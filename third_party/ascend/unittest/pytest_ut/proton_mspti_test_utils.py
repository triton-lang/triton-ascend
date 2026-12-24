"""MSPTI test support: run the same cases in a child with a live or replay library."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import triton


def run_mspti(test_file, tmp_path, *, replay=False):
    env = os.environ.copy()
    preloads = env.get("LD_PRELOAD", "").replace(":", " ").split()
    library = next((p for p in preloads if Path(p).name == "libmspti.so" or Path(p).name.startswith("libmspti.so.")),
                   None)
    if replay:
        preloads = [p for p in preloads if Path(p).name.split(".so")[0] != "libmspti"]
        library = str(_build_replay_library(tmp_path))
        env["LD_PRELOAD"] = " ".join([library, *preloads])
    elif not library:
        home = env.get("ASCEND_HOME_PATH")
        candidates = (Path(home) / d / "libmspti.so" for d in ("lib64", "tools/mspti/lib64")) if home else ()
        library = env.get("PROTON_MSPTI_LIBRARY_PATH") or next(
            (str(p) for p in candidates if p.is_file()), "libmspti.so")
        env["LD_PRELOAD"] = " ".join([library, *preloads])
    # Do not inherit e.g. -n auto: the parent fixture already assigned a device.
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run([
        sys.executable, test_file,
        str(torch.npu.current_device()),
        str(tmp_path), library, "replay" if replay else "live"
    ], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=600)
    selected = f"MSPTI: {library} (ASCEND_HOME_PATH={env.get('ASCEND_HOME_PATH')})"
    if result.returncode:
        pytest.fail(f"{selected}; child exited with {result.returncode}\n{result.stdout}", pytrace=False)
    print(selected)
    print(result.stdout, end="")


def _install_launch_replay(library, monkeypatch):
    # Deliver the runtime callback while the real launch hook's scope is still active.
    emit = library.protonTestReplayLaunch
    emit.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
    emit.restype = None
    launcher = triton.runtime.driver.active.launcher_cls
    original = launcher.__call__
    stream_ids = {}

    def launch(self, *args, **kwargs):
        exit_hook = args[8]

        def exit_with_activity(metadata):
            stream_id = stream_ids.setdefault(args[3], len(stream_ids) + 1)
            emit(self.metadata.name.encode(), torch.npu.current_device(), stream_id)
            if exit_hook is not None:
                exit_hook(metadata)

        return original(self, *args[:8], exit_with_activity, *args[9:], **kwargs)

    monkeypatch.setattr(launcher, "__call__", launch)


def run_mspti_cases(test_file):
    # The ELF loader ignores missing LD_PRELOAD entries; do not silently test dlopen instead.
    library = ctypes.CDLL(sys.argv[3], mode=os.RTLD_NOLOAD)
    torch.npu.set_device(int(sys.argv[1]))
    with pytest.MonkeyPatch.context() as monkeypatch:
        if sys.argv[4] == "replay":
            _install_launch_replay(library, monkeypatch)
        sys.exit(
            pytest.main([
                test_file, "--noconftest", "-o", "python_functions=case_*", "-o", "addopts=", "-o",
                "markers=proton_live_mspti: live MSPTI capture", "--basetemp",
                str(Path(sys.argv[2]) / "mspti"), "-v", "-s", "--tb=short"
            ]))


def _build_replay_library(tmp_path):
    # MsptiProfiler loads native symbols; compile the test double against this image's CANN headers.
    home = Path(os.environ["ASCEND_HOME_PATH"])
    library = tmp_path / "libmspti.so"
    subprocess.run([
        "c++", "-std=c++17", "-shared", "-fPIC", "-pthread", "-Wl,-soname,libmspti.so",
        f"-I{home / 'tools/mspti/include'}", f"-I{home / 'include'}", "-x", "c++", "-", "-o",
        str(library)
    ], input=_REPLAY_SOURCE, text=True, check=True)
    return library


_REPLAY_SOURCE = r"""
// Test-only MSPTI activity source. The subscriber and buffer consumer are TA's.
#include <mspti.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

struct msptiSubscriber_st {
  msptiCallbackFunc callback{};
  void *user{};
};

namespace {
msptiSubscriber_st subscriber;
msptiBuffersCallbackRequestFunc request;
msptiBuffersCallbackCompleteFunc complete;
bool launchEnabled, kernelEnabled, externalEnabled;
thread_local std::vector<uint64_t> externalIds;
std::atomic<uint64_t> nextId{1};

struct Launch {
  uint64_t id, externalId, start;
  uint32_t device, stream;
  std::string name;
};
std::mutex queueMutex;
std::vector<Launch> pending;

struct Packet {
  msptiActivityKernel kernel{};
  msptiActivityExternalCorrelation external{};
  bool kernelOnly{}, externalOnly{};
};
} // namespace

msptiResult msptiGetTimestamp(uint64_t *timestamp) {
  // Keep activities in the same, deliberately non-wall-clock, domain as
  // msptiGetTimestamp. The profiler must calibrate before emitting a trace.
  using namespace std::chrono;
  *timestamp = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
  return MSPTI_SUCCESS;
}

extern "C" void protonTestReplayLaunch(const char *name, uint32_t device,
                                       uint32_t stream) {
  if (!subscriber.callback || !launchEnabled || !kernelEnabled ||
      !externalEnabled)
    return;
  msptiCallbackData data{};
  data.correlationId = nextId++;
  data.symbolName = name;
  data.callbackSite = MSPTI_API_ENTER;
  subscriber.callback(subscriber.user, MSPTI_CB_DOMAIN_RUNTIME,
                      MSPTI_CBID_RUNTIME_AIV_LAUNCH, &data);
  if (!externalIds.empty()) {
    uint64_t start;
    msptiGetTimestamp(&start);
    std::lock_guard<std::mutex> lock(queueMutex);
    pending.push_back(
        {data.correlationId, externalIds.back(), start, device, stream, name});
  }
  data.callbackSite = MSPTI_API_EXIT;
  subscriber.callback(subscriber.user, MSPTI_CB_DOMAIN_RUNTIME,
                      MSPTI_CBID_RUNTIME_AIV_LAUNCH, &data);
}

extern "C" int protonTestSubscribed() { return subscriber.callback != nullptr; }

extern "C" void protonTestWorkerLaunch(uint32_t device) {
  std::thread worker(protonTestReplayLaunch, "worker", device, 1);
  worker.join();
}

msptiResult msptiSubscribe(msptiSubscriberHandle *handle, msptiCallbackFunc cb,
                           void *user) {
  subscriber = {cb, user};
  *handle = &subscriber;
  return MSPTI_SUCCESS;
}
msptiResult msptiUnsubscribe(msptiSubscriberHandle) {
  subscriber = {};
  return MSPTI_SUCCESS;
}
msptiResult msptiEnableCallback(uint32_t enable, msptiSubscriberHandle,
                                msptiCallbackDomain domain,
                                msptiCallbackId id) {
  if (domain == MSPTI_CB_DOMAIN_RUNTIME && id == MSPTI_CBID_RUNTIME_AIV_LAUNCH)
    launchEnabled = enable;
  return MSPTI_SUCCESS;
}
msptiResult
msptiActivityRegisterCallbacks(msptiBuffersCallbackRequestFunc req,
                               msptiBuffersCallbackCompleteFunc done) {
  request = req;
  complete = done;
  return MSPTI_SUCCESS;
}
msptiResult msptiActivityEnable(msptiActivityKind kind) {
  if (kind == MSPTI_ACTIVITY_KIND_KERNEL)
    kernelEnabled = true;
  if (kind == MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION)
    externalEnabled = true;
  return MSPTI_SUCCESS;
}
msptiResult msptiActivityDisable(msptiActivityKind kind) {
  if (kind == MSPTI_ACTIVITY_KIND_KERNEL)
    kernelEnabled = false;
  if (kind == MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION)
    externalEnabled = false;
  return MSPTI_SUCCESS;
}
msptiResult
msptiActivityPushExternalCorrelationId(msptiExternalCorrelationKind kind,
                                       uint64_t id) {
  if (kind != MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0)
    return MSPTI_ERROR_INVALID_PARAMETER;
  externalIds.push_back(id);
  return MSPTI_SUCCESS;
}
msptiResult
msptiActivityPopExternalCorrelationId(msptiExternalCorrelationKind kind,
                                      uint64_t *id) {
  if (kind != MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0 || externalIds.empty())
    return MSPTI_ERROR_INVALID_PARAMETER;
  *id = externalIds.back();
  externalIds.pop_back();
  return MSPTI_SUCCESS;
}

msptiResult msptiActivityFlushAll(uint32_t) {
  std::vector<Launch> launches;
  {
    std::lock_guard<std::mutex> lock(queueMutex);
    launches.swap(pending);
  }
  // A later stream can finish first. Attribution must use the correlation ID.
  std::reverse(launches.begin(), launches.end());
  for (const auto &l : launches) {
    uint8_t *buf = nullptr;
    size_t size = 0, maxRecords = 0;
    request(&buf, &size, &maxRecords);
    if (!buf || size < sizeof(Packet)) {
      complete(buf, size, 0);
      return MSPTI_ERROR_INVALID_PARAMETER;
    }
    auto *p = new (buf) Packet{};
    p->kernel.kind = MSPTI_ACTIVITY_KIND_KERNEL;
    p->kernel.name = l.name.c_str();
    p->kernel.ds.deviceId = l.device;
    p->kernel.ds.streamId = l.stream;
    p->kernel.correlationId = p->external.correlationId = l.id;
    p->kernel.start = l.start;
    p->kernel.end = p->kernel.start + 125;
    p->external.kind = MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION;
    p->external.externalKind = MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0;
    p->external.externalId = l.externalId;
    // Split alternate launches across callbacks. complete() releases the
    // original buffer, so the consumer must retain its own activity copy.
    if (l.id % 2) {
      const auto external = p->external;
      p->kernelOnly = true;
      complete(buf, size, sizeof(Packet));
      request(&buf, &size, &maxRecords);
      if (!buf || size < sizeof(Packet)) {
        complete(buf, size, 0);
        return MSPTI_ERROR_INVALID_PARAMETER;
      }
      p = new (buf) Packet{};
      p->external = external;
      p->externalOnly = true;
    }
    complete(buf, size, sizeof(Packet));
  }
  return MSPTI_SUCCESS;
}

msptiResult msptiActivityGetNextRecord(uint8_t *buf, size_t size,
                                       msptiActivity **record) {
  if (size != sizeof(Packet))
    return MSPTI_ERROR_INVALID_PARAMETER;
  auto *p = reinterpret_cast<Packet *>(buf);
  auto *kernel = reinterpret_cast<msptiActivity *>(&p->kernel);
  // Deliberately deliver KERNEL before its EXTERNAL_CORRELATION mapping.
  if (!*record && !p->externalOnly)
    *record = kernel;
  else if (!p->kernelOnly && (!*record || *record == kernel))
    *record = reinterpret_cast<msptiActivity *>(&p->external);
  else
    return MSPTI_ERROR_MAX_LIMIT_REACHED;
  return MSPTI_SUCCESS;
}
"""
