#include "Profiler/Mspti/MsptiProfiler.h"
#include "Context/Context.h"
#include "Context/Python.h"
#include "Data/Metric.h"
#include "Device.h"
#include "Driver/GPU/MsptiApi.h"
#include "Profiler/Instrumentation/AscendRuntime.h"
#include "Utility/Env.h"
#include "Utility/Errors.h"
#include "Utility/String.h"

#include <Python.h>

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace proton {

template <>
thread_local GPUProfiler<MsptiProfiler>::ThreadState
    GPUProfiler<MsptiProfiler>::threadState(MsptiProfiler::instance());

namespace {

thread_local std::vector<bool> callbackHasExternalId;
// Triton launch hooks and MSPTI runtime callbacks can run on different
// threads. Preserve launch order so callbacks can reuse hook-created ops.
std::deque<uint64_t> pendingExternalIds;
std::mutex pendingExternalIdsMutex;
// A kernel and its external correlation can arrive in either order, even in
// separate MSPTI buffers. Own the name beyond the lifetime of its record.
struct PendingKernel {
  msptiActivityKernel activity;
  std::string name;
};
std::unordered_map<uint64_t, PendingKernel> pendingKernels;
std::mutex activityMutex;
std::mutex activeStatesMutex;
std::map<std::thread::id, Context> activeStates;

std::optional<Context> getActiveState() {
  std::lock_guard<std::mutex> lock(activeStatesMutex);
  if (activeStates.empty())
    return std::nullopt;
  const auto &state = activeStates.begin()->second;
  for (const auto &entry : activeStates) {
    if (entry.second != state)
      return std::nullopt;
  }
  return state;
}

class ScopedCallbackState {
public:
  ScopedCallbackState() : previousState(ContextSource::getThreadState()) {
    if (previousState.has_value())
      return;
    auto activeState = getActiveState();
    if (!activeState.has_value())
      return;
    ContextSource::setThreadState(std::move(activeState));
    installedState = true;
  }

  ~ScopedCallbackState() {
    if (installedState)
      ContextSource::setThreadState(std::move(previousState));
  }

private:
  std::optional<Context> previousState;
  bool installedState{false};
};

// A runtime worker must not wait for the GIL while Python waits for it.
// Keep the propagated state, including the normal metadata scope expansion.
struct StateOnlyContext : ContextSource {
  size_t getDepth() override { return 0; }
  std::vector<Context> getContextsImpl() override { return {}; }
};

DataEntry captureEntry(Data *data, ContextSource *source) {
  if (dynamic_cast<PythonContextSource *>(source)) {
#ifndef Py_LIMITED_API
    if (PyGILState_Check())
      return data->addOp();
#endif
    return data->addOp(data->getPhaseInfo().current, Data::kRootEntryId,
                       StateOnlyContext{}.getContexts());
  }
  return data->addOp();
}

std::unique_ptr<Metric>
convertActivityToMetric(const msptiActivityKernel *kernel) {
  if (kernel->start == 0 && kernel->end == 0)
    return nullptr;
  if (kernel->start >= kernel->end)
    return nullptr;
  return std::make_unique<KernelMetric>(
      static_cast<uint64_t>(kernel->start), static_cast<uint64_t>(kernel->end),
      /*invocations=*/1, static_cast<uint64_t>(kernel->ds.deviceId),
      static_cast<uint64_t>(DeviceType::NPU),
      static_cast<uint64_t>(kernel->ds.streamId));
}

void processActivityKernel(GPUCorrelation &correlation,
                           const msptiActivityKernel *kernel,
                           const std::string &activityKernelName) {
  auto corrId = kernel->correlationId;
  size_t externId = 0;
  if (!correlation.corrIdToExternId.withRead(
          corrId, [&](size_t value) { externId = value; })) {
    if (correlation.externIdToState.size() != 0)
      pendingKernels.try_emplace(corrId,
                                 PendingKernel{*kernel, activityKernelName});
    return;
  }
  correlation.corrIdToExternId.erase(corrId);
  bool isMissingName = false;
  DataToEntryMap dataToEntry;
  if (!correlation.externIdToState.withRead(
          externId, [&](const ExternIdState &state) {
            isMissingName = state.isMissingName;
            dataToEntry = state.dataToEntry;
          })) {
    return;
  }
  const std::string apiKernelName =
      activityKernelName.empty() ? "kernel" : activityKernelName;
  for (auto &[data, entry] : dataToEntry) {
    auto metric = convertActivityToMetric(kernel);
    if (!metric)
      continue;
    if (isMissingName) {
      auto child =
          data->addOp(entry.phase, entry.id, {Context(apiKernelName)});
      child.upsertMetric(std::move(metric));
    } else {
      entry.upsertMetric(std::move(metric));
    }
  }
  correlation.externIdToState.erase(externId);
  correlation.complete(1, externId);
}

bool isDriverAPILaunch(msptiCallbackId cbId) {
  return cbId == MSPTI_CBID_RUNTIME_LAUNCH ||
         cbId == MSPTI_CBID_RUNTIME_AICPU_LAUNCH ||
         cbId == MSPTI_CBID_RUNTIME_AIV_LAUNCH ||
         cbId == MSPTI_CBID_RUNTIME_FFTS_LAUNCH ||
         cbId == MSPTI_CBID_RUNTIME_CPU_LAUNCH;
}

void setRuntimeCallbacks(msptiSubscriberHandle subscriber, bool enable) {
#define CALLBACK_ENABLE(id)                                                    \
  mspti::enableCallback<true>(static_cast<uint32_t>(enable), subscriber,       \
                              MSPTI_CB_DOMAIN_RUNTIME, (id))

  CALLBACK_ENABLE(MSPTI_CBID_RUNTIME_LAUNCH);
  CALLBACK_ENABLE(MSPTI_CBID_RUNTIME_AICPU_LAUNCH);
  CALLBACK_ENABLE(MSPTI_CBID_RUNTIME_AIV_LAUNCH);
  CALLBACK_ENABLE(MSPTI_CBID_RUNTIME_FFTS_LAUNCH);
  CALLBACK_ENABLE(MSPTI_CBID_RUNTIME_CPU_LAUNCH);
#undef CALLBACK_ENABLE
}

} // namespace

struct MsptiProfiler::MsptiProfilerPimpl
    : public GPUProfiler<MsptiProfiler>::GPUProfilerPimplInterface {

  MsptiProfilerPimpl(MsptiProfiler &profiler)
      : GPUProfiler<MsptiProfiler>::GPUProfilerPimplInterface(profiler) {}
  virtual ~MsptiProfilerPimpl() = default;

  void doStart() override;
  void doFlush() override;
  void doStop() override;

  static void allocBuffer(uint8_t **buffer, size_t *bufferSize,
                          size_t *maxNumRecords);
  static void completeBuffer(uint8_t *buffer, size_t size, size_t validSize);
  static void callbackFn(void *userData, msptiCallbackDomain domain,
                         msptiCallbackId cbId, const msptiCallbackData *cbData);

  static constexpr size_t BufferSize = 64 * 1024 * 1024;

  msptiSubscriberHandle subscriber{};
};

void MsptiProfiler::MsptiProfilerPimpl::allocBuffer(uint8_t **buffer,
                                                    size_t *bufferSize,
                                                    size_t *maxNumRecords) {
  *buffer = static_cast<uint8_t *>(std::malloc(BufferSize));
  if (!*buffer)
    throw std::runtime_error("[proton/mspti] allocBuffer: malloc failed");
  *bufferSize = BufferSize;
  *maxNumRecords = 0;
}

void MsptiProfiler::MsptiProfilerPimpl::completeBuffer(uint8_t *buffer,
                                                       size_t /*size*/,
                                                       size_t validSize) {
  std::unique_ptr<uint8_t, decltype(&std::free)> owner(buffer, std::free);
  if (validSize == 0 || buffer == nullptr)
    return;

  auto &correlation = threadState.profiler.correlation;
  // Serialize matching and writes to the same DataEntry across buffers.
  std::lock_guard<std::mutex> lock(activityMutex);
  msptiActivity *record = nullptr;
  do {
    auto status =
        mspti::activityGetNextRecord<false>(buffer, validSize, &record);
    if (status == MSPTI_SUCCESS) {
      if (record->kind == MSPTI_ACTIVITY_KIND_KERNEL) {
        auto *kernel = reinterpret_cast<const msptiActivityKernel *>(record);
        processActivityKernel(correlation, kernel,
                              kernel->name ? kernel->name : "");
      } else if (record->kind == MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
        auto *external =
            reinterpret_cast<const msptiActivityExternalCorrelation *>(record);
        if (external->externalKind == MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0 &&
            correlation.externIdToState.contains(external->externalId)) {
          const auto id = external->correlationId;
          correlation.corrIdToExternId.insert(id, external->externalId);
          auto pending = pendingKernels.find(id);
          if (pending != pendingKernels.end()) {
            processActivityKernel(correlation, &pending->second.activity,
                                  pending->second.name);
            pendingKernels.erase(pending);
          }
        }
      }
    } else if (status == MSPTI_ERROR_MAX_LIMIT_REACHED) {
      break;
    } else {
      throw std::runtime_error("mspti::activityGetNextRecord failed");
    }
  } while (true);
}

void MsptiProfiler::MsptiProfilerPimpl::callbackFn(
    void * /*userData*/, msptiCallbackDomain domain, msptiCallbackId cbId,
    const msptiCallbackData *cbData) {
  if (domain != MSPTI_CB_DOMAIN_RUNTIME)
    return;
  if (!isDriverAPILaunch(cbId))
    return;

  auto &profiler = threadState.profiler;
  if (cbData->callbackSite == MSPTI_API_ENTER) {
    uint64_t externalId = Scope::DummyScopeId;
    {
      std::lock_guard<std::mutex> lock(pendingExternalIdsMutex);
      // Prefer the same-thread hook when concurrent streams launch in a
      // different order. Only a task-queue worker needs the FIFO fallback.
      auto launch = pendingExternalIds.begin();
      if (!threadState.scopeStack.empty())
        launch = std::find(launch, pendingExternalIds.end(),
                           threadState.scopeStack.back().scopeId);
      if (launch != pendingExternalIds.end()) {
        externalId = *launch;
        pendingExternalIds.erase(launch);
      }
    }

    if (externalId == Scope::DummyScopeId) {
      // Non-Triton launches have no hook. Snapshot the active sessions
      // here and attach the kernel name when the activity arrives.
      std::lock_guard<std::mutex> lock(profiler.sessionsMutex);
      ScopedCallbackState callbackState;
      DataToEntryMap entries;
      for (const auto &[data, source] : profiler.sessions)
        if (source)
          entries.emplace(data, captureEntry(data, source));
      if (entries.empty()) {
        callbackHasExternalId.push_back(false);
        return;
      }
      externalId = Scope::getNewScopeId();
      profiler.correlation.externIdToState.upsert(
          externalId, [&](ExternIdState &state) {
            state.dataToEntry = std::move(entries);
            state.isMissingName = true;
          });
      profiler.correlation.submit(1, externalId);
    }
    mspti::activityPushExternalCorrelationId<true>(
        MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, externalId);
    callbackHasExternalId.push_back(true);
  } else if (cbData->callbackSite == MSPTI_API_EXIT &&
             !callbackHasExternalId.empty()) {
    if (callbackHasExternalId.back()) {
      uint64_t externalId = 0;
      mspti::activityPopExternalCorrelationId<true>(
          MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &externalId);
    }
    callbackHasExternalId.pop_back();
  }
}

void MsptiProfiler::MsptiProfilerPimpl::doStart() {
  profiler.correlation.clear();
  mspti::subscribe<true>(&subscriber, callbackFn, nullptr);
  try {
    mspti::activityRegisterCallbacks<true>(allocBuffer, completeBuffer);
    mspti::activityEnable<true>(MSPTI_ACTIVITY_KIND_KERNEL);
    mspti::activityEnable<true>(MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
    setRuntimeCallbacks(subscriber, /*enable=*/true);
    // Exclude lazy symbol resolution and clock setup from calibration.
    uint64_t timestamp;
    mspti::getTimestamp<true>(&timestamp);
    profiler.timestampOffsetNs =
        detail::computeTimestampOffsetNs(mspti::getTimestamp<true>);
  } catch (...) {
    mspti::activityDisable<false>(MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
    mspti::activityDisable<false>(MSPTI_ACTIVITY_KIND_KERNEL);
    mspti::unsubscribe<false>(subscriber);
    subscriber = nullptr;
    throw;
  }
}

void MsptiProfiler::MsptiProfilerPimpl::doFlush() {
  unsigned attempt = 0;
  profiler.correlation.flush(/*maxRetries=*/100, /*sleepUs=*/10, [&]() {
    if (attempt++ == 1) {
      // MSPTI 26.1 may only drain the host activity buffer. On the first
      // retry, cycle KERNEL once to drain the device channel as well.
      mspti::activityDisable<true>(MSPTI_ACTIVITY_KIND_KERNEL);
      mspti::activityFlushAll<true>(/*flag=*/0);
      mspti::activityEnable<true>(MSPTI_ACTIVITY_KIND_KERNEL);
      return;
    }
    mspti::activityFlushAll<true>(/*flag=*/0);
  });
  mspti::activityFlushAll<true>(/*flag=*/1);

  {
    // The forced flush is the end of this batch. Never retain references to
    // DataEntries past a clear/finalize, even if MSPTI dropped a record.
    std::scoped_lock lock(activityMutex, pendingExternalIdsMutex);
    if (const auto missing = profiler.correlation.externIdToState.size())
      std::cerr << "[PROTON] MSPTI did not return " << missing
                << " kernel activity record(s) after forced flush\n";
    profiler.correlation.clear();
    pendingExternalIds.clear();
    pendingKernels.clear();
  }
  if (profiler.periodicFlushingEnabled) {
    DataPhases phases;
    for (auto *data : profiler.dataSet)
      detail::updateDataPhases(phases, data, data->getPhaseInfo().current);
    profiler.flushDataPhases(phases, nullptr);
  }
}

void MsptiProfiler::MsptiProfilerPimpl::doStop() {
  mspti::activityDisable<true>(MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
  mspti::activityDisable<true>(MSPTI_ACTIVITY_KIND_KERNEL);
  setRuntimeCallbacks(subscriber, /*enable=*/false);
  mspti::unsubscribe<true>(subscriber);
  subscriber = nullptr;
  {
    std::lock_guard<std::mutex> lock(activeStatesMutex);
    activeStates.clear();
  }
  std::scoped_lock lock(activityMutex, pendingExternalIdsMutex);
  profiler.correlation.clear();
  pendingExternalIds.clear();
  pendingKernels.clear();
}

MsptiProfiler::MsptiProfiler() {
  metricBuffer = std::make_unique<MetricBuffer>(
      getIntEnv("TRITON_PROFILE_METRIC_BUFFER_SIZE", 64 * 1024 * 1024),
      &AscendRuntime::instance(), /*mappedHostBuffer=*/false);
  pImpl = std::make_unique<MsptiProfilerPimpl>(*this);
}

MsptiProfiler::~MsptiProfiler() = default;

void MsptiProfiler::setSessionContext(Data *data, ContextSource *source) {
  std::lock_guard<std::mutex> lock(sessionsMutex);
  sessions[data] = source;
}

bool MsptiProfiler::releaseSession(Data *data) {
  std::lock_guard<std::mutex> lock(sessionsMutex);
  sessions.erase(data);
  return sessions.empty();
}

void MsptiProfiler::setState(std::optional<Context> state) {
  std::lock_guard<std::mutex> lock(activeStatesMutex);
  const auto threadId = std::this_thread::get_id();
  activeStates.erase(threadId);
  if (state)
    activeStates.try_emplace(threadId, state->name, true);
}

void MsptiProfiler::startOp(const Scope &scope) {
  // Finish older phases before submitting the first launch of the next one.
  // Serializing from the MSPTI worker can block on Python device queries.
  if (periodicFlushingEnabled) {
    for (auto *data : dataSet) {
      const auto phase = data->getPhaseInfo();
      if (phase.current && !phase.isComplete(phase.current - 1)) {
        flush();
        break;
      }
    }
  }
  GPUProfiler<MsptiProfiler>::startOp(scope);
  correlation.externIdToState.upsert(scope.scopeId, [&](ExternIdState &state) {
    state.numNodes = 1;
    state.dataToEntry = threadState.dataToEntry;
    state.isMissingName = false;
  });
  std::lock_guard<std::mutex> lock(pendingExternalIdsMutex);
  // Account for work waiting in the host task queue too. The activity's
  // correlation ID is assigned later, so pair submit/complete by external ID.
  correlation.submit(1, scope.scopeId);
  pendingExternalIds.push_back(static_cast<uint64_t>(scope.scopeId));
}

void MsptiProfiler::stopOp(const Scope &scope) {
  GPUProfiler<MsptiProfiler>::stopOp(scope);
}

void MsptiProfiler::doSetMode(const std::vector<std::string> &modeAndOptions) {
  const auto mode = toLower(modeAndOptions.front());
  periodicFlushingEnabled = false;
  periodicFlushingFormat.clear();
  if (mode == "periodic_flushing")
    detail::setPeriodicFlushingMode(periodicFlushingEnabled,
                                    periodicFlushingFormat, modeAndOptions,
                                    "MsptiProfiler");
  else if (!mode.empty())
    throw makeInvalidArgument("MsptiProfiler: unsupported mode: " + mode);
}

} // namespace proton
