"""Exercise the TA MSPTI backend with deterministic activities, or with the real CANN library."""
import ctypes
import json
import math
import sys
import threading
import time

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("triton._C.libproton")
import triton
import triton.language as tl
import triton.profiler as proton

from proton_mspti_test_utils import run_mspti, run_mspti_cases


def test_mspti_cli(monkeypatch):
    from triton.profiler import proton as cli

    assert cli._select_backend() == "mspti"
    assert {"mspti", "instrumentation"} <= set(cli.libproton.get_available_profilers())
    monkeypatch.setattr(sys, "argv", ["proton", "-b", "mspti", "-m", "periodic_flushing", "profile.py"])
    args, command = cli.parse_arguments()
    assert (args.backend, args.mode, command) == ("mspti", "periodic_flushing", ["profile.py"])


@pytest.mark.proton_live_mspti
def test_mspti_live(tmp_path, pytestconfig):
    if not pytestconfig.getoption("--proton-live"):
        pytest.skip("real MSPTI activity capture requires --proton-live")
    run_mspti(__file__, tmp_path)


def test_mspti_replay(tmp_path):
    run_mspti(__file__, tmp_path, replay=True)


@triton.jit
def lifecycle_add_kernel(x_ptr, y_ptr, n: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < n
    tl.store(
        y_ptr + offsets,
        tl.load(x_ptr + offsets, mask=mask) + 1,
        mask=mask,
    )


def walk_profile(nodes):
    for node in nodes:
        yield node
        yield from walk_profile(node.get("children", []))


def launch(x, y, count, synchronize=True):
    for _ in range(count):
        lifecycle_add_kernel[(4, )](x, y, n=1024, block=256)
    if synchronize:
        torch.npu.synchronize()


def profile_kernel_count(profile):
    return sum(
        node.get("metrics", {}).get("count", 0)
        for node in walk_profile(profile)
        if node.get("frame", {}).get("name") == "lifecycle_add_kernel")


def kernel_count(path):
    return profile_kernel_count(json.loads(path.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def npu_tensors():
    x = torch.arange(1024, device="npu", dtype=torch.float32)
    y = torch.empty_like(x)
    launch(x, y, 1)
    return x, y


def case_deactivate_reactivate(tmp_path, npu_tensors):
    x, y = npu_tensors
    path = tmp_path / "reactivate.hatchet"
    session = proton.start(str(path.with_suffix("")), backend="mspti", hook="triton")
    try:
        with proton.scope("enabled_before"):
            launch(x, y, 2)
        proton.deactivate(session)
        launch(x, y, 3)
        proton.activate(session)
        with proton.scope("enabled_after"):
            launch(x, y, 4)
    finally:
        proton.finalize(session)

    profile = json.loads(path.read_text(encoding="utf-8"))
    scopes = {node.get("frame", {}).get("name") for node in walk_profile(profile)}
    assert kernel_count(path) == 6
    assert {"enabled_before", "enabled_after"}.issubset(scopes)


def case_multiple_sessions(tmp_path, npu_tensors):
    x, y = npu_tensors
    path0 = tmp_path / "session0.hatchet"
    path1 = tmp_path / "session1.hatchet"
    session0 = proton.start(str(path0.with_suffix("")), backend="mspti", hook="triton")
    session1 = proton.start(str(path1.with_suffix("")), backend="mspti", hook="triton")
    try:
        with proton.scope("both_sessions"):
            launch(x, y, 2)
        proton.finalize(session0)
        # Ending one session twice must not stop the shared MSPTI subscriber.
        proton.finalize(session0)
        with proton.scope("second_session_only"):
            launch(x, y, 3)
    finally:
        proton.finalize(session0)
        proton.finalize(session1)

    assert kernel_count(path0) == 2
    assert kernel_count(path1) == 5


def case_flush_read_clear(tmp_path, npu_tensors):
    x, y = npu_tensors
    session = proton.start(str(tmp_path / "read"), backend="mspti", hook="triton")
    try:
        with proton.scope("before"):
            launch(x, y, 2)
        phase = proton.data.advance_phase(session)
        assert phase == 1
        with proton.scope("after"):
            launch(x, y, 3)
        proton.deactivate(session, flushing=True)
        assert proton.data.is_phase_complete(session, 0)
        assert not proton.data.is_phase_complete(session, phase)
        for index, (name, expected) in enumerate((("before", 2), ("after", 3))):
            profile = proton.data.get(session, phase=index)
            assert profile_kernel_count(profile) == expected
            packed = proton.data.get_msgpack(session, phase=index)
            assert isinstance(packed, bytes)
            assert name.encode() in packed and b"lifecycle_add_kernel" in packed
        proton.data.clear(session, phase=phase, clear_up_to_phase=True)
        assert proton.data.get(session, phase=phase)[0]["children"] == []
        proton.activate(session)
        with proton.scope("fresh"):
            launch(x, y, 1)
        proton.deactivate(session, flushing=True)
        fresh = proton.data.get(session, phase=phase)
        assert profile_kernel_count(fresh) == 1
        assert [child["frame"]["name"] for child in fresh[0]["children"]] == ["fresh"]
    finally:
        proton.finalize(session)


@pytest.mark.parametrize("fmt", ["hatchet", "hatchet_msgpack", "chrome_trace"])
def case_periodic_flushing(tmp_path, npu_tensors, fmt):
    x, y = npu_tensors
    data = "trace" if fmt == "chrome_trace" else "tree"
    base = tmp_path / "steps"
    mode = "periodic_flushing" if fmt == "hatchet" else f"periodic_flushing:format={fmt}"
    session = proton.start(str(base), backend="mspti", hook="triton", data=data, mode=mode)
    try:
        with proton.scope("first"):
            launch(x, y, 1)
        proton.data.advance_phase(session)
        with proton.scope("second"):
            launch(x, y, 2)
        # A new launch must export the previous phase without deactivating.
        assert proton.data.is_phase_complete(session, 0)
        assert (tmp_path / f"steps.part_0.{fmt}").stat().st_size > 0
        proton.deactivate(session, flushing=True)
    finally:
        proton.finalize(session, output_format=fmt)
    assert len(list(tmp_path.glob(f"steps*.{fmt}"))) == 2
    for phase, name in enumerate(("first", "second")):
        path = tmp_path / f"steps.part_{phase}.{fmt}"
        if fmt == "hatchet_msgpack":
            packed = path.read_bytes()
            assert name.encode() in packed and b"lifecycle_add_kernel" in packed
            continue
        profile = json.loads(path.read_text())
        if data == "trace":
            kernels = [e for e in profile["traceEvents"] if e.get("cat") == "kernel"]
            assert len(kernels) == phase + 1
            assert all(name in e["args"]["call_stack"] for e in kernels)
        else:
            assert profile_kernel_count(profile) == phase + 1
            assert [child["frame"]["name"] for child in profile[0]["children"]] == [name]


def case_exception_and_restart(tmp_path, npu_tensors):
    x, y = npu_tensors
    first = proton.start(str(tmp_path / "aborted"), backend="mspti", hook="triton")
    try:
        with pytest.raises(ValueError, match="interrupted"):
            with proton.scope("exception"):
                launch(x, y, 1)
                raise ValueError("interrupted")
    finally:
        proton.finalize(first)
    assert kernel_count(tmp_path / "aborted.hatchet") == 1
    second = proton.start(str(tmp_path / "resumed"), backend="mspti", hook="triton")
    try:
        with proton.scope("resumed"):
            launch(x, y, 2)
    finally:
        proton.finalize(second)
    profile = json.loads((tmp_path / "resumed.hatchet").read_text())
    assert profile_kernel_count(profile) == 2
    assert [child["frame"]["name"] for child in profile[0]["children"]] == ["resumed"]


def case_vector_metrics(tmp_path, npu_tensors):
    x, y = npu_tensors
    metrics = {
        "bytes": torch.tensor([64, 32], device="npu"),
        "flops32": [16, 8],
        "samples": torch.tensor(2, device="npu"),
    }
    session = proton.start(str(tmp_path / "metrics"), backend="mspti")
    try:
        with proton.scope("work", metrics=metrics):
            launch(x, y, 1)
        proton.deactivate(session, flushing=True)
        profile = proton.data.get(session)
    finally:
        proton.finalize(session)
    work = next(child for child in profile[0]["children"] if child["frame"]["name"] == "work")
    assert work["metrics"]["bytes"] == [64, 32]
    assert work["metrics"]["flops32"] == [16.0, 8.0]
    assert work["metrics"]["samples"] == 2
    assert profile_kernel_count([work]) == 1


def case_do_bench_proton(npu_tensors):
    from triton.testing import do_bench_proton

    x, y = npu_tensors
    # Two launches in one iteration must contribute to the same sample.
    samples = do_bench_proton(lambda: launch(x, y, 2, synchronize=False), warmup=0, rep=0, return_mode="all")
    assert samples and all(math.isfinite(t) and t > 0 for t in samples)
    if hasattr(ctypes.CDLL(None), "protonTestReplayLaunch"):
        assert all(t == pytest.approx(250 / 1e6) for t in samples)


def case_restart_after_finalize(tmp_path, npu_tensors):
    x, y = npu_tensors
    for index, expected in enumerate((1, 2)):
        path = tmp_path / f"restart{index}.hatchet"
        session = proton.start(str(path.with_suffix("")), hook="triton")
        try:
            launch(x, y, expected)
        finally:
            proton.finalize(session)
        assert kernel_count(path) == expected


def case_state_without_hook(tmp_path, npu_tensors):
    x, y = npu_tensors
    path = tmp_path / "state_no_hook.hatchet"
    session = proton.start(str(path.with_suffix("")), backend="mspti")
    try:
        with proton.scope("state_scope"):
            with proton.state("warmup"):
                launch(x, y, 1)
            with proton.state("steady"):
                launch(x, y, 1)
    finally:
        proton.finalize(session)

    profile = json.loads(path.read_text(encoding="utf-8"))
    root = profile[0]
    scope = next(child for child in root["children"] if child.get("frame", {}).get("name") == "state_scope")
    states = {child.get("frame", {}).get("name"): child for child in scope.get("children", [])}
    assert states.keys() == {"warmup", "steady"}
    for state in states.values():
        kernels = [
            node for node in walk_profile(state.get("children", []))
            if node.get("frame", {}).get("name") == "lifecycle_add_kernel"
        ]
        assert len(kernels) == 1
        assert kernels[0].get("metrics", {}).get("count") == 1


def case_python_context_on_worker(tmp_path):
    # PyDLL holds the GIL while the caller waits for the runtime callback.
    launch_worker = getattr(ctypes.PyDLL(None), "protonTestWorkerLaunch", None)
    if launch_worker is None:
        pytest.skip("requires the MSPTI replay library")
    launch_worker.argtypes = [ctypes.c_uint32]
    launch_worker.restype = None
    session = proton.start(str(tmp_path / "worker"), backend="mspti", context="python")
    try:
        with proton.state("queued"):
            launch_worker(torch.npu.current_device())
    finally:
        proton.finalize(session)
    root = json.loads((tmp_path / "worker.hatchet").read_text())[0]
    state, = root["children"]
    kernel, = state["children"]
    assert state["frame"]["name"] == "queued"
    assert kernel["frame"]["name"] == "worker"
    assert kernel["metrics"]["count"] == 1


def case_multiple_streams(tmp_path, npu_tensors):
    x, _ = npu_tensors
    path = tmp_path / "streams.hatchet"
    session = proton.start(str(path.with_suffix("")), backend="mspti", hook="triton")
    try:
        streams = [torch.npu.Stream(), torch.npu.Stream()]
        outputs = [torch.empty_like(x), torch.empty_like(x)]
        for i, (stream, output) in enumerate(zip(streams, outputs)):
            with torch.npu.stream(stream), proton.scope(f"stream_{i}"):
                launch(x, output, 3 + 2 * i, synchronize=False)
        torch.npu.synchronize()
    finally:
        proton.finalize(session)

    profile = json.loads(path.read_text())
    assert profile_kernel_count(profile) == 8
    assert {node["frame"]["name"]: profile_kernel_count([node])
            for node in profile[0]["children"]} == {"stream_0": 3, "stream_1": 5}


def case_multiple_threads(tmp_path, npu_tensors):
    x, _ = npu_tensors
    path = tmp_path / "threads.hatchet"
    session = proton.start(str(path.with_suffix("")), backend="mspti", hook="triton")
    errors = []

    def worker():
        try:
            torch.npu.set_device(x.device)
            stream = torch.npu.Stream()
            output = torch.empty_like(x)
            with torch.npu.stream(stream):
                launch(x, output, 3, synchronize=False)
            stream.synchronize()
        except Exception as error:
            errors.append(error)

    try:
        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors
        torch.npu.synchronize()
    finally:
        proton.finalize(session)

    assert kernel_count(path) == 6


def case_chrome_trace(tmp_path, npu_tensors):
    x, y = npu_tensors
    path = tmp_path / "trace.chrome_trace"
    session = proton.start(
        str(path.with_suffix("")),
        data="trace",
        backend="mspti",
        hook="triton",
    )
    try:
        with proton.scope("trace_scope") as scope:
            launch(x, y, 2)
    finally:
        proton.finalize(session)

    trace = json.loads(path.read_text(encoding="utf-8"))
    assert abs(time.time_ns() - trace["baseTimeNanoseconds"]) < 60 * 1_000_000_000
    events = trace["traceEvents"]
    cpu, = [e for e in events if e.get("cat") == "scope" and e["name"] == "trace_scope"]
    assert cpu["args"]["scope_id"] == scope.id
    kernels = [e for e in events if e.get("cat") == "kernel" and e["name"] == "lifecycle_add_kernel"]
    assert len(kernels) == 2
    for kernel in kernels:
        assert kernel["dur"] > 0 and "trace_scope" in kernel["args"]["call_stack"]
        assert cpu["ts"] <= kernel["ts"] <= cpu["ts"] + cpu["dur"]
    flows = [e for e in events if e.get("cat") == "flow"]
    starts = [e["id"] for e in flows if e["ph"] == "s"]
    ends = [e for e in flows if e["ph"] == "f"]
    assert len(set(starts)) == 2 and sorted(starts) == sorted(e["id"] for e in ends)
    assert sorted(e["ts"] for e in ends) == sorted(e["ts"] for e in kernels)


def case_smoke(tmp_path, npu_tensors):
    x, y = npu_tensors
    path = tmp_path / "smoke.hatchet"
    session = proton.start(str(path.with_suffix("")), backend="mspti", hook="triton")
    try:
        with proton.scope("vector_add"):
            launch(x, y, 5)
    finally:
        proton.finalize(session)
    torch.testing.assert_close(y, x + 1)
    root, devices = json.loads(path.read_text())
    scope, = root["children"]
    kernel, = scope["children"]
    assert scope["frame"]["name"] == "vector_add"
    assert kernel["frame"]["name"] == "lifecycle_add_kernel"
    metrics = kernel["metrics"]
    assert metrics["count"] == 5 and metrics["time (ns)"] > 0
    if hasattr(ctypes.CDLL(None), "protonTestReplayLaunch"):
        assert metrics["time (ns)"] == 5 * 125
    info = devices["NPU"][str(metrics["device_id"])]
    assert info["arch"] not in ("", "ascend") and info["bus_width"] >= 0
    assert info["num_sms"] > 0
    assert all(info[key] >= 0 for key in ("clock_rate", "memory_clock_rate"))


def launch_metadata(grid, metadata, args):
    return {"name": "named_add", "flops32": args["n"], "bytes": args["n"] * 12}


@triton.jit(launch_metadata=launch_metadata)
def metadata_add(x, y, z, n: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(z + offsets,
             tl.load(x + offsets, offsets < n, other=0) + tl.load(y + offsets, offsets < n, other=0), offsets < n)


def case_resume_after_other_session_ends(tmp_path, npu_tensors):
    x, y = npu_tensors
    first = proton.start(str(tmp_path / "first"), backend="mspti")
    second = proton.start(str(tmp_path / "second"), backend="mspti", hook="triton")
    try:
        proton.deactivate(second, flushing=True)
        launch(x, y, 1)
        proton.finalize(first)
        subscribed = getattr(ctypes.CDLL(None), "protonTestSubscribed", None)
        if subscribed:
            assert subscribed()
        proton.activate(second)
        metadata_add[(4, )](x, x, y, 1024, BLOCK=256)
        torch.npu.synchronize()
    finally:
        proton.finalize(first)
        proton.finalize(second)
    if subscribed:
        assert not subscribed()
    assert kernel_count(tmp_path / "first.hatchet") == 1
    profile = json.loads((tmp_path / "second.hatchet").read_text())
    named, = [node for node in walk_profile(profile) if node.get("frame", {}).get("name") == "named_add"]
    assert named["metrics"]["flops32"] == 1024
    assert profile_kernel_count(profile) == 0


def case_metadata_filter(tmp_path, npu_tensors):
    from triton.profiler.hooks.launch import LaunchHook

    x, y = npu_tensors
    metadata_add[(4, )](x, x, y, 1024, BLOCK=256)
    torch.npu.synchronize()
    hook = LaunchHook()
    session = proton.start(str(tmp_path / "filtered"), backend="mspti", hook=hook)
    try:
        hook.configure(exclude="metadata_add")
        with proton.scope("excluded"):
            metadata_add[(4, )](x, x, y, 1024, BLOCK=256)
            torch.npu.synchronize()
        hook.configure()
        with proton.scope("included"):
            metadata_add[(4, )](x, x, y, 1024, BLOCK=256)
            torch.npu.synchronize()
    finally:
        hook.configure()
        proton.finalize(session)
    profile = json.loads((tmp_path / "filtered.hatchet").read_text())
    named, = [node for node in walk_profile(profile) if node.get("frame", {}).get("name") == "named_add"]
    assert named["metrics"]["count"] == 1
    assert named["metrics"]["flops32"] == 1024
    included = next(child for child in profile[0]["children"] if child["frame"]["name"] == "included")
    assert named in included["children"]


@pytest.mark.parametrize("hook", [None, "triton"])
@pytest.mark.parametrize("limit_cores", [False, True])
def case_mspti_metadata_and_activation(tmp_path, monkeypatch, hook, limit_cores):
    n = 1024
    x = torch.arange(n, device="npu", dtype=torch.float32)
    y = torch.ones_like(x)
    z = torch.empty_like(x)

    def launch():
        metadata_add[(4, )](x, y, z, n, BLOCK=256)
        torch.npu.synchronize()

    launch()
    utils = triton.runtime.driver.active.utils
    hardware_aic, hardware_aiv = utils.get_device_core()
    divisor = math.gcd(hardware_aic, hardware_aiv)
    if limit_cores:
        monkeypatch.setenv("NPU_DEVICE_LIMIT", f"{hardware_aic // divisor},{hardware_aiv // divisor}")
    else:
        monkeypatch.delenv("NPU_DEVICE_LIMIT", raising=False)
    expected_aiv = hardware_aiv // divisor if limit_cores else hardware_aiv
    base = tmp_path / "mspti"
    # Also exercises default NPU -> MSPTI backend selection.
    session = proton.start(str(base), hook=hook)
    try:
        with proton.scope("before"):
            launch()
        proton.deactivate(session)
        launch()
        proton.activate(session)
        with proton.scope("after"):
            launch()
            launch()
    finally:
        proton.finalize(session)
    torch.testing.assert_close(z, x + y)
    profile = json.loads(base.with_suffix(".hatchet").read_text())
    scopes = {child["frame"]["name"]: child for child in profile[0]["children"]}
    assert scopes.keys() == {"before", "after"}
    for scope, count in (("before", 1), ("after", 2)):
        kernels = [node for node in walk_profile([scopes[scope]]) if node.get("metrics", {}).get("count", 0)]
        assert len(kernels) == 1
        kernel = kernels[0]
        metrics = kernel["metrics"]
        assert metrics["count"] == count
        assert metrics["time (ns)"] > 0
        assert metrics["device_type"] == "NPU"
        assert str(metrics["device_id"]) in profile[1]["NPU"]
        device_info = profile[1]["NPU"][str(metrics["device_id"])]
        assert device_info["num_sms"] == expected_aiv
        assert device_info["arch"] == utils.get_arch()
        logical_device = int(metrics["device_id"])
        assert device_info["clock_rate"] == utils.get_vector_clock_rate(logical_device)
        assert device_info["memory_clock_rate"] == utils.get_hbm_clock_rate(logical_device)
        if hook == "triton":
            assert kernel["frame"]["name"] == "named_add"
            assert metrics["flops32"] == n * count
            assert metrics["bytes"] == n * 12 * count
        else:
            assert kernel["frame"]["name"] == "metadata_add"
            assert "flops32" not in metrics


def case_mspti_unavailable_device_clocks(tmp_path, monkeypatch):
    n = 1024
    x = torch.arange(n, device="npu", dtype=torch.float32)
    y = torch.ones_like(x)
    z = torch.empty_like(x)
    metadata_add[(4, )](x, y, z, n, BLOCK=256)
    torch.npu.synchronize()
    utils = triton.runtime.driver.active.utils
    native = utils._load_mod()
    monkeypatch.setattr(utils, "get_vector_clock_rate", lambda device: native.get_vector_clock_rate(999999))
    monkeypatch.setattr(utils, "get_hbm_clock_rate", lambda device: native.get_hbm_clock_rate(999999))
    base = tmp_path / "unavailable_clocks"
    session = proton.start(str(base), backend="mspti", hook="triton")
    try:
        metadata_add[(4, )](x, y, z, n, BLOCK=256)
        torch.npu.synchronize()
    finally:
        with pytest.warns(RuntimeWarning, match="clock rate is unavailable"):
            proton.finalize(session)
    profile = json.loads(base.with_suffix(".hatchet").read_text())
    kernels = [node for node in walk_profile([profile[0]]) if node.get("metrics", {}).get("count", 0)]
    assert len(kernels) == 1
    assert kernels[0]["metrics"]["count"] == 1
    assert kernels[0]["metrics"]["time (ns)"] > 0
    info = profile[1]["NPU"][str(kernels[0]["metrics"]["device_id"])]
    assert info["clock_rate"] == info["memory_clock_rate"] == 0


if __name__ == "__main__":
    run_mspti_cases(__file__)
