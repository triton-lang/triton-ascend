"""Exercise the same instrumented vector add on software-buffer and hardware-sampled NPUs."""
import json
import math
import struct
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("triton._C.libproton")
import triton
import triton.language as tl
import triton.profiler as proton
import triton.profiler.language as pl
from triton.backends.ascend.compiler import NPUOptions


def _is_a5():
    arch = triton.runtime.driver.active.get_current_target().arch
    return isinstance(arch, str) and arch.startswith(("Ascend910_95", "Ascend950"))


@triton.jit
def scoped_add(x, y, z, n: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with pl.scope("kernel"):
        with pl.scope("load"):
            left = tl.load(x + offsets, offsets < n, other=0)
            right = tl.load(y + offsets, offsets < n, other=0)
        with pl.scope("compute"):
            result = left + right
        with pl.scope("store"):
            tl.store(z + offsets, result, offsets < n)


@pytest.fixture(autouse=True)
def instrumentation_semantic(monkeypatch):
    monkeypatch.setattr(pl, "_SEMANTICS", pl._SEMANTICS.copy())
    pl.enable_semantic("triton")
    monkeypatch.delenv("PROTON_INSTRUMENTATION_WARMUP_LAUNCHES", raising=False)


def _check_instrumentation(tmp_path, n):
    x = torch.randn(n, device="npu")
    y = torch.randn_like(x)
    out = torch.empty_like(x)
    grid = (16, )
    block = triton.cdiv(n, grid[0])
    # Keep one group per logical program on software buffers. Older compilers do not batch.
    options = {"block_batching_factor": 1} if hasattr(NPUOptions, "block_batching_factor") else {}

    def launch():
        kernel = scoped_add[grid](x, y, out, n, BLOCK=block, **options)
        torch.npu.synchronize()
        torch.testing.assert_close(out, x + y)
        return kernel

    before = launch()
    assert (before.metadata.profile_scratch_size, before.metadata.profile_scratch_align) == (0, 1)
    assert "proton.record" not in before.asm["ttir"]
    base = tmp_path / "instrumentation"
    mixed = _is_a5()
    if mixed:
        plain_out = torch.empty_like(x[:256])
    session = proton.start(str(base), backend="instrumentation", data="trace")
    try:
        if mixed:
            plain_add[(1, )](x, y, plain_out, BLOCK=256)
        for _ in range(2):
            compiled = launch()
        if mixed:
            plain_add[(1, )](plain_out, y, plain_out, BLOCK=256)
            torch.npu.synchronize()
    finally:
        proton.finalize(session, output_format="chrome_trace")
    if mixed:
        torch.testing.assert_close(plain_out, x[:256] + y[:256] + y[:256])
    after = launch()
    assert (after.metadata.profile_scratch_size, after.metadata.profile_scratch_align) == (0, 1)
    assert after.asm["ttir"] == before.asm["ttir"]

    trace = json.loads(base.with_suffix(".chrome_trace").read_text())
    events = [e for e in (trace if isinstance(trace, list) else trace["traceEvents"]) if e["ph"] in ("X", "i")]
    counts = Counter(e["name"] for e in events)
    assert counts.keys() == {"kernel", "load", "compute", "store"}
    assert len(set(counts.values())) == 1
    assert all(math.isfinite(e["ts"]) for e in events)

    # Hardware traces cover sampled channels; only software buffers promise one group per program.
    assert (getattr(compiled.metadata, "proton_collection", None) == "perf_monitor") == mixed
    if not mixed:
        assert compiled.metadata.profile_scratch_size > 0 and compiled.metadata.profile_scratch_align == 64
        assert compiled.metadata.profile_num_units == 1
        assert counts["kernel"] == 2 * grid[0]
        assert all(e["ph"] == "X" and math.isfinite(e["dur"]) and e["dur"] >= 0 for e in events)
        for e in events:
            args = e["args"]
            assert args["Post Final Time (ns)"] >= args["Init Time (ns)"]
            assert args["Finalization Time (ns)"] >= 0
        return
    assert (compiled.metadata.profile_scratch_size, compiled.metadata.profile_scratch_align) == (0, 1)
    for e in events:
        args = e["args"]
        assert "Init Time (ns)" not in args and "Post Final Time (ns)" not in args
        assert args["coverage"] == "sampled_hardware_channels"
        assert args["all_logical_blocks"] is False and args["channel_id_is_core_id"] is False
        freq = args["Frequency (MHz)"]
        cycles = args["end_cycle"] - args["start_cycle"]
        assert cycles > 0 and math.isfinite(freq) and freq >= 0
        if freq == 0:
            assert e["ph"] == "i" and e["ts"] == 0 and "dur" not in e
        else:
            assert e["ph"] == "X" and e["dur"] == pytest.approx(cycles / freq)
    for parent in (e for e in events if e["name"] == "kernel"):
        children = [
            e["name"] for e in events if e["pid"] == parent["pid"] and e["name"] != "kernel" and e["args"]
            ["start_cycle"] >= parent["args"]["start_cycle"] and e["args"]["end_cycle"] <= parent["args"]["end_cycle"]
        ]
        assert sorted(children) == ["compute", "load", "store"]
    return events


@pytest.fixture
def live_capture(pytestconfig):
    if _is_a5() and not pytestconfig.getoption("--proton-live"):
        pytest.skip("real A5 hardware channel capture requires --proton-live")


@pytest.mark.proton_live_capture
@pytest.mark.parametrize("n", [256, 4096])
def test_instrumentation(tmp_path, n, live_capture):
    _check_instrumentation(tmp_path, n)


def _replay_aiv_channel(monkeypatch, words):
    from triton.profiler import ascend_perf_monitor as pm

    # Supply device bytes at the driver boundary; the real collector drains and decodes them.
    payload = b"".join(struct.pack("<HH", delta, marker) for delta, marker in words)
    driver = Mock()
    driver.physical.return_value = driver.start.return_value = driver.stop.return_value = 0
    driver.clocks.return_value = (1500, 1650)
    pending = b""

    def flush(device, channel, size):
        nonlocal pending
        if channel == 12:
            pending = payload
        return 0

    def read(device, channel, buf, capacity):
        nonlocal pending
        if channel != 12 or not pending:
            return 0
        n = len(pending)
        assert n <= capacity
        buf[:n] = pending
        pending = b""
        return n

    driver.flush, driver.read = flush, read
    monkeypatch.setattr(pm, "_Driver", lambda: driver)
    return driver


@pytest.mark.parametrize("n", [256, 4096])
def test_scope_trace_replay(tmp_path, monkeypatch, n):
    if not _is_a5():
        pytest.skip("Requires the A5 performance monitor hook")
    # Region IDs 0..3: kernel containing load, compute and store, all on AIV0.
    words = [(10, 0x400), (2, 0x401), (5, 0xC01), (1, 0x402), (11, 0xC02), (1, 0x403), (7, 0xC03), (3, 0xC00)]
    driver = _replay_aiv_channel(monkeypatch, words)
    events = _check_instrumentation(tmp_path, n)
    cycles = {"kernel": 30, "load": 5, "compute": 11, "store": 7}
    assert Counter(e["name"] for e in events) == {name: 2 for name in cycles}
    for e in events:
        assert e["args"]["channel_id"] == 12
        assert e["dur"] == pytest.approx(cycles[e["name"]] / 1650)
    assert driver.set_command.call_args_list == [call(0, 1), call(0, 2)] * 2


@triton.jit
def plain_add(x, y, out, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    tl.store(out + offsets, tl.load(x + offsets) + tl.load(y + offsets))


@triton.jit
def restart_add(x, y, out, BLOCK: tl.constexpr):
    with pl.scope("iks_add"):
        plain_add(x, y, out, BLOCK)


@pytest.mark.parametrize(("data", "suffix"), [("tree", ".hatchet"), ("trace", ".chrome_trace")])
def test_kernel_without_records(tmp_path, data, suffix):
    x = torch.arange(256, device="npu", dtype=torch.float32)
    out = torch.full_like(x, float("nan"))
    base = tmp_path / "empty"
    session = proton.start(str(base), backend="instrumentation", data=data)
    try:
        compiled = plain_add[(1, )](x, x, out, BLOCK=256)
        torch.npu.synchronize()
    finally:
        proton.finalize(session)
    torch.testing.assert_close(out, x + x)
    if _is_a5():
        assert compiled.metadata.proton_collection == "none"
        assert not hasattr(compiled.metadata, "proton_metadata")
    path = base.with_suffix(suffix)
    if data == "trace":
        assert json.loads(path.read_text())["traceEvents"] == []
    else:
        root = json.loads(path.read_text())[0]
        assert root["frame"]["name"] == "ROOT" and root["children"] == []


def test_software_buffer_trace_replay(tmp_path):
    # Replay the ProtonToHIVM software ABI via a real device allocation. This
    # also checks its 50 MHz timestamps on hosts with only A5 hardware.
    from triton._C.libproton import proton as native

    base = tmp_path / "software"
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"profile_scratch_size": 64, "profile_num_units": 1}))
    # 40-byte header, one word count, two tagged 64-bit records, alignment.
    raw = struct.pack("<IIIIQQQIIIII4x", 0xDEADBEEF, 0, 0, 16, 100, 165, 170, 4, 0, 110, 0x80000000, 150)
    buffer = torch.tensor(list(raw), dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    function = 0xCA75
    session = proton.start(str(base), backend="instrumentation", data="trace")
    try:
        native.init_function_metadata(function, "old", [(0, "stale")], [], str(metadata))
        native.destroy_function_metadata(function)
        native.init_function_metadata(function, "new", [(0, "scoped")], [], str(metadata))
        native.enter_instrumented_op(0, function, buffer.data_ptr(), len(raw))
        native.exit_instrumented_op(0, function, buffer.data_ptr(), len(raw))
    finally:
        native.destroy_function_metadata(function)
        proton.finalize(session)
    event, = json.loads(base.with_suffix(".chrome_trace").read_text())["traceEvents"]
    assert event["name"] == "scoped"
    assert event["dur"] == pytest.approx(0.8)
    assert event["args"]["Init Time (ns)"] == 2000
    assert event["args"]["Post Final Time (ns)"] == 3400
    assert event["args"]["Finalization Time (ns)"] == 100


def test_scratch_and_unload(monkeypatch):
    from triton.profiler.hooks import instrumentation as instrument

    hook = instrument.InstrumentationHook(None)
    hook.profile_buffer_alignment = 64
    scratch = hook.allocator(65, 64, None)
    assert hook.buffer.data_ptr() == scratch.data_ptr()
    assert hook.buffer.numel() == 65 and scratch.numel() == 128
    assert hook.allocator(0, 64, None) is None
    assert hook.buffer is None

    native = Mock()
    monkeypatch.setattr(instrument, "libproton", native)
    hook.buffer = scratch
    empty = SimpleNamespace(data={"function": 1}, _proton_collection="none")
    hook.exit(empty)
    assert hook.buffer is None
    native.exit_instrumented_op.assert_not_called()

    hook.buffer = scratch
    native.exit_instrumented_op.side_effect = RuntimeError("failed to read scratch")
    with pytest.raises(RuntimeError, match="failed to read scratch"):
        hook.exit(SimpleNamespace(data={"function": 2, "stream": 0}))
    assert hook.buffer is None

    hook.metadata_path.update({1: "first.json", 2: "second.json"})
    hook._warmup_remaining.update({1: 2, 2: 1})
    hook.destroy_handle(None, 1, "first", {}, "hash")
    native.destroy_function_metadata.assert_called_once_with(1)
    assert hook.metadata_path == {2: "second.json"}
    assert hook._warmup_remaining == {2: 1}


def _scopes(node, name):
    if node["frame"]["name"] == name:
        yield node
    for child in node["children"]:
        yield from _scopes(child, name)


def test_cached_kernel_hook_routing(tmp_path, monkeypatch):
    if not _is_a5():
        pytest.skip("Requires the A5 performance monitor hook")
    driver = _replay_aiv_channel(monkeypatch, [(100, 0x400), (17, 0xC00)])
    x = torch.arange(256, device="npu", dtype=torch.float32)
    out = torch.empty_like(x)
    handles = []
    for i, launches in enumerate((1, 1, 3)):
        base = tmp_path / f"cached_{i}"
        session = proton.start(str(base), backend="instrumentation")
        try:
            # No hardware monitor command or stale record for a zero grid.
            restart_add[(0, )](x, x, out, BLOCK=256, block_batching_factor=1)
            for _ in range(launches):
                handles.append(restart_add[(1, )](x, x, out, BLOCK=256, block_batching_factor=1).function)
            torch.npu.synchronize()
        finally:
            proton.finalize(session)
        kernel, = json.loads(base.with_suffix(".hatchet").read_text())[0]["children"]
        scope, = kernel["children"]
        assert scope["frame"]["name"] == "iks_add"
        assert scope["metrics"]["cycles"] == scope["metrics"]["normalized_cycles"] == 17 * launches
    assert handles[0] and len(set(handles)) == 1
    assert driver.set_command.call_args_list == [call(0, 1), call(0, 2)] * 5
    torch.testing.assert_close(out, x + x)


@pytest.mark.proton_live_capture
def test_restart_with_loaded_kernel(tmp_path, live_capture):
    x = torch.arange(256, device="npu", dtype=torch.float32)
    out = torch.empty_like(x)
    handles = []
    for label, launches in (("warm", 1), ("single", 1), ("aggregate", 3)):
        out.fill_(float("nan"))
        base = tmp_path / label
        session = proton.start(str(base), backend="instrumentation", data="tree")
        try:
            for _ in range(launches):
                compiled = restart_add[(1, )](x, x, out, BLOCK=256)
                handles.append(compiled.function)
            torch.npu.synchronize()
        finally:
            proton.finalize(session)
        torch.testing.assert_close(out, x + x)
        root = json.loads(base.with_suffix(".hatchet").read_text())[0]
        scopes = list(_scopes(root, "iks_add"))
        assert scopes, f"{label}: no iks_add scope in {root}"
        for scope in scopes:
            for key in ("cycles", "normalized_cycles"):
                value = scope["metrics"][key]
                assert math.isfinite(value) and value > 0, (label, key, value)
    assert handles[0] and len(set(handles)) == 1


def test_partial_clock_trace(tmp_path, monkeypatch):
    if not _is_a5():
        pytest.skip("Requires the A5 performance monitor hook")
    from triton.profiler import ascend_perf_monitor as pm

    def info(device, module, kind, out):
        if module == 4:
            return 8
        out._obj.value = 1650
        return 0

    driver = object.__new__(pm._Driver)
    driver.info = info
    with pytest.warns(RuntimeWarning, match="module 4"):
        clocks = driver.clocks(0)
    assert clocks == [0, 1650]
    collector = Mock(active=False)
    collector.stop.return_value = [(11, 0, 0, 100, 133, clocks[0]), (12, 0, 0, 400, 433, clocks[1])]
    monkeypatch.setattr(pm, "PerfMonitorCollector", lambda: collector)
    x = torch.arange(256, device="npu", dtype=torch.float32)
    out = torch.empty_like(x)
    base = tmp_path / "partial_clock"
    session = proton.start(str(base), backend="instrumentation", data="trace")
    try:
        restart_add[(1, )](x, x, out, BLOCK=256, block_batching_factor=1)
        torch.npu.synchronize()
    finally:
        proton.finalize(session)
    events = json.loads(base.with_suffix(".chrome_trace").read_text())["traceEvents"]
    markers = {e["args"]["channel_id"]: e for e in events if e.get("name") == "iks_add"}
    unknown, known = markers[11], markers[12]
    assert unknown["args"]["Frequency (MHz)"] == 0 and unknown["ph"] == "i" and "dur" not in unknown
    assert unknown["args"]["end_cycle"] - unknown["args"]["start_cycle"] == 33
    assert known["ph"] == "X" and known["dur"] == pytest.approx(33 / 1650)
