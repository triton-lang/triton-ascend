# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Candidate compilation, cache integrity and fallback on the CPU."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from block_batching_test_utils import assign_npu  # noqa: F401
from triton import knobs
from triton.backends.ascend import block_batching as batch
from triton.compiler import compiler
from triton.runtime import cache


def test_stage_refusal_is_distinct_from_an_internal_error():
    decline = batch.BatchDecline("unsupported", "ttir")
    with pytest.raises(batch._Rejected) as refusal:
        batch.checked_stage(lambda mod, meta: decline)(object(), {})
    assert refusal.value.args[0] is decline
    with pytest.raises(ValueError, match="internal"):
        batch.checked_stage(Mock(side_effect=ValueError("internal")))(object(), {})


@pytest.mark.parametrize("failure", ["timeout", "spawn", "signal", "error", "missing", "invalid", "conflict", "normal"])
def test_worker_requires_successful_exit_and_one_result(tmp_path, monkeypatch, failure):

    def run(command, **kwargs):
        assert Path(command[-1]) == tmp_path
        assert json.loads((tmp_path / "compile.json").read_text()) == {"x": 1}
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 1)
        if failure == "spawn":
            raise OSError("unavailable")
        result = dict(hash="ok")
        if failure == "conflict":
            result["reason"] = "declined"
        if failure != "missing":
            (tmp_path / "result.json").write_text("{" if failure == "invalid" else json.dumps(result))
        return subprocess.CompletedProcess(command, dict(signal=-9, error=1).get(failure, 0), stderr=b"worker error")

    monkeypatch.setattr(subprocess, "run", run)
    if failure == "timeout":
        assert batch._submit(tmp_path, {"x": 1}) == dict(reason="CANDIDATE_TIMEOUT")
    elif failure == "normal":
        assert batch._submit(tmp_path, {"x": 1}) == dict(hash="ok")
    else:
        with pytest.raises(batch.BatchCompileError):
            batch._submit(tmp_path, {"x": 1})


@pytest.fixture
def build(tmp_path, monkeypatch):

    class Local:

        def __init__(self, key):
            self.path = tmp_path / key

        def get_file(self, name):
            return self.path if self.path.exists() else None

        def put(self, text, name, binary):
            self.path.write_text(text)

    monkeypatch.setattr(cache, "get_cache_manager", Local)
    chosen = object()
    submitted = []

    def submit(path, request):
        assert (path / "source.mlirbc").read_bytes() == b"ttir"
        submitted.append(path)
        return dict(hash="verified")

    mock = Mock(side_effect=submit)
    monkeypatch.setattr(batch, "_submit", mock)
    load = Mock(return_value=chosen)
    monkeypatch.setattr(batch, "_load", load)

    def attempt(force=False, identity="F1", **changes):
        request = dict(dict(bytecode="input", target="A5", env={"FOO": "1"}, options={"factor": 2}), **changes)
        return batch._resolve(SimpleNamespace(hash=identity), request, None, {}, b"ttir", force)

    return SimpleNamespace(run=attempt, submit=mock, load=load, chosen=chosen, dirs=submitted)


def test_worker_restores_python_overrides_without_changing_environment(build, tmp_path, monkeypatch):
    monkeypatch.setattr(knobs, "propagate_env", False)
    monkeypatch.setenv("TRITON_KERNEL_DUMP", "0")
    monkeypatch.setitem(vars(knobs.compilation), "dump_ir", True)
    monkeypatch.setitem(vars(knobs.compilation), "instrumentation_mode", "test")
    monkeypatch.setitem(vars(knobs.compilation), "listener", Mock())
    monkeypatch.setitem(vars(knobs.ascend), "print_ub_bits", True)
    monkeypatch.setitem(vars(knobs.autotuning), "cache", True)
    monkeypatch.setitem(vars(knobs.cache), "dir", str(tmp_path / "cache"))
    monkeypatch.setitem(vars(knobs.cache), "dump_dir", str(tmp_path / "dump"))
    build.run(force=True, knobs=batch._compile_knobs())
    request = build.submit.call_args.args[1]
    (tmp_path / "compile.json").write_text(json.dumps(request))
    probe = """
import os
from triton import knobs
from triton.backends.ascend import block_batching as batch

def check(path, request):
    assert knobs.compilation.dump_ir and knobs.compilation.always_compile
    assert knobs.compilation.instrumentation_mode == "test"
    assert knobs.ascend.print_ub_bits and knobs.autotuning.cache
    assert not knobs.propagate_env and os.environ["TRITON_KERNEL_DUMP"] == "0"
    assert knobs.cache.dir == str(path / "cache") and knobs.cache.dump_dir == str(path / "dump")
    return {}

batch._compile_job = check
batch._worker()
"""
    subprocess.run([sys.executable, "-c", probe, str(tmp_path.resolve())], check=True)
    monkeypatch.setitem(vars(knobs.compilation), "instrumentation_mode", "")
    build.run(knobs=batch._compile_knobs())
    assert build.submit.call_count == 2
    assert batch._candidate_source_hash(request) != batch._candidate_source_hash(build.submit.call_args.args[1])


def test_worker_cache_revalidates_the_binary_on_every_cold_hit(build, tmp_path):
    assert build.run()[1] is build.chosen
    assert build.run()[1] is build.chosen
    assert build.submit.call_count == 1 and build.load.call_count == 2
    assert all(not d.exists() for d in build.dirs)
    next(tmp_path.iterdir()).write_text("truncated")
    assert build.run()[1] is build.chosen
    assert build.submit.call_count == 2
    build.load.side_effect = [batch.BatchCompileError("missing"), build.chosen]
    assert build.run()[1] is build.chosen
    assert build.submit.call_count == 3


@pytest.mark.parametrize("changes", [
    dict(force=True),
    dict(identity="other"),
    dict(bytecode="other"),
    dict(target="A3"),
    dict(env={}),
    dict(options={"factor": 4})
])
def test_cache_cannot_cross_requests_or_ignore_forced_compilation(build, changes):
    build.run()
    build.run(**changes)
    assert build.submit.call_count == 2


@pytest.mark.parametrize("reason,stage,calls", [("UNSUPPORTED_BATCH_OP", "ttir", 1), ("RESOURCE_LIMIT", "npubin", 2),
                                                ("CANDIDATE_TIMEOUT", None, 2)])
def test_only_static_refusals_survive_cache_reset(build, reason, stage, calls):
    build.submit.side_effect = None
    build.submit.return_value = dict(reason=reason, stage=stage)
    for _ in range(2):
        assert build.run() == (dict(reason=reason, stage=stage), None)
    assert build.submit.call_count == calls
    build.load.assert_not_called()


def test_failed_load_never_publishes_a_decision(build, tmp_path):
    build.load.side_effect = RuntimeError("unusable")
    with pytest.raises(RuntimeError, match="unusable"):
        build.run()
    assert not list(tmp_path.iterdir())
    assert not build.dirs[0].exists()


@pytest.mark.parametrize("change", ["binary", "plan", "target", "axis", "factor", "hash", "key", "missing", "none"])
def test_executable_is_bound_to_its_original_request(monkeypatch, change):
    backend = SimpleNamespace(target="A5", parse_options=dict)
    request = dict(bytecode="abc", env={"DEBUG": "0"})
    answer = dict(factor=2, axis=0, hash="key", selection=dict(selected_axis=0, selected_factor=2))
    report = dict(selected_axis=0)
    meta = dict(block_batching=report, hash="key", target="A5", block_batching_factor=2,
                block_batching_binary_sha256=sha256(b"binary").hexdigest(),
                block_batching_plan_sha256=batch.digest(report))
    kernel = SimpleNamespace(metadata=SimpleNamespace(_asdict=lambda: meta), kernel=b"binary")
    if change == "axis":
        answer["selection"]["selected_axis"] = 1
    if change == "plan":
        report["selected_axis"] = 1
    if change == "factor":
        answer["factor"] = 4
    if change in ("target", "hash"):
        meta[change] = "other"
    if change == "binary":
        kernel.kernel = b"other"
    monkeypatch.setattr(batch, "_variant_hash", lambda *args: "other" if change == "key" else "key")
    monkeypatch.setattr(cache, "get_cache_manager",
                        lambda key: SimpleNamespace(get_group=lambda name: change != "missing"))
    monkeypatch.setattr(compiler, "CompiledKernel", lambda *args: kernel)
    monkeypatch.setattr(batch, "validate_compilation_result", lambda m, *, loading: None)

    def load():
        return batch._load(SimpleNamespace(src=SimpleNamespace(name="test")), request, backend,
                           dict(block_batching_factor="auto"), answer)

    if change == "none":
        assert load() is kernel
    else:
        with pytest.raises(batch.BatchCompileError):
            load()


@pytest.mark.parametrize("factor,arch,has_contract,expected", [(1, "Ascend950", True, False),
                                                               ("auto", "Ascend910_9382", True, False),
                                                               ("auto", "Ascend950", False, False),
                                                               ("auto", "Ascend950", True, True),
                                                               (2, "Ascend910_9382", False, True)])
def test_public_compile_builds_ordinary_variant_once(monkeypatch, factor, arch, has_contract, expected):
    backend = SimpleNamespace(target=SimpleNamespace(arch=arch), parse_options=lambda o: SimpleNamespace(**o))
    options = dict(block_batching_factor=factor, block_auto_contract="request" if has_contract else None, debug=True)
    build = Mock()
    candidate = Mock()
    monkeypatch.setattr(batch, "prepare", candidate)
    result = batch.compile_bundle(backend, object(), options, build)
    build.assert_called_once_with(dict(debug=True))
    assert candidate.call_count == int(expected)
    assert result is (candidate.return_value if expected else build.return_value)


def test_public_compile_returns_launchable_baseline_for_static_exclusion(monkeypatch):
    backend = SimpleNamespace(target=SimpleNamespace(arch="Ascend950"), parse_options=lambda o: SimpleNamespace(**o))
    baseline = SimpleNamespace(run=Mock())
    monkeypatch.setattr(batch, "prepare", Mock(return_value=batch._F1_ONLY))
    assert batch.compile_bundle(backend, object(), dict(block_batching_factor=2), lambda _: baseline) is baseline


@pytest.mark.parametrize("folded", [(1, ), 1, "folded"])
def test_jit_and_public_auto_requests_share_the_same_decision_key(monkeypatch, folded):
    from triton._C.libtriton import ascend
    source = Mock(spec=compiler.ASTSource)
    source.signature = {"folded": "i32", "x": "*fp32", "BLOCK": "constexpr", "data": "i32", "limit": "i32"}
    source.fn = SimpleNamespace(arg_names=["omitted", *source.signature])
    source.constants = {(0, ): 8, folded: 32}
    source.name = "kernel"
    target = SimpleNamespace(arch="Ascend950", backend="npu", warp_size=0)
    metadata = SimpleNamespace(target=target, hash="F1", _asdict=dict)
    base = SimpleNamespace(src=source, hash="F1", metadata=metadata)
    ordinary = SimpleNamespace(is_pure_simt=False, ir_override=None)
    backend = SimpleNamespace(target=target, prepare_block_compile_options=lambda opts, cache: opts,
                              load_dialects=Mock(), get_codegen_implementation=Mock(), get_module_map=Mock())
    monkeypatch.setattr(batch, "_variant_hash", lambda *args: "F1")
    monkeypatch.setattr(ascend, "serialize_block_input", lambda mod: b"module")
    monkeypatch.setattr(ascend, "block_data_only_arguments", lambda mod, count: [1])
    resolve = Mock(return_value=(dict(reason="unmerged"), None))
    monkeypatch.setattr(batch, "_resolve", resolve)
    bound = dict(folded=32, x=None, BLOCK=512, data=128, limit=99)
    spec = [(ty, None) for ty in source.signature.values()]
    options = batch._prepare_launch("auto", (256, 1, 1), bound, spec, False)
    public = dict(options, block_auto_contract=json.dumps(options["block_auto_contract"]))
    for extra in (options, public):
        plan = batch.prepare(backend, base, ordinary, extra, {})
        assert plan.positions == (1, 3, 4)
        request, prepared = resolve.call_args.args[1], resolve.call_args.args[3]
        assert request["scalars"] == [None, None, 99]
        contract = json.loads(prepared["block_auto_contract"])
        assert contract["argument_order"] == ["x", "data", "limit"]
        assert "folded" not in contract["arguments"]
        assert contract["arguments"]["data"] == {"kind": "scalar"}
    assert resolve.call_args_list[0].args[1] == resolve.call_args_list[1].args[1]

    # Invalid device options must fail before materializing another IR module.
    source.make_ir.reset_mock()
    backend.prepare_block_compile_options = Mock(side_effect=ValueError("invalid compile context"))
    with pytest.raises(ValueError, match="invalid compile context"):
        batch.prepare(backend, base, ordinary, public, {})
    source.make_ir.assert_not_called()


@pytest.mark.parametrize("outcome",
                         ["identity", "options", "baseline", "resource", "abi", "hook", "unknown", "success"])
def test_candidate_initialization_cannot_hide_baseline_or_unknown_errors(monkeypatch, outcome):
    from triton._C.libtriton import ascend
    from triton.runtime.errors import OutOfResources
    source = Mock(spec=compiler.ASTSource)
    source.signature = {"folded": "i32", "input": "*fp32", "BLOCK": "constexpr"}
    source.fn = SimpleNamespace(arg_names=list(source.signature))
    source.constants = {(0, ): 8}
    source.name = "kernel"
    source.make_ir.return_value = "ttir"
    ordinary = SimpleNamespace(is_pure_simt=False, ir_override=None)
    target = SimpleNamespace(arch="Ascend950", backend="npu", warp_size=0)
    meta = dict(hash="different" if outcome == "identity" else "F1", target=target)
    base = SimpleNamespace(src=source, hash="F1", metadata=SimpleNamespace(**meta, _asdict=lambda: meta),
                           _init_handles=Mock())
    backend = SimpleNamespace(target=target, prepare_block_compile_options=lambda opts, cache: opts,
                              load_dialects=Mock(), get_codegen_implementation=Mock(), get_module_map=Mock())
    monkeypatch.setattr(batch, "_variant_hash", lambda *args: "new" if outcome == "options" else "F1")
    monkeypatch.setattr(ascend, "serialize_block_input", lambda mod: b"module")
    monkeypatch.setattr(knobs.ascend, "compile_only", False)
    candidate = SimpleNamespace(_init_handles=Mock(), metadata=SimpleNamespace(block_batching=dict(guard={})))
    resolve = Mock(return_value=(dict(factor=2, hash="F2"), candidate))
    monkeypatch.setattr(batch, "_resolve", resolve)
    monkeypatch.setattr(batch, "RuntimeGuard", Mock(return_value=SimpleNamespace(failure=None)))
    if outcome == "baseline":
        base._init_handles.side_effect = RuntimeError("baseline")
    if outcome in ("resource", "hook"):
        candidate._load_hook_started = outcome == "hook"
        candidate._init_handles.side_effect = OutOfResources(2, 1, "shared")
    if outcome in ("abi", "unknown"):
        error = NotImplementedError("launcher")
        error.ascend_launcher_abi_mismatch = outcome == "abi"
        candidate._init_handles.side_effect = error

    def compile_plan():
        return batch.prepare(backend, base, ordinary, dict(block_batching_factor=2), {})

    if outcome == "hook":
        with pytest.raises(OutOfResources):
            compile_plan()
    elif outcome in ("identity", "baseline", "unknown"):
        with pytest.raises((RuntimeError, NotImplementedError), match=dict(identity="identity", baseline="baseline",
                                                                           unknown="launcher")[outcome]):
            compile_plan()
        if outcome == "baseline":
            candidate._init_handles.assert_not_called()
    elif outcome == "options":
        assert compile_plan() is base
        resolve.assert_not_called()
    else:
        h = compile_plan()
        assert h.baseline is base
        assert h.candidate is (candidate if outcome == "success" else None)
        assert h.positions == (1, )
        if outcome == "success":
            assert batch.RuntimeGuard.call_args.args[2] == ["*fp32"]


@pytest.mark.parametrize("rc,need,extra,refused", [(1, 4096, b"", True), (1, 128, b"", False),
                                                   (1, 4096, b"LLVM ERROR", False), (-11, 4096, b"", False),
                                                   (2, 4096, b"", False)])
def test_only_known_resource_errors_can_decline(rc, need, extra, refused):
    diag = f"error: ub overflow, requires {need} bits while 2048 bits available!".encode()
    error = subprocess.CalledProcessError(rc, ["vendor"], output=extra, stderr=diag)
    result = batch.vendor_decline(error, dict(cv_mode="disabled"), True)
    assert (result is not None) is refused
