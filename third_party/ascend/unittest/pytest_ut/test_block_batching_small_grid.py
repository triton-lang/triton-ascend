# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Exercise the small-grid policy with the packaged JIT continuation, without NPU."""
import ast
from contextvars import ContextVar
import importlib
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture(scope="session", autouse=True)
def assign_npu():
    yield


@pytest.fixture(scope="module")
def jit_source(tmp_path_factory):
    root = Path(__file__).resolve().parents[4]
    staging = tmp_path_factory.mktemp("small-grid-jit")
    relative = "python/triton/runtime/jit.py"
    path = staging / relative
    path.parent.mkdir(parents=True)
    shutil.copyfile(root / relative, path)
    if "def _run_jit_tail(" not in path.read_text():
        subprocess.run(
            ["git", "apply", "--include=" + relative,
             str(root / "third_party/ascend/patch/triton-ascend-3.6.0.patch")], cwd=staging, check=True)
    tree = ast.parse(path.read_text())
    key = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_cache_key")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "JITFunction")
    tail = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_run_jit_tail")
    return ast.Module(body=[key, tail], type_ignores=[])


@pytest.fixture
def host(monkeypatch, jit_source):
    knobs = SimpleNamespace(ascend=SimpleNamespace(compile_only=False),
                            runtime=SimpleNamespace(launch_enter_hook=None, launch_exit_hook=None))
    namespace = dict(knobs=knobs, is_namedtuple=lambda value: False, JITCallable=type("JITCallable", (), {}))
    exec(compile(jit_source, "packaged-jit.py", "exec"), namespace)
    package = "_small_grid_test"

    def module(name, **values):
        result = ModuleType(name)
        result.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    module(package, __path__=[str(Path(__file__).resolve().parents[2] / "backend")])
    module(package + ".compiler", _normalize_auto_simt_scope_mode=lambda mode: mode or "off")
    module(package + ".reuse", __path__=[])
    module(package + ".reuse.config", enabled=lambda: False)
    module("triton", knobs=knobs, __path__=[])
    module("triton.runtime", __path__=[])
    scope = ContextVar("autotuning", default=None)
    module("triton.runtime.autotuner", _autotuning_kernel=scope)
    module("triton.runtime.jit", compute_cache_key=namespace["compute_cache_key"])
    properties = Mock(return_value=dict(num_aicore=28, num_vectorcore=56))
    module("triton.runtime.driver", active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=properties)))
    batching = importlib.import_module(package + ".block_batching")
    monkeypatch.setattr(batching, "_capture_state", lambda: False)
    monkeypatch.delenv("NPU_DEVICE_LIMIT", raising=False)
    backend = SimpleNamespace(target=SimpleNamespace(arch="Ascend950"),
                              prepare_block_compile_options=Mock(side_effect=lambda options, **_: options))
    events = []
    state = SimpleNamespace(mode="aiv", abort=False, deferred=False)

    def bind(x, n, **options):
        events.append("bind")
        return dict(x=x, n=n), [("*fp32", None), ("i32", None)], options

    fn = SimpleNamespace(fn=lambda: None, arg_names=["x", "n"], cache_key="source", used_global_vals={},
                         device_caches={d: [{}, {}, None, backend, bind]
                                        for d in (0, 1)})
    fn._pack_args = lambda backend, kwargs, bound, spec, options: (options, {}, {}, {})

    def compile_kernel(key, signature, device, constexprs, options, attrs, warmup):
        automatic = options.get("block_batching_factor") == "auto"
        events.append(("compile", automatic, warmup))
        if state.abort:
            return None
        kernel = SimpleNamespace(metadata=SimpleNamespace(mix_mode=state.mode), function=automatic, packed_metadata=(),
                                 launch_metadata=lambda *args: None, _init_handles=lambda: None,
                                 run=lambda *args: events.append(("launch", automatic, args[:3])))
        if automatic:
            kernel.baseline = SimpleNamespace(metadata=SimpleNamespace(mix_mode=state.mode), function=False,
                                              packed_metadata=(), launch_metadata=lambda *args: None,
                                              run=lambda *args: events.append(("launch", False, args[:3])))
        result = SimpleNamespace(result=lambda: kernel) if state.deferred else kernel
        fn.device_caches[device][0][key] = result
        return result

    fn._do_compile = compile_kernel
    tensor = SimpleNamespace(dtype="float32", shape=(4096, ), stride=lambda: (1, ), storage_offset=lambda: 0)

    def run(grid, *, warmup=False, device=0, **options):
        return batching.get_launch_handler().run(fn, (tensor, 4096), options, grid, warmup, device, 42, backend,
                                                 lambda *a, **k: namespace["_run_jit_tail"](fn, *a, **k))

    return SimpleNamespace(run=run, events=events, state=state, fn=fn, batching=batching, backend=backend,
                           properties=properties, scope=scope)


@pytest.mark.parametrize("mode", ["aiv", "aic", "mix"])
@pytest.mark.parametrize("grid,automatic", [
    ((1, ), False),
    ((28, ), False),
    ((29, ), False),
    ((55, ), False),
    ((56, ), False),
    ((57, ), True),
    ((2, 7, 4), False),
    ((2, 29), True),
])
@pytest.mark.parametrize("explicit_auto", [False, True])
def test_vector_core_boundary_is_independent_of_mode(host, monkeypatch, mode, grid, automatic, explicit_auto):
    host.state.mode = mode
    options = dict(block_batching_factor="auto") if explicit_auto else {}
    if not automatic:
        forbidden = Mock(side_effect=AssertionError("small grid entered automatic batching"))
        monkeypatch.setattr(host.batching, "_argument", forbidden)
        monkeypatch.setattr(host.batching.json, "dumps", forbidden)
        monkeypatch.setattr(host.batching, "initialize_auto_kernel", forbidden)
        host.backend.prepare_block_compile_options = forbidden
    first = host.run(grid, **options)
    before = len([e for e in host.events if isinstance(e, tuple) and e[0] == "compile"])
    host.events.clear()
    assert host.run(grid, **options) is first
    assert first.function is automatic
    assert ("launch", automatic, (*grid, *((1, ) * (3 - len(grid))))) in host.events
    assert not any(isinstance(e, tuple) and e[0] == "compile" for e in host.events)
    if not automatic:
        assert before == 1
        assert host.events.count("bind") == 1


@pytest.mark.parametrize("grids", [(16, 256, 56, 256, 16), (256, 56, 16, 256, 56)])
def test_small_and_large_grids_keep_separate_cached_executables(host, grids):
    kernels = {}
    for grid in grids:
        key = grid > 56
        kernel = host.run((grid, ))
        assert kernel.function is key
        assert kernel is kernels.setdefault(key, kernel)
    assert kernels[False] is not kernels[True]
    assert host.run((256, ), block_batching_factor="auto") is kernels[True]
    assert host.run((56, ), block_batching_factor="auto") is kernels[False]
    expected_compiles = 1 if grids[0] > 56 else 2
    assert len([e for e in host.events if isinstance(e, tuple) and e[0] == "compile"]) == expected_compiles


@pytest.mark.parametrize("factor", [None, 1, 2])
@pytest.mark.parametrize("grid", [(8, 4), (16, 8)])
def test_costmodel_grid_participates_in_cache_key(host, monkeypatch, factor, grid):
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE", raising=False)
    options = dict(compile_mode="simd_simt", auto_simt_scope_mode="auto")
    if factor is not None:
        options["block_batching_factor"] = factor
    host.fn._do_compile = Mock(wraps=host.fn._do_compile)
    callback = Mock(return_value=grid)
    first = host.run(callback, **options)
    callback.assert_called_once()
    assert host.fn._do_compile.call_args.args[4]["logical_program_grid"] == (*grid, 1)
    assert host.run(grid, **options) is first
    assert host.run(grid[::-1], **options) is not first
    assert host.fn._do_compile.call_count == 2


def test_costmodel_grid_does_not_force_warmup_callback(host, monkeypatch):
    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", "simd_simt")
    monkeypatch.setenv("TRITON_ASCEND_AUTO_SIMT_SCOPE", "report")
    callback = Mock(return_value=(8, ))
    host.run(callback, warmup=True, block_batching_factor=1)
    callback.assert_not_called()
    host.run(callback, block_batching_factor=1)
    callback.assert_called_once()


def test_auto_warm_launch_keeps_plain_capture_cache_ready(host, monkeypatch):
    automatic = host.run((256, ))
    host.events.clear()
    monkeypatch.setattr(host.batching, "_capture_state", lambda: True)
    plain = host.run((256, ))
    assert plain is automatic.baseline
    assert host.events == ["bind", ("launch", False, (256, 1, 1))]


def test_async_auto_warmup_registers_its_baseline_without_recompiling(host, monkeypatch):
    host.state.deferred = True
    pending = host.run((256, ), warmup=True)
    automatic = pending.result()
    host.events.clear()
    monkeypatch.setattr(host.batching, "_capture_state", lambda: True)
    assert host.run((256, )) is automatic.baseline
    assert host.events == ["bind", ("launch", False, (256, 1, 1))]


@pytest.mark.parametrize("warmup", [False, True])
def test_callable_grid_and_compile_hook_warmup_are_preserved(host, warmup):
    grid = Mock(return_value=(56, ))
    kernel = host.run(grid, warmup=warmup)
    grid.assert_called_once()
    assert host.events.count("bind") == 1
    assert ("compile", False, warmup) in host.events
    launches = [e for e in host.events if isinstance(e, tuple) and e[0] == "launch"]
    assert len(launches) == (0 if warmup else 1)
    assert host.run((56, )) is kernel


def test_consumed_compile_request_does_not_retry_or_launch(host):
    host.state.abort = True
    assert host.run((56, )) is None
    assert host.events == ["bind", ("compile", False, False)]


def test_device_limit_refresh_and_cache_lifetime(host, monkeypatch):
    for grid in (16, 28, 56):
        host.run((grid, ))
    host.properties.assert_called_once_with(0)
    host.run((16, ), device=1)
    assert host.properties.call_count == 2
    monkeypatch.setenv("NPU_DEVICE_LIMIT", "8,16")
    host.properties.return_value = dict(num_aicore=8, num_vectorcore=16)
    assert host.run((16, )).function is False
    assert host.run((17, )).function is True
    assert host.properties.call_count == 3
    host.fn.device_caches[0][1].clear()
    host.run((16, ))
    assert host.properties.call_count == 4


def test_explicit_factors_and_autotune_do_not_query_new_policy(host):
    for factor in (1, 2, 4):
        host.run((16, ), block_batching_factor=factor)
    token = host.scope.set(host.fn.fn)
    try:
        host.run((16, ))
    finally:
        host.scope.reset(token)
    host.properties.assert_not_called()


def test_core_properties_are_cached_per_current_device(monkeypatch):
    import functools
    source = Path(__file__).resolve().parents[2] / "backend/driver.py"
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "NPUUtils")
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("get_device_core", "_get_device_core")
    ]
    namespace = dict(functools=functools)
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
    utils = type("Utils", (), {name: namespace[name] for name in ("get_device_core", "_get_device_core")})()
    query = Mock(
        side_effect=lambda device: SimpleNamespace(cube_core_num=28 - device * 4, vector_core_num=56 - device * 8))
    current = Mock(return_value=0)
    monkeypatch.setitem(sys.modules, "torch",
                        SimpleNamespace(npu=SimpleNamespace(current_device=current, get_device_properties=query)))
    assert utils.get_device_core() == (28, 56)
    current.return_value = 1
    assert utils.get_device_core() == (24, 48)
    current.return_value = 0
    assert utils.get_device_core() == (28, 56)
    assert query.call_count == 2
