# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Exercise the small-grid policy with the packaged JIT continuation, without NPU."""
import ast
from concurrent.futures import Future
from contextvars import ContextVar
import importlib
from functools import partial
from pathlib import Path
from runpy import run_path
import shutil
import subprocess
import sys
from types import MethodType, ModuleType, SimpleNamespace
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
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("create_binder", "run", "_run_jit_tail")
    ]
    future_kernel = run_path(str(root / "python/triton/runtime/_async_compile.py"))["FutureKernel"]
    return ast.Module(body=[key, *methods], type_ignores=[]), future_kernel


@pytest.fixture
def host(monkeypatch, jit_source):
    knobs = SimpleNamespace(ascend=SimpleNamespace(compile_only=False),
                            runtime=SimpleNamespace(launch_enter_hook=None, launch_exit_hook=None))
    namespace = dict(knobs=knobs, is_namedtuple=lambda value: False, JITCallable=type("JITCallable", (), {}),
                     partial=partial, __package__="triton.runtime")
    source, future_kernel = jit_source
    exec(compile(source, "packaged-jit.py", "exec"), namespace)
    package = "_small_grid_test"

    def module(name, **values):
        result = ModuleType(name)
        result.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    module(package, __path__=[str(Path(__file__).resolve().parents[2] / "backend")])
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
    backend = SimpleNamespace(target=SimpleNamespace(arch="Ascend950"), parse_options=dict,
                              prepare_block_compile_options=Mock(side_effect=lambda options, **_: options))
    events = []
    state = SimpleNamespace(mode="aiv", abort=False, deferred=False)

    def bind(x, n, **options):
        events.append("bind")
        return dict(x=x, n=n), [("*fp32", None), ("i32", None)], options

    def device_cache():
        keys = batching.get_launch_handler().create_key_cache()
        return [keys.kernel_cache, keys, None, backend, bind]

    fn = SimpleNamespace(fn=lambda: None, arg_names=["x", "n"], cache_key="source", used_global_vals={},
                         device_caches={d: device_cache()
                                        for d in (0, 1)})
    fn._pack_args = lambda backend, kwargs, bound, spec, options: (options, {}, {}, {})

    def executable(automatic):
        return SimpleNamespace(metadata=SimpleNamespace(mix_mode=state.mode), function=automatic, packed_metadata=(),
                               launch_metadata=lambda *args: None, _init_handles=lambda: None,
                               run=lambda *args: events.append(("launch", automatic, args[:3])))

    def prepare(baseline, ordinary, options, cache):
        backend.prepare_block_compile_options(options, cache=cache)
        events.append(("prepare", options["block_batching_factor"]))
        plan = executable(options["block_batching_factor"] == "auto")
        plan.baseline = baseline
        return plan

    backend.prepare_block_candidate = prepare

    def compile_kernel(key, signature, device, constexprs, options, attrs, warmup):
        assert "block_batching_factor" not in options or "block_batching_factor" in fn.arg_names
        events.append(("compile", False, warmup))
        if state.abort:
            return None
        kernel = executable(False)
        kernels = fn.device_caches[device][0]
        if state.deferred:
            future = state.deferred
            if future is True:
                future = Future()
                future.set_result(kernel)
            return future_kernel(lambda value: kernels.__setitem__(key, value), future)
        kernels[key] = kernel
        return kernel

    fn._do_compile = compile_kernel
    tensor = SimpleNamespace(dtype="float32", shape=(4096, ), stride=lambda: (1, ), storage_offset=lambda: 0)
    launches = {}

    def run(grid, *, warmup=False, device=0, **options):
        if device not in launches:
            tail = lambda *a, **k: namespace["_run_jit_tail"](fn, *a, **k)
            device_backend = SimpleNamespace(**vars(backend))
            fn.device_caches[device][3] = device_backend
            device_backend.jit_run = batching.get_launch_handler().bind(fn, device_backend, tail,
                                                                        fn.device_caches[device][1])
            launches[device] = device_backend
        return launches[device].jit_run((tensor, 4096), options, grid, warmup, device, 42)

    return SimpleNamespace(run=run, events=events, state=state, fn=fn, batching=batching, backend=backend,
                           properties=properties, scope=scope, namespace=namespace, module=module, tensor=tensor)


@pytest.mark.parametrize("explicit_auto", [False, True])
@pytest.mark.parametrize("grid_kind", ["tuple", "list", "callable"])
@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize("mode", ["aiv", "aic", "mix"])
def test_a3_auto_uses_plain_launch_without_batching_work(host, monkeypatch, explicit_auto, grid_kind, warmup, mode):
    host.backend.target.arch = "Ascend910_9391"
    host.state.mode = mode
    forbidden = Mock(side_effect=AssertionError("A3 auto entered batching preparation"))
    for name in ("_prepare_launch", "_capture_state", "_available_vector_cores", "_argument"):
        monkeypatch.setattr(host.batching, name, forbidden)
    monkeypatch.setattr(host.batching.json, "dumps", forbidden)
    host.backend.prepare_block_compile_options = forbidden
    host.properties.side_effect = forbidden
    options = dict(block_batching_factor="auto") if explicit_auto else {}
    kernels = []
    for blocks in (8, 256, 4096):
        grid = (blocks, ) if grid_kind == "tuple" else [blocks]
        if grid_kind == "callable":
            grid = Mock(return_value=(blocks, ))
        kernels.append(host.run(grid, warmup=warmup, **options))
        if grid_kind == "callable":
            assert grid.call_count == (0 if warmup else 1)
    assert all(kernel is kernels[0] and not kernel.function for kernel in kernels)
    assert len([event for event in host.events if isinstance(event, tuple) and event[0] == "compile"]) == 1
    assert "block_auto_vector_cores" not in host.fn.device_caches[0][1]
    forbidden.assert_not_called()


def test_a3_explicit_auto_reuses_default_cache_and_discards_old_contract(host):
    host.backend.target.arch = "Ascend910_9391"
    baseline = host.run((256, ))
    assert host.run((4096, ), block_batching_factor="auto", block_auto_contract="old contract") is baseline
    assert len([event for event in host.events if isinstance(event, tuple) and event[0] == "compile"]) == 1


@pytest.mark.parametrize("factor", [1, 2, 4, 64])
def test_a3_manual_factors_keep_existing_dispatch(host, factor):
    host.backend.target.arch = "Ascend910_9391"
    host.run((4096, ), block_batching_factor=factor)
    if factor == 1:
        host.backend.prepare_block_compile_options.assert_not_called()
    else:
        host.backend.prepare_block_compile_options.assert_called_once()
        options = host.backend.prepare_block_compile_options.call_args.args[0]
        assert options["block_batching_factor"] == factor
        assert "block_auto_contract" not in options


@pytest.mark.parametrize("arch,automatic", [("Ascend910B1", False), ("Ascend910B4", False), ("Ascend950PR_9579", True),
                                            ("Ascend910_9589", True)])
@pytest.mark.parametrize("options", [{}, {"block_batching_factor": "auto"}])
def test_automatic_selection_is_a5_only(host, arch, automatic, options):
    host.backend.target.arch = arch
    assert host.run((256, ), **options).function is automatic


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
def test_small_and_large_grids_reuse_first_specialization(host, grids):
    kernels = {}
    automatic = grids[0] > 56
    for grid in grids:
        key = automatic and grid > 56
        kernel = host.run((grid, ))
        assert kernel.function is key
        assert kernel is kernels.setdefault(key, kernel)
    if automatic:
        assert kernels[False] is not kernels[True]
    assert host.run((256, ), block_batching_factor="auto") is kernels[automatic]
    assert host.run((56, ), block_batching_factor="auto") is kernels[False]
    assert len([e for e in host.events if isinstance(e, tuple) and e[0] == "compile"]) == 1


@pytest.mark.parametrize("grid_kind", ["tuple", "list", "callable"])
@pytest.mark.parametrize("explicit_auto", [False, True])
def test_primed_baseline_reuses_dynamic_grids_without_auto_preparation(host, monkeypatch, grid_kind, explicit_auto):
    options = dict(block_batching_factor="auto") if explicit_auto else {}
    baseline = host.run((1, ), **options)
    forbidden = Mock(side_effect=AssertionError("primed specialization entered automatic compilation"))
    monkeypatch.setattr(host.fn, "_do_compile", forbidden)
    monkeypatch.setattr(host.batching, "_argument", forbidden)
    monkeypatch.setattr(host.batching.json, "dumps", forbidden)
    host.backend.prepare_block_compile_options = forbidden
    host.events.clear()
    for blocks in (16, 17, 32, 56, 57, 256, 4096, 65536):
        grid = (blocks, ) if grid_kind == "tuple" else [blocks]
        if grid_kind == "callable":
            grid = Mock(return_value=(blocks, ))
        assert host.run(grid, **options) is baseline
        if grid_kind == "callable":
            grid.assert_called_once()
        assert ("launch", False, (blocks, 1, 1)) in host.events
    forbidden.assert_not_called()
    assert host.events.count("bind") == 8


@pytest.mark.parametrize("deferred", [False, True])
def test_plain_warmup_is_reused_after_grid_growth(host, monkeypatch, deferred):
    host.state.deferred = deferred
    warmed = host.run((1, ), warmup=True)
    baseline = warmed.result() if deferred else warmed
    monkeypatch.setattr(host.fn, "_do_compile", Mock(side_effect=AssertionError("warmup compiled twice")))
    assert host.run((256, )) is baseline


def test_primed_baseline_does_not_hide_new_specializations_options_or_manual_factors(host):
    baseline = host.run((1, ))
    assert host.run((256, ), enable_hivm_batch_matmul=True).function is True
    assert host.run((256, )) is baseline
    binder = host.fn.device_caches[0][4]

    def changed_dtype(*args, **kwargs):
        bound, specialization, options = binder(*args, **kwargs)
        specialization[0] = ("*fp16", None)
        return bound, specialization, options

    host.fn.device_caches[0][4] = changed_dtype
    assert host.run((256, )).function is True
    host.fn.device_caches[0][4] = binder
    assert host.run((256, ), block_batching_factor=2) is not baseline
    assert host.run((256, )) is baseline


def test_clearing_executables_allows_automatic_selection_again(host):
    host.run((1, ))
    host.fn.device_caches[0][0].clear()
    assert host.run((256, )).function is True


def test_cv_plan_survives_grid_changes(host):
    host.state.mode = "mix"
    automatic = host.run((256, ))
    assert host.run((1, )) is automatic.baseline
    assert host.run((512, )) is automatic
    assert host.run((256, )) is automatic
    assert host.events.count(("prepare", "auto")) == 1
    assert len(host.fn.device_caches[0][0]) == 1


@pytest.mark.parametrize("grid", [(28, ), (56, ), (2, 7, 4), [28], [2, 7, 4]])
@pytest.mark.parametrize("explicit_auto", [False, True])
def test_warm_static_small_grid_skips_auto_preparation(host, monkeypatch, grid, explicit_auto):
    options = dict(block_batching_factor="auto") if explicit_auto else {}
    baseline = host.run(grid, **options)
    host.events.clear()
    forbidden = Mock(side_effect=AssertionError("warm small grid entered automatic preparation"))
    monkeypatch.setattr(host.batching, "_prepare_launch", forbidden)
    monkeypatch.setattr(host.batching, "_capture_state", forbidden)
    host.properties.side_effect = forbidden
    assert host.run(grid, **options) is baseline
    assert host.events == ["bind", ("launch", False, (*grid, *((1, ) * (3 - len(grid)))))]
    assert host.run(grid, warmup=True, **options) is baseline
    assert forbidden.call_count == 0


def test_single_block_needs_no_device_snapshot(host, monkeypatch):
    forbidden = Mock(side_effect=AssertionError("single block entered automatic preparation"))
    monkeypatch.setattr(host.batching, "_prepare_launch", forbidden)
    host.properties.side_effect = forbidden
    first = host.run((1, ), block_batching_factor="auto")
    assert host.run((1, 1, 1)) is first
    assert first.function is False
    assert forbidden.call_count == 0


@pytest.mark.parametrize("arch", ["Ascend950", "Ascend910_9391"])
def test_warm_small_grid_keeps_dynamic_reuse_owner(host, monkeypatch, arch):
    host.backend.target.arch = arch
    package = host.batching.__package__
    monkeypatch.setattr(sys.modules[package + ".reuse.config"], "enabled", lambda: True)
    handler = SimpleNamespace(run=Mock(return_value="reused"))
    bridge = ModuleType(package + ".reuse.bridge")
    bridge.get_handler = lambda: handler
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    assert host.run((28, )) == "reused"
    handler.run.assert_called_once()
    grid = Mock(return_value=(256, ))
    assert host.run(grid, block_batching_factor=1) == "reused"
    assert handler.run.call_args.args[2] == {}
    assert handler.run.call_args.args[3] is grid
    grid.assert_not_called()


@pytest.mark.parametrize("factor", [1, 2, 4, "auto"])
@pytest.mark.parametrize("arch", ["Ascend950", "Ascend910_9391"])
def test_fast_path_preserves_explicit_factors_and_kernel_arguments(host, monkeypatch, factor, arch):
    host.backend.target.arch = arch
    if factor == "auto":
        host.fn.arg_names.append("block_batching_factor")
    host.run((28, ))
    prepare = Mock(wraps=host.batching._prepare_launch)
    monkeypatch.setattr(host.batching, "_prepare_launch", prepare)
    host.run((28, ), block_batching_factor=factor)
    prepare.assert_not_called()
    host.backend.prepare_block_compile_options.assert_not_called()


def test_capture_cannot_prepare_a_new_manual_candidate(host, monkeypatch):
    automatic = host.run((256, ))
    host.events.clear()
    monkeypatch.setattr(host.batching, "_capture_state", lambda: True)
    plain = host.run((256, ), block_batching_factor=2)
    assert plain is automatic.baseline
    assert host.events == ["bind", ("launch", False, (256, 1, 1))]


def test_async_warmup_publishes_only_consumed_kernels(host):
    host.state.deferred = True
    kernels = host.fn.device_caches[0][0]
    tasks = [host.run((1, ), warmup=True, num_warps=n) for n in (1, 2, 4, 8)]
    assert not kernels
    assert host.run((1, ), warmup=True, num_warps=1) is tasks[0]
    assert host.events.count(("compile", False, True)) == 4
    first = host.run((1, ), num_warps=1)
    assert list(kernels.values()) == [first]
    assert first is tasks[0].result()
    for task in tasks[1:]:
        task.result()
    assert len(kernels) == 4
    assert not kernels.pending


@pytest.mark.parametrize("cancel", [False, True])
def test_async_compile_failure_allows_retry(host, cancel):
    future = host.state.deferred = Future()
    host.run((256, ), warmup=True)
    if cancel:
        future.cancel()
    else:
        future.set_exception(RuntimeError("compile failed"))
    host.state.deferred = False
    assert host.run((1, )).function is False
    assert host.events.count(("compile", False, False)) == 1


def test_async_auto_warmup_registers_its_baseline_without_recompiling(host):
    host.state.deferred = True
    pending = host.run((256, ), warmup=True)
    assert not host.fn.device_caches[0][0]
    assert host.events == ["bind", ("compile", False, True)]
    baseline = pending.result()
    assert host.events[-1] == ("prepare", "auto")
    host.events.clear()
    assert host.run((256, )).baseline is baseline
    assert host.run((1, )) is baseline
    assert host.events == ["bind", ("launch", True, (256, 1, 1)), "bind", ("launch", False, (1, 1, 1))]


@pytest.mark.parametrize("warmup", [False, True])
def test_callable_grid_and_compile_hook_warmup_are_preserved(host, warmup):
    grid = Mock(return_value=(56, ))
    kernel = host.run(grid, warmup=warmup)
    assert grid.call_count == (0 if warmup else 1)
    assert host.events.count("bind") == 1
    assert ("compile", False, warmup) in host.events
    launches = [e for e in host.events if isinstance(e, tuple) and e[0] == "launch"]
    assert len(launches) == (0 if warmup else 1)
    assert host.run((56, )) is kernel


def test_consumed_compile_request_does_not_retry_or_launch(host):
    host.state.abort = True
    assert host.run((56, )) is None
    assert host.events == ["bind", ("compile", False, False)]


def test_device_limit_snapshot_and_cache_lifetime(host, monkeypatch):
    for grid in (16, 28, 56):
        host.run((grid, ))
    host.properties.assert_called_once_with(0)
    host.run((16, ), device=1)
    assert host.properties.call_count == 2
    monkeypatch.setenv("NPU_DEVICE_LIMIT", "8,16")
    host.properties.return_value = dict(num_aicore=8, num_vectorcore=16)
    # Existing launchers and their small-grid policy retain their snapshot.
    assert host.run((28, )).function is False
    assert host.run((17, )).function is False
    assert host.properties.call_count == 2
    host.fn.device_caches[0][1].clear()
    assert host.run((16, )).function is False
    # A smaller effective limit does not invalidate an already compiled F1.
    assert host.run((17, )).function is False
    assert host.properties.call_count == 2
    # Only a new executable needs to query the current device again.
    host.fn.device_caches[0][0].clear()
    assert host.run((16, )).function is False
    assert host.properties.call_count == 3
    host.fn.device_caches[0][0].clear()
    assert host.run((17, )).function is True
    assert host.properties.call_count == 3


@pytest.mark.parametrize("explicit_auto", [False, True])
def test_cached_small_grid_does_not_read_or_revalidate_policy(host, monkeypatch, explicit_auto):
    options = dict(block_batching_factor="auto") if explicit_auto else {}
    baseline = host.run((2, 7, 4), **options)
    forbidden = Mock(side_effect=AssertionError("repeated launch policy work"))
    monkeypatch.setattr(host.batching, "_prepare_launch", forbidden)
    monkeypatch.setattr(host.batching.os, "getenv", forbidden)
    monkeypatch.setattr(host.batching.math, "prod", forbidden)
    monkeypatch.setattr(sys.modules[host.batching.__package__ + ".reuse.config"], "enabled", forbidden)
    host.properties.side_effect = forbidden
    host.events.clear()
    assert host.run((2, 7, 4), **options) is baseline
    assert host.events == ["bind", ("launch", False, (2, 7, 4))]
    forbidden.assert_not_called()


def test_cached_small_grid_does_not_retry_a_failed_launch(host):
    kernel = host.run((28, ))
    kernel.run = Mock(side_effect=TypeError("launch failed"))
    with pytest.raises(TypeError, match="launch failed"):
        host.run((28, ))
    kernel.run.assert_called_once()


def test_cached_grid_preserves_changed_options_and_list_mutation(host):
    baseline = host.run((28, ))
    assert host.run((28, ), enable_hivm_batch_matmul=True) is not baseline
    assert host.run((28, )) is baseline
    grid = [28]
    assert host.run(grid).function is False
    grid[0] = 256
    assert host.run(grid) is baseline


@pytest.mark.parametrize("bind_handler", [False, True])
def test_packaged_jit_prepares_backend_runner_once(host, monkeypatch, bind_handler):
    fn, namespace, backend = host.fn, host.namespace, host.backend
    handler = host.batching.get_launch_handler()
    if bind_handler:
        create_cache = Mock(wraps=handler.create_key_cache)
        bind_runner = Mock(wraps=handler.bind)
        monkeypatch.setattr(handler, "create_key_cache", create_cache)
        monkeypatch.setattr(handler, "bind", bind_runner)
    else:
        handler = SimpleNamespace(run=handler.run)
    backend.get_jit_reuse_handler = Mock(return_value=handler)
    namespace["driver"] = SimpleNamespace(active=SimpleNamespace(
        get_current_device=lambda: 0, get_current_stream=lambda device: 42, get_current_target=lambda: backend.target))
    namespace["create_function_from_signature"] = lambda *args: fn.device_caches[0][4]
    host.module("triton.compiler", CompiledKernel=object, compile=lambda: None,
                ASTSource=SimpleNamespace(frontend_kind="triton"), make_backend=lambda target: backend)
    fn.signature, fn.params, fn.debug, fn.pre_run_hooks = None, [], False, []
    namespace["knobs"].runtime.debug = False
    namespace["knobs"].compilation = SimpleNamespace(instrumentation_mode=None)
    fn._run_jit_tail = MethodType(namespace["_run_jit_tail"], fn)
    fn.device_caches[0] = namespace["create_binder"](fn)
    assert callable(backend.jit_run)
    for _ in range(3):
        prepared_run = backend.jit_run
        launch = Mock(wraps=prepared_run)
        backend.jit_run = launch
        namespace["run"](fn, host.tensor, 4096, grid=(28, ), warmup=False)
        launch.assert_called_once()
        if backend.jit_run is launch:
            backend.jit_run = prepared_run
    backend.get_jit_reuse_handler.assert_called_once()
    if bind_handler:
        create_cache.assert_called_once_with()
        bind_runner.assert_called_once_with(fn, backend, fn._run_jit_tail, fn.device_caches[0][1])
        assert isinstance(fn.device_caches[0][1], host.batching._BatchLaunchCache)
        assert fn.device_caches[0][0] is fn.device_caches[0][1].kernel_cache
        assert not fn.device_caches[0][0].pending
    assert host.events.count("bind") == 3
    assert len([event for event in host.events if isinstance(event, tuple) and event[0] == "launch"]) == 3


def test_explicit_f1_and_autotune_do_not_query_new_policy(host):
    host.run((16, ), block_batching_factor=1)
    token = host.scope.set(host.fn.fn)
    try:
        for factor in (1, 2, 4, "auto"):
            host.run((4096, ), block_batching_factor=factor)
    finally:
        host.scope.reset(token)
    host.properties.assert_not_called()
    host.backend.prepare_block_compile_options.assert_not_called()


def test_explicit_f1_callable_grid_reuses_ordinary_entry_during_autotune(host, monkeypatch):
    base = host.run((1, ))
    grid = Mock(return_value=(256, ))
    forbidden = Mock(side_effect=AssertionError("explicit F1 entered batching policy"))
    monkeypatch.setattr(host.batching, "_request", forbidden)
    monkeypatch.setattr(host.fn, "_do_compile", forbidden)
    token = host.scope.set(host.fn.fn)
    host.events.clear()
    try:
        assert host.run(grid, warmup=True, block_batching_factor=1) is base
        grid.assert_not_called()
        assert host.run(grid, block_batching_factor=1) is base
    finally:
        host.scope.reset(token)
    grid.assert_called_once_with(dict(x=host.tensor, n=4096))
    assert host.events == ["bind", "bind", ("launch", False, (256, 1, 1))]


@pytest.mark.parametrize("factor", ["auto", 1, 2, 4])
def test_tuned_callback_reuses_f1_without_changing_caller_options(host, monkeypatch, factor):
    base = host.run((1, ))
    opts = {"block_batching_factor": factor, "num_warps": 4}
    run = host.fn.device_caches[0][3].jit_run
    grid = Mock(return_value=(256, ))
    forbidden = Mock(side_effect=AssertionError("tuned callback requested a batching plan"))
    monkeypatch.setattr(host.batching, "_grid", forbidden)
    token = host.scope.set(host.fn.fn)
    try:
        warm = run((host.tensor, 4096), opts, grid, True, 0, 42)
        grid.assert_not_called()
        assert warm is not base
        assert run((host.tensor, 4096), opts, grid, False, 0, 42) is warm
    finally:
        host.scope.reset(token)
    assert opts == {"block_batching_factor": factor, "num_warps": 4}
    grid.assert_called_once_with(dict(x=host.tensor, n=4096))


def test_explicit_f1_preserves_same_named_argument(host):
    host.fn.arg_names.append("block_batching_factor")
    binder = Mock(wraps=host.fn.device_caches[0][4])
    host.fn.device_caches[0][4] = binder
    host.run(lambda _: (256, ), block_batching_factor=1)
    assert binder.call_args.kwargs == dict(block_batching_factor=1)


@pytest.mark.parametrize("options", [
    dict(block_batching_factor=True),
    dict(block_batching_factor=1.0),
    dict(block_batching_factor=1, block_batching_axis=3),
    dict(block_batching_factor=1, block_batching_layout="invalid"),
])
def test_callable_grid_preserves_explicit_option_validation(host, options):
    grid = Mock(return_value=(256, ))
    with pytest.raises(ValueError):
        host.run(grid, **options)
    grid.assert_not_called()
    assert not host.events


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


def test_plan_lookup_follows_the_current_grid(host, monkeypatch):
    plan = host.run((256, ))
    base = plan.baseline
    reads = []

    class Entry(SimpleNamespace):

        def __getattribute__(self, name):
            if name in ("_auto_plan", "_manual_plans"):
                reads.append(name)
            return super().__getattribute__(name)

    kernels = host.fn.device_caches[0][0]
    entry = Entry(**vars(base))
    kernels[next(iter(kernels))] = entry
    monkeypatch.setattr(host.batching, "_wait", Mock(side_effect=AssertionError("waited on a ready plan")))
    for grid in ((0, 256), (1, ), (55, ), (2, 7, 4)):
        assert host.run(grid) is entry
        assert host.run(grid, block_batching_factor=2) is entry
    assert host.run((256, ), block_batching_factor=1) is entry
    assert not reads
    assert host.run((57, )) is plan
    assert host.run([256], block_batching_factor="auto") is plan
    assert reads == ["_auto_plan", "_auto_plan"]


def test_static_manual_f1_is_reused_but_context_fallback_retries(host, monkeypatch):
    base = host.run((1, ))
    backend = host.fn.device_caches[0][3]
    prepare = Mock(side_effect=[base, host.batching._F1_ONLY, SimpleNamespace(**vars(base))])
    monkeypatch.setattr(backend, "prepare_block_candidate", prepare)
    for grid in (128, 256, 512):
        assert host.run((grid, ), block_batching_factor=2) is base
    assert prepare.call_count == 2
    assert host.run((128, ), block_batching_factor=4) is not base
    assert prepare.call_count == 3


@pytest.mark.parametrize("second", [1, "auto", 2])
def test_concurrent_cold_call_has_one_ordinary_creator(host, monkeypatch, second):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    entered, joined, release = Event(), Event(), Event()
    # Bind the device runner first, then start with an empty executable cache.
    host.run((1, ))
    host.fn.device_caches[0][0].clear()
    compile_kernel = host.fn._do_compile
    wait = host.batching._wait

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return compile_kernel(*args)

    def waiting(task):
        joined.set()
        return wait(task)

    monkeypatch.setattr(host.batching, "_wait", waiting)
    compile_count = Mock(side_effect=blocked)
    monkeypatch.setattr(host.fn, "_do_compile", compile_count)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(host.run, (256, ))
            assert entered.wait(3)
            caller = pool.submit(host.run, (256, ), block_batching_factor=second)
            assert joined.wait(3)
        finally:
            release.set()
        result, other = first.result(), caller.result()
    assert getattr(other, "baseline", other) is result.baseline
    assert compile_count.call_count == 1


def test_policy_change_invalidates_plans_and_preserves_the_base(host, monkeypatch):
    plan = host.run((256, ))
    manual = host.run((256, ), block_batching_factor=2)
    monkeypatch.setenv("NPU_DEVICE_LIMIT", "8,16")
    host.properties.return_value = dict(num_aicore=8, num_vectorcore=16)
    assert host.run((16, )) is plan.baseline
    assert host.fn.device_caches[0][1]["block_auto_vector_cores"] == 16
    assert host.run((17, )) is plan.baseline
    assert host.run((17, ), block_batching_factor=2) is not manual
    assert host.events.count(("prepare", "auto")) == 1
    assert host.events.count(("compile", False, False)) == 1


@pytest.mark.parametrize(
    "options",
    [{}, {"block_batching_factor": 2}, {"block_batching_factor": 4, "block_batching_layout": "semantic_only"}])
def test_small_grid_defers_scoring_until_large_grid(host, monkeypatch, options):
    plan = host.run((256, ), **options)
    monkeypatch.setenv("TA_BLOCK_BATCHING_CORE_FLOOR", "8")
    with monkeypatch.context() as checks:
        forbidden = Mock(side_effect=AssertionError("read scoring policy for a small grid"))
        checks.setattr(host.batching, "_resources", forbidden)
        assert host.run((56, ), **options) is plan.baseline
        assert host.run((8, ), warmup=True, **options) is plan.baseline
    updated = host.run((256, ), **options)
    if options:
        assert updated is not plan and updated.baseline is plan.baseline
    else:
        assert updated is plan.baseline
    host.properties.assert_called_once_with(0)


def test_manual_grid_tracks_device_limit_changes(host, monkeypatch):
    options = dict(block_batching_factor=2)
    base = host.run((28, ), **options)
    monkeypatch.setenv("NPU_DEVICE_LIMIT", "8,16")
    host.properties.return_value = dict(num_vectorcore=16)
    assert host.run((28, ), **options).baseline is base
    monkeypatch.delenv("NPU_DEVICE_LIMIT")
    host.properties.return_value = dict(num_vectorcore=56)
    assert host.run((28, ), **options) is base
    assert host.properties.call_count == 3


def test_concurrent_manual_preparation_does_not_block_f1(host, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    entered, release = Event(), Event()
    base = host.run((1, ))
    backend = host.fn.device_caches[0][3]
    prepare = backend.prepare_block_candidate

    def slow_prepare(*args):
        entered.set()
        assert release.wait(5)
        return prepare(*args)

    monkeypatch.setattr(backend, "prepare_block_candidate", slow_prepare)
    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            first = pool.submit(host.run, (256, ), block_batching_factor=2)
            assert entered.wait(5)
            other = pool.submit(host.run, (512, ), block_batching_factor=2)
            assert pool.submit(host.run, (1, )).result(timeout=2) is base
            assert pool.submit(host.run, (512, ), block_batching_factor=1).result(timeout=2) is base
        finally:
            release.set()
        assert first.result() is other.result()
    assert host.events.count(("prepare", 2)) == 1


def test_clear_during_preparation_keeps_new_entry_plain(host, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    entered, release = Event(), Event()
    prepare = host.backend.prepare_block_candidate

    def block(*args):
        entered.set()
        assert release.wait(5)
        return prepare(*args)

    monkeypatch.setattr(host.backend, "prepare_block_candidate", block)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            first = pool.submit(host.run, (256, ))
            assert entered.wait(5)
            host.fn.device_caches[0][0].clear()
            new = host.run((1, ))
        finally:
            release.set()
        assert first.result().baseline is not new
    assert host.run((512, )) is new
    assert host.events.count(("prepare", "auto")) == 1


def test_candidate_launch_failure_is_never_replayed(host):
    first = host.run((256, ))
    first.run = Mock(side_effect=RuntimeError("submission failed"))
    host.events.clear()
    with pytest.raises(RuntimeError, match="submission failed"):
        host.run((512, ))
    first.run.assert_called_once()
    assert host.events == ["bind"]


@pytest.mark.parametrize("warmup", [False, True])
def test_changed_global_still_fails_on_cache_hit(host, warmup):
    host.run((256, ))
    host.fn.used_global_vals[("N", 1)] = (32, {"N": 64})
    host.events.clear()
    with pytest.raises(RuntimeError, match="Global variable N has changed"):
        host.run((256, ), warmup=warmup)
    assert host.events == ["bind"]


def test_async_warmup_has_one_publisher_and_cannot_replace_a_new_entry(host):
    host.state.deferred = True
    old = host.run((256, ), warmup=True)
    assert host.run((256, ), warmup=True) is old
    assert host.events.count(("compile", False, True)) == 1
    host.fn.device_caches[0][0].clear()
    host.state.deferred = False
    current = host.run((1, ))
    old.finalize_compile(SimpleNamespace())
    assert host.run((256, )) is current
    assert ("prepare", "auto") not in host.events


def test_consumed_future_can_be_reused_after_clear(host, monkeypatch):
    host.state.deferred = True
    pending = host.run((1, ), warmup=True)
    baseline = pending.result()
    kernels = host.fn.device_caches[0][0]
    kernels.clear()
    monkeypatch.setattr(host.fn, "_do_compile", Mock(return_value=pending))
    assert host.run((1, )) is baseline
    assert list(kernels.values()) == [baseline]
    assert not kernels.pending


@pytest.mark.parametrize("during_submit", [False, True])
def test_cleared_async_warmup_cannot_repopulate_empty_cache(host, monkeypatch, during_submit):
    host.state.deferred = True
    kernels = host.fn.device_caches[0][0]
    compile_kernel = host.fn._do_compile

    def submit(*args):
        pending = compile_kernel(*args)
        kernels.clear()
        return pending

    if during_submit:
        monkeypatch.setattr(host.fn, "_do_compile", submit)
    pending = host.run((256, ), warmup=True)
    if not during_submit:
        kernels.clear()
    pending.result()
    assert not kernels
    assert ("prepare", "auto") not in host.events


def test_error_wakes_waiter_and_next_request_can_retry(host, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    joined = Event()
    base = host.run((1, ))
    backend = host.fn.device_caches[0][3]
    wait = host.batching._wait

    def fail(*args):
        assert joined.wait(5)
        raise RuntimeError("candidate failed")

    def waiting(task):
        joined.set()
        return wait(task)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "prepare_block_candidate", fail)
        patch.setattr(host.batching, "_wait", waiting)
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(host.run, (256, ), block_batching_factor=2) for _ in range(2)]
            for call in calls:
                with pytest.raises(RuntimeError, match="candidate failed"):
                    call.result(timeout=6)
    assert host.run((256, ), block_batching_factor=2).baseline is base


def test_reissuing_pending_compile_after_clear_does_not_resume_old_auto(host, monkeypatch):
    host.state.deferred = True
    pending = host.run((256, ), warmup=True)
    stale = pending.finalize_compile
    kernels = host.fn.device_caches[0][0]
    kernels.clear()
    monkeypatch.setattr(host.fn, "_do_compile", Mock(return_value=pending))
    assert host.run((1, ), warmup=True) is pending
    stale(object())
    assert not kernels
    base = pending.result()
    assert host.run((256, )) is base
    assert ("prepare", "auto") not in host.events
