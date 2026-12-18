import contextlib
import json
import os
import sys
import warnings
from pathlib import Path
from unittest.mock import MagicMock
from types import SimpleNamespace

import pytest

import triton
import triton.language as tl
import triton.backends.ascend.compiler as compiler
from triton._C.libtriton import ir
from triton.backends.ascend import utils
from triton.backends.compiler import GPUTarget

pytestmark = pytest.mark.backend("native")


@pytest.fixture(autouse=True)
def reset_option_warnings(monkeypatch):
    monkeypatch.setattr(utils, "_WARNED_DEPRECATED_NPU_OPTIONS", set())


@pytest.fixture(params=["Ascend910B1", "Ascend910_9581"])
def backend(request):
    return compiler.AscendBackend(GPUTarget("npu", request.param, 32))


def _make_torch_npu_mock(cfg_dir):
    """Create a mock torch_npu module whose __file__ is in cfg_dir."""
    mock = MagicMock()
    mock.__file__ = os.path.join(cfg_dir, "__init__.py")
    return mock


def _write_acl_config(cfg_dir, config):
    """Write acl_default.json into cfg_dir."""
    cfg_path = os.path.join(cfg_dir, "acl_default.json")
    with open(cfg_path, "w") as f:
        json.dump(config, f)
    return cfg_path


@pytest.mark.parametrize(
    "arch, filename",
    [
        ("Ascend910B1", "libdevice.220.bc"),
        ("Ascend910_9391", "libdevice.220.bc"),
        ("Ascend910_9581", "libdevice.10.bc"),
        ("Ascend950PR_9579", "libdevice.10.bc"),
        ("Ascend910_9691", "libdevice.9201.bc"),
        ("Ascend960", "libdevice.9201.bc"),
    ],
)
def test_get_libdevice_selects_architecture_specific_bitcode(arch, filename):
    assert Path(compiler.get_libdevice(arch)).name == filename


def test_get_libdevice_rejects_unsupported_architecture():
    with pytest.raises(ValueError, match="unsupported Ascend architecture"):
        compiler.get_libdevice("unknown")


def test_get_simt_stack_limit_default(monkeypatch):
    """Without torch_npu installed, should return default 1152."""
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    result = compiler.get_simt_stack_limit()
    assert result == 1152


def test_get_simt_stack_limit_from_config(monkeypatch, tmp_path):
    """When acl_default.json has valid simt_stack_size, return it."""
    _write_acl_config(str(tmp_path), {"StackSize": {"simt_stack_size": 2048}})
    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert result == 2048


def test_get_simt_stack_limit_no_StackSize_key(monkeypatch, tmp_path):
    """When acl_default.json has no StackSize key, return default 1152."""
    _write_acl_config(str(tmp_path), {"OtherConfig": {"foo": 1}})
    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert result == 1152


def test_get_simt_stack_limit_no_simt_stack_size_key(monkeypatch, tmp_path):
    """When StackSize exists but simt_stack_size is absent, return default 1152."""
    _write_acl_config(str(tmp_path), {"StackSize": {"other_field": 100}})
    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert result == 1152


def test_get_simt_stack_limit_empty_StackSize(monkeypatch, tmp_path):
    """When StackSize is an empty dict, return default 1152."""
    _write_acl_config(str(tmp_path), {"StackSize": {}})
    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert result == 1152


def test_get_simt_stack_limit_empty_config(monkeypatch, tmp_path):
    """When acl_default.json is an empty dict, return default 1152."""
    _write_acl_config(str(tmp_path), {})
    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert result == 1152


def test_get_simt_stack_limit_file_not_found(monkeypatch, tmp_path):
    """When acl_default.json does not exist, return default 1152."""
    # Do not write acl_default.json; only mock torch_npu.__file__
    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert result == 1152


def test_get_simt_stack_limit_invalid_json(monkeypatch, tmp_path):
    """When acl_default.json is invalid JSON, return default 1152."""
    cfg_path = os.path.join(str(tmp_path), "acl_default.json")
    with open(cfg_path, "w") as f:
        f.write("{invalid json content}")

    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert result == 1152


def test_get_simt_stack_limit_from_config_returns_int(monkeypatch, tmp_path):
    """Return value from config should be an integer."""
    _write_acl_config(str(tmp_path), {"StackSize": {"simt_stack_size": 2048}})
    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert isinstance(result, int)
    assert result == 2048


def test_get_simt_stack_limit_config_overrides_default(monkeypatch, tmp_path):
    """Config value should take precedence over default 1152."""
    _write_acl_config(str(tmp_path), {"StackSize": {"simt_stack_size": 9999}})
    mock_npu = _make_torch_npu_mock(str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch_npu", mock_npu)

    result = compiler.get_simt_stack_limit()
    assert result == 9999
    assert result != 1152


def test_block_compile_context_preserves_hardware_inputs_and_identity(monkeypatch):
    backend = compiler.AscendBackend(GPUTarget('npu', 'Ascend950PR_9579', 32))
    hardware = SimpleNamespace(get_aicore_num=lambda: 12, get_aivector_core_num=lambda: 24, get_device_limit=lambda:
                               (True, 12, 24))
    monkeypatch.setattr(compiler, 'NPUUtils', lambda: hardware)
    values = backend.prepare_block_compile_options(dict(block_batching_factor=2))
    assert values['block_compile_context'] == (backend.target.arch, 12, (True, 12, 24), None)

    def no_device():
        pytest.fail('worker must consume the captured target without querying a device')

    monkeypatch.setattr(compiler, 'NPUUtils', no_device)
    options = backend.parse_options(values)
    assert compiler._graph_optimize_core_num(options) == 12
    assert compiler._compile_device_limit(options) == (True, 12, 24)
    assert backend.prepare_block_compile_options(values) == values
    identities = {options.hash()}
    for context in ((backend.target.arch, 13, (True, 12, 24), None), (backend.target.arch, 12, (True, 13, 26), None),
                    (backend.target.arch, 12, (False, 12, 24), None)):
        identities.add(backend.parse_options(dict(values, block_compile_context=context)).hash())
    assert len(identities) == 4
    with pytest.raises(ValueError, match='architecture'):
        backend.parse_options(dict(values, block_compile_context=('Ascend910_9391', 12, (True, 12, 24), None)))


@pytest.mark.parametrize("compile_only", [False, True])
@pytest.mark.parametrize("simt", [False, True])
def test_direct_compilation_preserves_device_queries(monkeypatch, compile_only, simt):
    from triton import knobs
    backend = compiler.AscendBackend(GPUTarget('npu', 'Ascend950PR_9579', 32))
    hardware = SimpleNamespace(get_aicore_num=lambda: 12, get_aivector_core_num=lambda: 24, get_device_limit=lambda:
                               (True, 12, 24))
    monkeypatch.setattr(compiler, 'NPUUtils', lambda: hardware)
    with knobs.ascend.scope():
        knobs.ascend.compile_only = compile_only
        options = backend.parse_options(dict(compile_mode='simt_only') if simt else {})
        assert compiler._graph_optimize_core_num(options) == (24 if simt else 12)
        assert compiler._compile_device_limit(options) == (True, 12, 24)


@pytest.mark.parametrize("compile_only", [False, True])
def test_direct_compilation_preserves_device_query_failures(monkeypatch, compile_only):
    from triton import knobs
    backend = compiler.AscendBackend(GPUTarget('npu', 'Ascend950PR_9579', 32))

    def unavailable():
        raise RuntimeError('device unavailable')

    monkeypatch.setattr(compiler, 'NPUUtils', unavailable)
    with knobs.ascend.scope():
        knobs.ascend.compile_only = compile_only
        options = backend.parse_options({})
        assert compiler._graph_optimize_core_num(options) == 0
        with pytest.raises(RuntimeError, match='device unavailable'):
            compiler._compile_device_limit(options)


def test_compile_only_block_batching_requires_explicit_target_without_runtime_queries(monkeypatch):
    from triton import knobs
    backend = compiler.AscendBackend(GPUTarget('npu', 'Ascend950PR_9579', 32))
    monkeypatch.setattr(compiler, 'NPUUtils', lambda: pytest.fail('offline compilation queried the NPU'))
    with knobs.ascend.scope():
        knobs.ascend.compile_only = True
        with pytest.raises(ValueError, match='explicit block_compile_context'):
            backend.prepare_block_compile_options(dict(block_batching_factor=2))
        values = dict(block_batching_factor=2, block_compile_context=(backend.target.arch, 24, (False, 24, 48), None))
        assert backend.prepare_block_compile_options(values) == values
        options = backend.parse_options(values)
        assert compiler._graph_optimize_core_num(options) == 24
        assert compiler._compile_device_limit(options) == (False, 24, 48)
        with pytest.raises(ValueError, match='SIMT stack'):
            backend.parse_options(dict(values, compile_mode='simt_only'))
        simt = dict(values, compile_mode='simt_only',
                    block_compile_context=(backend.target.arch, 48, (False, 24, 48), 2048))
        assert backend.prepare_block_compile_options(simt) == simt
        changed = dict(simt, block_compile_context=(backend.target.arch, 48, (False, 24, 48), 4096))
        assert backend.parse_options(simt).hash() != backend.parse_options(changed).hash()


def test_a3_auto_compile_only_uses_declared_core_counts(monkeypatch):
    from triton import knobs
    arch = 'Ascend910_9391'
    backend = compiler.AscendBackend(GPUTarget('npu', arch, 32))
    monkeypatch.setattr(compiler, 'NPUUtils', lambda: pytest.fail('queried a device for an explicit target'))
    with knobs.ascend.scope():
        knobs.ascend.compile_only = True
        values = dict(block_batching_factor='auto', enable_graph_optimize=False)
        with pytest.raises(ValueError, match='AIC/AIV'):
            backend.prepare_block_compile_options(dict(values, block_compile_context=(arch, None, None, None)))
        v = dict(values, block_compile_context=(arch, None, (False, 24, 48), None))
        assert backend.prepare_block_compile_options(v) == v


def test_empty_options_expose_all_legacy_names(backend):
    options = backend.parse_options({})

    assert utils._DEPRECATED_NPU_OPTIONS <= options.__dict__.keys()
    assert options.__dict__["arch"] == options.arch == backend.target.arch
    assert options.__dict__["warp_size"] == 32
    assert options.__dict__["use_bytecode"] is False
    assert options.__dict__["enable_vf_fusion"] is None


def test_active_options_keep_explicit_values(backend):
    raw = {"enable_mixed_cv": True, "enable_dynamic_cv_pipeline": False, "num_warps": 16}

    options = backend.parse_options(raw)

    assert options.enable_mixed_cv is True
    assert options.enable_dynamic_cv_pipeline is False
    assert options.num_warps == 16


@pytest.mark.parametrize(
    "arch, requested, expected",
    [
        ("Ascend910_9581", None, True),
        ("Ascend910_9581", False, False),
        ("Ascend910_9691", None, False),
        ("Ascend910_9691", True, False),
        ("Ascend960", True, False),
        ("Ascend910B1", None, False),
    ],
)
def test_dynamic_cv_pipeline_is_enabled_only_on_a5(arch, requested, expected):
    backend = compiler.AscendBackend(GPUTarget("npu", arch, 32))
    raw = {} if requested is None else {"enable_dynamic_cv_pipeline": requested}

    options = backend.parse_options(raw)

    assert options.enable_dynamic_cv_pipeline is expected


def test_text_pipeline_uses_ttadapter_directly(backend, monkeypatch):
    options = backend.parse_options({})
    stages = {}
    backend.add_stages(stages, options, language=None)
    assert list(stages) == ["ttir", "ttadapter", "npubin"]

    def no_bridge(*args, **kwargs):
        pytest.fail("text compatibility stage must not launch a subprocess")

    monkeypatch.setattr(compiler.subprocess, "run", no_bridge)
    text = "module { /* overridden BishengIR text */ }"
    monkeypatch.setattr(compiler, "ttir_to_linalg", lambda *args, **kwargs: text)
    assert stages["ttadapter"](object(), {"hash": "text-export-test"}) == text
    consumed = []

    def compile_text(src, metadata, options):
        consumed.append(src)
        return b"npubin"

    monkeypatch.setattr(compiler, "linalg_to_bin_enable_npu_compile_910_95", compile_text)
    monkeypatch.setattr(compiler, "linalg_to_bin_enable_npu_compile_A2_A3", compile_text)
    monkeypatch.setattr(compiler, "rewrite_debug_line", lambda artifact, **kwargs: artifact)
    assert stages["npubin"](text, {}) == b"npubin"
    assert consumed == [text]


@pytest.mark.parametrize("extension", ["mlirbc", "bcmlir"])
def test_reject_retired_bridge_override(backend, extension):
    with pytest.raises(ValueError, match="stages have been removed"):
        backend.parse_options({"ir_override": f"kernel.{extension}"})


def test_ubtuner_uses_ttadapter_without_bridge_stage(monkeypatch):
    from triton.backends.ascend.runtime.ubtuner import UBConfig, UBTuner

    text = "module { /* directly consumable ttadapter */ }"
    compiled = SimpleNamespace(asm={"ttadapter": text})
    tuner = object.__new__(UBTuner)
    tuner.fn = SimpleNamespace(run=lambda *args, **kwargs: compiled)
    monkeypatch.setattr(tuner, "_create_npu_options", lambda metadata: object())
    monkeypatch.setattr(tuner, "_get_benefit_cost", lambda *args: {})
    expected = UBConfig()
    consumed = []

    def try_algorithms(algorithms, benefit_cost, available_options, linalg_ir, metadata, options):
        consumed.append(linalg_ir)
        yield expected

    monkeypatch.setattr(tuner, "_try_algorithms", try_algorithms)
    assert tuner._find_best_config() is expected
    assert consumed == [text]


@pytest.mark.parametrize("raw", [{}, {"compile_mode": None}, {"compile_mode": "simd"}])
def test_compile_mode_env_enables_costmodel_without_launch_options(monkeypatch, raw):
    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", "simd_simt")
    monkeypatch.setenv("TRITON_ASCEND_AUTO_SIMT_SCOPE", "auto")
    monkeypatch.setenv("TRITON_ASCEND_AUTO_SIMT_SCOPE_DUMP", "./test_costmodel.json")
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 32))
    original = dict(raw)

    options = backend.parse_options(raw)

    assert options.compile_mode == "simd_simt"
    assert options.auto_simt_scope_mode == "auto"
    assert options.auto_simt_scope_dump == "./test_costmodel.json"
    assert raw == original


@pytest.mark.parametrize("env_mode", [None, ""])
@pytest.mark.parametrize("raw, expected", [({}, "simd_simt_template"), ({"compile_mode": "simd"}, "simd")])
def test_unset_or_empty_compile_mode_env_preserves_options(monkeypatch, env_mode, raw, expected):
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE", raising=False)
    if env_mode is not None:
        monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", env_mode)
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 32))

    assert backend.parse_options(raw).compile_mode == expected


@pytest.mark.parametrize("env_mode, arch, expected", [
    ("simt_template", "Ascend950PR_9579", "simd_simt_template"),
    ("simt_only", "Ascend950PR_9579", "simt_only"),
])
def test_compile_mode_env_uses_canonical_validation(monkeypatch, env_mode, arch, expected):
    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", env_mode)
    options = compiler.AscendBackend(GPUTarget("npu", arch, 32)).parse_options({})

    assert options.compile_mode == expected
    assert options.is_pure_simt == (expected == "simt_only")


@pytest.mark.parametrize("env_mode, arch, message", [
    ("unknown_mode", "Ascend950PR_9579", "invalid compile_mode"),
    ("simt_only", "Ascend910B1", "supported only on Ascend 950"),
])
def test_compile_mode_env_rejects_invalid_modes_and_targets(monkeypatch, env_mode, arch, message):
    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", env_mode)
    backend = compiler.AscendBackend(GPUTarget("npu", arch, 32))

    with pytest.raises(ValueError, match=message):
        backend.parse_options({})


@pytest.mark.parametrize("factor", [1, "auto"])
def test_costmodel_launch_grid_cache(monkeypatch, factor):
    from triton.backends.ascend import block_batching
    from triton.backends.ascend.reuse import config
    from triton.runtime import jit

    @triton.jit
    def kernel(n, BLOCK: tl.constexpr = 32):
        pass

    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", "simd_simt")
    monkeypatch.setenv("TRITON_ASCEND_AUTO_SIMT_SCOPE", "auto")
    monkeypatch.setattr(config, "enabled", lambda: False)
    monkeypatch.setattr(block_batching, "_capture_state", lambda: False)
    monkeypatch.setattr(block_batching, "_available_vector_cores", lambda *args: 56)
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 32))
    monkeypatch.setattr(compiler, "_compile_device_limit", lambda options: (False, 28, 56))
    binder = jit.create_function_from_signature(kernel.signature, kernel.params, backend)
    kernel.device_caches[0] = {}, {}, backend.target, backend, binder
    compiled = []

    def compile_kernel(key, signature, device, constexprs, options, attrs, warmup):
        compiled.append(options.logical_program_count_hint)
        result = SimpleNamespace(function=None, packed_metadata=(), launch_metadata=MagicMock(), run=MagicMock(),
                                 _init_handles=MagicMock())
        kernel.device_caches[device][0][key] = result
        return result

    monkeypatch.setattr(kernel, "_do_compile", compile_kernel)

    def launch(grid, **opts):
        kwargs = dict(block_batching_factor=factor, **opts)
        return backend.get_jit_reuse_handler().run(kernel, (128, ), kwargs, grid, False, 0, 0, backend,
                                                   kernel._run_jit_tail)

    small = launch((8, ))
    callback = MagicMock(side_effect=lambda meta: (meta["BLOCK"], 2, 3))
    large = launch(callback)
    callback.assert_called_once()
    assert large.run.call_args.args[:3] == (32, 2, 3)
    assert launch((32, 2, 3)) is large
    assert launch((32, 2)) is not large
    assert launch((8, )) is small
    assert compiled == [8, 192, 64]
    monkeypatch.setattr(block_batching, "_capture_state", lambda: True)
    assert launch((32, 2, 3)) is large
    launch((4, ), logical_program_count_hint=17)
    launch((4, ), logical_program_count_hint=0)
    launch((4, ), auto_simt_scope_mode="off")
    assert compiled[-3:] == [17, 4, 0]
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE")
    launch((4, ), compile_mode="simd_simt", auto_simt_scope_mode="report")
    launch((4, ), compile_mode="simd")
    assert compiled[-2:] == [4, 0]


def test_costmodel_deferred_grid(monkeypatch):
    from triton.backends.ascend import block_batching
    from triton.backends.ascend.reuse import config

    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", "simd_simt")
    monkeypatch.setenv("TRITON_ASCEND_AUTO_SIMT_SCOPE", "auto")
    fn = SimpleNamespace(arg_names=[])
    callback = MagicMock()
    for warmup, reuse in ((True, False), (False, True)):
        monkeypatch.setattr(config, "enabled", lambda: reuse)
        options, grid = block_batching._prepare_costmodel_grid(fn, (), {}, callback, warmup, 0)
        assert options == {} and grid is callback
    callback.assert_not_called()


def test_compile_mode_env_keeps_runtime_scalar_binding_consistent(monkeypatch):
    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", "simd_simt")
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 32))

    assert backend.get_runtime_compile_options(
        {"N": 17}, [("i32", )], {"compile_mode": "simd"}) == {"auto_simt_runtime_scalar_values": ((0, 17), )}


@pytest.mark.parametrize("env_mode", [None, "simt_only"])
def test_runtime_scalar_binding_defers_target_validation(monkeypatch, env_mode):
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE", raising=False)
    if env_mode is not None:
        monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", env_mode)
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend910B1", 32))

    assert backend.get_runtime_compile_options({"N": 17}, [("i32", )], {"compile_mode": "simt_only"}) == {}
    with pytest.raises(ValueError, match="supported only on Ascend 950"):
        backend.parse_options({"compile_mode": "simt_only"})


_IGNORED_OPTIONS = sorted(utils._DEPRECATED_NPU_OPTIONS - utils._DEPRECATED_NPU_OPTION_ROUTES.keys() -
                          utils._DEPRECATED_NPU_OPTION_ALIASES.keys() - {"stream"})


@pytest.mark.parametrize("name", _IGNORED_OPTIONS)
def test_ignored_values_preserve_defaults_and_input(backend, name):
    baseline = backend.parse_options({})
    raw = {name: object()}
    original = dict(raw)

    with pytest.warns(FutureWarning, match=name):
        options = backend.parse_options(raw)

    assert raw == original
    assert options.__dict__ == baseline.__dict__
    assert options.hash() == baseline.hash()


@pytest.mark.parametrize("value", [None, "", "--unsupported-bisheng-option"])
def test_legacy_bisheng_options_launch_uses_backend_defaults(backend, value):

    @triton.jit
    def kernel():
        pass

    baseline = backend.parse_options({})
    kwargs = {"bisheng_options": value}

    with pytest.warns(FutureWarning, match="bisheng_options.*backend-managed"):
        options, signature, constexprs, attrs = kernel._pack_args(backend, kwargs, {}, [], {})

    assert kwargs == {"bisheng_options": value}
    assert options.bisheng_options == "-cce-link-aicore-ll-module " + compiler.get_libdevice(options.target_arch)
    assert options.__dict__ == baseline.__dict__
    assert options.hash() == baseline.hash()
    assert signature == constexprs == attrs == {}


@pytest.mark.parametrize("stream", [None, 0, object()], ids=["none", "zero", "unused-object"])
def test_legacy_stream_is_consumed_without_losing_option_discovery(backend, stream):
    baseline = backend.parse_options({"num_warps": 16})
    raw = {"stream": stream, "num_warps": 16, "kernel_arg": 42}

    with pytest.warns(FutureWarning, match="stream"):
        options = backend.parse_options(raw)

    assert raw == {"num_warps": 16, "kernel_arg": 42}
    assert options.__dict__["stream"] is None
    assert options.__dict__ == baseline.__dict__
    assert options.hash() == baseline.hash()


@pytest.mark.parametrize(
    "raw, expected",
    [
        ({"force_simt_only": True, "compile_mode": "simd"}, {"compile_mode": "simt_only"}),
        ({"force_simt_only": True, "force_simt_template": True}, {"compile_mode": "simt_only"}),
        ({"force_simt_template": True}, {"compile_mode": "simd_simt_template"}),
        ({"force_simt_only": False, "compile_mode": "simd"}, {"compile_mode": "simd"}),
        ({"intra_cache_num": 4}, {"buf_slot_num_of_veccore": 4}),
        ({"inter_cache_num": 3}, {"buf_slot_num_of_crosscore": 3}),
        ({"load_cache_num": 2}, {"buf_slot_num_of_gm": 2}),
        ({"intra_cache_num": 4, "buf_slot_num_of_veccore": 6}, {"buf_slot_num_of_veccore": 6}),
        ({"enable_bishengir_simt_optimization": 101, "compile_mode": "simt_only"
          }, {"simt_optimization_mode": 101, "compile_mode": "simt_only"}),
        ({"enable_bishengir_simt_optimization": 101, "simt_optimization_mode": 100, "compile_mode": "simt_only"
          }, {"simt_optimization_mode": 100, "compile_mode": "simt_only"}),
    ],
)
def test_legacy_routes_preserve_precedence_and_input(raw, expected):
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend910_9581", 32))
    original = dict(raw)
    baseline = backend.parse_options(expected)

    with pytest.warns(FutureWarning):
        options = backend.parse_options(raw)

    assert raw == original
    assert options.__dict__ == baseline.__dict__
    assert options.hash() == baseline.hash()


def test_simt_alias_obeys_target_and_mode_restrictions(backend):
    raw = {"enable_bishengir_simt_optimization": 101}

    with pytest.warns((FutureWarning, UserWarning)) as caught:
        options = backend.parse_options(raw)

    assert any("only takes effect" in str(warning.message) for warning in caught)
    assert options.simt_optimization_mode == 0
    assert raw == {"enable_bishengir_simt_optimization": 101}


def test_internal_grid_value_survives_serialization_and_reparse(backend):
    raw = {"grid_num_tiles": utils._InternalNPUOptionInt(8)}
    options = backend.parse_options(raw)
    serialized = json.loads(json.dumps(options.__dict__))
    # JITFunction.preload restores tuple-valued options after JSON decoding.
    restored = {name: tuple(value) if isinstance(value, list) else value for name, value in serialized.items()}
    original = dict(restored)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reparsed = backend.parse_options(restored)

    assert not caught
    assert restored == original
    assert reparsed.grid_num_tiles == options.grid_num_tiles == 8
    assert reparsed.__dict__ == options.__dict__
    assert reparsed.hash() == options.hash()


def test_unknown_options_remain_available_for_jit_validation(backend):
    raw = {"unknown_compile_option": True}

    options = backend.parse_options(raw)

    assert raw == {"unknown_compile_option": True}
    assert "unknown_compile_option" not in options.__dict__


def test_save_temps_isolates_same_hash_compilations(monkeypatch, tmp_path):
    monkeypatch.setattr(compiler, "get_dump_manager", lambda key: MagicMock(cache_dir=str(tmp_path)))
    first = Path(compiler._get_save_temps_dir("same-hash"))
    (first / "kernel.ll").write_text("first compilation")
    second = Path(compiler._get_save_temps_dir("same-hash"))
    (second / "kernel.ll").write_text("second compilation")

    assert first != second
    assert first.parent == second.parent == tmp_path
    assert (first / "kernel.ll").read_text() == "first compilation"
    assert (second / "kernel.ll").read_text() == "second compilation"


# The callback library is loaded to evaluate a few int64 constants and is then
# released, so these tests pin the cleanup contract without dlopen'ing anything.
_CALLBACK_SYMBOLS = {
    "_infer_task_type_function": 11,
    "_infer_workspace_shape_function": 22,
    "_infer_sync_block_lock_num_function": 33,
    "_infer_sync_block_lock_init_function": 44,
}

_CALLBACK_METADATA = {
    "bs_task_type": 11,
    "workspace_size": 22,
    "sync_block_lock_layout": 33,
    "lock_init_val": 44,
}

# Two leading underscores, so bind the helper once instead of writing an
# attribute access that a class body would mangle.
_load_metadata_by_callback = getattr(compiler, "__load_metadata_by_callback")


class _FakeCallback:
    """Stand in for a ctypes function pointer returning an int64 constant."""

    def __init__(self, value):
        self.value = value
        self.restype = None
        self.argtypes = None

    def __call__(self):
        if isinstance(self.value, BaseException):
            raise self.value
        return self.value


class _FakeLib:
    """Stand in for ctypes.CDLL: only the declared symbols resolve, like dlsym."""

    def __init__(self, handle, kernel_name, symbols):
        self._handle = handle
        for postfix, value in symbols.items():
            setattr(self, kernel_name + postfix, _FakeCallback(value))


def test_metadata_is_read_before_the_callback_library_is_unloaded(monkeypatch):
    metadata = {"kernel_name": "triton_add"}
    closed = []
    lib = _FakeLib(0xBEEF, "triton_add", _CALLBACK_SYMBOLS)
    monkeypatch.setattr(compiler.ctypes, "CDLL", lambda path: lib)
    monkeypatch.setattr(compiler, "_ctypes",
                        SimpleNamespace(dlclose=lambda handle: closed.append((handle, dict(metadata)))))

    _load_metadata_by_callback("/nonexistent/libkernel.so", metadata)

    assert metadata == {"kernel_name": "triton_add", **_CALLBACK_METADATA}
    assert len(closed) == 1
    handle, metadata_at_close = closed[0]
    # The handle must still be the one dlopen reported, and every callback must
    # already have been copied, because nothing may read the library afterwards.
    assert handle == 0xBEEF
    assert metadata_at_close == metadata


def test_callback_library_is_unloaded_once_when_a_callback_raises(monkeypatch):
    metadata = {"kernel_name": "triton_add"}
    closed = []
    symbols = dict(_CALLBACK_SYMBOLS, _infer_sync_block_lock_num_function=OSError("callback exploded"))
    lib = _FakeLib(0xBEEF, "triton_add", symbols)
    monkeypatch.setattr(compiler.ctypes, "CDLL", lambda path: lib)
    monkeypatch.setattr(compiler, "_ctypes", SimpleNamespace(dlclose=closed.append))

    with pytest.raises(OSError, match="callback exploded"):
        _load_metadata_by_callback("/nonexistent/libkernel.so", metadata)

    assert closed == [0xBEEF]
    assert metadata == {"kernel_name": "triton_add", "bs_task_type": 11, "workspace_size": 22}


def test_callback_library_is_unloaded_when_no_symbol_resolves(monkeypatch):
    metadata = {"kernel_name": "triton_add"}
    closed = []
    lib = _FakeLib(0xBEEF, "triton_add", {})
    monkeypatch.setattr(compiler.ctypes, "CDLL", lambda path: lib)
    monkeypatch.setattr(compiler, "_ctypes", SimpleNamespace(dlclose=closed.append))

    _load_metadata_by_callback("/nonexistent/libkernel.so", metadata)

    assert metadata == {"kernel_name": "triton_add"}
    assert closed == [0xBEEF]


def test_missing_dlclose_warns_without_failing_the_compilation(monkeypatch):
    metadata = {"kernel_name": "triton_add"}
    lib = _FakeLib(0xBEEF, "triton_add", _CALLBACK_SYMBOLS)
    monkeypatch.setattr(compiler.ctypes, "CDLL", lambda path: lib)
    monkeypatch.setattr(compiler, "_ctypes", SimpleNamespace())

    with pytest.warns(UserWarning, match="could not unload /nonexistent/libkernel.so"):
        _load_metadata_by_callback("/nonexistent/libkernel.so", metadata)

    assert metadata == {"kernel_name": "triton_add", **_CALLBACK_METADATA}


def test_failing_dlclose_warns_without_failing_the_compilation(monkeypatch):
    metadata = {"kernel_name": "triton_add"}
    lib = _FakeLib(0xBEEF, "triton_add", _CALLBACK_SYMBOLS)

    def failing_dlclose(handle):
        raise OSError("cannot unload")

    monkeypatch.setattr(compiler.ctypes, "CDLL", lambda path: lib)
    monkeypatch.setattr(compiler, "_ctypes", SimpleNamespace(dlclose=failing_dlclose))

    with pytest.warns(UserWarning, match="could not unload /nonexistent/libkernel.so: cannot unload"):
        _load_metadata_by_callback("/nonexistent/libkernel.so", metadata)

    assert metadata == {"kernel_name": "triton_add", **_CALLBACK_METADATA}
