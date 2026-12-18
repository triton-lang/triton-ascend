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


@pytest.mark.parametrize("dtype, deprecated", [
    (tl.float8e5, False),
    (tl.float8e4nv, False),
    (tl.float8e4b8, False),
    (tl.float8e5b16, False),
    (tl.float8e4b8, True),
    (tl.float8e5b16, True),
])
def test_fp8_dot_frontend_options(backend, dtype, deprecated):

    @triton.jit
    def kernel(dtype: tl.constexpr):
        a = tl.full((64, 64), 0.0, dtype)
        tl.dot(a, a)

    raw = {"deprecated_fp8_dot_operand_dtypes": (str(dtype), )} if deprecated else {}
    options = backend.parse_options(raw)
    source = triton.compiler.ASTSource(kernel, {"dtype": "constexpr"}, {"dtype": dtype})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    warning = pytest.warns(UserWarning, match="upcasted to fp16") if deprecated else contextlib.nullcontext()
    with warning:
        module = source.make_ir(backend.target, options, backend.get_codegen_implementation(options),
                                backend.get_module_map(), context)

    assert module.verify()
    dot = next(line for line in str(module).splitlines() if "tt.dot " in line)
    software_fp8 = str(dtype) in getattr(options, "software_fp8_dtypes", ())
    assert ("tensor<64x64xf16>" in dot) == (deprecated or software_fp8)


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


def test_costmodel_launch_grid_cache(monkeypatch):
    from triton.backends.ascend.reuse import config
    from triton.runtime import jit

    @triton.jit
    def kernel(n, BLOCK: tl.constexpr = 32):
        pass

    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", "simd_simt")
    monkeypatch.setenv("TRITON_ASCEND_AUTO_SIMT_SCOPE", "auto")
    monkeypatch.setattr(config, "enabled", lambda: False)
    driver = MagicMock()
    driver.active.get_current_device.return_value = 0
    driver.active.get_current_stream.return_value = 0
    monkeypatch.setattr(jit, "driver", driver)
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 32))
    # Exercise the ordinary JIT path without device-specific reuse handlers.
    monkeypatch.setattr(backend, "get_jit_reuse_handler", lambda: None)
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
        return kernel.run(128, grid=grid, warmup=False, **opts)

    small = launch((8, ))
    callback = MagicMock(side_effect=lambda meta: (meta["BLOCK"], 2, 3))
    large = launch(callback)
    callback.assert_called_once()
    assert large.run.call_args.args[:3] == (32, 2, 3)
    assert launch((32, 2, 3)) is large
    assert launch((32, 2)) is not large
    assert launch((8, )) is small
    assert compiled == [8, 192, 64]
    launch((4, ), logical_program_count_hint=17)
    launch((4, ), logical_program_count_hint=0)
    launch((4, ), auto_simt_scope_mode="off")
    assert compiled[-3:] == [17, 4, 0]

    deferred = MagicMock(return_value=(4, ))
    kernel.run(128, grid=deferred, warmup=True)
    deferred.assert_not_called()


def test_costmodel_deferred_grid_and_kernel_parameter(monkeypatch):
    from triton.backends.ascend.reuse import config

    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", "simd_simt")
    monkeypatch.setenv("TRITON_ASCEND_AUTO_SIMT_SCOPE", "auto")
    monkeypatch.setattr(config, "enabled", lambda: True)
    resolve = compiler.AscendBackend.get_launch_compile_options
    callback = MagicMock()
    bind = MagicMock()
    assert resolve(callback, {}, bind) == (callback, {})
    callback.assert_not_called()
    bind.assert_not_called()
    assert resolve((8, ), {}, bind, arg_names=["logical_program_count_hint"]) == ((8, ), {})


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
