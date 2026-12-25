from types import SimpleNamespace

import pytest

import triton.backends.ascend.compiler as compiler
from triton.backends.compiler import GPUTarget

pytestmark = pytest.mark.backend("native")


@pytest.mark.parametrize("launch_options, num_warps, explicit", [
    ({}, 32, False),
    ({"num_warps": 8}, 8, True),
    ({"num_warps": 32}, 32, True),
])
def test_num_warps_provenance_round_trip(monkeypatch, launch_options, num_warps, explicit):
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE", raising=False)
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 32))

    options = backend.parse_options(dict(launch_options, compile_mode="simd_simt", auto_simt_scope_mode="auto"))

    assert (options.num_warps, options.num_warps_explicit) == (num_warps, explicit)
    reparsed = backend.parse_options(vars(options))
    assert (reparsed.num_warps, reparsed.num_warps_explicit) == (num_warps, explicit)


@pytest.fixture
def resolve_costmodel_warps():
    resolve = getattr(compiler.ascend.passes.ttir, "costmodel_warps_if_eligible", None)
    if resolve is None:
        pytest.skip("native CostModel is disabled")

    def resolve_ttir(ttir, num_warps=32, explicit=False):
        mod = compiler._parse_ttir_text(ttir)
        before = str(mod)
        result = resolve(mod, num_warps, explicit)
        assert str(mod) == before
        return result

    return resolve_ttir


@pytest.mark.parametrize("columns, num_warps, explicit, expected", [
    (63, 32, False, 4),
    (1, 32, False, None),
    (64, 32, False, None),
    (64, 32, True, None),
    (64, 4, True, None),
    (63, 8, True, 8),
    (63, 32, True, 32),
])
def test_costmodel_warps_underfill(resolve_costmodel_warps, columns, num_warps, explicit, expected):
    ttir = f"""
    tt.func public @pointwise(%input: tensor<2x{columns}xf32>) {{
      %value = arith.addf %input, %input : tensor<2x{columns}xf32>
      tt.return
    }}
    """
    assert resolve_costmodel_warps(ttir, num_warps, explicit) == expected


@pytest.mark.parametrize("op, columns, combine, expected", [
    ("reduce", 32, "addi", 4),
    ("reduce", 1, "muli", None),
    ("reduce", 32, "subi", 4),
    ("reduce", 64, "addi", None),
    ("reduce", 128, "muli", 4),
    ("reduce", 128, "xori", None),
    ("reduce", 64, "andi", 4),
    ("reduce", 64, "ori", 4),
    ("scan", 1, "addi", None),
    ("scan", 32, "addi", 4),
    ("scan", 64, "muli", None),
    ("scan", 64, "addi", None),
    ("scan", 128, "andi", None),
])
def test_costmodel_warps_reduce_or_scan(resolve_costmodel_warps, op, columns, combine, expected):
    operand = f"tensor<2x{columns}xi32>"
    result = f"tensor<{columns}xi32>" if op == "reduce" else operand
    reverse = ", reverse = false" if op == "scan" else ""
    ttir = f"""
    tt.func public @fold(%input: {operand}) {{
      %value = "tt.{op}"(%input) ({{
      ^bb0(%lhs: i32, %rhs: i32):
        %combined = arith.{combine} %lhs, %rhs : i32
        tt.{op}.return %combined : i32
      }}) {{axis = 0 : i32{reverse}}} : ({operand}) -> {result}
      tt.return
    }}
    """
    assert resolve_costmodel_warps(ttir) == expected


@pytest.mark.parametrize("stride, indirect, expected", [(1, False, None), (2, False, None), (1, True, 4)])
def test_costmodel_warps_discrete_or_indirect_access(resolve_costmodel_warps, stride, indirect, expected):
    index_load = """
      %index_ptr = tt.addptr %ptr, %range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
      %index = tt.load %index_ptr : tensor<64x!tt.ptr<i32>>
    """ if indirect else ""
    offset = "%index" if indirect else "%offset"
    ttir = f"""
    tt.func public @load(%base: !tt.ptr<i32>) {{
      %range = tt.make_range {{start = 0 : i32, end = 64 : i32}} : tensor<64xi32>
      %stride = arith.constant dense<{stride}> : tensor<64xi32>
      %offset = arith.muli %range, %stride : tensor<64xi32>
      %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
      {index_load}
      %address = tt.addptr %ptr, {offset} : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
      %data = tt.load %address : tensor<64x!tt.ptr<i32>>
      tt.return
    }}
    """
    assert resolve_costmodel_warps(ttir) == expected


@pytest.mark.parametrize("op", [
    "tt.histogram %x : tensor<32xi32> -> tensor<16xi32>",
    "tt.gather %x[%x] {axis = 0 : i32} : (tensor<32xi32>, tensor<32xi32>) -> tensor<32xi32>",
])
def test_costmodel_does_not_match_by_op_name(resolve_costmodel_warps, op):
    assert resolve_costmodel_warps(f"""
    tt.func public @excluded(%x: tensor<32xi32>) {{
      %y = {op}
      tt.return
    }}
    """) is None


@pytest.mark.parametrize("store_data, expected", [(False, None), (True, 4)])
def test_costmodel_short_stride_is_not_data_compute(resolve_costmodel_warps, store_data, expected):
    store = "tt.store %ptr, %offset : tensor<32x!tt.ptr<i32>>" if store_data else ""
    assert resolve_costmodel_warps(f"""
    tt.func public @stride(%base: !tt.ptr<i32>) {{
      %range = tt.make_range {{start = 0 : i32, end = 32 : i32}} : tensor<32xi32>
      %stride = arith.constant dense<2> : tensor<32xi32>
      %offset = arith.muli %range, %stride : tensor<32xi32>
      %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
      %address = tt.addptr %ptr, %offset : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
      %data = tt.load %address : tensor<32x!tt.ptr<i32>>
      {store}
      tt.return
    }}
    """) == expected


@pytest.mark.parametrize("access", [
    "tt.store %addr, %idx : tensor<64x!tt.ptr<i32>>",
    "%x = tt.atomic_rmw add, relaxed, gpu, %addr, %idx : (tensor<64x!tt.ptr<i32>>, tensor<64xi32>) -> tensor<64xi32>",
    "%x = tt.atomic_cas acq_rel, gpu, %addr, %idx, %idx : "
    "(tensor<64x!tt.ptr<i32>>, tensor<64xi32>, tensor<64xi32>) -> tensor<64xi32>",
])
def test_costmodel_unstructured_write(resolve_costmodel_warps, access):
    assert resolve_costmodel_warps(f"""
    tt.func public @indirect(%base: !tt.ptr<i32>) {{
      %range = tt.make_range {{start = 0 : i32, end = 64 : i32}} : tensor<64xi32>
      %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
      %p = tt.addptr %ptr, %range : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
      %idx = tt.load %p : tensor<64x!tt.ptr<i32>>
      %addr = tt.addptr %ptr, %idx : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
      {access}
      tt.return
    }}
    """) == 4


def test_costmodel_classification_cache(monkeypatch):
    monkeypatch.setenv("TRITON_ASCEND_COMPILE_MODE", "simd_simt")
    monkeypatch.setenv("TRITON_ASCEND_AUTO_SIMT_SCOPE", "auto")
    key = "TRITON_ASCEND_COSTMODEL_ENABLE_CLASSIFICATION"
    monkeypatch.delenv(key, raising=False)
    backend = compiler.AscendBackend(GPUTarget("npu", "Ascend950PR_9579", 32))
    default = backend.parse_options({})
    assert default.costmodel_enable_classification
    original = backend.get_runtime_compile_options({}, [], {})
    monkeypatch.setenv(key, "0")
    disabled = backend.parse_options({})
    assert not disabled.costmodel_enable_classification
    assert disabled.hash() != default.hash()
    assert backend.get_runtime_compile_options({}, [], {}) != original
    assert backend.parse_options({"costmodel_enable_classification": True}).costmodel_enable_classification
    monkeypatch.setenv(key, "1")
    assert backend.get_runtime_compile_options({}, [], {}) == original
    assert not backend.parse_options({"costmodel_enable_classification": False}).costmodel_enable_classification


@pytest.mark.parametrize("mode, columns, explicit, classify, expected", [
    ("off", 32, False, True, None),
    ("off", 32, False, False, None),
    ("auto", 64, False, True, None),
    ("auto", 64, True, True, None),
    ("report", 64, False, True, None),
    ("report", 32, False, True, 4),
    ("auto", 32, True, True, 32),
    ("auto", 32, False, True, 4),
    ("auto", 64, False, False, 32),
    ("report", 64, False, False, 32),
    ("auto", 1, False, False, 4),
    ("auto", 1, True, False, 32),
])
def test_costmodel_gate_before_layout(monkeypatch, resolve_costmodel_warps, mode, columns, explicit, classify,
                                      expected):
    mod = compiler._parse_ttir_text(f"""
    tt.func public @pointwise(%input: tensor<2x{columns}xf32>) {{
      %value = arith.addf %input, %input : tensor<2x{columns}xf32>
      tt.return
    }}
    """)
    opt = SimpleNamespace(compile_mode="simd_simt", auto_simt_scope_mode=mode, num_warps=32,
                          num_warps_explicit=explicit, enable_ttir_layout_merge=True,
                          costmodel_enable_classification=classify)
    metadata = {"compile_mode": opt.compile_mode, "num_warps": 32, "auto_simt_scope_mode": mode}
    calls = []

    def record(step):

        def run(*args):
            calls.append(step)
            return "backend_default"

        return run

    for step in ("_run_ttir_layout_merge", "_resolve_auto_blockify_v1_policy", "_publish_route_transform_capability",
                 "_build_costmodel_analysis_ttir", "_run_cpp_simd_simt_costmodel"):
        monkeypatch.setattr(compiler, step, record(step))

    assert compiler._select_simd_simt_route(mod, metadata, opt) == "backend_default"
    assert opt.auto_simt_scope_mode == mode
    assert opt.compile_mode == "simd_simt"
    filtered = mode != "off" and expected is None
    assert metadata["compile_mode"] == ("simd_simt_template" if filtered else "simd_simt")
    assert metadata["auto_simt_scope_mode"] == ("off" if expected is None else mode)
    assert metadata["num_warps"] == (32 if expected is None else expected)
    assert calls == ([] if expected is None else [
        "_run_ttir_layout_merge", "_resolve_auto_blockify_v1_policy", "_publish_route_transform_capability",
        "_build_costmodel_analysis_ttir", "_run_cpp_simd_simt_costmodel"
    ])


@pytest.mark.parametrize("compile_mode, mode", [("simd", "auto"), ("simd_simt_template", "auto"), ("simd_simt", "off")])
def test_costmodel_disabled_skips_classification(monkeypatch, compile_mode, mode):

    def unexpected(*args, **kwargs):
        pytest.fail("disabled modes must not run pointer analysis")

    monkeypatch.setattr(compiler.ascend.passes.ttir, "costmodel_warps_if_eligible", unexpected, raising=False)
    opt = SimpleNamespace(auto_simt_scope_mode=mode)
    assert compiler._select_simd_simt_route(None, {"compile_mode": compile_mode}, opt) == "backend_default"


def test_costmodel_indirect_combine_is_not_prod(resolve_costmodel_warps):
    assert resolve_costmodel_warps("""
    tt.func public @fold(%input: tensor<2x64xi32>) {
      %value = "tt.reduce"(%input) ({
      ^bb0(%lhs: i32, %rhs: i32):
        %sum = arith.addi %lhs, %rhs : i32
        %combined = arith.muli %sum, %rhs : i32
        tt.reduce.return %combined : i32
      }) {axis = 0 : i32} : (tensor<2x64xi32>) -> tensor<64xi32>
      tt.return
    }
    """) is None


def test_costmodel_short_mask_only(resolve_costmodel_warps):
    assert resolve_costmodel_warps("""
    tt.func public @mask(%base: !tt.ptr<i32>, %n: i32) {
      %range = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
      %bound = tt.splat %n : i32 -> tensor<32xi32>
      %mask = arith.cmpi slt, %range, %bound : tensor<32xi32>
      %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
      %address = tt.addptr %ptr, %range : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
      %data = tt.load %address, %mask : tensor<32x!tt.ptr<i32>>
      tt.return
    }
    """) is None


def test_costmodel_loaded_uniform_offset_is_structured(resolve_costmodel_warps):
    # A scalar load shifts every lane by the same amount.
    assert resolve_costmodel_warps("""
    tt.func public @uniform(%base: !tt.ptr<i32>) {
      %delta = tt.load %base : !tt.ptr<i32>
      %shift = tt.splat %delta : i32 -> tensor<64xi32>
      %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
      %offset = arith.addi %range, %shift : tensor<64xi32>
      %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
      %address = tt.addptr %ptr, %offset : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
      %data = tt.load %address : tensor<64x!tt.ptr<i32>>
      tt.return
    }
    """) is None


def test_costmodel_mixed_reduce_results(resolve_costmodel_warps):
    assert resolve_costmodel_warps("""
    tt.func public @pair(%input: tensor<2x64xf32>) {
      %value:2 = "tt.reduce"(%input, %input) ({
      ^bb0(%a: f32, %b: f32, %c: f32, %d: f32):
        %sum = arith.addf %a, %c : f32
        %prod = arith.mulf %d, %b : f32
        tt.reduce.return %sum, %prod : f32, f32
      }) {axis = 0 : i32} : (tensor<2x64xf32>, tensor<2x64xf32>) -> (tensor<64xf32>, tensor<64xf32>)
      tt.return
    }
    """) == 4
