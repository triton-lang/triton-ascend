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
    resolve = getattr(compiler.ascend.passes.ttir, "resolve_costmodel_num_warps", None)
    if resolve is None:
        pytest.skip("native CostModel is disabled")

    def resolve_ttir(ttir, num_warps=32, explicit=False):
        return resolve(compiler._parse_ttir_text(ttir), num_warps, explicit)

    return resolve_ttir


@pytest.mark.parametrize("columns, num_warps, explicit, expected", [
    (63, 32, False, 4),
    (64, 32, False, 32),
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


@pytest.mark.parametrize("columns, expected", [(32, 4), (64, 32)])
def test_costmodel_warps_underfill_requires_all_tensor_operands(resolve_costmodel_warps, columns, expected):
    lhs = "tensor<16x32xf16>"
    rhs = f"tensor<32x{columns}xf16>"
    accumulator = f"tensor<16x{columns}xf32>"
    ttir = f"""
    tt.func public @matmul(%lhs: {lhs}, %rhs: {rhs}, %acc: {accumulator}) {{
      %value = tt.dot %lhs, %rhs, %acc : {lhs} * {rhs} -> {accumulator}
      tt.return
    }}
    """
    assert resolve_costmodel_warps(ttir) == expected


@pytest.mark.parametrize("op, columns, combine, expected", [
    ("reduce", 32, "addi", 4),
    ("reduce", 64, "addi", 32),
    ("reduce", 64, "andi", 4),
    ("reduce", 64, "ori", 4),
    ("scan", 64, "muli", 4),
    ("scan", 64, "addi", 32),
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


def test_costmodel_warps_reduce_accepts_one_short_operand(resolve_costmodel_warps):
    assert resolve_costmodel_warps("""
    tt.func public @fold(%narrow: tensor<2x64xi16>, %wide: tensor<2x64xi32>) {
      %a, %b = "tt.reduce"(%narrow, %wide) ({
      ^bb0(%a_lhs: i16, %b_lhs: i32, %a_rhs: i16, %b_rhs: i32):
        %a_sum = arith.addi %a_lhs, %a_rhs : i16
        %b_sum = arith.addi %b_lhs, %b_rhs : i32
        tt.reduce.return %a_sum, %b_sum : i16, i32
      }) {axis = 0 : i32} : (tensor<2x64xi16>, tensor<2x64xi32>) -> (tensor<64xi16>, tensor<64xi32>)
      tt.return
    }
    """) == 4


@pytest.mark.parametrize("stride, indirect, expected", [(1, False, 32), (2, False, 4), (1, True, 4)])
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
