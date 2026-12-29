"""Check the optional L1 bias operand on the native FP32 MMAD operation."""
import triton.language as tl
import triton.language.extra.tla as tla

from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def _mmad_with_bias():
    with tla.scope.cube():
        a = tla.alloc((8, 2, 16, 8), tl.float32, space="l1")
        b = tla.alloc((16, 4, 16, 8), tl.float32, space="l1")
        acc = tla.alloc((8, 2, 16, 16), tl.float32, space="l0c")
        bias = tla.alloc((128, ), tl.float32, space="l1")
        tla.cube.mmad(a, b, acc, bias=bias, clear_accum=True)


def test_ir_l1_bias():
    module, ctx = compile_offline(_mmad_with_bias, {}, {})
    text = str(lower_offline(module, ctx))
    op, = (line for line in text.splitlines() if "hivm.hir.mmadL1 " in line)
    assert "memref<128xf32" in op.split("outs(")[0]
