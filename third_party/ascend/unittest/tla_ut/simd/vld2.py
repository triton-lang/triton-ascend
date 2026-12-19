"""Native two-register loads with dynamic base and additional offsets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import (
    compile_offline,
    lower_offline,
    get_stages,
    check_kernel_binary,
)


@tla.jit
def deinterleave(X, OUT, base, extra, BITS: tl.constexpr, DTYPE: tl.constexpr):
    LANES: tl.constexpr = 2048 // BITS
    with tla.scope.vector():
        src = tla.alloc((4 * LANES, ), DTYPE)
        dst = tla.alloc((2 * LANES, ), DTYPE)
        tla.load_gm_to_ub(tla.view(X, (4 * LANES, )), src)
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.V, 0)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.V, 0)
        with tla.scope.simd():
            if BITS == 32:
                a, b = tla.simd.vld2(src[base], dist="DINTLV_B32", off=extra)
            else:
                a, b = tla.simd.vld2(src[base], dist="DINTLV_B16", off=extra)
            tla.simd.vsts(dst[0], a)
            tla.simd.vsts(dst[LANES], b)
        tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 0)
        tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 0)
        tla.store_ub_to_gm(dst, tla.view(OUT, (2 * LANES, )))


@pytest.mark.parametrize(
    "bits,dtype",
    [(16, tl.float16), (16, tl.bfloat16), (32, tl.float32), (32, tl.int32)],
)
def test_ir(bits, dtype):
    tag = {
        tl.float16: "fp16",
        tl.bfloat16: "bf16",
        tl.float32: "fp32",
        tl.int32: "i32",
    }[dtype]
    module, ctx = compile_offline(
        deinterleave,
        {"X": "*" + tag, "OUT": "*" + tag, "base": "i32", "extra": "i32"},
        {"BITS": bits, "DTYPE": dtype},
    )
    text = str(lower_offline(module, ctx))
    assert text.count(f"ave.hir.vload <DINTLV_B{bits}>") == 1
    assert "ave.hir.vdintlv" not in text
    assert "ave.unaligned_ub_access" in text
    assert "arith.addi" in text


@pytest.mark.parametrize("bits,name", [(16, "float16"), (16, "bfloat16"), (32, "float32"), (32, "int32")])
def test_run(bits, name):
    if not get_stages()[2]:
        pytest.skip("NPU execution not requested")
    import torch
    import torch_npu

    lanes = 2048 // bits
    dtype = getattr(tl, name)
    x = torch.arange(4 * lanes, dtype=getattr(torch, name), device="npu")
    out = torch.empty((2 * lanes, ), dtype=x.dtype, device="npu")
    kernel = deinterleave[(1, )](x, out, lanes // 2, lanes // 2, bits, dtype, enable_auto_bind_sub_block=False)
    check_kernel_binary(kernel)
    torch.npu.synchronize()
    expected = torch.cat((x[lanes:3 * lanes:2], x[lanes + 1:3 * lanes:2]))
    assert torch.equal(out, expected)
