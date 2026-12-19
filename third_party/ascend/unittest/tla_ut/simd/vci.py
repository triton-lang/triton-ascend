"""Check constant and runtime lane indices at both VCI register widths."""
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, lower_offline

SIGNATURE = {"O16": "*i16", "O32": "*i32", "base": "i32"}


@tla.jit
def vci_kernel(O16, O32, base):
    out16 = tla.alloc((2, 128), tl.int16, space="ub")
    out32 = tla.alloc((2, 64), tl.int32, space="ub")
    base16 = tla.cast(base, tl.int16)
    with tla.scope.simd():
        tla.simd.vsts(out16[0, 0], tla.simd.vci(0, dtype=tl.int16), dist="NORM_B16")
        tla.simd.vsts(out16[1, 0], tla.simd.vci(base16, dtype=tl.int16), dist="NORM_B16")
        tla.simd.vsts(out32[0, 0], tla.simd.vci(-3, dtype=tl.int32), dist="NORM_B32")
        tla.simd.vsts(out32[1, 0], tla.simd.vci(base), dist="NORM_B32")
    tla.store_ub_to_gm(out16, tla.view(O16, (2, 128)))
    tla.store_ub_to_gm(out32, tla.view(O32, (2, 64)))


def test_ir():
    module, ctx = compile_offline(vci_kernel, SIGNATURE, {})
    text = str(lower_offline(module, ctx))
    ops = [line for line in text.splitlines() if "ave.hir.vci " in line]
    assert sum("<INCREASE> : i16, vector<128xi16>" in line for line in ops) == 2
    assert sum("<INCREASE> : i32, vector<64xi32>" in line for line in ops) == 2


def test_compile():
    compile_native_kernel(vci_kernel, SIGNATURE, {})


def test_run():
    for base in (-32768, -17, 32640, 32767, 2147483647):
        out16 = torch.empty((2, 128), dtype=torch.int16, device="npu")
        out32 = torch.empty((2, 64), dtype=torch.int32, device="npu")
        vci_kernel[(1, )](out16, out32, base)
        lanes = torch.arange(128)
        expected16 = torch.stack((lanes, lanes + base)).to(torch.int16)
        expected32 = torch.stack((lanes[:64] - 3, lanes[:64] + base)).to(torch.int32)
        torch.testing.assert_close(out16.cpu(), expected16, rtol=0, atol=0)
        torch.testing.assert_close(out32.cpu(), expected32, rtol=0, atol=0)
