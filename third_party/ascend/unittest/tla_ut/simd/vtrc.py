"""Same-width nearest-even rounding for FP32 quotients in a vector GCD loop."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, get_stages, lower_offline

SIGNATURE = {"X": "*fp32", "Y": "*fp32"}


@tla.jit
def round_quotients(X, Y):
    x = tla.alloc((64, ), tl.float32)
    y = tla.alloc((3, 64), tl.float32)
    tla.load_gm_to_ub(tla.view(X, (64, )), x)
    with tla.scope.simd():
        q = tla.simd.vlds(x[0])
        prefix = tla.simd.pset(32, tla.simd.PAT.VL32)
        tla.simd.vsts(y[0, 0], tla.simd.vtrc(q))
        tla.simd.vsts(y[1, 0], tla.simd.vtrc(q, mask=prefix))
        tla.simd.vsts(y[2, 0], tla.simd.vtrc(q, mask=prefix, mode=tla.simd.MODE.MERGING))
    tla.store_ub_to_gm(y, tla.view(Y, (3, 64)))


def test_ir():
    mod, ctx = compile_offline(round_quotients, SIGNATURE, {})
    text = str(lower_offline(mod, ctx))
    ops = [line for line in text.splitlines() if "ave.hir.vtrc " in line]
    assert len(ops) >= 2 and all("rint" in line and "vector<64xf32>" in line for line in ops)
    assert "ave.hir.vfptosi" not in text and "ave.hir.vsitofp" not in text


def test_compile():
    compile_native_kernel(round_quotients, SIGNATURE, {})


def test_run():
    x = torch.tensor([-3.5, -2.5, -1.5, -0.5, 0., 0.5, 1.5, 2.5, 3.5, 0.49, 0.51, -0.6, 2.**40, -2.**40, 1., -1.] * 4)
    y = torch.empty((3, 64), dtype=x.dtype, device="npu")
    round_quotients[(1, )](x.npu(), y)
    expected = x.round().repeat(3, 1)
    expected[1:, 32:] = 0
    torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)


if __name__ == "__main__":
    do_ir, do_compile, do_run = get_stages()
    if do_ir:
        test_ir()
    if do_compile:
        test_compile()
    if do_run:
        test_run()
