"""TLA 3-in-1 test for 128-lane b16 prefix predicates and masked bitwise AND."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import check_kernel_binary, check_lowered_ir, compile_offline, get_stages, lower_offline

COUNTS = (0, 1, 3, 63, 64, 65, 97, 127, 128)


@tla.jit
def tail_mask_b16(X, O, COUNT: tl.constexpr):
    x = tla.alloc((128, ), tl.int16, space="ub")
    o = tla.alloc((2, 128), tl.int16, space="ub")
    tla.load_gm_to_ub(tla.view(X, (128, )), x)
    with tla.scope.simd():
        mask = tla.simd.tail_mask_b16(COUNT)
        bits = tla.simd.vsel(mask, tla.simd.vdup(1, tl.int16), tla.simd.vdup(0, tl.int16))
        values = tla.simd.vand(tla.simd.vlds(x[0]), tla.simd.vdup(0x7fff, tl.int16), mask=mask)
        tla.simd.vsts(o[0, 0], bits, dist="NORM_B16")
        tla.simd.vsts(o[1, 0], values, dist="NORM_B16")
    tla.store_ub_to_gm(o, tla.view(O, (2, 128)))


@pytest.mark.parametrize("count", COUNTS)
def test_ir(count, output_dir=None):
    module, ctx = compile_offline(tail_mask_b16, {"X": "*i16", "O": "*i16"}, {"COUNT": count}, output_dir=output_dir)
    text = str(module)
    assert text.count("ave.hir.vci") == 1
    assert "ave.hir.vcmp <LT>" in text
    assert "<INCREASE> : i16, vector<128xi16>" in text
    assert "-> vector<128xi1>" in text
    lowered = lower_offline(module, ctx, output_dir=output_dir)
    check_lowered_ir(str(lowered), loads=1, stores=1, extra=("ave.hir.vcmp", "ave.hir.vand"))


def _launch(count):
    x = torch.arange(-128, 0, dtype=torch.int16)
    out = torch.empty((2, 128), dtype=torch.int16, device="npu")
    kernel = tail_mask_b16[(1, )](x.to("npu"), out, count)
    torch.npu.synchronize()
    return kernel, out, x


@pytest.mark.parametrize("count", COUNTS)
def test_compile(count):
    kernel, _, _ = _launch(count)
    check_kernel_binary(kernel)


@pytest.mark.parametrize("count", COUNTS)
def test_run(count):
    _, out, x = _launch(count)
    active = torch.arange(128) < count
    expected = torch.stack((active.short(), torch.where(active, x & 0x7fff, 0)))
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    do_ir, do_compile, do_run = get_stages()
    for count in COUNTS:
        if do_ir:
            test_ir(count)
        if do_compile:
            test_compile(count)
        if do_run:
            test_run(count)
    print("ALL PASS: tail_mask_b16")
