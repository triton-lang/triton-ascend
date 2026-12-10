"""Ascend950 byte-label histograms with 32-bit lane masks."""

import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def histogram_kernel(Labels, Active, Out):
    with tla.scope.vector():
        labels = tla.alloc((64, ), tl.int32)
        active = tla.alloc((64, ), tl.int32)
        out = tla.alloc((2, 128), tl.int16)
        tla.load_gm_to_ub(tla.view(Labels, (64, )), labels)
        tla.load_gm_to_ub(tla.view(Active, (64, )), active)
        with tla.scope.simd():
            keys = tla.simd.vbitcast(tla.simd.vlds(labels[0]), "uint32")
            mask = tla.simd.vcmps(tla.simd.vlds(active[0]), 0, op=tla.simd.CMP.NE)
            counts = tla.simd.vhistogram_u8(keys, mask)
            prefix = tla.simd.vhistogram_u8(keys, mask, cumulative=True)
            tla.simd.vsts(out[0, 0], tla.simd.vbitcast(counts, "int16"), dist="NORM_B16")
            tla.simd.vsts(out[1, 0], tla.simd.vbitcast(prefix, "int16"), dist="NORM_B16")
        tla.store_ub_to_gm(tla.reshape(out, (256, )), tla.view(Out, (256, )))


def test_ir():
    module, ctx = compile_offline(histogram_kernel, {"Labels": "*i32", "Active": "*i32", "Out": "*i16"}, {})
    lowered = str(lower_offline(module, ctx))
    assert lowered.count("ave.hir.histogram_u8") == 2
    assert 'parallel_mode = "simd"' in lowered


@pytest.mark.parametrize("pattern", ["all", "empty", "alternating"])
def test_run(pattern):
    from triton.runtime import driver

    if not driver.active.get_current_target().arch.startswith("Ascend950"):
        pytest.skip("vhistogram_u8 requires Ascend950")
    lanes = torch.arange(64, dtype=torch.int32)
    labels = ((lanes * 37) % 16) * 8 + 7
    labels[0] = 0
    active = {"all": lanes >= 0, "empty": lanes < 0, "alternating": lanes % 2 == 0}[pattern]
    expected = torch.bincount(labels[active].long(), minlength=128)
    out = torch.empty((2, 128), dtype=torch.int16, device="npu")
    histogram_kernel[(1, )](labels.npu(), active.int().npu(), out)
    torch.testing.assert_close(out.cpu().long(), torch.stack((expected, expected.cumsum(0))))
