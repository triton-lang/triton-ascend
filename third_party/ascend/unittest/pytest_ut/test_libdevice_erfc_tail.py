# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import pytest
import torch
import torch_npu  # noqa: F401

import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


@triton.jit
def _erfc_kernel(X, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0.0)
    tl.store(Z + offsets, libdevice.erfc(x), offsets < N)


def test_libdevice_erfc_tail_a5():
    target = triton.runtime.driver.active.get_current_target()
    if not str(target.arch).startswith(("Ascend910_95", "Ascend950")):
        pytest.skip("A5-only regression")

    values = [
        float("-inf"), -5.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 3.95, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0,
        float("inf")
    ]
    x = torch.tensor(values, dtype=torch.float32)
    out = torch.empty_like(x, device="npu")
    _erfc_kernel[(1, )](x.npu(), out, x.numel(), 32, compile_mode="simd")
    expected = torch.special.erfc(x.double()).float()
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=0.0)

    nan_in = torch.tensor([float("nan")], dtype=torch.float32, device="npu")
    nan_out = torch.empty_like(nan_in)
    _erfc_kernel[(1, )](nan_in, nan_out, 1, 16, compile_mode="simd")
    assert torch.isnan(nan_out.cpu()).all()
