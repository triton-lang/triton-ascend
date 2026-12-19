# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import math

import pytest
import torch
import torch_npu  # noqa: F401

import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


@triton.jit
def _fmod_kernel(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets, mask, other=0.0)
    y = tl.load(Y + offsets, mask, other=1.0)
    tl.store(Z + offsets, libdevice.fmod(x, y), mask)


def test_libdevice_fmod_large_and_special_a5():
    target = triton.runtime.driver.active.get_current_target()
    if not str(target.arch).startswith(("Ascend910_95", "Ascend950")):
        pytest.skip("A5-only regression")

    xs = [5.0, -5.0, 1e9, -1e9, 1e20, -1e20, 1e38, 1.0, -1.0, 0.0, -0.0, 1.5]
    ys = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 1.0, float("inf"), float("-inf"), float("inf"), float("inf"), 2.5]
    x = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.float32)
    out = torch.empty_like(x, device="npu")
    _fmod_kernel[(1, )](x.npu(), y.npu(), out, x.numel(), 16, compile_mode="simd")
    actual = out.cpu().tolist()
    expected = torch.fmod(x, y).tolist()
    for a, r in zip(actual, expected):
        assert a == r and math.copysign(1.0, a) == math.copysign(1.0, r)

    nan_x = torch.tensor([float("inf"), 1.0, float("nan")], dtype=torch.float32, device="npu")
    nan_y = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32, device="npu")
    nan_out = torch.empty_like(nan_x)
    _fmod_kernel[(1, )](nan_x, nan_y, nan_out, 3, 16, compile_mode="simd")
    assert torch.isnan(nan_out.cpu()).all()
