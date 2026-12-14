# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import pytest
import torch
import torch_npu  # noqa: F401

import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


@triton.jit
def _large_trig(X, S, C, T, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0.0)
    tl.store(S + offsets, libdevice.sin(x), offsets < N)
    tl.store(C + offsets, libdevice.cos(x), offsets < N)
    tl.store(T + offsets, libdevice.tan(x), offsets < N)


def test_libdevice_large_trig_a5():
    target = triton.runtime.driver.active.get_current_target()
    if not str(target.arch).startswith(("Ascend910_95", "Ascend950")):
        pytest.skip("A5-only regression")

    x = torch.tensor([0.0, 1.0, 1e6, -1e6, 1e8, -1e8, 1e10, -1e10, 1e12, -1e12], dtype=torch.float32)
    device_x = x.npu()
    sin_out, cos_out, tan_out = (torch.empty_like(device_x) for _ in range(3))
    _large_trig[(1, )](device_x, sin_out, cos_out, tan_out, x.numel(), 16, compile_mode="simd")
    for actual, expected in ((sin_out, torch.sin(x)), (cos_out, torch.cos(x)), (tan_out, torch.tan(x))):
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-4, atol=2e-5)
