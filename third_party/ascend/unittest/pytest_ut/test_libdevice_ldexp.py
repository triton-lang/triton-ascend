# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import pytest
import torch
import torch_npu  # noqa: F401

import triton
import triton.language as tl
from triton.language.extra.cann import libdevice

_BLOCK = 1024


@triton.jit
def _ldexp_kernel(X, N, Y, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    x = tl.load(X + offsets)
    n = tl.load(N + offsets)
    tl.store(Y + offsets, libdevice.ldexp(x, n))


def _assert_ldexp_exact(x, n):
    x = x.to(torch.float32)
    n = n.to(torch.int32)
    if x.numel() < _BLOCK:
        pad = _BLOCK - x.numel()
        x = torch.cat([x, torch.zeros(pad, dtype=torch.float32)])
        n = torch.cat([n, torch.zeros(pad, dtype=torch.int32)])
    assert x.numel() == _BLOCK and n.numel() == _BLOCK
    device_x = x.npu()
    device_n = n.npu()
    out = torch.empty_like(device_x)
    _ldexp_kernel[(1, )](device_x, device_n, out, _BLOCK, compile_mode="simd")
    torch.npu.synchronize()
    actual = out.cpu()
    # Scale in float64 so that 2**n itself cannot overflow or underflow float32.
    expected = (x.to(torch.float64) * torch.exp2(n.to(torch.float64))).to(torch.float32)
    actual_bits = actual.view(torch.int32)
    expected_bits = expected.view(torch.int32)
    same = (actual_bits == expected_bits) | (actual.isnan() & expected.isnan())
    bad = (~same).nonzero().flatten()
    if bad.numel():
        x_bits = x.view(torch.int32)
        details = []
        for idx in bad[:8].tolist():
            details.append(f"{idx}: x={hex(x_bits[idx].item() & 0xffffffff)} n={int(n[idx])} "
                           f"got={hex(actual_bits[idx].item() & 0xffffffff)} "
                           f"expected={hex(expected_bits[idx].item() & 0xffffffff)}")
        pytest.fail(f"{bad.numel()}/{same.numel()} mismatched: " + "; ".join(details))


def test_libdevice_ldexp_a5():
    target = triton.runtime.driver.active.get_current_target()
    if not str(target.arch).startswith(("Ascend910_95", "Ascend950")):
        pytest.skip("A5-only regression")

    torch.manual_seed(0)
    normal_x = torch.ldexp(torch.randn(1024), torch.randint(-120, 121, (1024, ), dtype=torch.int32))
    normal_n = torch.randint(-300, 301, (1024, ), dtype=torch.int32)
    _assert_ldexp_exact(normal_x, normal_n)

    mant = torch.randint(1, 1 << 23, (512, ), dtype=torch.int32)
    subnormal_x = (mant | (torch.randint(0, 2, (512, ), dtype=torch.int32) << 31)).view(torch.float32)
    subnormal_n = torch.randint(-40, 40, (512, ), dtype=torch.int32)
    _assert_ldexp_exact(subnormal_x, subnormal_n)

    # Overflow, underflow and subnormal rounding boundaries.
    boundary_x = []
    boundary_n = []
    for exp0 in (1, 2, 3, 23, 24, 25, 100, 254):
        for mant0 in (0, 1, 0x400000, 0x7FFFFF, 0x7FFFFE, 0x555555):
            for dn in (0, 1, -1, 20, -20, -100, -126, -127, -128, -149, -150, -254, -255, 255, 256):
                bits = (exp0 << 23) | mant0
                boundary_x.append(torch.tensor(bits, dtype=torch.int32).view(torch.float32).item())
                boundary_n.append(dn)
    _assert_ldexp_exact(torch.tensor(boundary_x, dtype=torch.float32), torch.tensor(boundary_n, dtype=torch.int32))

    special_x = torch.tensor(
        [0.0, -0.0, float("inf"),
         float("-inf"), float("nan"), 1.0, -1.5, 2.0**-149, -(2.0**-149)], dtype=torch.float32)
    special_n = torch.tensor([0, 1, 10, -10, 5, 1000, 1024, 1, -1], dtype=torch.int32)
    _assert_ldexp_exact(special_x, special_n)

    extreme_x = torch.tensor([1.0, -1.0, 1.5, 2.0**-149, 0.5, 3.0], dtype=torch.float32)
    extreme_n = torch.tensor([2**31 - 1, -(2**31), 1024, -1024, 100000, -100000], dtype=torch.int32)
    _assert_ldexp_exact(extreme_x, extreme_n)
