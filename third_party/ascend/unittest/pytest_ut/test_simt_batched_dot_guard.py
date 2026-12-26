# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import pytest
import torch
import torch_npu  # noqa: F401

import triton
import triton.language as tl


@triton.jit
def _rank3_dot(X, Y, Z, B: tl.constexpr):
    b = tl.arange(0, B)[:, None, None]
    m = tl.arange(0, 16)[None, :, None]
    k = tl.arange(0, 16)[None, None, :]
    n = tl.arange(0, 16)[None, None, :]
    lhs = tl.load(X + b * 256 + m * 16 + k)
    rhs = tl.load(Y + b * 256 + tl.arange(0, 16)[None, :, None] * 16 + n)
    tl.store(Z + b * 256 + m * 16 + n, tl.dot(lhs, rhs))


@triton.jit
def _rank2_dot(X, Y, Z):
    m = tl.arange(0, 16)[:, None]
    k = tl.arange(0, 16)[None, :]
    lhs = tl.load(X + m * 16 + k)
    rhs = tl.load(Y + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
    tl.store(Z + m * 16 + tl.arange(0, 16)[None, :], tl.dot(lhs, rhs))


def test_simt_rejects_rank3_dot_before_vendor_compile():
    target = triton.runtime.driver.active.get_current_target()
    if not str(target.arch).startswith(("Ascend910_95", "Ascend950")):
        pytest.skip("A5-only regression")
    lhs = torch.randn((2, 16, 16), device="npu", dtype=torch.float16)
    rhs = torch.randn_like(lhs)
    output = torch.empty_like(lhs)
    with pytest.raises(Exception, match='simt_only.*rank >= 3 tl.dot'):
        _rank3_dot[(1, )](lhs, rhs, output, B=2, compile_mode="simt_only")


def test_simt_rank2_dot_remains_supported():
    target = triton.runtime.driver.active.get_current_target()
    if not str(target.arch).startswith(("Ascend910_95", "Ascend950")):
        pytest.skip("A5-only regression")
    lhs = torch.randn((16, 16), device="npu", dtype=torch.float16)
    rhs = torch.randn_like(lhs)
    output = torch.empty_like(lhs)
    _rank2_dot[(1, )](lhs, rhs, output, compile_mode="simt_only")
    torch.testing.assert_close(output.cpu(), (lhs.float() @ rhs.float()).half().cpu(), rtol=1e-3, atol=1e-3)
