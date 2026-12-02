# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import math

import pytest

import triton
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice
from triton.backends.ascend.utils import AscendArchGen, arch_generation
import test_common

import torch
import torch_npu


@triton.jit
def triton_sinh(in_ptr0, out_ptr0, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    offset = tl.program_id(0) * XBLOCK
    base1 = tl.arange(0, XBLOCK_SUB)
    loops1: tl.constexpr = XBLOCK // XBLOCK_SUB
    for loop1 in range(loops1):
        x0 = offset + (loop1 * XBLOCK_SUB) + base1
        tmp0 = tl.load(in_ptr0 + (x0), None)
        tmp1 = libdevice.sinh(tmp0)
        tl.store(out_ptr0 + (x0), tmp1, None)


@pytest.mark.parametrize('param_list', ['float32', 'float16', 'bfloat16'])
def test_sinh_special(param_list):
    dtype = param_list
    x_near_zero = torch.linspace(-1.0, 1.0, 256, dtype=eval("torch." + dtype)).npu()
    x_medium_neg = torch.linspace(-10.0, -1.0, 128, dtype=eval("torch." + dtype)).npu()
    x_medium_pos = torch.linspace(1.0, 10.0, 128, dtype=eval("torch." + dtype)).npu()

    x_large_neg = torch.linspace(-1e4, -10.0, 64, dtype=eval("torch." + dtype)).npu()
    x_large_pos = torch.linspace(10.0, 1e4, 64, dtype=eval("torch." + dtype)).npu()

    x0 = torch.cat([x_near_zero, x_medium_neg, x_medium_pos, x_large_neg, x_large_pos], dim=0)

    y_ref = torch.sinh(x0)
    y_cal = torch.zeros_like(y_ref)
    triton_sinh[1, 1, 1](x0, y_cal, x0.shape[0], x0.shape[0])
    test_common.validate_cmp(dtype, y_cal, y_ref)


@pytest.mark.skipif(
    arch_generation(triton.runtime.driver.active.get_current_target().arch) != AscendArchGen.GEN5,
    reason="A5 FP32 libdevice regression",
)
def test_sinh_issue_3294():
    # The last two magnitudes straddle the FP32 overflow threshold.
    inputs = (
        -88.0,
        88.0,
        -89.0,
        89.0,
        -89.415985107421875,
        89.415985107421875,
        -89.41599273681640625,
        89.41599273681640625,
    )
    x_cpu = torch.tensor(inputs, dtype=torch.float32)
    expected = torch.tensor([math.sinh(v) for v in x_cpu.tolist()], dtype=torch.float64).float()
    x = x_cpu.npu()
    y = torch.empty_like(x)
    triton_sinh[(1, )](x, y, x.numel(), x.numel())

    actual = y.cpu()
    torch.testing.assert_close(actual.double(), expected.double(), rtol=1e-5, atol=0)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_sinh_small_and_near_overflow_boundaries(dtype):
    torch_dtype = getattr(torch, dtype)
    if dtype == 'float16':
        vals = [
            -11.75, -11.5, -11.2, -1e-4, -0.0, 0.0, 1e-4, 2e-4, 11.2, 11.5, 11.75, 20.0,
            float('-inf'),
            float('inf'),
            float('nan'), 1.0
        ]
    else:
        vals = [
            -89.0, -25.0, -1e-3, -1e-10, -0.0, 0.0, 1e-10, 1e-3, 1.0, 25.0, 89.0, 100.0,
            float('-inf'),
            float('inf'),
            float('nan'), 5.0
        ]
    x_cpu = torch.tensor(vals, dtype=torch_dtype)
    expected = torch.sinh(x_cpu.double()).to(torch_dtype)
    y = torch.empty_like(expected).npu()
    triton_sinh[(1, )](x_cpu.npu(), y, x_cpu.numel(), x_cpu.numel())

    actual = y.cpu()
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    non_nan = ~torch.isnan(expected)
    rtol = 1e-5 if dtype == 'float32' else 2e-2
    torch.testing.assert_close(actual[non_nan].float(), expected[non_nan].float(), rtol=rtol, atol=0)
    assert torch.equal(torch.signbit(actual[non_nan]), torch.signbit(expected[non_nan]))
