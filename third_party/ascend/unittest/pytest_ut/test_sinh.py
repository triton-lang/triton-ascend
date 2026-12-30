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


@triton.jit
def _sinh_select_kernel(x_ptr, y_ptr, out_ptr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    offsets = i[:, None] * BLOCK + i[None, :]
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    a = tl.where(x >= y, y, x)
    selected = tl.where(a > libdevice.sinh(a), y, x)
    tl.store(out_ptr + offsets, libdevice.exp10(selected))


@pytest.mark.skipif(arch_generation() != AscendArchGen.GEN5, reason="Requires the A5 libdevice bitcode")
@pytest.mark.parametrize("mode", ["default", "simd", "simt_only"])
def test_libdevice_sinh_issue_3859(mode):
    # An error near zero can flip the predicate and change the input to exp10.
    generator = torch.Generator().manual_seed(0)
    n = 64
    x = torch.rand((n, n), generator=generator, dtype=torch.float32) * 0.25 - 0.125
    y = torch.rand((n, n), generator=generator, dtype=torch.float32) * 0.25 - 0.125
    out = torch.empty_like(x, device="npu")
    opts = {} if mode == "default" else {"compile_mode": mode}
    _sinh_select_kernel[(1, )](x.npu(), y.npu(), out, BLOCK=n, **opts)
    a = torch.where(x >= y, y, x)
    selected = torch.where(a > torch.sinh(a), y, x)
    expected = torch.pow(torch.tensor(10.0, dtype=torch.float32), selected)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0.01)
