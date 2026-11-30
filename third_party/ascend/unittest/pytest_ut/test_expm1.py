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


def torch_expm1(x0):
    return torch.expm1(x0)


@triton.jit
def triton_expm1(in_ptr0, out_ptr0, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    offset = tl.program_id(0) * XBLOCK
    base1 = tl.arange(0, XBLOCK_SUB)
    loops1: tl.constexpr = XBLOCK // XBLOCK_SUB
    for loop1 in range(loops1):
        x0 = offset + (loop1 * XBLOCK_SUB) + base1
        tmp0 = tl.load(in_ptr0 + (x0), None)
        tmp1 = libdevice.expm1(tmp0)
        tl.store(out_ptr0 + (x0), tmp1, None)


@pytest.mark.skip(reason="expm1 failed sometimes, wait for fix")
@pytest.mark.parametrize('param_list', [
    ['float32', (2, 4096, 8), 2, 32768, 1024],
])
def test_expm1(param_list):
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x0_ref = test_common.generate_tensor(shape, dtype)
    # error gains when input is large; expm1 used to handle small input when exp(x) close to 1
    x0_ref[x0_ref > 1] = 1
    y_ref = torch_expm1(x0_ref)

    x0 = x0_ref.npu()
    y_cal = torch.zeros(shape, dtype=eval('torch.' + dtype)).npu()
    triton_expm1[ncore, 1, 1](x0, y_cal, xblock, xblock_sub)
    test_common.validate_cmp(dtype, y_cal, y_ref)


@pytest.mark.skipif(
    arch_generation(triton.runtime.driver.active.get_current_target().arch) != AscendArchGen.GEN5,
    reason="A5 FP32 libdevice regression",
)
def test_expm1_issue_3316():
    inputs = (1e-8, -1e-8, 1e-6, -1e-6)
    x_cpu = torch.tensor(inputs, dtype=torch.float32)
    expected = torch.tensor([math.expm1(v) for v in x_cpu.tolist()], dtype=torch.float64).float()
    x = x_cpu.npu()
    y = torch.empty_like(x)
    triton_expm1[(1, )](x, y, x.numel(), x.numel())

    # A default absolute tolerance would hide small outputs flushed to zero.
    actual = y.cpu()
    torch.testing.assert_close(actual.double(), expected.double(), rtol=1e-5, atol=0)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))
