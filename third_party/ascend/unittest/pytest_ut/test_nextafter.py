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

import pytest

import triton
import triton.language as tl
from triton.backends.ascend.utils import AscendArchGen, arch_generation
import triton.language.extra.cann.libdevice as libdevice
import test_common

import torch
import torch_npu
import numpy as np


def torch_nextafter(x0, x1):
    return torch.nextafter(x0, x1)


@triton.jit
def triton_nextafter(in_ptr0, in_ptr1, out_ptr0, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    offset = tl.program_id(0) * XBLOCK
    base1 = tl.arange(0, XBLOCK_SUB)
    loops1: tl.constexpr = XBLOCK // XBLOCK_SUB
    for loop1 in range(loops1):
        x0 = offset + (loop1 * XBLOCK_SUB) + base1
        tmp0 = tl.load(in_ptr0 + (x0), None)
        tmp1 = tl.load(in_ptr1 + (x0), None)
        tmp2 = libdevice.nextafter(tmp0, tmp1)
        tl.store(out_ptr0 + (x0), tmp2, None)


@pytest.mark.parametrize('param_list', [
    ['float32', (2, 4096, 8), 2, 32768, 1024],
    ['float16', (2, 4096, 8), 2, 32768, 1024],
])
def test_nextafter(param_list):
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x0_ref = test_common.generate_tensor(shape, dtype)
    x1_ref = test_common.generate_tensor(shape, dtype)
    x0 = x0_ref.npu()
    x1 = x1_ref.npu()
    y_ref = torch_nextafter(x0_ref, x1_ref)
    y_cal = torch.zeros(shape, dtype=eval('torch.' + dtype)).npu()
    triton_nextafter[ncore, 1, 1](x0, x1, y_cal, xblock, xblock_sub)
    test_common.validate_cmp(dtype, y_cal, y_ref)


@pytest.mark.skipif(arch_generation() != AscendArchGen.GEN5, reason="Requires the A5 libdevice bitcode")
@pytest.mark.parametrize("mode", ["default", "simt_only"])
def test_libdevice_nextafter_neighbor(mode):
    # Issue #3953: moving toward zero across a power of two changes the ULP size.
    x = torch.tensor([-2, -1, 1, 2, 1e-40, float("inf"), 1, 1], dtype=torch.float32)
    y = torch.tensor([-1, 0, 0, 0.5, 0, 0, 1, 2], dtype=torch.float32)
    out = torch.empty_like(x, device="npu")
    opts = {} if mode == "default" else {"compile_mode": mode}
    triton_nextafter[(1, )](x.npu(), y.npu(), out, x.numel(), x.numel(), **opts)
    expected = torch.nextafter(x, y)
    torch.testing.assert_close(out.cpu().view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
