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
import triton.language.extra.cann.libdevice as libdevice

import time

import torch
import torch_npu
import test_common


@triton.jit
def triton_rint(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    offset = tl.program_id(0) * XBLOCK
    for loop1 in range(0, XBLOCK, XBLOCK_SUB):
        x0 = offset + loop1 + tl.arange(0, XBLOCK_SUB)
        xmask = x0 < xnumel
        tmp0 = tl.load(in_ptr0 + x0, mask=xmask)
        tmp1 = libdevice.rint(tmp0)
        tl.store(out_ptr0 + x0, tmp1, mask=xmask)


@pytest.mark.parametrize('param_list', [
    ['float32', (2, 4096, 8), 32, 2048, 64],
    ['float16', (2, 4096, 8), 32, 2048, 64],
    ['bfloat16', (2, 4096, 8), 32, 2048, 64],
])
def test_rint(param_list):
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x = test_common.generate_tensor(shape, dtype).npu()
    y_ref = torch.round(x)
    y_cal = test_common.generate_tensor(x.shape, dtype).npu()
    triton_rint[ncore, 1, 1](x, y_cal, x.numel(), xblock, xblock_sub, debug=True)
    test_common.validate_cmp_with_expection(dtype, y_cal, y_ref, True)


@pytest.mark.parametrize('dtype', [
    'float32',
    'float16',
    'bfloat16',
])
def test_rint_half(dtype):
    torch_dtype = getattr(torch, dtype)
    near_half = torch.nextafter(torch.tensor(0.5, dtype=torch_dtype), torch.tensor(0.0, dtype=torch_dtype)).item()
    x0 = torch.tensor(
        [
            -4.5, -2.5, -1.5, -0.5, -near_half, -0.0, 0.0, near_half, 0.5, 1.5, 2.5, 4.5,
            float('-inf'),
            float('inf'),
            float('nan'), 100.0
        ],
        dtype=torch_dtype,
    ).npu()
    y_ref = torch.round(x0.cpu()).npu()
    y_cal = torch.empty_like(y_ref)
    triton_rint[1, 1, 1](x0, y_cal, x0.numel(), 64, 64, debug=True)
    test_common.validate_cmp_with_expection(dtype, y_cal, y_ref, True)
