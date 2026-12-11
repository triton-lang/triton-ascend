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

import triton
import triton.language as tl
import torch
import torch_npu
import pytest
import test_common
import triton.language.extra.cann.libdevice as libdevice
from triton.backends.ascend.utils import AscendArchGen, arch_generation


@triton.jit
def triton_lgamma(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    for xoffset_sub in range(0, XBLOCK, XBLOCK_SUB):
        xindex = xoffset + xoffset_sub + tl.arange(0, XBLOCK_SUB)[:]
        xmask = xindex < xnumel
        x0 = tl.load(in_ptr0 + xindex, xmask)
        y = libdevice.lgamma(x0)
        tl.store(out_ptr0 + xindex, y, xmask)


@pytest.mark.parametrize('param_list', [
    ['float32', (2, 4096, 8), 2, 32768, 1024],
])
def test_lgamma_case(param_list):
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x = test_common.generate_tensor(shape, dtype).npu()

    # Avoid numerical instability near negative integer
    nearest_int = torch.round(x)
    neg_mask = nearest_int <= -1
    threshold = torch.zeros_like(x)
    if neg_mask.any():
        neg_ints = nearest_int[neg_mask]
        threshold[neg_mask] = 5.75e-5 * (2.42**(-1 - neg_ints))
    mask = (torch.abs(x - nearest_int) < threshold) & (nearest_int <= -1)
    if mask.any():
        x = torch.where(mask, nearest_int, x)

    y_ref = torch.lgamma(x).npu()
    y_cal = torch.zeros(shape, dtype=eval('torch.' + dtype)).npu()
    triton_lgamma[ncore, 1, 1](x, y_cal, x.numel(), xblock, xblock_sub)
    test_common.validate_cmp(dtype, y_cal, y_ref)


@pytest.mark.parametrize('param_list', [
    ['float32', (2, 4096, 8), 2, 32768, 1024],
])
def test_all_blocks_parallel(param_list):
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x = test_common.generate_tensor(shape, dtype).npu()

    # Avoid numerical instability near negative integer
    nearest_int = torch.round(x)
    neg_mask = nearest_int <= -1
    threshold = torch.zeros_like(x)
    if neg_mask.any():
        neg_ints = nearest_int[neg_mask]
        threshold[neg_mask] = 5.75e-5 * (2.42**(-1 - neg_ints))
    mask = (torch.abs(x - nearest_int) < threshold) & (nearest_int <= -1)
    if mask.any():
        x = torch.where(mask, nearest_int, x)

    y_ref = torch.lgamma(x).npu()
    y_cal = torch.zeros(shape, dtype=eval('torch.' + dtype)).npu()
    triton_lgamma[ncore, 1, 1](x, y_cal, x.numel(), xblock, xblock_sub)
    test_common.validate_cmp(dtype, y_cal, y_ref)


@pytest.mark.parametrize('param_list', [
    ['float32', (2, 2048, 8), 2, 32768, 512],
])
def test_auto_blockify(param_list):
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x = test_common.generate_tensor(shape, dtype).npu()

    # Avoid numerical instability near negative integer
    nearest_int = torch.round(x)
    neg_mask = nearest_int <= -1
    threshold = torch.zeros_like(x)
    if neg_mask.any():
        neg_ints = nearest_int[neg_mask]
        threshold[neg_mask] = 5.75e-5 * (2.42**(-1 - neg_ints))
    mask = (torch.abs(x - nearest_int) < threshold) & (nearest_int <= -1)
    if mask.any():
        x = torch.where(mask, nearest_int, x)

    y_ref = torch.lgamma(x).npu()
    y_cal = torch.zeros(shape, dtype=eval('torch.' + dtype)).npu()
    triton_lgamma[ncore, 1, 1](x, y_cal, x.numel(), xblock, xblock_sub, auto_blockify_size=ncore)
    test_common.validate_cmp(dtype, y_cal, y_ref)


@pytest.mark.skipif(
    arch_generation(triton.runtime.driver.active.get_current_target().arch) != AscendArchGen.GEN5,
    reason="A5 FP32 libdevice regression",
)
def test_lgamma_issue_3319():
    inputs = (30.0, 100.0)
    x_cpu = torch.tensor(inputs, dtype=torch.float32)
    expected = torch.tensor([math.lgamma(v) for v in x_cpu.tolist()], dtype=torch.float64).float()
    x = x_cpu.npu()
    y = torch.empty_like(x)
    triton_lgamma[(1, )](x, y, x.numel(), x.numel(), x.numel())

    actual = y.cpu()
    torch.testing.assert_close(actual.double(), expected.double(), rtol=1e-5, atol=0)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))
