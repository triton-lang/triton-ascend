# Copyright (c) 2026 AAAAAZBX. All rights reserved.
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
import torch
import torch_npu

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def conv2d_same_kernel(X, W, Y, KH: tl.constexpr, KW: tl.constexpr):
    c = tl.arange(0, 4)
    h = tl.arange(0, 8)
    w = tl.arange(0, 8)
    x = tl.load(X + c[:, None, None] * 64 + h[None, :, None] * 8 + w[None, None, :])

    co = tl.arange(0, 8)
    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)
    offset = (co[:, None, None, None] * 4 + c[None, :, None, None]) * KH * KW
    weight = tl.load(W + offset + kh[None, None, :, None] * KW + kw[None, None, None, :])

    y = al.conv2d(x, weight, stride=(1, 1), padding="same")
    tl.store(Y + co[:, None, None] * 64 + h[None, :, None] * 8 + w[None, None, :], y)


@pytest.mark.parametrize("kh, kw", [(3, 3), (2, 3), (3, 2)])
def test_conv2d_same_padding(kh, kw):
    generator = torch.Generator().manual_seed(3906)
    x = torch.randn((4, 8, 8), generator=generator)
    weight = torch.randn((8, 4, kh, kw), generator=generator)
    expected = torch.nn.functional.conv2d(x, weight, padding="same")
    actual = torch.empty_like(expected, device="npu")
    conv2d_same_kernel[(1, )](x.npu(), weight.npu(), actual, kh, kw)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)
