# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
from triton.backends.ascend.utils import AscendArchGen, arch_generation

pytestmark = pytest.mark.skipif(arch_generation() != AscendArchGen.GEN5, reason="A5 precise FP32 math")


@triton.jit
def _div_rn_kernel(x_ptr, y_ptr, out_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    tl.store(out_ptr + offsets, tl.div_rn(x, y))


@triton.jit
def _sqrt_rn_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets)
    tl.store(out_ptr + offsets, tl.sqrt_rn(x))


def test_div_rn():
    # The last two quotients differ by one ULP with ordinary A5 division.
    x = torch.tensor([1.0, -1.0, 1.0, 2281.86181640625], dtype=torch.float32).repeat(64)
    y = torch.tensor([2.0, 3.0, 0.006994559895247221, 0.02525005303323269], dtype=torch.float32).repeat(64)
    out = torch.empty_like(x, device="npu")
    _div_rn_kernel[(1, )](x.npu(), y.npu(), out, x.numel(), compile_mode="simd_simt_template", num_warps=1)
    torch.testing.assert_close(out.cpu(), (x.double() / y.double()).float(), rtol=0, atol=0)


def test_sqrt_rn():
    # Ordinary A5 sqrt rounds sqrt(3431014) one ULP below the reference.
    x = torch.tensor([1.0, 4.0, 16.0, 3431014.0], dtype=torch.float32).repeat(64)
    out = torch.empty_like(x, device="npu")
    _sqrt_rn_kernel[(1, )](x.npu(), out, x.numel(), compile_mode="simd_simt_template", num_warps=1)
    torch.testing.assert_close(out.cpu(), x.double().sqrt().float(), rtol=0, atol=0)


@triton.jit
def _scalar_rn_kernel(x_ptr, y_ptr, a_ptr, q_ptr, s_ptr):
    i = tl.program_id(0)
    x = tl.load(x_ptr + i)
    y = tl.load(y_ptr + i)
    a = tl.load(a_ptr + i)
    tl.store(q_ptr + i, tl.div_rn(x, y))
    tl.store(s_ptr + i, tl.sqrt_rn(a))


def test_scalar_rn():
    # The smallest normal divided by itself also distinguishes scalar and vector lowering.
    tiny = torch.finfo(torch.float32).tiny
    x = torch.tensor([1.0, 2281.86181640625, -1.0, tiny], dtype=torch.float32)
    y = torch.tensor([0.006994559895247221, 0.02525005303323269, 3.0, tiny], dtype=torch.float32)
    a = torch.tensor([3431014.0, 2.0, 4.0, tiny], dtype=torch.float32)
    q = torch.empty_like(x, device="npu")
    s = torch.empty_like(a, device="npu")
    _scalar_rn_kernel[(x.numel(), )](x.npu(), y.npu(), a.npu(), q, s, compile_mode="simd_simt_template", num_warps=1)
    torch.testing.assert_close(q.cpu(), (x.double() / y.double()).float(), rtol=0, atol=0)
    torch.testing.assert_close(s.cpu(), a.double().sqrt().float(), rtol=0, atol=0)
