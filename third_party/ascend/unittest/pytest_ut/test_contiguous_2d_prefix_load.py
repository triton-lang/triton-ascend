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
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def bitpack_2d_prefix_kernel(src_ptr, dst_ptr, n_bools: tl.int64, n_bytes: tl.int64, BLOCK: tl.constexpr,
                             BITS: tl.constexpr):
    byte_off = tl.arange(0, BLOCK).to(tl.int64)
    bit = tl.arange(0, BITS)
    byte_mask = byte_off < n_bytes
    src_off = byte_off[:, None] * BITS + bit[None, :]
    src_mask = byte_mask[:, None] & (src_off < n_bools)
    vals = tl.load(src_ptr + src_off, mask=src_mask, other=0).to(tl.int32)
    packed = tl.sum(vals << bit[None, :], axis=1)
    tl.store(dst_ptr + byte_off, packed.to(tl.uint8), mask=byte_mask)


@pytest.mark.parametrize("n_bytes,tail", [(4, 0), (4, 1), (4, 7), (16, 3)])
def test_contiguous_2d_prefix_load_tail(n_bytes, tail):
    block = 16
    n_bools = n_bytes * 8 - tail
    src = (torch.arange(n_bools, device="npu", dtype=torch.int32) % 3) == 0
    dst = torch.full((n_bytes, ), -1, device="npu", dtype=torch.int8)

    bitpack_2d_prefix_kernel[(1, )](src, dst, n_bools, n_bytes, BLOCK=block, BITS=8)

    bits = src.to(torch.uint8).cpu()
    expected = torch.zeros(n_bytes, dtype=torch.uint8)
    for byte in range(n_bytes):
        value = 0
        for bit in range(8):
            index = byte * 8 + bit
            if index < n_bools:
                value |= int(bits[index]) << bit
        expected[byte] = value
    assert torch.equal(dst.cpu().view(torch.uint8), expected)
