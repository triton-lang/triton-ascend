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
import triton
import triton.language as tl

import torch
import torch_npu
import pytest
import test_common


def torch_interleave_load(q, k, head_dim_half, bias):
    d_indices = torch.arange(0, head_dim_half)
    k[d_indices * 2 + bias] = q[d_indices * 2 + bias]
    k[d_indices * 2 + 1 + bias] = -q[d_indices * 2 + 1 + bias]
    return k


def torch_interleave_load_with_mask(q, k, head_dim_half, bias, numel):
    d_indices = torch.arange(0, min(head_dim_half, numel))
    k[d_indices * 2 + bias] = q[d_indices * 2 + bias]
    k[d_indices * 2 + 1 + bias] = -q[d_indices * 2 + 1 + bias]
    return k


def torch_interleave_loadstore_with_mask(q, head_dim_half, bias, numel):
    d_indices = torch.arange(0, min(head_dim_half, numel))
    # it's unneccessary since we store it back without edit: q[d_indices * 2 + bias] = q[d_indices * 2 + bias]
    q[d_indices * 2 + 1 + bias] = -q[d_indices * 2 + 1 + bias]
    return q


@triton.jit
def triton_interleave_load(q_ptr, k_ptr, head_dim_half: tl.constexpr, bias: tl.constexpr):
    d_indices = tl.program_id(0) + tl.arange(0, head_dim_half)
    q_base = q_ptr + bias
    q_real = tl.load(q_base + d_indices * 2)
    q_imag = tl.load(q_base + d_indices * 2 + 1)
    new_q_real = q_real
    new_q_imag = -q_imag
    tl.store(k_ptr + d_indices * 2 + bias, new_q_real)
    tl.store(k_ptr + d_indices * 2 + 1 + bias, new_q_imag)


@triton.jit
def triton_deinterleave_static_pair(q_ptr, out_ptr, second_offset: tl.constexpr, head_dim_half: tl.constexpr):
    d_indices = tl.program_id(0) + tl.arange(0, head_dim_half)
    first = tl.load(q_ptr + d_indices * 2 + 64)
    second = tl.load(q_ptr + d_indices * 2 + second_offset)
    tl.store(out_ptr + d_indices, first)
    tl.store(out_ptr + d_indices + head_dim_half, second)


@triton.jit
def triton_interleave_load_runtime_bias(q_ptr, out_ptr, bias, head_dim_half: tl.constexpr):
    d_indices = tl.program_id(0) + tl.arange(0, head_dim_half)
    q_base = q_ptr + bias
    q_real = tl.load(q_base + d_indices * 2)
    q_imag = tl.load(q_base + d_indices * 2 + 1)
    tl.store(out_ptr + d_indices, q_real)
    tl.store(out_ptr + d_indices + head_dim_half, -q_imag)


@triton.jit
def triton_interleave_load_with_mask(q_ptr, k_ptr, head_dim_half: tl.constexpr, bias: tl.constexpr,
                                     numel: tl.constexpr):
    d_indices = tl.program_id(0) + tl.arange(0, head_dim_half)
    mask = d_indices < numel
    q_base = q_ptr + bias
    q_real = tl.load(q_base + d_indices * 2, mask)
    q_imag = tl.load(q_base + d_indices * 2 + 1, mask)
    new_q_real = q_real
    new_q_imag = -q_imag
    tl.store(k_ptr + d_indices * 2 + bias, new_q_real, mask)
    tl.store(k_ptr + d_indices * 2 + 1 + bias, new_q_imag, mask)


# when load and store are on the same pointer, sometimes we can only optimize the store with mask
@triton.jit
def triton_interleave_loadstore_with_mask(q_ptr, head_dim_half: tl.constexpr, bias: tl.constexpr, numel: tl.constexpr):
    d_indices = tl.arange(0, head_dim_half)
    mask = d_indices < numel
    q_base = q_ptr + bias
    q_real = tl.load(q_base + d_indices * 2, mask)
    q_imag = tl.load(q_base + d_indices * 2 + 1, mask)
    new_q_real = q_real
    new_q_imag = -q_imag
    tl.store(q_base + d_indices * 2, new_q_real, mask)
    tl.store(q_base + d_indices * 2 + 1, new_q_imag, mask)


@pytest.mark.parametrize('para_type,data_type,head_dim_half,bias', [
    ['float32', torch.float32, 16, 4],
    ['float32', torch.float32, 16, 64],
    ['float32', torch.float32, 16, 65],
])
def test_interleave(para_type, data_type, head_dim_half, bias):
    length = bias + head_dim_half * 2
    q = torch.randn((length, ), dtype=data_type).npu()
    k = torch.zeros_like(q, dtype=data_type).npu()
    k_ref = torch.zeros_like(q, dtype=data_type).npu()

    triton_interleave_load[(1, )](q, k, head_dim_half, bias)
    k_ref = torch_interleave_load(q, k_ref, head_dim_half, bias)
    assert torch.allclose(k, k_ref)


@pytest.mark.parametrize("second_offset,expect_deinterleave", [(65, True), (66, False)])
def test_static_deinterleave_pair_selection(second_offset, expect_deinterleave):
    head_dim_half = 16
    q_cpu = torch.randn((64 + head_dim_half * 2 + 2, ), dtype=torch.float32)
    expected = torch.cat((q_cpu[64::2][:head_dim_half], q_cpu[second_offset::2][:head_dim_half]))
    q = q_cpu.npu()
    out = torch.empty((head_dim_half * 2, ), dtype=torch.float32).npu()

    kernel = triton_deinterleave_static_pair[(1, )](q, out, second_offset, head_dim_half)

    assert torch.allclose(out.cpu(), expected)
    assert ("tensor.extract_slice" in kernel.asm["ttadapter"]) == expect_deinterleave


def test_interleave_runtime_bias_uses_deinterleave():
    head_dim_half = 16
    bias = 64
    q = torch.randn((bias + head_dim_half * 2, ), dtype=torch.float32).npu()
    out = torch.empty((head_dim_half * 2, ), dtype=torch.float32).npu()

    kernel = triton_interleave_load_runtime_bias[(1, )](q, out, bias, head_dim_half)

    expected = torch.cat((q[bias::2][:head_dim_half], -q[bias + 1::2][:head_dim_half]))
    assert torch.allclose(out, expected)
    assert kernel.asm["ttadapter"].count("tensor.extract_slice") == 2


@pytest.mark.parametrize('para_type,data_type,head_dim_half,bias,numel', [
    ['float32', torch.float32, 16, 0, 8],
    ['float32', torch.float32, 16, 64, 8],
])
def test_interleave_with_mask(para_type, data_type, head_dim_half, bias, numel):
    length = bias + head_dim_half * 2
    q = torch.randn((length, ), dtype=data_type).npu()
    k = torch.zeros_like(q, dtype=data_type).npu()
    k_ref = torch.zeros_like(q, dtype=data_type).npu()

    triton_interleave_load_with_mask[(1, )](q, k, head_dim_half, bias, numel)
    k_ref = torch_interleave_load_with_mask(q, k_ref, head_dim_half, bias, numel)
    assert torch.allclose(k, k_ref)


def torch_discrete_deinterleave_pair(src, idx, half, bias):
    seg = src[idx][:, bias:bias + half * 2]
    return torch.cat((seg[:, 0::2], seg[:, 1::2]), dim=1)


@triton.jit
def triton_discrete_deinterleave_pair(src_ptr, idx_ptr, out_ptr, row: tl.constexpr, half: tl.constexpr,
                                      bias: tl.constexpr, block_n: tl.constexpr):
    n = tl.arange(0, block_n)
    d = tl.arange(0, half)
    rows = tl.load(idx_ptr + n)
    base = src_ptr + rows[:, None] * row + bias + d[None, :] * 2
    even = tl.load(base)
    odd = tl.load(base + 1)
    tl.store(out_ptr + n[:, None] * (2 * half) + d[None, :], even)
    tl.store(out_ptr + n[:, None] * (2 * half) + d[None, :] + half, odd)


# Discrete gather (row addresses come from an index tensor) combined with a stride-2
# interleaved last dim. Without the deinterleave writeback, the gathered rows are read
# back from an unwritten buffer; in the correct form both parity loads share a single
# ExtractedLoadOrStore loop. A 64 B continuous axis (half=16 f32) is now inside the
# <=128 B template-SIMT cutoff and uses the flat indirect path instead; half=64
# (256 B) keeps exercising the unstructure loop.
@pytest.mark.parametrize('data_type,block_n,half,bias', [
    [torch.float32, 32, 16, 0],
    [torch.float32, 32, 16, 64],
    [torch.float32, 32, 64, 0],
])
def test_discrete_deinterleave_load(data_type, block_n, half, bias):
    row = bias + half * 2 + 8
    src_cpu = torch.randn((block_n * 4, row), dtype=data_type)
    idx_cpu = torch.randperm(block_n * 4)[:block_n].to(torch.int32)
    expected = torch_discrete_deinterleave_pair(src_cpu, idx_cpu, half, bias)

    src = src_cpu.npu()
    idx = idx_cpu.npu()
    out = torch.empty((block_n, half * 2), dtype=data_type).npu()

    kernel = triton_discrete_deinterleave_pair[(1, )](src, idx, out, row, half, bias, block_n)

    assert torch.allclose(out.cpu(), expected)
    ttadapter = kernel.asm["ttadapter"]
    if ttadapter.count("call @triton_indirect_load") == 2:
        # Flat indirect path: both parity loads write the deinterleaved halves
        # directly, so no gathered-row loop is needed.
        assert "ExtractedLoadOrStore" not in ttadapter
    else:
        assert ttadapter.count("ExtractedLoadOrStore") == 1


@pytest.mark.parametrize('para_type,data_type,head_dim_half,bias,numel', [
    ['float32', torch.float32, 16, 0, 8],
    ['float32', torch.float32, 16, 64, 8],
])
def test_interleave_loadstore_with_mask(para_type, data_type, head_dim_half, bias, numel):
    length = bias + head_dim_half * 2
    q = torch.randn((length, ), dtype=data_type).npu()
    q_ref = q.clone()

    triton_interleave_loadstore_with_mask[(1, )](q, head_dim_half, bias, numel)
    q_ref = torch_interleave_loadstore_with_mask(q_ref, head_dim_half, bias, numel)
    assert torch.allclose(q, q_ref)
