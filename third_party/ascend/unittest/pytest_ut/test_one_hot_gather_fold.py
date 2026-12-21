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
"""Regression tests for folding one-hot gather after max_with_index.

The fold is only safe when the argmax cannot select a masked lane and the
comparison index is a one-to-one range. Issue #2585 showed a finite fill (0)
breaks the first precondition; a duplicated index breaks the second.
"""

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _choose(a, ai, b, bi):
    greater = a > b
    return tl.where(greater, a, b), tl.where(greater, ai, bi)


@triton.jit
def masked_one_hot_gather(logits_ptr, mask_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, NEG_INF_FILL: tl.constexpr):
    rows = tl.arange(0, M)
    cols = tl.arange(0, N)
    offsets = rows[:, None] * N + cols[None, :]
    logits = tl.load(logits_ptr + offsets).to(tl.float32)
    mask = tl.load(mask_ptr + offsets)
    indices = tl.broadcast_to(cols[None, :], (M, N))
    if NEG_INF_FILL:
        values = tl.where(mask, logits, float("-inf"))
    else:
        values = tl.where(mask, logits, 0.0)
    _, index = tl.reduce((values, indices), 1, _choose)
    one_hot = (indices == index[:, None]).to(tl.float32)
    result = tl.sum(logits * one_hot, 1)
    tl.store(out_ptr + rows, result)


@triton.jit
def duplicated_index_gather(logits_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
    rows = tl.arange(0, M)
    cols = tl.arange(0, N)
    offsets = rows[:, None] * N + cols[None, :]
    logits = tl.load(logits_ptr + offsets).to(tl.float32)
    indices = tl.broadcast_to((cols % 2)[None, :], (M, N))
    _, index = tl.reduce((logits, indices), 1, _choose)
    one_hot = (indices == index[:, None]).to(tl.float32)
    result = tl.sum(logits * one_hot, 1)
    tl.store(out_ptr + rows, result)


def _ttadapter(kernel, *args, grid):
    return kernel.warmup(*args, grid=grid).asm["ttadapter"]


def test_zero_fill_keeps_one_hot_gather():
    # Issue #2585: column 1 is masked to 0 and wins the argmax, but the gather
    # must read the original logit (-4). Folding would return the masked max 0.
    m, n = 4, 32
    logits_cpu = -(torch.arange(n, dtype=torch.float32) + 3).repeat(m, 1)
    mask_cpu = torch.ones((m, n), dtype=torch.bool)
    mask_cpu[:, 1] = False

    logits = logits_cpu.npu()
    mask = mask_cpu.npu()
    out = torch.empty((m, ), dtype=torch.float32, device='npu')
    masked_one_hot_gather[(1, )](logits, mask, out, m, n, False)
    torch.npu.synchronize()

    torch.testing.assert_close(out.cpu(), torch.full((m, ), -4.0))
    asm = _ttadapter(masked_one_hot_gather, logits, mask, out, m, n, False, grid=(1, ))
    assert "reduce_mode = \"max_with_index\"" in asm
    assert "arith.uitofp" in asm


def test_neg_inf_fill_still_folds():
    # A masked lane holds a large logit; -inf fill keeps argmax away from it, so
    # the fold returns the selected original logit (-3).
    m, n = 4, 32
    logits_cpu = -(torch.arange(n, dtype=torch.float32) + 3).repeat(m, 1)
    logits_cpu[:, 1] = 100.0
    mask_cpu = torch.ones((m, n), dtype=torch.bool)
    mask_cpu[:, 1] = False

    logits = logits_cpu.npu()
    mask = mask_cpu.npu()
    out = torch.empty((m, ), dtype=torch.float32, device='npu')
    masked_one_hot_gather[(1, )](logits, mask, out, m, n, True)
    torch.npu.synchronize()

    torch.testing.assert_close(out.cpu(), torch.full((m, ), -3.0))
    asm = _ttadapter(masked_one_hot_gather, logits, mask, out, m, n, True, grid=(1, ))
    assert "reduce_mode = \"max_with_index\"" in asm
    assert "arith.uitofp" not in asm


@pytest.mark.skipif(triton.runtime.driver.active.get_current_target().arch.startswith(('Ascend950', 'Ascend910_95')),
                    reason="1221 sync leftover: A5 hfusion.reduce_with_index only supports a rank-1 source")
def test_duplicated_index_keeps_one_hot_gather():
    # With a duplicated index the one-hot row has several ones; the gather sums
    # all matching logits instead of returning only the max.
    m, n = 4, 32
    logits_cpu = -(torch.arange(n, dtype=torch.float32) + 3).repeat(m, 1)
    indices_cpu = (torch.arange(n) % 2).repeat(m, 1)
    win = indices_cpu.gather(1, logits_cpu.argmax(dim=1)[:, None])
    expected = (logits_cpu * (indices_cpu == win).float()).sum(dim=1)

    logits = logits_cpu.npu()
    out = torch.empty((m, ), dtype=torch.float32, device='npu')
    duplicated_index_gather[(1, )](logits, out, m, n)
    torch.npu.synchronize()

    torch.testing.assert_close(out.cpu(), expected)
    assert expected[0].item() == -288.0
    asm = _ttadapter(duplicated_index_gather, logits, out, m, n, grid=(1, ))
    assert "arith.uitofp" in asm
