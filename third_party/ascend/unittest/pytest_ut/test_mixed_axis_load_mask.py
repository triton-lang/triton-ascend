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
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.ascend.utils import is_compile_on_910_95


@triton.jit
def _dot_dynamic_pitch(a, b, out, origin, pitch, TRANSFORM: tl.constexpr):
    i = tl.arange(0, 32)
    offsets = i[:, None] * pitch + i[None, :]
    lhs = tl.load(a + origin + offsets)
    rhs = tl.load(b + i[:, None] * 32 + i[None, :])
    if TRANSFORM:
        lhs = lhs + tl.full((32, 32), 1.0, tl.float16)
    tl.store(out + i[:, None] * 32 + i[None, :], tl.dot(lhs, rhs))


@pytest.mark.parametrize("pitch", [48, 32, 16, 0, -32])
@pytest.mark.parametrize("transform", [False, True])
def test_dot_dynamic_pitch(pitch, transform):
    # Identity multiplication exposes each individual address read by the
    # matrix load, including overlapping, broadcast and reversed rows.
    origin = 32 + max(0, -31 * pitch)
    source = torch.arange(32 * 50, dtype=torch.float16)
    i = torch.arange(32)
    expected = source[origin + i[:, None] * pitch + i[None, :]]
    out = torch.empty((32, 32), dtype=torch.float32, device="npu")
    if transform:
        expected = expected + 1
    _dot_dynamic_pitch[(1, )](source.npu(), torch.eye(32, dtype=torch.float16).npu(), out, origin, pitch, transform)
    torch.testing.assert_close(out.cpu(), expected.float(), rtol=0, atol=0)


@triton.jit
def _dot_partial_axes(a, b, out, m, n, k, stride):
    i = tl.arange(0, 16)
    lhs = tl.load(a + (i[:, None] % m) * 64 + 16 + i[None, :] * stride, i[None, :] < k, other=0.0)
    rhs = tl.load(b + i[:, None] * n + i[None, :] % n, i[:, None] < k, other=0.0)
    tl.store(out + i[:, None] * 16 + i[None, :], tl.dot(lhs, rhs))


@pytest.mark.parametrize("stride,k", [(1, 11), (2, 16), (-1, 7), (0, 5), (1, 0)])
def test_dot_partial_axes(stride, k):
    # M and N wrap within the tile. The K tail must contribute zero on
    # both inputs regardless of the runtime K stride.
    m, n = 5, 7
    a = (torch.arange(m * 64) % 7 - 3).half().reshape(m, 64)
    b = (torch.arange(16 * n) % 11 - 5).half().reshape(16, n)
    i = torch.arange(16)
    lhs = a[i[:, None] % m, 16 + torch.arange(k)[None, :] * stride]
    rhs = b[:k, i % n]
    out = torch.empty((16, 16), dtype=torch.float32, device="npu")
    _dot_partial_axes[(1, )](a.npu(), b.npu(), out, m, n, k, stride)
    torch.testing.assert_close(out.cpu(), lhs.float() @ rhs.float(), rtol=0, atol=0)


@triton.jit
def _dot_padded_rows(a, b, out, m, rows, cols, stride, other, UNIT: tl.constexpr):
    i = tl.arange(0, 16)
    step = 1 if UNIT else stride
    mask = (i[:, None] < rows) & (i[None, :] < cols)
    lhs = tl.load(a + (i[:, None] % m) * 64 + 16 + i[None, :] * step, mask, other=other)
    rhs = tl.load(b + i[:, None] * 16 + i[None, :])
    tl.store(out + i[:, None] * 16 + i[None, :], tl.dot(lhs, rhs))


@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("rows,cols,other", [(0, 16, 2.0), (16, 0, -3.0), (5, 11, 2.0), (1, 7, -4.0)])
def test_dot_padded_rows(unit, rows, cols, other):
    # Multiplication by identity exposes the untouched rows and the padded
    # suffix of a short transfer, including when no row is transferred.
    a = (torch.arange(5 * 64) % 7 - 3).half().reshape(5, 64)
    expected = torch.full((16, 16), other, dtype=torch.float32)
    expected[:rows, :cols] = a[torch.arange(rows) % 5, 16:16 + cols]
    out = torch.empty_like(expected, device="npu")
    _dot_padded_rows[(1, )](a.npu(), torch.eye(16, dtype=torch.float16).npu(), out, 5, rows, cols, 1, other, unit)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@triton.jit
def _short_row_store(out, origin, pitch, cols):
    row = tl.arange(0, 16)[:, None]
    col = tl.arange(0, 4)[None, :]
    tl.store(out + origin + row * pitch + col, row * 4 + col, col < cols)


@pytest.mark.parametrize("pitch,cols", [(8, 3), (4, 4), (2, 2), (-8, 3), (0, 0)])
def test_short_row_store(pitch, cols):
    # A short pitch can still leave the active part of every row disjoint.
    origin = 16 + max(0, -15 * pitch)
    expected = torch.full((160, ), -1, dtype=torch.int32)
    out = expected.npu()
    row = torch.arange(16)[:, None]
    col = torch.arange(cols)[None, :]
    expected[origin + row * pitch + col] = (row * 4 + col).int()
    _short_row_store[(1, )](out, origin, pitch, cols)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@triton.jit
def _mixed_axis_bounds(input_ptr, output_ptr, rows, lower, upper, TENSOR_OTHER: tl.constexpr):
    x = tl.arange(0, 3)[:, None]
    r = tl.arange(0, 32)[None, :]
    # A nonstructured row and a structured, strided column. Only the masked
    # interval has storage; a nonzero lower bound makes preceding addresses
    # invalid too. Empty intervals must perform no reads.
    ptr = input_ptr + (x % 2) + (r - lower) * 16
    mask = (x < rows) & (r >= lower) & (r < upper)
    other = (x * 100 + r).to(tl.float32) if TENSOR_OTHER else -7.0
    value = tl.load(ptr, mask, other=other)
    tl.store(output_ptr + x * 32 + r, value)


@pytest.mark.parametrize("lower,upper", [(0, 32), (0, 20), (7, 23), (20, 7), (32, 32)])
@pytest.mark.parametrize("rows", [0, 2, 3])
@pytest.mark.parametrize("tensor_other", [False, True])
def test_mixed_axis_bounds(lower, upper, rows, tensor_other):
    source = torch.arange(max(upper - lower, 1) * 16, dtype=torch.float32).reshape(-1, 16)
    x = torch.arange(3)[:, None]
    r = torch.arange(32)[None, :]
    expected = (x * 100 + r).float() if tensor_other else torch.full((3, 32), -7.0)
    for row in range(rows):
        if upper > lower:
            expected[row, lower:upper] = source[:, row % 2]
    output = torch.empty((3, 32), dtype=torch.float32, device="npu")
    _mixed_axis_bounds[(1, )](source.npu(), output, rows, lower, upper, tensor_other, multibuffer=False)
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@triton.jit
def _mixed_axis_variance(input_ptr, output_ptr, xnumel, rnumel, WIDTH: tl.constexpr, XBLOCK: tl.constexpr,
                         RBLOCK: tl.constexpr):
    x = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    xmask = x < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    accum = tl.full((XBLOCK, RBLOCK), 0, tl.float32)
    for start in range(0, rnumel, RBLOCK):
        r = start + rbase
        mask = xmask & (r < rnumel)
        offset = x % WIDTH + WIDTH * r + WIDTH * rnumel * (x // WIDTH)
        value = tl.load(input_ptr + offset, mask, other=0.0)
        accum = tl.where(mask, accum + value, accum)
    mean = tl.sum(accum, 1)[:, None] / rnumel
    variance = tl.full((XBLOCK, RBLOCK), 0, tl.float32)
    for start in range(0, rnumel, RBLOCK):
        r = start + rbase
        mask = xmask & (r < rnumel)
        offset = x % WIDTH + WIDTH * r + WIDTH * rnumel * (x // WIDTH)
        value = tl.load(input_ptr + offset, mask, other=0.0)
        diff = value - mean
        variance = tl.where(mask, variance + diff * diff, variance)
    result = tl.sum(variance, 1) / rnumel
    tl.store(output_ptr + tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK), result,
             tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK) < xnumel)


@pytest.mark.parametrize("rnumel", [16, 32, 48, 64])
def test_mixed_axis_reduction_tail(rnumel):
    # XBLOCK=3 crosses WIDTH=8 boundaries and leaves one row in the final tile.
    torch.manual_seed(0)
    source = torch.randn((2, rnumel, 8), dtype=torch.float32)
    expected = source.var(dim=1, correction=0).flatten()
    output = torch.empty(16, dtype=torch.float32, device="npu")
    _mixed_axis_variance[(triton.cdiv(16, 3), )](source.npu(), output, 16, rnumel, 8, 3, 32, multibuffer=False)
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), expected, rtol=1e-5, atol=1e-5)


@triton.jit
def _small_indirect_store(indices_ptr, output_ptr, count, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = lane < count
    index = tl.load(indices_ptr + lane, active, other=0)
    tl.store(output_ptr + index, lane + 1, active)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int32, torch.uint8])
def test_small_indirect_store_shared_cache_line(dtype):
    # Six programs update adjacent lanes in one cache line. Runtime indices
    # force the exact lane path; the final program has two inactive lanes.
    count = 16
    indices = torch.arange(count, dtype=torch.int32, device="npu")
    expected = torch.full((32, ), 255, dtype=dtype)
    expected[:count] = torch.arange(1, count + 1).to(dtype)
    for _ in range(3):
        output = torch.full((32, ), 255, dtype=dtype, device="npu")
        _small_indirect_store[(triton.cdiv(count, 3), )](indices, output, count, BLOCK=3)
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@triton.jit
def _two_structured_axes(input_ptr, output_ptr, slo, shi, rlo, rhi, rstride):
    x = tl.arange(0, 3)[:, None, None]
    s = tl.arange(0, 4)[None, :, None]
    r = tl.arange(0, 32)[None, None, :]
    ptr = input_ptr + x % 2 + (s - slo) * rstride * 16 + (r - rlo) * 16
    mask = (s >= slo) & (s < shi) & (r >= rlo) & (r < rhi)
    value = tl.load(ptr, mask, other=-7.0)
    tl.store(output_ptr + x * 128 + s * 32 + r, value)


@pytest.mark.parametrize("slo,shi,rlo,rhi", [(0, 3, 0, 20), (1, 3, 7, 23), (3, 1, 0, 32)])
def test_two_structured_axes(slo, shi, rlo, rhi):
    ns, nr = max(shi - slo, 1), max(rhi - rlo, 1)
    source = torch.arange(ns * nr * 16, dtype=torch.float32).reshape(ns, nr, 16)
    expected = torch.full((3, 4, 32), -7.0)
    if shi > slo and rhi > rlo:
        for row in range(3):
            expected[row, slo:shi, rlo:rhi] = source[:, :, row % 2]
    output = torch.empty_like(expected, device="npu")
    _two_structured_axes[(1, )](source.npu(), output, slo, shi, rlo, rhi, nr, multibuffer=False)
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@triton.jit
def _mixed_axis_column_loop(input_ptr, output_ptr, rows, width, out_stride, TENSOR_OTHER: tl.constexpr):
    x = tl.program_id(0) * 32 + tl.arange(0, 32)[:, None]
    rbase = tl.arange(0, 64)[None, :]
    for start in range(0, width, 64):
        r = start + rbase
        # Irregular rows, contiguous columns and a runtime column tail. The
        # row predicate is loop-covered; the column predicate must survive.
        mask = (x < rows) & (r < width)
        other = (x * 1000 + r).to(tl.float32) if TENSOR_OTHER else -7.0
        value = tl.load(input_ptr + (x % 5) * width + r, mask, other=other)
        tl.store(output_ptr + x * out_stride + r, value)


@pytest.mark.parametrize("width", [63, 64, 65, 130, 512])
@pytest.mark.parametrize("rows", [0, 1, 33])
@pytest.mark.parametrize("tensor_other", [False, True])
@pytest.mark.parametrize("multibuffer", [False, True])
def test_mixed_axis_column_loop(width, rows, tensor_other, multibuffer):
    nr, nc = max(triton.cdiv(rows, 32), 1) * 32, triton.cdiv(width, 64) * 64
    source = torch.arange(5 * width, dtype=torch.float32).reshape(5, width)
    x, r = torch.arange(nr)[:, None], torch.arange(nc)[None, :]
    expected = (x * 1000 + r).float() if tensor_other else torch.full((nr, nc), -7.0)
    expected[:rows, :width] = source[torch.arange(rows) % 5]
    output = torch.empty((nr, nc), dtype=torch.float32, device="npu")
    _mixed_axis_column_loop[(nr // 32, )](source.npu(), output, rows, width, nc, tensor_other, multibuffer=multibuffer)
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@triton.jit
def _mixed_axis_row_gate(input_ptr, output_ptr, lower, upper, width, gate, EQUALITY: tl.constexpr):
    x = tl.arange(0, 8)[:, None]
    r = tl.arange(0, 32)[None, :]
    row_mask = (x == lower) if EQUALITY else ((x >= lower) & (x < upper))
    mask = row_mask & (r < width) & gate
    value = tl.load(input_ptr + (x % 2) * width + r, mask, other=-7.0)
    tl.store(output_ptr + x * 32 + r, value)


@pytest.mark.parametrize("lower,upper,equality", [(-5, 3, False), (2, 7, False), (7, 2, False), (-5, 8, True),
                                                  (3, 8, True)])
@pytest.mark.parametrize("gate", [False, True])
def test_mixed_axis_row_gate(lower, upper, equality, gate):
    width = 20
    source = torch.arange(2 * width, dtype=torch.float32).reshape(2, width)
    x = torch.arange(8)
    valid = ((x == lower) if equality else ((x >= lower) & (x < upper))) & gate
    expected = torch.full((8, 32), -7.0)
    expected[valid, :width] = source[x[valid] % 2]
    output = torch.empty_like(expected, device="npu")
    _mixed_axis_row_gate[(1, )](source.npu(), output, lower, upper, width, gate, equality, multibuffer=False)
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@triton.jit(do_not_specialize=["width"])
def _masked_table_load(table, ids, output, width, other, PER_ROW: tl.constexpr):
    y = tl.arange(0, 4)[:, None, None]
    r = tl.arange(0, 8)[None, :, None]
    x = tl.arange(0, 64)[None, None, :]
    index = tl.load(ids + y)
    active = index >= 0
    if PER_ROW:
        active = active & ((r % 2) == 0)
    value = tl.load(table + index * 768 + r * 96 + x, active & (x < width), other=other)
    tl.store(output + y * 512 + r * 64 + x, value)


@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
@pytest.mark.parametrize("per_row", [False, True])
@pytest.mark.parametrize("width,other", [(0, -3.0), (1, 2.0), (37, 0.0), (37, -7.0), (64, 2.0)])
def test_masked_table_load(width, other, per_row, index_type):
    if not is_compile_on_910_95(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("requires the Ascend 950 masked table load lowering")

    # Store every lane so a later masked reduction cannot hide a bad fill.
    table = torch.arange(3 * 8 * 96, dtype=torch.float32).reshape(3, 8, 96)
    ids = torch.tensor([2, -1, 0, 2], dtype=index_type)
    expected = torch.full((4, 8, 64), other)
    rows = slice(None, None, 2 if per_row else 1)
    active = ids >= 0
    expected[active, rows, :width] = table[ids[active], rows, :width]
    output = torch.empty_like(expected, device="npu")
    _masked_table_load[(1, )](table.npu(), ids.npu(), output, width, other, per_row, compile_mode="simd_simt_template",
                              block_batching_factor=1)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@triton.jit
def _masked_table_reduce(weights, ids, table, output, rows, block):
    start = tl.program_id(0) * block
    r = tl.arange(0, 64)[None, :, None]
    for i in range((block + 3) // 4):
        y = (start + i * 4 + tl.arange(0, 4))[:, None, None]
        valid = y < min(start + block, rows)
        for j in range(6):
            x = (j * 64 + tl.arange(0, 64))[None, None, :]
            mask = valid & (x < 384)
            weight = tl.load(weights + (r + 64 * y), valid, other=0.0).to(tl.float32)
            index = tl.load(ids + y, valid, other=0)
            index = tl.where(index < 0, index + 3, index)
            value = tl.load(table + (x + 384 * r + 24576 * index), mask, other=0.0)
            total = tl.sum(tl.where(mask, weight * value, 0.0), axis=1)
            tl.store(output + (x + 1248 * y), total[:, None, :] * 0.0625, mask)


def test_masked_table_reduce():
    if not is_compile_on_910_95(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("requires Ascend 950 reshape propagation")

    # The nested loops and reduction expose the rank-reducing UB subview
    # to reshape propagation. A standalone table load misses this case.
    rows, block = 11, 7
    ids = torch.arange(rows) % 6 - 3
    weights = (torch.arange(rows * 64) % 7 - 3).half().reshape(rows, 64)
    table = (torch.arange(3 * 64 * 384) % 11 - 5).float().reshape(3, 64, 384)
    expected = torch.full((rows, 1248), -1000.0, dtype=torch.float16)
    expected[:, :384] = (table[ids] * weights[:, :, None]).sum(dim=1) * 0.0625
    output = torch.full_like(expected, -1000.0, device="npu")
    _masked_table_reduce[(triton.cdiv(rows, block), )](weights.npu(), ids.npu(), table.npu(), output, rows, block,
                                                       num_warps=1, num_stages=2, block_batching_factor=1,
                                                       compile_mode="simd_simt_template", multibuffer=True)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@triton.jit(do_not_specialize=["origin", "limit", "width"])
def _capped_table_rows(table, ids, output, masked, origin, limit, width):
    y = tl.arange(0, 4)
    lane = y[:, None, None]
    r = tl.arange(0, 8)[None, :, None]
    x = tl.arange(0, 64)[None, None, :]
    valid = ((origin + y) < min(limit, 7))[:, None, None]
    index = tl.load(ids + lane, valid, other=0)
    mask = valid & (x < width)
    value = tl.load(table + (index * 768 + r * 96 + x), mask, other=-7.0)
    tl.store(output + (lane * 512 + r * 64 + x), value)
    tl.store(masked + (lane * 64 + x), index + x, mask)


@pytest.mark.parametrize("origin,limit,width", [
    (0, 9, 64),
    (5, 9, 37),
    (7, 9, 64),
    (0, 7, 0),
    (2**31 - 2, 7, 64),
    (2**31 - 2, -2**31 + 1, 37),
    (2**31 - 2, -2**31, 64),
    (-2**31, 7, 64),
])
def test_capped_table_rows(origin, limit, width):
    if not is_compile_on_910_95(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("requires the Ascend 950 masked table load lowering")

    # Only the mask coordinate wraps. All source and destination addresses
    # are ordinary in-bounds indices, including for the signed suffix.
    active = (torch.arange(4, dtype=torch.int32) + origin) < min(limit, 7)
    ids = torch.tensor([2, 1, 0, 2], dtype=torch.int64)
    table = torch.arange(3 * 8 * 96, dtype=torch.float32).reshape(3, 8, 96)
    expected = torch.full((4, 8, 64), -7.0)
    expected[active, :, :width] = table[ids[active], :, :width]
    written = torch.full((4, 64), -23, dtype=torch.int64)
    written[active, :width] = ids[active, None] + torch.arange(width)
    output = torch.full_like(expected, -13.0, device="npu")
    masked = torch.full_like(written, -23, device="npu")
    _capped_table_rows[(1, )](table.npu(), ids.npu(), output, masked, origin, limit, width,
                              compile_mode="simd_simt_template", block_batching_factor=1)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(masked.cpu(), written, rtol=0, atol=0)
