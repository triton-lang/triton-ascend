import pytest
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def linearized_grouped_gather_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    K: tl.constexpr,
    G: tl.constexpr,
    BQ: tl.constexpr,
):
    row = tl.arange(0, BQ * G)
    head = row % G
    query = row // G
    selected = tl.load(idx_ptr + query)
    cols = tl.arange(0, K)
    values = tl.load(src_ptr + selected[:, None] * (G * K) + head[:, None] * K + cols[None, :])
    tl.store(out_ptr + row[:, None] * K + cols[None, :], values)


def test_linearized_grouped_gather_hits_buffer_opt():
    """Verify the linearized gather and grouped row copy optimizations on a real kernel."""
    bq, g, k = 2, 4, 16
    src_cpu = torch.arange(bq * g * k, dtype=torch.float16).reshape(bq, g, k)
    idx_cpu = torch.tensor([1, 0], dtype=torch.int32)
    expected = src_cpu[idx_cpu.long()].reshape(bq * g, k)

    src = src_cpu.npu()
    idx = idx_cpu.npu()
    out = torch.empty((bq * g, k), dtype=src_cpu.dtype, device="npu")

    compiled = linearized_grouped_gather_kernel.warmup(
        src,
        idx,
        out,
        grid=(1, ),
        K=k,
        G=g,
        BQ=bq,
        compile_mode="simd",
    )
    linearized_grouped_gather_kernel[(1, )](
        src,
        idx,
        out,
        K=k,
        G=g,
        BQ=bq,
        compile_mode="simd",
    )
    torch.npu.synchronize()

    assert torch.equal(out.cpu(), expected)

    ttadapter = compiled.asm["ttadapter"]
    assert "linalg.broadcast" not in ttadapter
    assert "tensor.reshape" not in ttadapter
    assert "arith.minsi" in ttadapter
    assert "arith.remsi" not in ttadapter
    assert f"memref<?x{k}x" in ttadapter


@triton.jit
def repeated_row_gather_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    valid_rows,
    valid_cols,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BY_REMAINDER: tl.constexpr,
):
    row = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    if BY_REMAINDER:
        slot = row % GROUP_SIZE
    else:
        slot = row // GROUP_SIZE
    selected = tl.load(idx_ptr + slot)
    mask = (row[:, None] < valid_rows) & (cols[None, :] < valid_cols)
    values = tl.load(src_ptr + selected[:, None] * BLOCK_COLS + cols[None, :], mask=mask, other=-1.0)
    tl.store(out_ptr + row[:, None] * BLOCK_COLS + cols[None, :], values)


@pytest.mark.parametrize("by_remainder", [True, False], ids=["remainder", "division"])
@pytest.mark.parametrize("valid_rows", [3, 7])
def test_repeated_row_gather_masked_tail(by_remainder, valid_rows):
    block_rows, block_cols, group_size = 8, 16, 4
    valid_cols = 11
    src = torch.arange(group_size * block_cols, dtype=torch.float16).reshape(group_size, block_cols)
    indices = torch.tensor([3, 1, 0, 2], dtype=torch.int32)
    rows = torch.arange(valid_rows)
    slots = rows % group_size if by_remainder else rows // group_size
    expected = torch.full((block_rows, block_cols), -1.0, dtype=src.dtype)
    expected[:valid_rows, :valid_cols] = src[indices[slots].long(), :valid_cols]

    out = torch.empty_like(expected, device="npu")
    compiled = repeated_row_gather_kernel[(1, )](
        src.npu(),
        indices.npu(),
        out,
        valid_rows,
        valid_cols,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        GROUP_SIZE=group_size,
        BY_REMAINDER=by_remainder,
        compile_mode="simd",
    )
    assert torch.equal(out.cpu(), expected)
    assert "linalg.broadcast ins(" in compiled.asm["ttadapter"]
    assert "tensor.reshape" not in compiled.asm["ttadapter"]


@triton.jit
def mixed_grouped_gather_kernel(src_ptr, idx_ptr, weight_ptr, out_ptr, count, scale):
    rows = tl.arange(0, 64)
    heads = tl.arange(0, 32)
    cols = tl.arange(0, 128)
    slot = rows // 32
    valid = slot < count
    selected = tl.load(idx_ptr + slot, mask=valid, other=0).to(tl.int64)
    offsets = selected[:, None] * 3200 + (rows % 32)[:, None] * 100 + cols[None, :]
    values = tl.load(src_ptr + offsets, mask=valid[:, None] & (cols[None, :] < 100), other=0.0)
    scaled = (values * scale).to(tl.float16)
    weight = tl.load(weight_ptr + heads[:, None] * 128 + cols[None, :])
    result = tl.dot(weight, tl.trans(scaled))
    tl.store(out_ptr + heads[:, None] * 64 + rows[None, :], result)


@pytest.mark.parametrize("count", [1, 2])
def test_mixed_grouped_gather_non_aligned_columns(count):
    src = (torch.arange(4 * 32 * 100) % 257).half().reshape(4, 32, 100)
    indices = torch.tensor([2, 0], dtype=torch.int32)
    weight = torch.eye(32, 128, dtype=torch.float16).roll(68, dims=1)
    expected = src[indices.long(), :, 68:].reshape(64, 32).T.float() * 0.5
    expected[:, count * 32:] = 0
    out = torch.empty((32, 64), dtype=torch.float32, device="npu")
    compiled = mixed_grouped_gather_kernel[(1, )](src.npu(), indices.npu(), weight.npu(), out, count, 0.5,
                                                  compile_mode="simd")
    assert torch.equal(out.cpu(), expected)
    if count == 2:
        assert "memref<?x100xf16" in compiled.asm["ttadapter"]
