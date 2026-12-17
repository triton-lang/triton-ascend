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
"""An unmasked tile copy must cross the segment boundary in this MTE regression."""

from contextlib import nullcontext
import math
import torch
import triton
import triton.language as tl
import torch_npu
import pytest


@triton.jit
def cont_disc_oob_inplace_2d_kernel(
    ptr,
    M,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    row_offs = tl.arange(0, BLOCK_M)
    col_offs = tl.arange(0, BLOCK_N)

    # Continuous bound (contMask): marks the M valid rows in this tile.
    row_boundary = row_offs < (M - pid_m * BLOCK_M)
    row_disc = (row_offs * 2) < BLOCK_M
    combined = row_boundary[:, None] & row_disc[:, None] & (col_offs < BLOCK_N)[None, :]

    row_start = pid_m * BLOCK_M
    ptr_2d = ptr + (row_start + row_offs[:, None]) * BLOCK_N + col_offs[None, :]

    # load triggers TritonMemoryAccess.
    # Before fix: copy size = BLOCK_M × BLOCK_N × 2 bytes = 32768 bytes (OOB).
    # After fix:  copy size = M      × BLOCK_N × 2 bytes =  8192 bytes (safe).
    data = tl.load(ptr_2d, mask=combined, other=0.0)
    tl.store(ptr_2d, data, mask=row_boundary[:, None])


def _segment_tail_input(rows, cols, target_free):
    # The small allocation pool uses 2 MiB segments. Two requests just below
    # 1 MiB leave room for the input and a small gap, even with 512 B rounding.
    # Use a private pool when supported so other tests cannot affect placement.
    pool = torch.npu.use_mem_pool(torch.npu.MemPool()) if hasattr(torch.npu, "MemPool") else nullcontext()
    with pool:
        chunk = 1024 * 1024 - target_free // 2
        fillers = [torch.empty(chunk, dtype=torch.uint8, device="npu") for _ in range(2)]
        tensor = torch.ones((rows, cols), dtype=torch.float16, device="npu")
    del fillers
    return tensor


def _segment_gap(tensor):
    # Global reserved - allocated also counts holes in unrelated segments.
    address = tensor.data_ptr()
    for segment in torch.npu.memory_snapshot():
        if segment["device"] != tensor.device.index:
            continue
        start = segment["address"]
        end = start + segment["total_size"]
        if start <= address < end:
            return end - address - tensor.nbytes
    pytest.skip("The allocator did not report the input segment")


@pytest.mark.parametrize("BLOCK_M,BLOCK_N,M", [
    (4, 4096, 1),
])
def test_mte_segment_boundary_oob(BLOCK_M, BLOCK_N, M):
    """TritonMemoryAccess must copy only M rows for the combined discrete mask."""
    # With this tile the valid input is 8 KiB and a full copy reads 24 KiB past it.
    row_bytes = BLOCK_N * 2  # float16
    in_bytes = M * row_bytes
    oob_bytes = (BLOCK_M - M) * row_bytes
    target_free = (in_bytes + oob_bytes) // 2

    in_tensor = _segment_tail_input(M, BLOCK_N, target_free)
    gap = _segment_gap(in_tensor)
    assert gap >= 0
    if in_bytes + gap > target_free or gap >= oob_bytes:
        pytest.skip(f"Input is too far from the segment boundary ({gap} bytes)")
    print(f"[mte] gap = {gap} bytes, unmasked overread = {oob_bytes} bytes")

    num_pids_m = math.ceil(M / BLOCK_M)
    cont_disc_oob_inplace_2d_kernel[(num_pids_m, )](in_tensor, M=M, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.npu.synchronize()
