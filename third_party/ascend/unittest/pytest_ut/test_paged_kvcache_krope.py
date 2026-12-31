import torch
import triton
import triton.language as tl
import pytest


@triton.jit
def rope_like_load_kernel(
    Kv_cache,
    Req_to_tokens,
    output_ptr,
    stride_kv: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):

    offs_d_kpe = tl.arange(HEAD_DIM_V, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    kv_page_number = tl.load(Req_to_tokens + offs_n // PAGE_SIZE)
    kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE

    offs_k_pe = kv_loc[None, :] * stride_kv + offs_d_kpe[:, None]

    k_pe = tl.load(Kv_cache + offs_k_pe)

    offs_out = offs_n[:, None] * ROPE_DIM + tl.arange(0, ROPE_DIM)[None, :]
    tl.store(output_ptr + offs_out, tl.trans(k_pe))


def test_bubbleup_extract_nonzero_offset():
    device = "npu"

    PAGE_SIZE = 2
    BLOCK_N = 4
    head_dim = 32
    head_dim_v = 24
    rope_dim = head_dim - head_dim_v
    num_pages = BLOCK_N // PAGE_SIZE

    req_to_tokens = torch.arange(num_pages, dtype=torch.int32, device=device)
    total_tokens = num_pages * PAGE_SIZE
    kv_cache = torch.zeros(total_tokens, head_dim, dtype=torch.float32, device=device)
    for token_id in range(total_tokens):
        kv_cache[token_id, :head_dim_v] = (torch.arange(head_dim_v, dtype=torch.float32) + token_id * 100)
        kv_cache[token_id, head_dim_v:] = (torch.arange(head_dim_v, head_dim, dtype=torch.float32) + token_id * 1000)
    output = torch.zeros(BLOCK_N, rope_dim, dtype=torch.float32, device=device)

    rope_like_load_kernel[(1, )](
        kv_cache.flatten(),
        req_to_tokens,
        output.flatten(),
        stride_kv=head_dim,
        HEAD_DIM_V=head_dim_v,
        HEAD_DIM=head_dim,
        PAGE_SIZE=PAGE_SIZE,
        BLOCK_N=BLOCK_N,
        ROPE_DIM=rope_dim,
    )

    expected = torch.zeros(BLOCK_N, rope_dim, dtype=torch.float32, device=device)
    for token_id in range(BLOCK_N):
        expected[token_id] = (torch.arange(head_dim_v, head_dim, dtype=torch.float32) + token_id * 1000)

    buggy = torch.zeros(BLOCK_N, rope_dim, dtype=torch.float32, device=device)
    for token_id in range(BLOCK_N):
        buggy[token_id] = (torch.arange(rope_dim, dtype=torch.float32) + token_id * 100)

    assert torch.allclose(output, expected, atol=1e-5)


@triton.jit
def paged_attention_kernel(Q, K, V, Blocks, Pages, Out, n_blocks, n_tokens, D: tl.constexpr):
    m = tl.arange(0, 16)
    n = tl.arange(0, 64)
    d = tl.arange(0, D)
    q = tl.load(Q + m[:, None] * D + d[None, :])

    # Each block index is shared by four tokens. Its validity feeds both
    # the second lookup and the full attention mask.
    slot = n // 4
    block = tl.load(Blocks + slot, mask=slot < n_blocks, other=-1)
    valid = (block >= 0) & (block < n_blocks)
    safe_block = tl.where(valid, block, 0)
    page = tl.load(Pages + safe_block // 4, mask=valid, other=0)
    valid = valid & (block * 4 + n % 4 < n_tokens)
    row = page.to(tl.int64) * 16 + (safe_block % 4) * 4 + n % 4
    offsets = row[:, None] * D + d[None, :]
    k = tl.load(K + offsets, mask=valid[:, None], other=0.)
    v = tl.load(V + offsets, mask=valid[:, None], other=0.)

    scores = tl.dot(q, tl.trans(k))
    scores = tl.where(valid[None, :], scores, -float("inf"))
    weights = tl.exp(scores - tl.max(scores, axis=1)[:, None])
    out = tl.dot(weights.to(tl.bfloat16), v) / tl.sum(weights, axis=1)[:, None]
    tl.store(Out + m[:, None] * D + d[None, :], out)


def test_paged_attention_masked_block_indices():
    # Regression for #4184. Include a masked tail, repeated blocks and an invalid entry.
    blocks = torch.tensor([12, 0, 5, -1, 3, 7, 1, 8, 9, 5, 2, 11, 4], dtype=torch.int32)
    pages = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    n_tokens = 50
    q = torch.randint(-4, 5, (16, 256)).bfloat16() / 4
    k = torch.randint(-4, 5, (64, 256)).bfloat16() / 4
    v = torch.randint(-4, 5, (64, 256)).bfloat16() / 4
    out = torch.full((16, 256), float("nan"), device="npu")
    paged_attention_kernel[(1, )](q.npu(), k.npu(), v.npu(), blocks.npu(), pages.npu(), out, len(blocks), n_tokens,
                                  D=256)

    tokens = (blocks[:, None] * 4 + torch.arange(4)).flatten()
    tokens = tokens[(tokens >= 0) & (tokens < n_tokens)]
    rows = pages[tokens // 16] * 16 + tokens % 16
    scores = q.float() @ k[rows].float().T
    weights = torch.exp(scores - scores.amax(dim=1, keepdim=True))
    expected = weights.bfloat16().float() @ v[rows].float() / weights.sum(dim=1, keepdim=True)
    torch.testing.assert_close(out.cpu(), expected, atol=1e-3, rtol=1e-3)
