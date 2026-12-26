"""Independent FP32 reference and AscendC calls for the two sparse layouts."""
from types import SimpleNamespace

import torch
import torch_npu


def sample(paged, spec, device, seed=17, *, ragged=True, mixed_kv=False):
    """Create equivalent resident caches, device metadata and a logical CPU reference."""
    b, s, n, h, tokens, pages = spec
    k = pages if paged else tokens
    rng = torch.Generator().manual_seed(seed)
    query = torch.randn((b, s, h, 576), generator=rng, dtype=torch.bfloat16)
    cache = torch.randn((b, n, 576), generator=rng, dtype=torch.bfloat16)
    nq = torch.full((b, ), s, dtype=torch.int32)
    nk = torch.full((b, ), n, dtype=torch.int32)
    width = torch.full((b, s), k, dtype=torch.int32)
    if ragged or mixed_kv:
        nk -= (torch.arange(b) * 43 + seed) % 127
    if ragged:
        nq -= torch.arange(b) % min(s, 5)
        width -= torch.arange(b * s).view(b, s) % min(k, 4)
    ids = torch.full((b, s, k), -1, dtype=torch.int32)
    ref = torch.zeros((b, s, h, 512))
    for batch in range(b):
        for row in range(int(nq[batch])):
            visible = int(nk[batch] - nq[batch] + row + 1 if paged else nk[batch])
            last = (visible - 1) // 128 if paged else visible - 1
            w = int(width[batch, row])
            # Force the last page to be present and vary its position.
            selected = torch.cat((torch.randperm(last, generator=rng)[:w - 1], torch.tensor([last])))
            if ragged and w > 2:
                selected[0:-1:5] = -1
            selected = selected.roll((row + batch + seed) % w)
            valid = selected >= 0
            picks = selected[valid]
            if paged:
                pos = (picks[:, None] * 128 + torch.arange(128)).flatten()
                pos = pos[pos < visible]
            else:
                pos = picks
                selected[valid] += batch * n
            ids[batch, row, :w] = selected.int()
            kv = cache[batch, pos].float()
            ref[batch, row] = (query[batch, row].float() @ kv.T / 24).softmax(-1) @ kv[:, :512]

    def put(t):
        return t.contiguous().to(device)

    opts = dict(actual_seq_q=put(nq), actual_seq_kv=put(nk), topk_lengths=put(width)) if ragged else {}
    data = dict(query=put(query[..., :512]), query_rope=put(query[..., 512:]), indices=put(ids.flatten(0, 1)))
    if mixed_kv:
        data["seq_lens"] = put(nk)
    if paged:
        total = b * (n // 128)
        table = torch.randperm(total + 7, generator=rng)[:total].view(b, -1)
        physical = torch.zeros((total + 7, 128, 576), dtype=cache.dtype)
        physical[table.flatten()] = cache.view(total, 128, 576)
        data.update(kv=put(physical[..., :512]), key_rope=put(physical[..., 512:]), block_table=put(table.int()))
    else:
        data.update(kv=put(cache.view(-1, 576)))
    x = SimpleNamespace(query=data["query"], query_rope=data["query_rope"], kernel_indices=data["indices"],
                        scale=1 / 24, capacity=n, seq_lens=data.get("seq_lens"))
    if paged:
        x.k_nope_pages, x.k_rope_pages, x.block_table = data["kv"], data["key_rope"], data["block_table"]
    else:
        x.key, x.key_rope = put(cache[..., :512]), put(cache[..., 512:])
    return data | opts, x, opts, ref


def ascendc(x, opts, paged):
    b, s, h, d = x.query.shape
    n = x.capacity
    ids = x.kernel_indices.view(b * s, -1)
    q = x.query.view(b * s, 1, h, d)
    qr = x.query_rope.view(b * s, 1, h, 64)
    k = ids.size(1)
    row = torch.arange(b * s, dtype=torch.int32, device=q.device)
    col = torch.arange(k, dtype=torch.int32, device=q.device)
    batch, position = row // s, row % s
    if not opts:
        if paged:
            table = x.block_table[batch[:, None], ids]
            live = n if x.seq_lens is None else x.seq_lens[batch]
            visible = live - s + position + 1
            partial = ids == ((visible - 1) // 128)[:, None]
            order = partial.int().argsort(dim=-1, stable=True)
            table = table.gather(1, order).contiguous()
            lengths = (k * 128 - partial.sum(-1) * ((-visible) % 128)).tolist()

            def fixed():
                return torch_npu.npu_fused_infer_attention_score(q, x.k_nope_pages, x.k_nope_pages, query_rope=qr,
                                                                 key_rope=x.k_rope_pages, block_table=table,
                                                                 actual_seq_lengths_kv=lengths, num_heads=h,
                                                                 scale=x.scale, block_size=128, input_layout="BSND",
                                                                 num_key_value_heads=1)[0].view_as(x.query)
        else:
            local = (ids - batch[:, None] * n).view(b, s, 1, k)
            key, rope = x.key.unsqueeze(2), x.key_rope.unsqueeze(2)

            def fixed():
                return torch_npu.npu_sparse_flash_attention(x.query, key, key, local, x.scale, query_rope=x.query_rope,
                                                            key_rope=rope, attention_mode=2, sparse_mode=0)[0]

        return fixed
    width = opts['topk_lengths'].view(-1, 1)
    nq, nk = opts['actual_seq_q'], opts['actual_seq_kv']

    def active():
        return (position < nq[batch])[:, None] & (col < width) & (ids >= 0)

    if paged:

        def run():
            visible = nk[batch] - nq[batch] + position + 1
            remaining = visible[:, None] - ids * 128
            valid = active() & (remaining > 0)
            lengths = torch.where(valid, remaining.clamp(max=128), 0).sum(-1)
            # Sorting active logical pages also puts the causal tail last.
            selected = torch.where(valid, ids, n // 128).sort(-1).values
            pages = x.block_table[batch[:, None], selected.clamp(max=n // 128 - 1)].contiguous()
            return torch_npu.npu_fused_infer_attention_score(q, x.k_nope_pages, x.k_nope_pages, query_rope=qr,
                                                             key_rope=x.k_rope_pages, block_table=pages,
                                                             actual_seq_lengths_kv=lengths.tolist(), num_heads=h,
                                                             scale=x.scale, block_size=128, input_layout="BSND",
                                                             num_key_value_heads=1)[0].view_as(x.query)
    else:
        key = x.key.view(1, b * n, 1, d)
        rope = x.key_rope.view(1, b * n, 1, 64)

        def run():
            # SFA does not mask -1 reliably. Group by exact width without copying KV.
            local = ids - batch[:, None] * n
            valid = active() & (local >= 0) & (local < nk[batch, None])
            compact = torch.where(valid, ids, -1).sort(-1, descending=True).values
            lengths = valid.sum(-1)
            out = torch.zeros_like(q)
            for size in sorted(set(lengths.tolist()) - {0}):
                rows = torch.nonzero(lengths == size).flatten()
                selected = compact[rows, :size].contiguous().view(1, -1, 1, size)
                y = torch_npu.npu_sparse_flash_attention(q[rows].transpose(0, 1), key, key, selected, x.scale,
                                                         attention_mode=2, query_rope=qr[rows].transpose(0, 1),
                                                         key_rope=rope, sparse_block_size=1, sparse_mode=0,
                                                         layout_query="BSND", layout_kv="BSND")[0]
                out[rows] = y.transpose(0, 1)
            return out.view_as(x.query)

    return run
