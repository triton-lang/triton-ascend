"""Offline lowering, functional and opt-in Ascend 950 performance tests."""

import os
from pathlib import Path
from statistics import median

import pytest

from kernels.utils import device_snapshot, load_kernel, profile, save_json
from utils.tla_test_utils import Options, compile_offline, lower_offline

PERF_ROUNDS = 2
PERF_SAMPLES = 31
MIN_SPEEDUP = 1.10
ROOT = Path(__file__).parent


class A5Options(Options):
    arch = "Ascend950PR_9579"


@pytest.fixture(scope="module")
def kernels():
    return tuple(load_kernel(ROOT / f"{name}_kernel.py") for name in ("sparse_mla", "minimax_m3"))


@pytest.mark.parametrize("paged", [False, True])
def test_ir(kernels, paged, output_dir):
    signature = dict(Q="*bf16", QR="*bf16", IDS="*i32", KV="*bf16", OUT="*fp32", MAX="*fp32", SUM="*fp32", Y="*bf16",
                     TAIL="i32", HEAD_SHIFT="i32", TOPK="i32", HEAD_JOBS="i32", SCALE="fp32")
    constants = dict(BM=64, SPLITS=3, CORES=28, FUSED=True)
    if paged:
        signature.update(TABLE="*i32", KR="*bf16", LENGTHS="*bf16", S1="i32", S2="i32", IDS_STRIDE="i32")
        constants.update(RAGGED=True)
    else:
        signature.update(TOTAL="i32")
        constants.update(MASKED=2, BN=128)
    module, ctx = compile_offline(kernels[paged].attention, signature, constants, output_dir, A5Options())
    text = str(lower_offline(module, ctx, output_dir))
    assert "hivm.hir.mmadL0" in text
    assert "hivm.hir.sync_block_set" in text and "hivm.hir.sync_block_wait" in text


@pytest.fixture(scope="module")
def device(npu_runtime, kernels):
    global torch, triton, sparse_mla, minimax_m3
    torch, _ = npu_runtime
    triton = pytest.importorskip("triton")
    sparse_mla, minimax_m3 = kernels
    return torch.device("npu", torch.npu.current_device())


def assert_reference(y, ref):
    assert y.shape == ref.shape and y.dtype == torch.bfloat16
    actual = y.cpu().float()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0.02)
    return (actual - ref).abs().max().item()


# Stratified samples. B, query capacity, KV capacity, heads, token K, page K.
SAMPLES = [
    (1, 1, 131072, 128, 2048, 64),
    (2, 2, 65536, 64, 1024, 32),
    (4, 1, 32768, 128, 512, 16),
    (8, 1, 8192, 32, 256, 8),
    (16, 1, 4096, 64, 128, 4),
    (32, 1, 1024, 16, 64, 1),
    (64, 1, 1024, 32, 128, 2),
    (128, 1, 1024, 16, 256, 4),
    (2, 7, 8192, 128, 1024, 8),
    (2, 16, 4096, 64, 512, 8),
    (1, 32, 4096, 128, 1024, 8),
    (1, 64, 4096, 64, 256, 4),
    (1, 128, 1024, 32, 128, 2),
    (1, 256, 1024, 16, 64, 1),
    (1, 512, 4096, 16, 128, 2),
] + [(1, s, 4096, 64, 512, 4) for s in (9, 10, 14, 15, 27, 28, 29)] + [
    (4, 1, 8192, 128, 2048, 16),
    (1, 1, 4096, 128, 2048, 16),
    (2, 1, 4096, 128, 2048, 16),
    (3, 1, 4096, 128, 1024, 8),
    (5, 1, 4096, 128, 1024, 8),
    (7, 1, 4096, 128, 1024, 8),
    (8, 1, 4096, 128, 2048, 16),
    (14, 1, 4096, 128, 1024, 8),
    (16, 1, 4096, 128, 1024, 8),
    (4, 1, 4096, 64, 2048, 16),
    (1, 14, 4096, 128, 1024, 8),
    (2, 16, 4096, 128, 1024, 8),
    (1, 64, 4096, 128, 1024, 8),
]


def make(paged, batch, length, heads, k, capacity, seed, device, *, shift=0, pattern="random"):
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(shape, generator=g, dtype=torch.bfloat16)
    q = rand(batch, length, heads, 576)
    kv = rand(batch, capacity, 576)
    scale = [1 / 24, 1 / 32, 0.05][seed % 3]
    if pattern == "flat":
        q.zero_()
    elif pattern == "constant":
        kv[:] = kv[:, :1].clone()
    elif pattern == "peak":
        q.mul_(2)
        scale = 1 / 24
    ids, refs = [], []
    for b in range(batch):
        for row in range(length):
            visible = capacity - length + row + 1 if paged else capacity
            stop = (visible + 127) // 128 if paged else visible
            # Include the last visible element at different positions, plus random orders.
            sel = torch.randperm(stop, generator=g)[:k]
            if (row + seed) % 3 != 0:
                sel = (stop - 1 - torch.arange(k)).roll((row + seed) % k)
            if paged:
                pos = (sel[:, None] * 128 + torch.arange(128)).flatten()
                pos = pos[pos < visible]
                ids.append(sel)
            else:
                pos = sel
                ids.append(sel + b * capacity)
            values = kv[b, pos].float()
            scores = (q[b, row].float() @ values.T) * scale
            refs.append(torch.softmax(scores, -1) @ values[:, :512])
    ref = torch.stack(refs).view(batch, length, heads, 512)
    idx = torch.empty(batch * length * k + shift, dtype=torch.int32, device=device)[shift:].view(-1, k)
    idx.copy_(torch.stack(ids))
    opts = dict(scale=scale)
    if paged:
        n = batch * (capacity // 128)
        table = torch.randperm(n + 7, generator=g)[:n]
        cache = torch.full((n + 7, 128, 576), float('nan'), dtype=kv.dtype)
        cache[table] = kv.view(n, 128, 576)
        opts.update(key_rope=cache[:, :, 512:].contiguous().to(device), block_table=table.int().view(batch,
                                                                                                     -1).to(device))
        keys = cache[:, :, :512]
        idx = idx.unsqueeze(0)
    else:
        keys = kv.view(-1, 576)
    args = [t.contiguous().to(device) for t in (q[..., :512], q[..., 512:], keys)] + [idx]
    return args, opts, ref


def matrix(changed):
    # Four load/mask paths, three head tile sizes, unsplit, 2-way and 3-way jobs.
    # The two shapes for each class deliberately change alignment and scalar values.
    for paged in (True, False):
        for mask in (False, True):
            for bm in (64, 32, 16):
                for way in (3, 2, 1, 0):
                    if way == 0 and bm != 64:
                        continue
                    n = ([3, 17, 12, 34], [4, 24, (6 if bm == 64 else 10), 32])[changed][way]
                    h = 128 if bm == 64 and changed else bm
                    if paged and not mask:
                        batch, length = n, 1
                    else:
                        batch, length = (2, n // 2) if changed else (1, n)
                    tiles = (4 if way == 1 else 5) + 2 * changed
                    k = tiles if paged else tiles * 128 - (1 + 4 * changed if mask else 0)
                    yield paged, batch, length, h, k, (10 + changed * 3) * 128


def check(case, seed, device, **kw):
    args, opts, ref = make(*case, seed, device, **kw)
    run = (minimax_m3 if case[0] else sparse_mla).prepare(*args, **opts)
    y = run()
    error = assert_reference(y, ref)
    assert torch.equal(y, run())
    return error


def test_dynamic_cache(device, monkeypatch):
    events = []

    def listener(src, cache_hit, **kwargs):
        if src.fn.__name__ in ("attention", "_merge", "_pack_tokens", "_pack_pages"):
            events.append((src.fn.__name__, cache_hit))

    monkeypatch.setattr(triton.knobs.compilation, "listener", listener)
    disk = os.environ.get("SFA_REQUIRE_HITS") == "1"
    for m in (sparse_mla, minimax_m3):
        m.prewarm_tla(device)
    warmed = len(events)
    if disk:
        assert events and all(hit for _, hit in events), events
        assert {name for name, _ in events} == {"attention", "_pack_tokens", "_pack_pages", "_merge"}
    errors = []
    for changed in (0, 1):
        for i, case in enumerate(matrix(changed)):
            errors.append(check(case, 101 + i + changed * 200 + disk * 400, device))
    edges = [
        (False, 2, 1, 16, 1, 33),
        (False, 1, 4, 32, 127, 130),
        (False, 2, 3, 64, 128, 131),
        (False, 1, 5, 128, 129, 257),
        (False, 1, 6, 128, 511, 512),
        (False, 1, 7, 128, 512, 1025),
        (False, 1, 9, 64, 2047, 2049),
        (False, 4, 1, 128, 2048, 8192),
        (False, 1, 14, 128, 2048, 2049),
        (False, 1, 57, 128, 513, 2048),
        (True, 2, 1, 16, 1, 256),
        (True, 1, 129, 32, 3, 1024),
        (True, 1, 127, 64, 5, 1024),
        (True, 1, 128, 128, 4, 1024),
        (True, 1, 130, 16, 5, 1024),
        (True, 1, 31, 128, 7, 1024),
        (True, 4, 1, 128, 16, 8192),
        (True, 1, 1, 64, 31, 4096),
        (True, 1, 1, 16, 2047, 262144),
    ]
    for i, case in enumerate(edges):
        for j, pattern in enumerate(("random", "flat", "constant", "peak")):
            if case[-1] > 8192 and j:
                continue
            errors.append(check(case, 700 + 4 * i + j, device, shift=j, pattern=pattern))
    assert len(errors) == 153
    for i, (batch, s, h, k) in enumerate(
        ((1, 1, 128, 16), (2, 1, 128, 9), (1, 3, 64, 19), (3, 2, 64, 8), (1, 1, 64, 33))):
        for j, pattern in enumerate(("flat", "peak", "random")):
            errors.append(check((True, batch, s, h, k, 5120), 1200 + 3 * i + j, device, shift=j, pattern=pattern))
    assert len(errors) == 168 and max(errors) <= 0.02
    assert not events[warmed:], events[warmed:]
    print("inputs", len(errors), "max_abs", max(errors), "warm_events", warmed, "disk_hits",
          sum(hit for _, hit in events), "new_builds_after_warmup", 0)


def test_invalid_inputs(device, monkeypatch):
    calls = []
    monkeypatch.setattr(triton.knobs.compilation, "listener", lambda **kw: calls.append(kw["src"].fn.__name__))
    passed = 0
    for paged in (False, True):
        args, kwargs, _ = make(paged, 2, 129, 16, 2, 768, 18, device)
        q, qr, kv, ids = args

        def reject(label, replacement=None, **options):
            nonlocal passed
            altered = list(args)
            if replacement is not None:
                index, value = replacement
                altered[index] = value
            try:
                (minimax_m3 if paged else sparse_mla).prepare(*altered, **(kwargs | options))
            except (ValueError, TypeError):
                passed += 1
                return
            raise AssertionError(label)

        reject("Q-rank", (0, q.flatten(0, 1)))
        reject("dtype", (0, q.float()))
        reject("Q-width", (0, q[..., :256].contiguous()))
        reject("heads", (0, q[:, :, :8].contiguous()))
        reject("RoPE", (1, qr[..., :32].contiguous()))
        reject("strides", (0, q.transpose(1, 2).contiguous().transpose(1, 2)))
        reject("index-type", (3, ids.long()))
        reject("index-rank", (3, ids.flatten()))
        reject("empty-index", (3, ids[..., :0]))
        reject("duplicate", (3, torch.zeros_like(ids)))
        reject("negative", (3, ids - 10000))
        reject("nonfinite-scale", scale=float("nan"))
        reject("Q-length", actual_seq_q=torch.tensor([130, 1], device=device, dtype=torch.int32))
        reject("KV-length", actual_seq_kv=torch.tensor([-1, 1], device=device, dtype=torch.int32))
        reject("TopK-shape", topk_lengths=torch.zeros(2, device=device, dtype=torch.int32))
        reject("TopK-overflow", topk_lengths=torch.full((2, 129), 3, device=device, dtype=torch.int32))
        reject("padding", (3, torch.full_like(ids, -2)), padded=True)
        reject("CPU", (1, qr.cpu()))
        reject("KV-width", (2, kv[..., :-1].contiguous()))
        if paged:
            table = kwargs["block_table"]
            reject("page-type", block_table=table.long())
            reject("missing-RoPE", key_rope=None)
            reject("page-overflow", block_table=table + kv.shape[0])
            reject("negative-page", block_table=table - kv.shape[0])
            bad = ids.cpu().clone()
            bad[0, 0] = torch.tensor([0, 5])
            reject("future", (3, bad.to(device)))
        else:
            reject("extra-RoPE", key_rope=qr)
            reject("dense", (3, torch.zeros((258, 768), dtype=torch.int32, device=device)))
            bad = ids.cpu().clone()
            bad[0, 0] = 768
            reject("cross-batch", (3, bad.to(device)))
    assert not calls
    assert passed == 46


def ragged_data(paged, seed, h, s, k, cap=640):
    rng = torch.Generator().manual_seed(seed)
    b = 4

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16)

    nq = [max(1, s - seed % 2), max(1, s - 1 - seed % 3), 1, 0]
    nk = [257 + seed % 3, (383, 384, 385)[seed % 3], (1, 127, 128)[seed % 3], 0]
    if cap > 640:
        nk[:2] = [cap - seed % 3, cap - 129]
    query = rand(b, s, h, 576)
    dense = rand(b, cap, 576)
    ids = torch.full((b, s, k), -1, dtype=torch.int32)
    widths = torch.zeros((b, s), dtype=torch.int32)
    ref = torch.zeros((b, s, h, 512))
    for i, (q, n) in enumerate(zip(nq, nk)):
        dense[i, n:] = float("nan")
        for r in range(q):
            visible = n - q + r + 1 if paged else n
            size = (visible + 127) // 128 if paged else n
            width = [k, k - 1, 0, 1][(r + i + seed) % 4]
            widths[i, r] = width
            order = torch.randperm(size - 1, generator=rng).tolist() + [size - 1]
            cols = [j for j in range(width) if (j + r + seed) % 4 != 0]
            if width < k:
                ids[i, r, width:] = -2  # Outside the explicit prefix. Never read these as slots.
            selected = []
            for col, item in zip(cols, reversed(order)):
                ids[i, r, col] = item if paged else i * cap + item
                if paged:
                    selected.extend(range(item * 128, min((item + 1) * 128, visible)))
                else:
                    selected.append(item)
            if selected:
                v = dense[i, selected].float()
                ref[i, r] = (query[i, r].float() @ v.T / 24).softmax(-1) @ v[:, :512]

    pack = dict(query=query[..., :512].contiguous(), query_rope=query[..., 512:].contiguous(),
                indices=ids.flatten(0, 1), actual_seq_q=torch.tensor(nq, dtype=torch.int32),
                actual_seq_kv=torch.tensor(nk, dtype=torch.int32), topk_lengths=widths)
    if paged:
        table = torch.randperm(b * (cap // 128) + 2, generator=rng)[:b * (cap // 128)].view(b, cap // 128)
        physical = torch.full((b * (cap // 128) + 2, 128, 576), float('nan'), dtype=torch.bfloat16)
        physical[table] = dense.view(b, cap // 128, 128, 576)
        for i, n in enumerate(nk):
            table[i, (n + 127) // 128:] = -1
        pack.update(kv=physical[..., :512].contiguous(), key_rope=physical[..., 512:].contiguous(),
                    block_table=table.int())
    else:
        pack.update(kv=dense.view(-1, 576))
    return pack, ref


def _on_device(pack, device):
    return {k: v.to(device) for k, v in pack.items()}


def test_ragged(device, monkeypatch):
    """Replay first to detect stale metadata. Exercise rebinding and changing feeds independently."""
    events = []

    def listener(src, cache_hit, **kw):
        events.append((src.fn.__name__, cache_hit))

    monkeypatch.setattr(triton.knobs.compilation, "listener", listener)
    for m in (sparse_mla, minimax_m3):
        m.prewarm_tla(device)
    warm = len(events)
    errors = []
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for m in (sparse_mla, minimax_m3):
            paged = m is minimax_m3
            for h in (16, 32, 64, 128):
                for s in (4, 1):
                    k = (5 if s == 4 else 3) if paged else (257 if s == 4 else 128)
                    x, ref = ragged_data(paged, 0, h, s, k)
                    x = _on_device(x, device)
                    run = m.prepare(**x)
                    for _ in range(3):
                        assert_reference(run(), ref)
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        result = run()
                    for seed in range(8):
                        pack, ref = ragged_data(paged, seed, h, s, k)
                        other = _on_device(pack, device)
                        for key in x:
                            x[key].copy_(other[key])
                        graph.replay()
                        errors.append(assert_reference(result, ref))
                        y = run(m.make_feed(**other, check_indices=False))
                        assert_reference(y, ref)
                        assert torch.equal(y, run()) and torch.equal(y, m.prepare(**other)())
                        assert not result[-1].count_nonzero().item()
                        torch.testing.assert_close(other['kv'].cpu(), pack['kv'], equal_nan=True, rtol=0, atol=0)
                    del graph, result, run
            # K spans multiple shards. At least one shard can be entirely masked.
            for s, h, k, cap in [(1, 128, 16, 4096), (3, 64, 9, 2048), (8, 128, 5, 2048), (7, 32, 12, 2048),
                                 (2, 16, 4, 1024)]:
                k = k if paged else k * 128 - 3
                pack, ref = ragged_data(paged, 1, h, s, k, cap)
                args = _on_device(pack, device)
                errors.append(assert_reference(m.prepare(**args)(), ref))
    assert not events[warm:], events[warm:]
    print("ragged", len(errors), "max_abs", max(errors), "warm", warm, "post_warm", events[warm:])


@pytest.mark.parametrize("paged", [False, True])
def test_padding(device, paged):
    m = minimax_m3 if paged else sparse_mla
    pack, ref = ragged_data(paged, 2, 128, 1, 16 if paged else 2048, 4096)
    args = _on_device(pack, device)
    # Change the active shard, with holes before the first live slot. Check zero empty rows.
    for pos in (0, args["indices"].size(-1) // 2, -1):
        args["indices"].fill_(-1)
        args["indices"][0, pos] = 0
        args["topk_lengths"].fill_(args["indices"].size(-1))
        run = m.prepare(**args)
        ref.zero_()
        if paged:
            p = int(pack["block_table"][0, 0])
            keys = torch.cat([pack["kv"][p], pack["key_rope"][p]], -1).float()
            q = torch.cat([pack["query"][0, 0], pack["query_rope"][0, 0]], -1).float()
            ref[0, 0] = torch.softmax(q @ keys.T / 24, -1) @ keys[:, :512]
        else:
            ref[0, 0] = pack["kv"][0, :512].float()
        assert_reference(run(), ref)
        args["indices"].fill_(-1)
        assert torch.count_nonzero(run()).item() == 0
    for name, value in (("actual_seq_q", 2), ("actual_seq_kv", 4097), ("topk_lengths", -1), ("topk_lengths", 2049),
                        ("indices", -2), ("indices", 0)):
        with pytest.raises(ValueError):
            m.prepare(**(args | {name: torch.full_like(args[name], value)}))
    if paged:
        with pytest.raises(ValueError):
            m.prepare(**(args | {"block_table": torch.full_like(args["block_table"], -1)}))
    with pytest.raises(ValueError):
        m.prepare(**(args | {"topk_lengths": args["topk_lengths"].long()}))


@pytest.mark.parametrize("paged", [False, True])
def test_empty_capacity_and_prefix(device, paged):
    """Zero-length requests with NaN cache, a real row after an empty batch, and implicit padding."""
    m = minimax_m3 if paged else sparse_mla
    for k in ((1, 5, 16, 2047) if paged else (1, 257, 513, 2048)):
        pack, _ = ragged_data(paged, 0, 64, 1, k)
        x = _on_device(pack, device)
        x["actual_seq_q"].zero_()
        x["actual_seq_kv"].zero_()
        x["indices"].fill_(-1)
        x["kv"].fill_(float("nan"))
        x["query"].fill_(float("nan"))
        if paged:
            x["block_table"].fill_(-1)
            x["key_rope"].fill_(float("nan"))
        run = m.prepare(**x)
        assert not torch.count_nonzero(run()).item()
        # Activate only the last query. Its one valid token has the same value in every channel.
        x["actual_seq_q"][-1] = 1
        x["actual_seq_kv"][-1] = 1
        x["topk_lengths"][-1] = k
        x["query"][-1].zero_()
        x["indices"][-1, -1] = 0 if paged else 3 * 640
        if paged:
            x["block_table"][-1, 0] = 0
            x["kv"][0, 0].fill_(0.5)
            x["key_rope"][0, 0].zero_()
        else:
            x["kv"][3 * 640].fill_(0.5)
        expect = torch.zeros_like(x["query"])
        expect[-1].fill_(0.5)
        assert torch.equal(run(), expect)
    pack, _ = ragged_data(paged, 0, 64, 1, 1)
    pack["indices"].fill_(-1)
    if paged:
        pack["block_table"].zero_()
    x = _on_device({k: v for k, v in pack.items() if not k.startswith("actual_") and k != "topk_lengths"}, device)
    assert not torch.count_nonzero(m.prepare(**x, padded=True)()).item()


def test_pipeline_boundaries(device, monkeypatch):
    """Check row transitions, unaligned short gathers and wide reductions from a warm cache."""
    for m in (sparse_mla, minimax_m3):
        m.prewarm_tla(device)
    events = []
    monkeypatch.setattr(triton.knobs.compilation, "listener", lambda src, **kw: events.append(src.fn.__name__))
    errors = []
    for h in (16, 32, 64, 128):
        for k in (1, 63, 64, 65):
            for shift in (0, 1):
                errors.append(check((False, 2, 17, h, k, 256), 71 + k, device, shift=shift))
    for k in (1, 2, 3, 7, 8):
        errors.append(check((True, 3, 29, 128, k, 1280), 133 + k, device))
        data, ref = ragged_data(True, 31 + k, 64, 21, k, 1280)
        errors.append(assert_reference(minimax_m3.prepare(**_on_device(data, device))(), ref))
    for k in (47, 48, 49, 64):
        errors.append(check((True, 1, 1, 128, k, 8448), 600 + k, device))
    print("pipeline boundaries", len(errors), "max_abs", max(errors), "jit events", events)
    assert not events


def measured_calls(kernel, paged, spec, device, ragged, *, mixed_kv=False):
    from kernels.sparse_mla.reference import ascendc, sample
    data, x, opts, ref = sample(paged, spec, device, ragged=ragged, mixed_kv=mixed_kv)
    calls = {"ascendc": ascendc(x, opts, paged), "tla": kernel.prepare(**data)}
    errors = {name: assert_reference(call(), ref) for name, call in calls.items()}
    return calls, errors


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("spec", SAMPLES)
def test_run(device, kernels, paged, spec):
    measured_calls(kernels[paged], paged, spec, device, True)


@pytest.mark.parametrize("paged", [False, True])
def test_runner(device, kernels, paged):
    from kernels.sparse_mla.reference import sample
    kernel = kernels[paged]
    runner = kernel.create_runner(max_plans=3)
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    pending = []
    for i, b in enumerate((1, 2, 1, 4, 8, 2, 1, 8, 1, 4)):
        with torch.npu.stream(streams[i % 2]):
            data, _, _, ref = sample(paged, (b, 1, 4096, 64, 512, 4), device, seed=40 + i)
            y = runner(kernel.make_feed(**data))
            pending.append((y, ref))
            assert len(runner.plans) <= 3
    torch.npu.synchronize()
    for y, ref in pending:
        assert_reference(y, ref)
    with torch.npu.stream(streams[0]):
        bound = kernel.prepare(**data)
    with torch.npu.stream(streams[1]), pytest.raises(RuntimeError, match="stream"):
        bound()


@pytest.mark.parametrize("paged, ragged, mixed_kv", [
    pytest.param(False, True, False, id="token-ragged"),
    pytest.param(True, True, False, id="page-ragged"),
    pytest.param(False, False, False, id="token-fixed"),
    pytest.param(True, False, False, id="page-fixed"),
    pytest.param(True, False, True, id="page-mixed-kv"),
])
@pytest.mark.parametrize("spec", SAMPLES)
def test_perf(perf_output, device, kernels, paged, ragged, mixed_kv, spec):
    """Measure all device tasks from the current input. Keep host wall time separate."""
    snapshot = device_snapshot()
    assert snapshot["returncode"] == 0 and not set(snapshot["pids"]) - {str(os.getpid())}, snapshot
    calls, errors = measured_calls(kernels[paged], paged, spec, device, ragged, mixed_kv=mixed_kv)
    results = {
        "spec": spec, "paged": paged, "ragged": ragged, "mixed_kv": mixed_kv, "max_abs": errors, "ascendc": [], "tla":
        []
    }
    for round_id in range(PERF_ROUNDS):
        for name in list(calls)[::1 if round_id % 2 == 0 else -1]:
            stats = profile(calls[name], perf_output / f"{name}-{round_id}.json", PERF_SAMPLES)
            results[name].append(stats)
            save_json(perf_output / "results.json", results)
            assert stats["occupancy_consistent"] and all(
                set(s["pids"]) == {str(os.getpid())} for s in stats["device_snapshots"]), stats["device_snapshots"]

    def duration(name):
        return median(t for run in results[name] for t in run["samples_us"])

    speedup = duration("ascendc") / duration("tla")
    results["speedup"] = speedup
    save_json(perf_output / "results.json", results)
    print(spec, "AscendC", duration("ascendc"), "TLA", duration("tla"), "speedup", speedup)
    assert speedup > MIN_SPEEDUP
