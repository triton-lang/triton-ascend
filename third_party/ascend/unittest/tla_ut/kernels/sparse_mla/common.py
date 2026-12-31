"""Shared single-stream launchers, merge and device metadata for the two MLA kernels."""
import math
from collections import OrderedDict
from functools import partial

import torch
import triton.language.extra.tla as tla
from triton.language.extra.tla import simd
from triton.runtime import driver


@partial(tla.jit, do_not_specialize=["S", "N", "K", "PITCH", "TASKS"],
         do_not_specialize_on_alignment=["Ids", "Qlen", "Klen", "Width"])
def _pack_tokens(Ids, Qlen, Klen, Width, Packed, S, N, K, PITCH, TASKS, CORES: tla.constexpr):
    with tla.scope.vector():
        for tile in tla.range(tla.program_id(0), TASKS, CORES):
            row = tile // (PITCH // 128)
            start = tile % (PITCH // 128) * 128
            b = row // S
            q = tla.load_scalar(tla.view(Qlen + b, (1, )))
            n = tla.load_scalar(tla.view(Klen + b, (1, )))
            w = tla.load_scalar(tla.view(Width + row, (1, )))
            end = tla.select(row % S < q, w, 0)
            count = tla.minimum(128, K - start)
            src = tla.alloc((128, ), tla.int32, space=tla.AddressSpace.UB)
            packed = tla.alloc((256, ), tla.int32, space=tla.AddressSpace.UB)
            tla.load_gm_to_ub(tla.view(Ids + row * K + start, (count, )), tla.subview(src, (0, ), (count, )))
            with tla.scope.simd():
                lo = simd.vdup(b * N, tla.int32)
                hi = simd.vdup(b * N + n, tla.int32)
                limit = simd.vdup(end - start, tla.int32)
                for j in tla.static_range(0, 128, 64):
                    ids = simd.vlds(src[j])
                    valid = simd.vcmp(simd.vci(j), limit, op=simd.CMP.LT)
                    valid = simd.pand(valid, simd.vcmp(ids, lo, op=simd.CMP.GE))
                    valid = simd.pand(valid, simd.vcmp(ids, hi, op=simd.CMP.LT))
                    simd.vsts(packed[j], simd.vsel(valid, ids, lo))
                    simd.vsts(packed[128 + j], simd.vsel(valid, simd.vdup(1, tla.int32), simd.vdup(0, tla.int32)))
            base = row * (PITCH * 2) + start
            tla.store_ub_to_gm(tla.subview(packed, (0, ), (128, )), tla.view(Packed + base, (128, )))
            tla.store_ub_to_gm(tla.subview(packed, (128, ), (128, )), tla.view(Packed + base + PITCH, (128, )))


@partial(tla.jit, do_not_specialize=["S", "N", "K", "PAGES", "PHYS", "ROWS", "TASKS"],
         do_not_specialize_on_alignment=["Ids", "Qlen", "Klen", "Width", "Table"])
def _pack_pages(Ids, Qlen, Klen, Width, Table, KV, Packed, Limits, Last, S, N, K, PAGES, PHYS, ROWS, TASKS,
                CORES: tla.constexpr):
    with tla.scope.vector():
        for job in tla.range(tla.program_id(0), TASKS, CORES):
            chunks = (K + 7) // 8
            if job < ROWS * chunks:
                row = job // chunks
                start = job % chunks * 8
                b = row // S
                q = tla.load_scalar(tla.view(Qlen + b, (1, )))
                n = tla.load_scalar(tla.view(Klen + b, (1, )))
                width = tla.load_scalar(tla.view(Width + row, (1, )))
                for i in tla.range(start, tla.minimum(K, start + 8)):
                    pos = row * K + i
                    logical = tla.load_scalar(tla.view(Ids + pos, (1, )))
                    live = (row % S < q) & (i < width) & (logical >= 0) & (logical < PAGES)
                    index = tla.select(live, logical, 0)
                    page = tla.load_scalar(tla.view(Table + b * PAGES + index, (1, )))
                    remaining = n - q + row % S + 1 - index * 128
                    valid = live & (remaining > 0) & (page >= 0) & (page < PHYS)
                    addr = tla.select(index * 128 + 128 > n, -1 - page, page)
                    tla.store_scalar(tla.view(Packed + pos, (1, )), tla.select(valid, addr, -1))
                    tla.store_scalar(tla.view(Limits + pos, (1, )), tla.select(valid, tla.minimum(128, remaining), 0))
            else:
                # Copy only the live prefix. Never let an unwritten NaN enter PV.
                part = job - ROWS * chunks
                b = part // 8
                n = tla.load_scalar(tla.view(Klen + b, (1, )))
                last = tla.maximum(0, n - 1) // 128
                page = tla.load_scalar(tla.view(Table + b * PAGES + last, (1, )))
                offset = part % 8 * 8192
                length = tla.minimum(8192, (n - last * 128) * 512 - offset)
                buf = tla.alloc((8192, ), tla.bfloat16, space=tla.AddressSpace.UB)
                tla.fill(buf, 0)
                if length > 0 and page >= 0 and page < PHYS:
                    src = KV + page.to(tla.int64) * 65536 + offset
                    tla.load_gm_to_ub(tla.view(src, (length, )), tla.subview(buf, (0, ), (length, )))
                tgt = Last + b.to(tla.int64) * 65536 + offset
                tla.store_ub_to_gm(buf, tla.view(tgt, (8192, )))


def check_shape(query, query_rope, kv, indices, scale, *, kv_rank):
    if query.ndim != 4 or kv.ndim != kv_rank or indices.ndim not in (2, 3):
        raise ValueError("Invalid query, KV or index rank")
    if not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("Scale must be finite and representable as FP32")
    b, s1, h, d = query.shape
    sq = b * s1
    if not (b and s1 and h in (16, 32, 64, 128) and d == 512 and query_rope.shape == (b, s1, h, 64)):
        raise ValueError("Expected nonempty BSND MLA queries with 16/32/64/128 heads")
    topk = indices.shape[-1]
    if indices.dtype != torch.int32 or indices.shape not in ((sq, topk), (1, sq, topk)):
        raise ValueError("Expected one int32 index row per query")
    return b, s1, h, topk


def check_storage(query, kv_capacity, indices, *tensors):
    b = query.shape[0]
    tensors = (query, *tensors, indices)
    if query.numel() >= 2**31 or indices.numel() >= 2**31 or b * kv_capacity >= 2**31:
        raise ValueError("Input dimensions exceed kernel offset range")
    if any(t.dtype != torch.bfloat16 for t in tensors[:3]):
        raise TypeError("Expected BF16 Q, Q_RoPE and KV")
    device = query.device
    if device.type != 'npu' or any(t.device != device or not t.is_contiguous() for t in tensors):
        raise ValueError("Use contiguous tensors on a single NPU")
    if torch.npu.current_device() != device.index:
        raise ValueError("Select the query NPU before preparing and calling attention")

    if any(t.data_ptr() % 32 for t in tensors if t.dtype == torch.bfloat16):
        raise ValueError("BF16 storage must be 32-byte aligned")
    return device


def metadata(query, indices, capacity, qlen, klen, widths, check, table=None, pages=0):
    """Validate once, outside capture. Value changes between launches are device-resident."""
    b, s = query.shape[:2]
    k = indices.size(-1)

    def field(x, shape, default):
        if x is None:
            return torch.full(shape, default, device=query.device, dtype=torch.int32)
        if x.device != query.device or x.dtype != torch.int32 or x.shape != shape or not x.is_contiguous():
            raise ValueError(f"Expected contiguous int32 {shape} on {query.device}")
        return x

    q = field(qlen, (b, ), s)
    n = field(klen, (b, ), capacity)
    w = field(widths, (b, s), k)
    if check:
        nq, nk, width = (x.detach().cpu().long() for x in (q, n, w))
        if ((nq < 0) | (nq > s) | (nk < 0) | (nk > capacity)).any():
            raise ValueError("Invalid query or KV lengths")
        if ((width < 0) | (width > k)).any():
            raise ValueError("Invalid TopK prefix")
        row = torch.arange(s)[None, :]
        ids = indices.detach().cpu().long().reshape(b, s, k)
        active = (row < nq[:, None]).unsqueeze(-1) & (torch.arange(k) < width.unsqueeze(-1))
        selected = ids.masked_fill(~active, -1).sort(-1).values
        if ((selected[..., 1:] == selected[..., :-1]) & (selected[..., 1:] != -1)).any():
            raise ValueError("Duplicate sparse index")
        if table is None:
            low = (torch.arange(b) * capacity)[:, None, None]
            high = low + nk[:, None, None]
        else:
            if (nq > nk).any():
                raise ValueError("Causal Q length exceeds KV length")
            physical = table.cpu()[torch.arange(capacity // 128) * 128 < nk[:, None]]
            if ((physical < 0) | (physical >= pages)).any():
                raise ValueError("Invalid active physical page")
            low = 0
            high = ((nk - nq)[:, None] + row + 128).unsqueeze(-1) // 128
        if ((selected != -1) & ((selected < low) | (selected >= high))).any():
            raise ValueError("Invalid or invisible sparse index")
    return q, n, w


def ceildiv(n, d):
    return (n + d - 1) // d


def _bind_metadata(args, capacity, paged):
    """Preallocate metadata once per plan. Leave the caller's KV cache untouched."""
    vectors = driver.active.utils.get_device_properties(args[0].device)['num_vectorcore']
    query, qr, ids = args[:3]
    b, s = query.shape[:2]
    rows, k = b * s, ids.size(-1)
    if paged:
        table, kv = args[3:5]
        last = kv.new_empty((b, 128, 512))
        packed = torch.empty_like(ids)
        limits = torch.empty_like(ids)
        tasks = rows * ceildiv(k, 8) + b * 8
        grid = (min(tasks, vectors), 1, 1)
        tail = (packed, limits, last, s, capacity, k, capacity // 128, kv.size(0), rows, tasks, vectors)
        fn = _pack_pages.warmup(ids, *args[-3:], table, kv, *tail, grid=grid)[grid]

        def refresh(t):
            fn(t[2], *t[-3:], t[3], t[4], *tail)
            return t[0], t[1], packed, limits, t[4], t[5], last

        return (query, qr, packed, limits, kv, args[5], last), refresh

    pitch = ceildiv(k, 128) * 128
    if rows * pitch * 2 >= 2**31:
        raise ValueError("Packed sparse indices exceed int32 offsets")
    packed = ids.new_empty((rows, pitch * 2))
    tasks = rows * (pitch // 128)
    tail = (packed, s, capacity, k, pitch, tasks, vectors)
    grid = (min(tasks, vectors), 1, 1)
    fn = _pack_tokens.warmup(ids, *args[-3:], *tail, grid=grid)[grid]

    def refresh(t):
        fn(t[2], *t[-3:], *tail)
        return t[0], t[1], packed, t[3]

    return (query, qr, packed, args[3]), refresh


@partial(tla.jit, do_not_specialize=["ROWS", "OFFSET"])
def _merge(ACC, MAX, SUM, Y, ROWS, SPLITS: tla.constexpr, R: tla.constexpr, OFFSET, RAGGED: tla.constexpr):
    # Merge unnormalized FP32 numerators with a common softmax maximum.
    with tla.scope.vector():
        start = tla.program_id(0) * R
        partial = tla.alloc((SPLITS, R, 512), tla.float32, space=tla.AddressSpace.UB)
        maxima = tla.alloc((SPLITS, R), tla.float32, space=tla.AddressSpace.UB)
        sums = tla.alloc((SPLITS, R), tla.float32, space=tla.AddressSpace.UB)
        output = tla.alloc((R, 512), tla.bfloat16, space=tla.AddressSpace.UB)
        tla.load_gm_to_ub(tla.view(MAX + start, (SPLITS, R), strides=(ROWS, 1)), maxima)
        tla.load_gm_to_ub(tla.view(SUM + start, (SPLITS, R), strides=(ROWS, 1)), sums)
        tla.load_gm_to_ub(tla.view(ACC + start * 512, (SPLITS, R * 512), strides=(ROWS * 512, 1)),
                          tla.reshape(partial, (SPLITS, R * 512)))
        with tla.scope.simd():
            for r in tla.range(R):
                a = simd.vlds(maxima[0, r], dist=simd.LOAD_DIST.BRC_B32)
                b = simd.vlds(maxima[1, r], dist=simd.LOAD_DIST.BRC_B32)
                m = simd.vmax(a, b)
                if SPLITS == 3:
                    z = simd.vlds(maxima[2, r], dist=simd.LOAD_DIST.BRC_B32)
                    m = simd.vmax(m, z)
                    wz = simd.vexpdif(z, m)
                wa = simd.vexpdif(a, m)
                wb = simd.vexpdif(b, m)
                d = simd.vmul(wa, simd.vlds(sums[0, r], dist=simd.LOAD_DIST.BRC_B32))
                d = simd.vmula(d, wb, simd.vlds(sums[1, r], dist=simd.LOAD_DIST.BRC_B32))
                if SPLITS == 3:
                    d = simd.vmula(d, wz, simd.vlds(sums[2, r], dist=simd.LOAD_DIST.BRC_B32))
                if RAGGED:
                    zero = simd.vdup(0.0, tla.float32)
                    nonempty = simd.vcmp(zero, d, op=simd.CMP.LT)
                    d = simd.vmax(d, simd.vdup(1.0, tla.float32))
                inv = simd.vdiv(simd.vdup(1.0, tla.float32), d)
                for c in tla.static_range(0, 512, 128):
                    lo = simd.vmul(simd.vlds(partial[0, r, c]), wa)
                    hi = simd.vmul(simd.vlds(partial[0, r, c + 64]), wa)
                    lo = simd.vmula(lo, simd.vlds(partial[1, r, c]), wb)
                    hi = simd.vmula(hi, simd.vlds(partial[1, r, c + 64]), wb)
                    if SPLITS == 3:
                        lo = simd.vmula(lo, simd.vlds(partial[2, r, c]), wz)
                        hi = simd.vmula(hi, simd.vlds(partial[2, r, c + 64]), wz)
                    if RAGGED:
                        lo = simd.vsel(nonempty, lo, zero)
                        hi = simd.vsel(nonempty, hi, zero)
                    packed, _ = simd.vdintlv(simd.vcvt(simd.vmul(lo, inv), tla.bfloat16, round=simd.ROUND.A),
                                             simd.vcvt(simd.vmul(hi, inv), tla.bfloat16, round=simd.ROUND.A))
                    simd.vsts(output[r, c], packed)
        tla.store_ub_to_gm(output, tla.view(Y + (OFFSET + start) * 512, (R, 512)))


def bind(attention, initial, keep_inputs, *, paged):
    feed_type = type(initial)
    args = initial.tensors
    query = args[0]
    device, b, s1, h, s2, topk, scale, index_dtype, *extra = initial.layout
    ragged = bool(extra)
    if ragged:
        args, refresh = _bind_metadata(args, s2, paged)
    sq = b * s1
    props = driver.active.utils.get_device_properties(device)
    cores = props['num_aicore']
    if cores <= 0 or props['num_vectorcore'] != 2 * cores:
        raise ValueError("Expected two vector cores per cube")
    bm = min(h, 64)
    jobs = sq * h // bm
    # Only split the last incomplete wave. Fused groups must fit one wave.
    tail = jobs % cores
    tiles = topk if paged else ceildiv(topk, 128)
    splits = min(3, cores // tail) if tail and tiles >= 4 else 1
    # Use idle cores for wider groups, retaining at least two pages per producer.
    if paged and bm == 64 and jobs * 4 <= cores and topk >= 8:
        splits = 8 if jobs * 8 <= cores and topk >= 16 else 4
        if jobs * 12 <= cores and topk >= 48:
            splits = 12
    # For a single wave of four sparse tiles a second launch costs more than it saves.
    if not paged and jobs < cores and tiles == 4 and splits == 2:
        splits = 1
    whole = jobs - tail if splits > 1 else jobs
    grid = (min(cores, jobs + tail * (splits - 1)), 1, 1)
    fused = splits >= 3 and whole == 0 and bm == 64
    if paged:
        cfg = (jobs - whole, s1, s2, int(h > bm), topk, topk, whole, scale, bm, splits, cores, fused, ragged)
    else:
        masked = 2 if ragged else index_dtype == torch.int32
        pitch = tiles * 128 if ragged else topk
        bn = 64 if topk <= 64 else 128
        cfg = (jobs - whole, int(h > bm), pitch, tiles, whole, scale, masked, bm, splits, cores, fused, bn)
    options = dict(
        sanitize_overflow=False,
        enable_auto_bind_sub_block=False,
        enable_preload=False,
        unit_flag=False,
        sync_solver=True,
        npuir_extra_options=("--enable-lib-call-no-inline=false", "--enable-optimized-metaop=true"),
    )
    if splits > 1:
        rows = tail * bm
        shape = (2 if fused and splits == 3 else splits, rows)
        acc = torch.empty((*shape, 512), dtype=torch.float32, device=device)
        mx = torch.empty(shape, dtype=torch.float32, device=device)
        scratch = (acc, mx, torch.empty_like(mx))
    else:
        scratch = (None, None, None)
    separate = splits > 1 and not fused
    if separate:
        r = 16
        # tail * splits <= cores, BM <= 64, so a single vector wave suffices.
        merge_grid = (rows // r, 1, 1)
        merge_args = (rows, splits, r, whole * bm, ragged)
        merge = _merge.warmup(*scratch, query, *merge_args, grid=merge_grid, **options)[merge_grid]
    # Bind launchers once. No JIT dispatch, cached index values or reused output on call.
    main = attention.warmup(*args, *scratch, query, *cfg, grid=grid, **options)[grid]

    current_stream = driver.active.get_current_stream
    stream = current_stream()
    layout = initial.layout

    def forward(current=initial if keep_inputs else None):
        """Pass a prepared feed to change storage, or update the initial tensors in place."""
        if not isinstance(current, feed_type) or current.layout != layout:
            raise ValueError("Layout changed. Prepare a new forward for this shape and scale")
        if current_stream() != stream:
            raise RuntimeError("Prepare a separate forward on each NPU stream")
        y = torch.empty_like(current.tensors[0])
        handles = refresh(current.tensors) if ragged else current.tensors
        main(*handles, *scratch, y, *cfg, stream=stream)
        if separate:
            merge(*scratch, y, *merge_args, stream=stream)
        return y

    return forward


class Runner:
    """Bounded eager plan cache. Use a dedicated prepare() plan for each captured graph."""

    def __init__(self, build, feed_type, max_plans):
        if max_plans < 1:
            raise ValueError("Expected at least one workspace")
        self.build = build
        self.feed_type = feed_type
        self.max_plans = max_plans
        self.plans = OrderedDict()

    def __call__(self, current):
        if not isinstance(current, self.feed_type):
            raise TypeError("Pass a feed from this attention module")
        stream = torch.npu.current_stream()
        if stream.device != current.tensors[0].device:
            raise ValueError("Wrong current NPU")
        key = (current.layout, stream.npu_stream)
        plan = self.plans.get(key)
        if plan is None:
            plan = self.build(current, keep_inputs=False)
            self.plans[key] = plan
            if len(self.plans) > self.max_plans:
                self.plans.popitem(last=False)
        else:
            self.plans.move_to_end(key)
        return plan(current)
