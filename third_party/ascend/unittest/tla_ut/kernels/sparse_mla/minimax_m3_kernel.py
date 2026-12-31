"""Paged sparse MLA with causal page tails and a continuous multi-query pipeline.

Use prepare() to validate and bind once per stream. Calls take either the
original tensors or a new make_feed() of the same layout. Ragged inputs use
device lengths, per-query prefix widths and -1 holes. Empty rows return zero.
"""
from functools import partial
from typing import NamedTuple

import torch
import triton.language.extra.tla as tla
from triton.language.extra.tla import simd, sync
from triton.language.extra.tla.sync import MODE, PIPE
from triton.runtime import driver

from kernels.sparse_mla import common

# Cross-core event ids (0-15). Single ids are semaphores: producers and
# consumers walk the tiles in order, so one id carries the whole sequence.
FLAG_PARTIALS = tla.constexpr(8)  # inter-block, one arrival per participating Vector
FLAG_SCORE_TILE = tla.constexpr(1)  # qk fixpipe produced the score tile
FLAG_SCORE_FREE = tla.constexpr(13)  # vector finished reading the score tile
FLAG_P_TILE = tla.constexpr(2)  # BF16 P tile landed in L1
FLAG_P_FREE = tla.constexpr(6)  # BMM2 finished reading the P tile
FLAG_PV_TILE = tla.constexpr(3)  # pv fixpipe produced the accumulator tile
FLAG_PV_FREE = tla.constexpr(4)  # vector folded the previous pv tile into acc


@partial(tla.jit, do_not_specialize_on_alignment=["IDS", "TABLE", "LENGTHS"],
         do_not_specialize=["TAIL", "S1", "S2", "HEAD_SHIFT", "IDS_STRIDE", "TOPK", "HEAD_JOBS", "SCALE"])
def attention(
    Q,
    QR,
    IDS,
    TABLE,
    KV,
    KR,
    LENGTHS,
    OUT,
    MAX,
    SUM,
    Y,
    TAIL,
    S1,
    S2,
    HEAD_SHIFT,
    IDS_STRIDE,
    TOPK,
    HEAD_JOBS,
    SCALE,
    BM: tla.constexpr,
    SPLITS: tla.constexpr,
    CORES: tla.constexpr,
    FUSED: tla.constexpr,
    RAGGED: tla.constexpr,
):
    BN: tla.constexpr = 128
    VM: tla.constexpr = BM // 2
    # Full waves own complete queries. When the entire grid fits in one wave
    # of groups, consecutive programs share one slot and reduce it in place.
    pid = tla.program_id(0)
    # For complete rows use one continuous tile stream per core.
    STREAM: tla.constexpr = SPLITS == 1
    for job in tla.range(pid, pid + 1 if FUSED or STREAM else HEAD_JOBS + TAIL * SPLITS, CORES):
        if FUSED:
            slot = job // SPLITS
            part = job % SPLITS
            first = part * TOPK // SPLITS
            count = (part + 1) * TOPK // SPLITS - first
        elif SPLITS == 1:
            slot = job
            part = 0
            first = 0
            count = ((HEAD_JOBS - 1 - pid) // CORES + 1) * TOPK
        else:
            # Keep shards of the same output together in the final wave.
            split_id = job - HEAD_JOBS
            part = tla.maximum(split_id, 0) % SPLITS
            slot = tla.select(job < HEAD_JOBS, job, HEAD_JOBS + split_id // SPLITS)
            first = part * TOPK // SPLITS
            count = tla.select(job < HEAD_JOBS, TOPK, (part + 1) * TOPK // SPLITS - first)
        token = slot >> HEAD_SHIFT
        batch = token // S1
        page_offset = batch * (S2 // BN)
        if not RAGGED and not STREAM:
            length = tla.load_scalar(tla.view(LENGTHS + batch, (1, )), bypass_dcache=False)
            visible = length - S1 + token - batch * S1 + 1
        # L1: three 512-wide latent slots, two 64-wide RoPE slots, Q, one P tile.
        q_lat = tla.alloc((32, BM // 16, 16, 16), tla.bfloat16, space=tla.AddressSpace.L1)
        q_rope = tla.alloc((4, BM // 16, 16, 16), tla.bfloat16, space=tla.AddressSpace.L1)
        kv_lat = tla.alloc((3 * 32, BN // 16, 16, 16), tla.bfloat16, space=tla.AddressSpace.L1)
        kv_rope = tla.alloc((2 * 4, BN // 16, 16, 16), tla.bfloat16, space=tla.AddressSpace.L1)
        p = tla.alloc((BN // 16, BM // 16, 16, 16), tla.bfloat16, space=tla.AddressSpace.L1)
        pflat = tla.reshape(p, (BN // 16, BM * 16))
        qk_l0c = tla.alloc((BN // 16, BM // 16, 16, 16), tla.float32, space=tla.AddressSpace.L0C)
        pv_l0c = tla.alloc((512 // 16, BM // 16, 16, 16), tla.float32, space=tla.AddressSpace.L0C)
        score = tla.alloc((VM, BN), tla.float32, space=tla.AddressSpace.UB)
        if SPLITS == 12:
            # Once the barrier publishes all partials, reduction can reuse both PV and acc.
            shared = tla.alloc((2 * VM, 512), tla.float32, space=tla.AddressSpace.UB)
            pv = tla.subview(shared, (0, 0), (VM, 512))
            acc = tla.subview(shared, (VM, 0), (VM, 512))
        else:
            pv = tla.alloc((VM, 512), tla.float32, space=tla.AddressSpace.UB)
            acc = tla.alloc((VM, 512), tla.float32, space=tla.AddressSpace.UB)
        # Keep both correction vectors live while the owner prefetches remote state.
        stats = tla.alloc((256, ), tla.float32, space=tla.AddressSpace.UB)
        maximum = tla.subview(stats, (0, ), (64, ))
        denominator = tla.subview(stats, (64, ), (64, ))
        corrections = tla.subview(stats, (128, ), (128, ))
        if STREAM:
            # With a single page per row the next Softmax finishes before the last PV.
            final_sum = tla.alloc((128, ), tla.float32, space=tla.AddressSpace.UB)
        if not FUSED:
            output = tla.alloc((VM, 512), tla.bfloat16, space=tla.AddressSpace.UB)
        prob = tla.alloc((BN // 16, VM * 16 + 16), tla.bfloat16, space=tla.AddressSpace.UB)

        a = tla.alloc((2 * 128 * BM, ), tla.bfloat16, space=tla.AddressSpace.L0A)
        b = tla.alloc((2 * 128 * 128, ), tla.bfloat16, space=tla.AddressSpace.L0B)
        prob_a = tla.alloc((8, BM // 16, 16, 16), tla.bfloat16, space=tla.AddressSpace.L0A)
        with tla.scope.cube():
            tla.load_gm_to_l1(tla.view(Q + (slot * BM) * 512, (BM, 512)), q_lat)
            tla.load_gm_to_l1(tla.view(QR + (slot * BM) * 64, (BM, 64)), q_rope)
            sync.set_flag(PIPE.MTE2, PIPE.MTE1, 4)
            for event in tla.static_range(2):
                sync.set_flag(PIPE.M, PIPE.MTE1, event)
                sync.set_flag(PIPE.F, PIPE.M, event)
        with tla.scope.vector():
            with tla.scope.simd():
                zero = simd.vdup(0.0, tla.float32)
                neg = simd.vdup(-3.4028234663852886e38, tla.float32)
                simd.vsts(maximum[0], neg)
                simd.vsts(denominator[0], zero)
                for row in tla.range(VM):
                    for col in tla.static_range(8):
                        simd.vsts(acc[row, col * 64], zero)

        # Pipeline tick i: gather i, QK + softmax i-1, PV + rescale i-2.
        # Drain once per stream. The last two ticks are needed even for one tile.
        for i in tla.range(count + 2):
            t = i - 1
            with tla.scope.cube():
                if i < count:
                    lat_next = tla.subview(kv_lat, offsets=((i % 3) * 32, 0, 0, 0), sizes=(32, 8, 16, 16))
                    rope_next = tla.subview(kv_rope, offsets=((i % 2) * 4, 0, 0, 0), sizes=(4, 8, 16, 16))
                    if STREAM:
                        next_slot = pid + i // TOPK * CORES
                        next_token = next_slot >> HEAD_SHIFT
                        page_offset = next_token // S1 * (S2 // BN)
                        batch = next_token // S1
                        pos = next_token * IDS_STRIDE + i % TOPK
                    else:
                        pos = token * IDS_STRIDE + first + i
                    logical = tla.load_scalar(tla.view(IDS + pos, (1, )), bypass_dcache=False)
                    if RAGGED:
                        page = tla.select(logical < 0, -1 - logical, logical)
                    else:
                        page = tla.load_scalar(tla.view(TABLE + page_offset + logical, (1, )), bypass_dcache=False)
                    if i >= 2:
                        sync.wait_flag(PIPE.MTE1, PIPE.MTE2, i % 2)
                    # QK can consume the first 256 columns while the rest arrive.
                    base = KV + page.to(tla.int64) * (BN * 512)
                    if RAGGED:
                        # LENGTHS points to sanitized tail pages in this specialization.
                        if logical < 0:
                            base = LENGTHS + batch.to(tla.int64) * (BN * 512)
                    tla.load_gm_to_l1(tla.view(base, (BN, 256), strides=(512, 1)),
                                      tla.subview(lat_next, (0, 0, 0, 0), (16, 8, 16, 16)))
                    sync.set_flag(PIPE.MTE2, PIPE.MTE1, 2 + i % 2)
                    tla.load_gm_to_l1(tla.view(base + 256, (BN, 256), strides=(512, 1)),
                                      tla.subview(lat_next, (16, 0, 0, 0), (16, 8, 16, 16)))
                    tla.load_gm_to_l1(tla.view(KR + page.to(tla.int64) * (BN * 64), (BN, 64)), rope_next)
                    sync.set_flag(PIPE.MTE2, PIPE.MTE1, i % 2)
                if i >= 1 and i <= count:
                    lat_cur = tla.subview(kv_lat, offsets=((t % 3) * 32, 0, 0, 0), sizes=(32, BN // 16, 16, 16))
                    rope_cur = tla.subview(kv_rope, offsets=((t % 2) * 4, 0, 0, 0), sizes=(4, BN // 16, 16, 16))
                    if t == 0 or (STREAM and t % TOPK == 0):
                        sync.wait_flag(PIPE.MTE2, PIPE.MTE1, 4)
                    sync.wait_flag(PIPE.F, PIPE.M, 0)
                    # Alternate two 32 KiB K banks across four latent fragments and RoPE.
                    for k in tla.static_range(5):
                        bank = (t + k) % 2
                        sync.wait_flag(PIPE.M, PIPE.MTE1, bank)
                        if k < 4:
                            q0 = tla.subview(q_lat, (k * 8, 0, 0, 0), (8, BM // 16, 16, 16))
                            k0 = tla.subview(lat_cur, (k * 8, 0, 0, 0), (8, 8, 16, 16))
                        else:
                            q0, k0 = q_rope, rope_cur
                        qa = tla.reshape(tla.subview(a, (bank * 128 * BM, ), ((128 if k < 4 else 64) * BM, )),
                                         (8 if k < 4 else 4, BM // 16, 16, 16))
                        kb = tla.reshape(tla.subview(b, (bank * 128 * 128, ), ((128 if k < 4 else 64) * 128, )),
                                         (8 if k < 4 else 4, 8, 16, 16))
                        tla.copy_l1_to_l0(q0, qa)
                        if k == 0:
                            sync.wait_flag(PIPE.MTE2, PIPE.MTE1, 2 + t % 2)
                        if k == 2:
                            sync.wait_flag(PIPE.MTE2, PIPE.MTE1, t % 2)
                        tla.copy_l1_to_l0(k0, kb, tla.CopyL1ToL0Params(is_transpose=True))
                        sync.set_flag(PIPE.MTE1, PIPE.M, bank)
                        sync.wait_flag(PIPE.MTE1, PIPE.M, bank)
                        tla.cube.mmad_l0(qa, kb, qk_l0c, m=BM, n=BN, k=128 if k < 4 else 64, clear_accum=k == 0)
                        sync.set_flag(PIPE.M, PIPE.MTE1, bank)
                    sync.set_flag(PIPE.M, PIPE.F, 0)
                    sync.wait_flag(PIPE.M, PIPE.F, 0)
                    if t >= 1:
                        sync.block_wait_flag(MODE.BLOCK, PIPE.F, FLAG_SCORE_FREE)
                    tla.copy_l0c_to_ub(
                        qk_l0c,
                        score,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )
                    sync.set_flag(PIPE.F, PIPE.M, 0)
                    sync.block_set_flag(MODE.BLOCK, PIPE.F, FLAG_SCORE_TILE)
                    if STREAM and i < count and i % TOPK == 0:
                        # Last QK released Q. Prefetch the next Q during the two trailing PVs.
                        sync.set_flag(PIPE.MTE1, PIPE.MTE2, 4)
                        sync.wait_flag(PIPE.MTE1, PIPE.MTE2, 4)
                        qrow = (pid + i // TOPK * CORES) * BM
                        tla.load_gm_to_l1(tla.view(Q + qrow * 512, (BM, 512)), q_lat)
                        tla.load_gm_to_l1(tla.view(QR + qrow * 64, (BM, 64)), q_rope)
                        sync.set_flag(PIPE.MTE2, PIPE.MTE1, 4)
                if t >= 1:
                    # BMM2(t-1): P(t-1) x V(t-1), one 512-wide fixpipe.
                    lat_prev = tla.subview(kv_lat, offsets=(((t - 1) % 3) * 32, 0, 0, 0), sizes=(32, BN // 16, 16, 16))
                    sync.block_wait_flag(MODE.BLOCK, PIPE.MTE1, FLAG_P_TILE)
                    sync.wait_flag(PIPE.F, PIPE.M, 1)
                    if t >= 2:
                        sync.wait_flag(PIPE.M, PIPE.MTE1, 2)
                    tla.copy_l1_to_l0(p, prob_a)
                    if t < count:
                        sync.block_set_flag(MODE.BLOCK, PIPE.MTE1, FLAG_P_FREE)
                    # P stays in L0A while four V bands rotate through L0B.
                    for k in tla.static_range(4):
                        bank = (t + 1 + k) % 2
                        sync.wait_flag(PIPE.M, PIPE.MTE1, bank)
                        v = tla.subview(lat_prev, (k * 8, 0, 0, 0), (8, 8, 16, 16))
                        vb = tla.reshape(tla.subview(b, (bank * 128 * 128, ), (128 * 128, )), (8, 8, 16, 16))
                        band = tla.subview(pv_l0c, (k * 8, 0, 0, 0), (8, BM // 16, 16, 16))
                        tla.copy_l1_to_l0(v, vb)
                        sync.set_flag(PIPE.MTE1, PIPE.M, bank)
                        sync.wait_flag(PIPE.MTE1, PIPE.M, bank)
                        tla.cube.mmad_l0(prob_a, vb, band, m=BM, n=128, k=128, clear_accum=True)
                        sync.set_flag(PIPE.M, PIPE.MTE1, bank)
                    if t < count:
                        sync.set_flag(PIPE.M, PIPE.MTE1, 2)
                    else:
                        # The last V band releases L1 for the next query.
                        sync.set_flag(PIPE.MTE1, PIPE.MTE2, 2)
                        sync.wait_flag(PIPE.MTE1, PIPE.MTE2, 2)
                    sync.set_flag(PIPE.M, PIPE.F, 1)
                    sync.wait_flag(PIPE.M, PIPE.F, 1)
                    if t >= 2 or (not FUSED and job >= CORES):
                        sync.block_wait_flag(MODE.BLOCK, PIPE.F, FLAG_PV_FREE)
                    tla.copy_l0c_to_ub(
                        pv_l0c,
                        pv,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )
                    sync.set_flag(PIPE.F, PIPE.M, 1)
                    sync.block_set_flag(MODE.BLOCK, PIPE.F, FLAG_PV_TILE)
                if i >= 1 and i + 1 < count:
                    sync.set_flag(PIPE.MTE1, PIPE.MTE2, (i + 1) % 2)
            with tla.scope.vector():
                sub = tla.sub_block_id()
                if i >= 1 and i <= count:
                    sync.block_wait_flag(MODE.BLOCK, PIPE.V, FLAG_SCORE_TILE)
                    if STREAM:
                        row_token = (pid + t // TOPK * CORES) >> HEAD_SHIFT
                        pos_v = row_token * IDS_STRIDE + t % TOPK
                        if not RAGGED:
                            batch_v = row_token // S1
                            length_v = tla.load_scalar(tla.view(LENGTHS + batch_v, (1, )), bypass_dcache=False)
                            visible = length_v - S1 + row_token - batch_v * S1 + 1
                        if t % TOPK == 0:
                            with tla.scope.simd():
                                simd.vsts(maximum[0], simd.vdup(-3.4028234663852886e38, tla.float32))
                                simd.vsts(denominator[0], simd.vdup(0.0, tla.float32))
                    else:
                        pos_v = token * IDS_STRIDE + first + t
                    if RAGGED:
                        remaining = tla.load_scalar(tla.view(TABLE + pos_v, (1, )), bypass_dcache=False)
                    else:
                        block = tla.load_scalar(tla.view(IDS + pos_v, (1, )), bypass_dcache=False)
                        remaining = visible - block * BN
                    if t >= 1:
                        sync.wait_flag(PIPE.MTE3, PIPE.V, 0)
                    corr_view = tla.subview(corrections, offsets=((t % 2) * 64, ), sizes=(64, ))
                    with tla.scope.simd():
                        neg = simd.vdup(float('-inf'), tla.float32)
                        scale = simd.vdup(SCALE, tla.float32)
                        limit = simd.vdup(remaining, tla.int32)
                        valid0 = simd.vcmp(simd.vci(0), limit, op=simd.CMP.LT)
                        valid1 = simd.vcmp(simd.vci(64), limit, op=simd.CMP.LT)
                        for row in tla.range(VM):
                            x0 = simd.vmul(simd.vlds(score[row, 0]), scale)
                            x1 = simd.vmul(simd.vlds(score[row, 64]), scale)
                            x0 = simd.vsel(valid0, x0, neg)
                            x1 = simd.vsel(valid1, x1, neg)
                            tile_max = simd.vmax(x0, x1)
                            old_max = simd.vlds(maximum[row], dist=simd.LOAD_DIST.BRC_B32)
                            new_max = simd.vmax(simd.vdupv(simd.vcmax(tile_max)), old_max)
                            alpha = simd.vexpdif(old_max, new_max)
                            p0 = simd.vexpdif(x0, new_max)
                            p1 = simd.vexpdif(x1, new_max)
                            partial_sum = simd.vadd(p0, p1)
                            total = simd.vdupv(simd.vcadd(partial_sum))
                            total = simd.vadd(
                                total, simd.vmul(simd.vlds(denominator[row], dist=simd.LOAD_DIST.BRC_B32), alpha))
                            simd.vsts(maximum[row], new_max, dist='ONEPT_B32')
                            simd.vsts(denominator[row], total, dist='ONEPT_B32')
                            simd.vsts(corr_view[row], alpha, dist='ONEPT_B32')
                            packed, _ = simd.vdintlv(simd.vcvt(p0, tla.bfloat16, round=simd.ROUND.A),
                                                     simd.vcvt(p1, tla.bfloat16, round=simd.ROUND.A))
                            simd.vsstb(packed, prob[0, row * 16], (VM + 1) * 16)
                    if STREAM and (t + 1) % TOPK == 0:
                        with tla.scope.simd():
                            simd.vsts(final_sum[(t % 2) * 64], simd.vlds(denominator[0]))
                    if t < count - 1:
                        sync.block_set_flag(MODE.BLOCK, PIPE.V, FLAG_SCORE_FREE)
                    if t >= 1:
                        sync.block_wait_flag(MODE.BLOCK, PIPE.MTE3, FLAG_P_FREE)
                    sync.set_flag(PIPE.V, PIPE.MTE3, 0)
                    sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
                    tla.copy_ub_to_l1(
                        tla.subview(prob, offsets=(0, 0), sizes=(BN // 16, VM * 16)),
                        tla.subview(pflat, offsets=(0, sub * VM * 16), sizes=(BN // 16, VM * 16)),
                    )
                    if t < count - 1:
                        sync.set_flag(PIPE.MTE3, PIPE.V, 0)
                    sync.block_set_flag(MODE.BLOCK, PIPE.MTE3, FLAG_P_TILE)
                if t >= 1:
                    sync.block_wait_flag(MODE.BLOCK, PIPE.V, FLAG_PV_TILE)
                    corr_prev = tla.subview(corrections, offsets=(((t - 1) % 2) * 64, ), sizes=(64, ))
                    if (STREAM and t % TOPK == 0) or (not STREAM and not FUSED and job < HEAD_JOBS and t == count):
                        with tla.scope.simd():
                            one = simd.vdup(1.0, tla.float32)
                            for row in tla.range(VM):
                                alpha = simd.vlds(corr_prev[row], dist=simd.LOAD_DIST.BRC_B32)
                                if STREAM:
                                    d = simd.vlds(final_sum[((t - 1) % 2) * 64 + row], dist=simd.LOAD_DIST.BRC_B32)
                                else:
                                    d = simd.vlds(denominator[row], dist=simd.LOAD_DIST.BRC_B32)
                                if RAGGED:
                                    zero = simd.vdup(0.0, tla.float32)
                                    nonempty = simd.vcmp(zero, d, op=simd.CMP.LT)
                                    d = simd.vmax(d, simd.vdup(1.0, tla.float32))
                                inv = simd.vdiv(one, d)
                                for col in tla.static_range(0, 512, 128):
                                    lo = simd.vmula(simd.vlds(pv[row, col]), simd.vlds(acc[row, col]), alpha)
                                    hi = simd.vmula(simd.vlds(pv[row, col + 64]), simd.vlds(acc[row, col + 64]), alpha)
                                    if RAGGED:
                                        lo = simd.vsel(nonempty, lo, zero)
                                        hi = simd.vsel(nonempty, hi, zero)
                                    pair, _ = simd.vdintlv(
                                        simd.vcvt(simd.vmul(lo, inv), tla.bfloat16, round=simd.ROUND.A),
                                        simd.vcvt(simd.vmul(hi, inv), tla.bfloat16, round=simd.ROUND.A))
                                    simd.vsts(output[row, col], pair)
                                    if STREAM:
                                        simd.vsts(acc[row, col], simd.vdup(0.0, tla.float32))
                                        simd.vsts(acc[row, col + 64], simd.vdup(0.0, tla.float32))
                        if STREAM:
                            out_row = (pid + (t // TOPK - 1) * CORES) * BM + sub * VM
                            sync.set_flag(PIPE.V, PIPE.MTE3, 0)
                            sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
                            tla.store_ub_to_gm(output, tla.view(Y + out_row * 512, (VM, 512)))
                            sync.set_flag(PIPE.MTE3, PIPE.V, 0)
                            sync.wait_flag(PIPE.MTE3, PIPE.V, 0)
                    else:
                        with tla.scope.simd():
                            # In-place FP32 accumulator: acc = pv + alpha * acc.
                            for row in tla.range(VM):
                                alpha = simd.vlds(corr_prev[row], dist=simd.LOAD_DIST.BRC_B32)
                                for col in tla.static_range(8):
                                    value = simd.vmula(
                                        simd.vlds(pv[row, col * 64]),
                                        simd.vlds(acc[row, col * 64]),
                                        alpha,
                                    )
                                    simd.vsts(acc[row, col * 64], value)
                    sync.block_set_flag(MODE.BLOCK, PIPE.V, FLAG_PV_FREE)
        with tla.scope.vector():
            sub = tla.sub_block_id()
            if SPLITS > 1 and job >= HEAD_JOBS and (not FUSED or SPLITS > 3 or part < 2):
                row_base = (slot - HEAD_JOBS + part * TAIL) * BM + sub * VM
                sync.set_flag(PIPE.V, PIPE.MTE3, 0)
                sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
                tla.store_ub_to_gm(acc, tla.view(OUT + row_base * 512, (VM, 512)))
                tla.store_ub_to_gm(tla.subview(maximum, offsets=(0, ), sizes=(VM, )), tla.view(MAX + row_base, (VM, )))
                tla.store_ub_to_gm(tla.subview(denominator, offsets=(0, ), sizes=(VM, )),
                                   tla.view(SUM + row_base, (VM, )))
            if FUSED:
                # All Vector cores arrive exactly once. Producers publish after
                # stores. The owner arrives after P, with its final PV in flight.
                sync.block_set_flag(MODE.INTER, PIPE.MTE3, FLAG_PARTIALS)
                sync.block_wait_flag(MODE.INTER, PIPE.MTE2, FLAG_PARTIALS)
                if SPLITS > 3:
                    # Assign disjoint output rows to up to eight producers per group.
                    R: tla.constexpr = VM // (8 if SPLITS == 12 else SPLITS)
                    ROWS = TAIL * BM
                    base = slot * BM + sub * VM
                    offset = base + part * R
                    if SPLITS == 12:
                        partial = tla.reshape(tla.subview(shared, (0, 0), (SPLITS * R, 512)), (SPLITS, R, 512))
                    else:
                        partial = tla.reshape(pv, (SPLITS, R, 512))
                    maxima = tla.alloc((SPLITS, VM), tla.float32, space=tla.AddressSpace.UB)
                    sums = tla.alloc((SPLITS, VM), tla.float32, space=tla.AddressSpace.UB)
                    merged = tla.alloc((R, 512), tla.bfloat16, space=tla.AddressSpace.UB)
                    if part < VM // R:
                        tla.load_gm_to_ub(tla.view(MAX + base, (SPLITS, VM), strides=(ROWS, 1)), maxima)
                        tla.load_gm_to_ub(tla.view(SUM + base, (SPLITS, VM), strides=(ROWS, 1)), sums)
                        tla.load_gm_to_ub(tla.view(OUT + offset * 512, (SPLITS, R * 512), strides=(ROWS * 512, 1)),
                                          tla.reshape(partial, (SPLITS, R * 512)))
                        sync.set_flag(PIPE.MTE2, PIPE.V, 6)
                        sync.wait_flag(PIPE.MTE2, PIPE.V, 6)
                        with tla.scope.simd():
                            for r in tla.range(R):
                                row = part * R + r
                                m = simd.vlds(maxima[0, row], dist=simd.LOAD_DIST.BRC_B32)
                                for j in tla.static_range(1, SPLITS):
                                    m = simd.vmax(m, simd.vlds(maxima[j, row], dist=simd.LOAD_DIST.BRC_B32))
                                weights = ()
                                d = simd.vdup(0.0, tla.float32)
                                for j in tla.static_range(SPLITS):
                                    w = simd.vexpdif(simd.vlds(maxima[j, row], dist=simd.LOAD_DIST.BRC_B32), m)
                                    d = simd.vmula(d, w, simd.vlds(sums[j, row], dist=simd.LOAD_DIST.BRC_B32))
                                    weights = weights + (w, )
                                if RAGGED:
                                    zero = simd.vdup(0.0, tla.float32)
                                    nonempty = simd.vcmp(zero, d, op=simd.CMP.LT)
                                    d = simd.vmax(d, simd.vdup(1.0, tla.float32))
                                inv = simd.vdiv(simd.vdup(1.0, tla.float32), d)
                                for c in tla.static_range(0, 512, 128):
                                    lo = simd.vmul(simd.vlds(partial[0, r, c]), weights[0])
                                    hi = simd.vmul(simd.vlds(partial[0, r, c + 64]), weights[0])
                                    for j in tla.static_range(1, SPLITS):
                                        lo = simd.vmula(lo, simd.vlds(partial[j, r, c]), weights[j])
                                        hi = simd.vmula(hi, simd.vlds(partial[j, r, c + 64]), weights[j])
                                    if RAGGED:
                                        lo = simd.vsel(nonempty, lo, zero)
                                        hi = simd.vsel(nonempty, hi, zero)
                                    packed, _ = simd.vdintlv(
                                        simd.vcvt(simd.vmul(lo, inv), tla.bfloat16, round=simd.ROUND.A),
                                        simd.vcvt(simd.vmul(hi, inv), tla.bfloat16, round=simd.ROUND.A))
                                    simd.vsts(merged[r, c], packed)
                        sync.set_flag(PIPE.V, PIPE.MTE3, 0)
                        sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
                        tla.store_ub_to_gm(merged, tla.view(Y + offset * 512, (R, 512)))
                elif part == 2:
                    ROWS = TAIL * BM
                    R: tla.constexpr = VM // 2
                    base_row = slot * BM + sub * VM
                    # First half uses fresh UB. Delay reuse of PV until its last
                    # vector read. The second DMA can overlap first-half reduction.
                    merged = tla.alloc((VM // 2, 512), tla.bfloat16, space=tla.AddressSpace.UB)
                    early = tla.alloc((2, R, 512), tla.float32, space=tla.AddressSpace.UB)
                    late = tla.reshape(pv, (2, R, 512))
                    maxima = tla.alloc((2, VM), tla.float32, space=tla.AddressSpace.UB)
                    sums = tla.alloc((2, VM), tla.float32, space=tla.AddressSpace.UB)
                    tla.load_gm_to_ub(tla.view(MAX + base_row, (2, VM), strides=(ROWS, 1)), maxima)
                    tla.load_gm_to_ub(tla.view(SUM + base_row, (2, VM), strides=(ROWS, 1)), sums)
                    for half in tla.static_range(2):
                        start = half * R
                        offset = base_row + start
                        if half == 0:
                            partial = early
                        else:
                            partial = late
                        tla.load_gm_to_ub(tla.view(OUT + offset * 512, (2, R * 512), strides=(ROWS * 512, 1)),
                                          tla.reshape(partial, (2, R * 512)))
                        sync.set_flag(PIPE.MTE2, PIPE.V, 6)
                        if half == 0:
                            sync.set_flag(PIPE.V, PIPE.MTE2, 6)
                            sync.wait_flag(PIPE.V, PIPE.MTE2, 6)
                        sync.wait_flag(PIPE.MTE2, PIPE.V, 6)
                        with tla.scope.simd():
                            for r in tla.range(R):
                                m0 = simd.vlds(maxima[0, start + r], dist=simd.LOAD_DIST.BRC_B32)
                                m1 = simd.vlds(maxima[1, start + r], dist=simd.LOAD_DIST.BRC_B32)
                                m = simd.vmax(m0, m1)
                                z = simd.vlds(maximum[start + r], dist=simd.LOAD_DIST.BRC_B32)
                                m = simd.vmax(m, z)
                                wz = simd.vexpdif(z, m)
                                wa = simd.vexpdif(m0, m)
                                wb = simd.vexpdif(m1, m)
                                d = simd.vmul(wa, simd.vlds(sums[0, start + r], dist=simd.LOAD_DIST.BRC_B32))
                                d = simd.vmula(d, wb, simd.vlds(sums[1, start + r], dist=simd.LOAD_DIST.BRC_B32))
                                d = simd.vmula(d, wz, simd.vlds(denominator[start + r], dist=simd.LOAD_DIST.BRC_B32))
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
                                    lo = simd.vmula(lo, simd.vlds(acc[start + r, c]), wz)
                                    hi = simd.vmula(hi, simd.vlds(acc[start + r, c + 64]), wz)
                                    if RAGGED:
                                        lo = simd.vsel(nonempty, lo, zero)
                                        hi = simd.vsel(nonempty, hi, zero)
                                    out_pair, _ = simd.vdintlv(
                                        simd.vcvt(simd.vmul(lo, inv), tla.bfloat16, round=simd.ROUND.A),
                                        simd.vcvt(simd.vmul(hi, inv), tla.bfloat16, round=simd.ROUND.A))
                                    simd.vsts(merged[r, c], out_pair)
                        sync.set_flag(PIPE.V, PIPE.MTE3, 0)
                        sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
                        tla.store_ub_to_gm(merged, tla.view(Y + offset * 512, (R, 512)))
                        sync.set_flag(PIPE.MTE3, PIPE.V, 0)
                        sync.wait_flag(PIPE.MTE3, PIPE.V, 0)
            elif not STREAM:
                if job < HEAD_JOBS:
                    sync.set_flag(PIPE.V, PIPE.MTE3, 0)
                    sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
                    tla.store_ub_to_gm(output, tla.view(Y + (slot * BM + sub * VM) * 512, (VM, 512)))
                # Protect output/accumulator reuse locally while Cube starts the next Q.
                sync.set_flag(PIPE.MTE3, PIPE.V, 0)
                sync.wait_flag(PIPE.MTE3, PIPE.V, 0)
        with tla.scope.cube():
            for event in tla.static_range(2):
                sync.wait_flag(PIPE.M, PIPE.MTE1, event)
                sync.wait_flag(PIPE.F, PIPE.M, event)
            if STREAM or FUSED or job + CORES >= HEAD_JOBS + TAIL * SPLITS:
                sync.block_wait_flag(MODE.BLOCK, PIPE.F, FLAG_PV_FREE)


def _check_indices(indices, table, batch, length, capacity, pages, seq_lens):
    """Optional setup check, including per-query causality and cross-batch slots."""
    ids = indices.detach().cpu().long().view(batch, length, -1)
    ordered = ids.sort(-1).values
    if (ordered[..., 1:] == ordered[..., :-1]).any():
        raise ValueError("Duplicate sparse indices")
    live = seq_lens.detach().cpu().long()
    if (live > capacity).any() or (live < length).any():
        raise ValueError("KV length must lie between query length and table capacity")
    visible = live[:, None, None] - length + 1 + torch.arange(length)[None, :, None]
    if (ids < 0).any() or (ids * 128 >= visible).any():
        raise ValueError("Invalid or future logical page")
    physical = table.detach().cpu()[torch.arange(capacity // 128)[None, :] * 128 < live[:, None]]
    if (physical < 0).any() or (physical >= pages).any():
        raise ValueError("Invalid physical page")


class Feed(NamedTuple):
    layout: tuple
    tensors: tuple


def make_feed(query, query_rope, kv, indices, *, key_rope, block_table, seq_lens=None, scale=1.0 / 24,
              check_indices=True, padded=False, actual_seq_q=None, actual_seq_kv=None, topk_lengths=None):
    """Check metadata. Only explicit validation synchronizes NPU index values."""
    b, s1, h, topk = common.check_shape(query, query_rope, kv, indices, scale, kv_rank=3)
    ragged = padded or any(x is not None for x in (actual_seq_q, actual_seq_kv, topk_lengths))
    if key_rope is None or block_table is None or block_table.ndim != 2 or block_table.size(0) != b:
        raise ValueError("Expected paged RoPE and a [batch, logical_pages] table")
    if key_rope.dtype != query.dtype:
        raise TypeError("RoPE and query dtypes must match")
    pages = kv.shape[0]
    s2 = block_table.shape[1] * 128
    if not pages or kv.shape != (pages, 128, 512) or key_rope.shape != (pages, 128, 64):
        raise ValueError("Expected page size 128, latent 512 and RoPE 64")
    max_k = 2047 if ragged else min(2047, (s2 - s1) // 128)
    if not s2 or block_table.dtype != torch.int32 or not 1 <= topk <= max_k:
        raise ValueError("Invalid page table dtype or selection count")
    device = common.check_storage(query, s2, indices, query_rope, kv, key_rope, block_table)
    if ragged:
        if actual_seq_kv is not None and seq_lens is not None:
            raise ValueError("Provide either seq_lens or actual_seq_kv")
        live = seq_lens if actual_seq_kv is None else actual_seq_kv
        meta = common.metadata(query, indices, s2, actual_seq_q, live, topk_lengths, check_indices, block_table, pages)
        tensors = (query, query_rope, indices, block_table, kv, key_rope, *meta)
        return Feed((device, b, s1, h, s2, topk, float(scale), indices.dtype, pages), tensors)
    if seq_lens is None:
        seq_lens = torch.full((b, ), s2, device=device, dtype=torch.int32)
    if (seq_lens.shape != (b, ) or seq_lens.device != device or seq_lens.dtype != torch.int32
            or not seq_lens.is_contiguous()):
        raise ValueError("Expected contiguous int32 KV lengths [B] on the input NPU")
    if check_indices:
        _check_indices(indices, block_table, b, s1, s2, kv.shape[0], seq_lens)
    args = (query, query_rope, indices, block_table, kv, key_rope, seq_lens)
    return Feed((device, b, s1, h, s2, topk, float(scale), indices.dtype), args)


def prepare(query, query_rope, kv, indices, **options):
    """Create a stream-local forward. Supply actual_seq_q, actual_seq_kv, topk_lengths or padded=True for ragged rows."""
    return _bind(make_feed(query, query_rope, kv, indices, **options))


def create_runner(max_plans=8):
    """Cache per-stream launchers across dynamic shapes without retaining past inputs."""
    return common.Runner(_bind, Feed, max_plans)


def _bind(initial, keep_inputs=True):
    return common.bind(attention, initial, keep_inputs, paged=True)


def prewarm_tla(device):
    """Populate TLA's disk cache without executing kernels on placeholder inputs."""
    cores = driver.active.utils.get_device_properties(device)["num_aicore"]

    def bf(*shape):
        return torch.empty(shape, device=device, dtype=torch.bfloat16)

    # Cover separate tails and every co-resident reduction width.
    for h in (16, 32, 64):
        jobs = [(cores, 5), (cores // 2, 5), (cores + 2, 5)]
        if h == 64:
            jobs.extend([(2, 5), (1, 8), (1, 16), (1, 64)])
        for n, k in jobs:
            b, s = 1, n
            pages = k + 1 + s // 128
            table = torch.empty((b, pages), device=device, dtype=torch.int32)
            ids = torch.empty((1, n, k), device=device, dtype=torch.int32)
            for padded in (False, True):
                prepare(bf(b, s, h, 512), bf(b, s, h, 64), bf(b * pages, 128, 512), ids,
                        key_rope=bf(b * pages, 128, 64), block_table=table, padded=padded, check_indices=False)
