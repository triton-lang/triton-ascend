"""Ascend C-aligned FlashMLA BF16 sparse prefill kernel in TLA.

Matches deepseek-ai/FlashMLA@98cea922 (BN64, 1C2V, H64/H128, Dqk=Dv=512):
- Explicit manual intra-core & cross-core synchronization (--disable-hivm-auto-inject-sync=true):
  * AIC: 8 hardware L0 buffer tokens (L0A 0..3, L0B 4..7), L1 Q double-buffer events,
    per-slot cross-core flags on target hardware pipes (MTE1, FIX), optional UnitFlag.
  * AIV: hardware UB buffer tokens (RAW_INDICES=0, PROCESSED_INDICES=1, FINAL_LOGITS_LSE=2..3,
    O_ACCUM=4..7, GATHERED_KV=24..25, KV_IN_NZ=28, P_NZ=29, OUT_BF16=30..31),
    cross-core waits on hardware pipes (V, MTE3) and SSBuffer 64-bit vote on S.
- QK Fixpipe NZ2NZ + ROW_SPLIT -> grouped NZ softmax (8 heads x 16 cols, vcgmax,
  deferred vcgadd in final LSE, vcvt part_even/part_odd + vor -> contiguous NZ BF16 P).
- Hoisted attn_sink load (once at kernel start), vectorized 32-head LSE/denorm VF,
  128-col BF16 O epilogue (4 MTE3 stores per query with 2+2 / 3+1 stage split).
"""
import triton.language as tl
import triton.language.extra.tla as tla
from triton.runtime import driver

# Cross-core flag IDs (0..15), matching FlashMLA config.h::CrossCoreFlags
CC_UBUF_P = tl.constexpr(0)  # C->V: full, V->C: empty
CC_L1_S = tl.constexpr(1)  # V->C: full, C->V: empty
CC_SSBUF = tl.constexpr(2)  # V->C & C->V vote handshake (PIPE_S)
CC_O_FRAG = tl.constexpr(4)  # C->V: full, V->C: empty (1 scratch frag)
CC_O_ACCUM_BASE = tl.constexpr(5)  # 5..8: 4 independent O accumulator fragments
CC_L1_KV_BASE = tl.constexpr(9)  # 9..12: 4 independent L1 KV slots

# Hardware buffer token IDs (get_buf / rls_buf, 0..31)
# Cube:
BUF_L0A_BASE = tl.constexpr(0)  # 0..3
BUF_L0B_BASE = tl.constexpr(4)  # 4..7
# Vector:
BUF_RAW_INDICES = tl.constexpr(0)
BUF_PROC_INDICES = tl.constexpr(1)
BUF_FINAL_LSE_BASE = tl.constexpr(2)  # 2..3
BUF_O_ACCUM_BASE = tl.constexpr(4)  # 4..7
BUF_GATHERED_BASE = tl.constexpr(24)  # 24..25
BUF_KV_NZ = tl.constexpr(28)
BUF_P_NZ = tl.constexpr(29)
BUF_OUT_BF16_BASE = tl.constexpr(30)  # 30..31

# Intra-core event IDs (0..7)
# Cube:
EV_L1_Q_BASE = tl.constexpr(0)  # 0..1 (MTE1 <-> MTE2)
EV_L0C_O = tl.constexpr(0)  # M <-> FIX (PV accumulator rebase / legacy)
EV_L0C_P_BASE = tl.constexpr(1)  # 1 (M <-> FIX for QK score)
EV_L0C_O_FRAG = tl.constexpr(2)  # 2..5 (per-fragment M <-> FIX for PV tail -> next PV0)
# Vector:
EV_ATTN_SINK = tl.constexpr(0)  # MTE2 -> V (once at startup)
EV_S_FULL = tl.constexpr(0)  # V -> MTE3 (P_NZ ready)
EV_DELTA_FULL = tl.constexpr(0)  # V -> S (max_delta ready)


@tla.jit
def flashmla_ascendc_prefill(
    Q,
    KV,
    IDS,
    SINK,
    OUT,
    MAX,
    LSE,
    SQ: tl.constexpr,
    H: tl.constexpr,
    SKV: tl.constexpr,
    TOPK: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    IS: tl.constexpr,
    SCALE: tl.constexpr,
    CORES: tl.constexpr,
    HAS_SINK: tl.constexpr,
    GATHER_UNROLL: tl.constexpr,
    USE_UNIT_FLAG: tl.constexpr,
    USE_PAIRED_PACK: tl.constexpr,
    USE_REORDER_GATHER: tl.constexpr,
    DOUBLE_QK_L0C: tl.constexpr,
    USE_MMAD_DIR: tl.constexpr,
    USE_PER_FRAG_O: tl.constexpr,
    Q_L2_HINT: tl.constexpr,
):
    TILES: tl.constexpr = TOPK // 64
    HEAD_TILES: tl.constexpr = H // 64
    INDEX_BLOCK: tl.constexpr = 640 if TOPK % 640 == 0 else TOPK
    INDEX_TILES: tl.constexpr = INDEX_BLOCK // 64
    # Each vld2 consumes 128 indices, including the final partial chunk.
    INDEX_CHUNKS: tl.constexpr = (INDEX_BLOCK + 127) // 128
    RAW_ALLOC: tl.constexpr = INDEX_CHUNKS * 128
    # Keep processed smaller/larger indices live across overlapping queries
    INDEX_SLOTS: tl.constexpr = 5 if TILES < 4 else 2
    FACTOR_SLOTS: tl.constexpr = 3 if TILES == 1 else 2

    pid = tl.program_id(0)
    jobs = tl.cdiv(SQ * HEAD_TILES - pid, CORES)
    total_ticks = jobs * TILES

    # ===== L1 Banked Arena (512 KiB, exact Ascend C layout) =====
    l1 = tla.alloc((256 * 1024, ), tl.bfloat16, space="l1")
    q_lo = tla.reshape(tla.subview(l1, (0, ), (32 * 1024, )), (64, 2, 16, 16))
    kv_lo_buf = tla.subview(l1, (32 * 1024, ), (64 * 1024, ))
    p_l1 = tla.reshape(tla.subview(l1, (126 * 1024, ), (4096, )), (4, 4, 16, 16))
    kv_hi_buf = tla.subview(l1, (144 * 1024, ), (64 * 1024, ))
    q_hi = tla.reshape(tla.subview(l1, (224 * 1024, ), (32 * 1024, )), (64, 2, 16, 16))

    kv_lo = tla.reshape(kv_lo_buf, (128, 2, 16, 16))
    kv_hi = tla.reshape(kv_hi_buf, (128, 2, 16, 16))
    kv_lo_flat = tla.reshape(kv_lo_buf, (128, 512))
    kv_hi_flat = tla.reshape(kv_hi_buf, (128, 512))
    p_l1_flat = tla.reshape(p_l1, (4, 1024))

    # ===== L0A / L0B (4 slots x 64x128 = 64 KiB each) & L0C =====
    l0a = tla.alloc((32, 4, 16, 16), tl.bfloat16, space="l0a")
    l0b = tla.alloc((32, 4, 16, 16), tl.bfloat16, space="l0b")
    l0b_pv = tla.reshape(l0b, (16, 8, 16, 16))
    pv_l0c = tla.alloc((32, 4, 16, 16), tl.float32, space="l0c")
    QK_L0C_SLOTS: tl.constexpr = 2 if DOUBLE_QK_L0C else 1
    qk_l0c = tla.alloc((4 * QK_L0C_SLOTS, 4, 16, 16), tl.float32, space="l0c")

    # ===== UB Buffers (~220 KiB total <= 248 KiB) =====
    scores_nz = tla.alloc((4, 2, 16, 16), tl.float32, space="ub")
    scores_flat = tla.reshape(scores_nz, (2048, ))
    p_nz = tla.alloc((4, 512), tl.bfloat16, space="ub")
    p_nz_flat = tla.reshape(p_nz, (2048, ))

    accumulated = tla.alloc((128, 128), tl.float32, space="ub")
    partial = tla.alloc((32, 128), tl.float32, space="ub")
    out_bf16 = tla.alloc((64, 128), tl.bfloat16, space="ub")

    gathered = tla.alloc((64, 512), tl.bfloat16, space="ub")
    packed = tla.alloc((32, 528), tl.bfloat16, space="ub")

    raw_indices = tla.alloc((RAW_ALLOC, ), tl.int32, space="ub")
    pair_offsets = tla.alloc((RAW_ALLOC // 2, ), tl.int32, space="ub")
    pair_strides = tla.alloc((RAW_ALLOC // 2, ), tl.int32, space="ub")
    smaller_indices = tla.alloc((INDEX_SLOTS * (RAW_ALLOC // 2), ), tl.int32, space="ub")
    larger_indices = tla.alloc((INDEX_SLOTS * (RAW_ALLOC // 2), ), tl.int32, space="ub")

    row_max = tla.alloc((2 * 64, ), tl.float32, space="ub")
    row_max_for_o = tla.alloc((2 * 64, ), tl.float32, space="ub")
    row_sum = tla.alloc((2 * 4 * 64, ), tl.float32, space="ub")
    row_rescale = tla.alloc((4 * 64, ), tl.float32, space="ub")
    row_denorm = tla.alloc((FACTOR_SLOTS * 64, ), tl.float32, space="ub")
    max_out = tla.alloc((2 * 64, ), tl.float32, space="ub")
    lse_out = tla.alloc((2 * 64, ), tl.float32, space="ub")
    if HAS_SINK:
        attn_sink = tla.alloc((64, ), tl.float32, space="ub")
    # 16 floats = 64B cache line for single-line UB DCCI
    max_delta = tla.alloc((16, ), tl.float32, space="ub")

    # SSBuffer: two i32 lane votes share each naturally aligned i64 pair.
    votes = tla.alloc((128, ), tl.int32, space="ssbuf")
    vote_pairs = tla.reinterpret(votes, tl.int64)

    # =========================================================================
    # CUBE CORE (AIC) — exact Ascend C sync & pipelining
    # =========================================================================
    with tla.scope.cube():
        # Initial credits matching Ascend C kernel_body.h lines 2077-2083
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_L1_S)
        for i in tl.static_range(4):
            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_L1_KV_BASE + i)
        tla.sync.set_flag(tla.sync.PIPE.MTE1, tla.sync.PIPE.MTE2, EV_L1_Q_BASE)
        tla.sync.set_flag(tla.sync.PIPE.MTE1, tla.sync.PIPE.MTE2, EV_L1_Q_BASE + 1)
        if not USE_UNIT_FLAG:
            for i in tl.static_range(QK_L0C_SLOTS):
                tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_P_BASE + i)
        if USE_PER_FRAG_O:
            for i in tl.static_range(4):
                tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O_FRAG + i)
        else:
            tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O)
        aic_saw = 0

        job = 0
        tile = 0
        pjob = 0
        ptile = 0
        for tick in tl.range(total_ticks + 1):
            base_a = (tick - 1) & 3 if tick > 0 else 0
            # ----- 1) QK(g): load Q ahead + 4-slice pipelined QK^T + NZ2NZ Fixpipe -----
            if tick < total_ticks:
                g = tick
                q_slot = job & 1
                kv_slot = g & 3
                qk_slot = (g & 1) if DOUBLE_QK_L0C else 0
                qk_cur = tla.subview(qk_l0c, (qk_slot * 4, 0, 0, 0), (4, 4, 16, 16)) if DOUBLE_QK_L0C else qk_l0c

                # Prime Q(0) on tick 0, and prime Q(job+1) on tile 0 of job
                for q_ahead in tl.static_range(2):
                    load_q = (tick == 0) if q_ahead == 0 else (tile == 0 and tick + TILES < total_ticks)
                    if load_q:
                        q_job = job + q_ahead
                        logical = pid + q_job * CORES
                        token = logical // HEAD_TILES
                        head = (logical % HEAD_TILES) * 64
                        q_off = token * QS + head * QH
                        qs_idx = q_job & 1
                        tla.sync.wait_flag(tla.sync.PIPE.MTE1, tla.sync.PIPE.MTE2, EV_L1_Q_BASE + qs_idx)
                        if Q_L2_HINT >= 0:
                            tla.load_gm_to_l1(
                                tla.view(Q + q_off, (32, 512), strides=(QH, 1)),
                                tla.subview(q_lo, (qs_idx * 32, 0, 0, 0), (32, 2, 16, 16)),
                                tla.LoadGM2L1Params(l2_cache_ctrl=Q_L2_HINT),
                            )
                            tla.load_gm_to_l1(
                                tla.view(Q + q_off + 32 * QH, (32, 512), strides=(QH, 1)),
                                tla.subview(q_hi, (qs_idx * 32, 0, 0, 0), (32, 2, 16, 16)),
                                tla.LoadGM2L1Params(l2_cache_ctrl=Q_L2_HINT),
                            )
                        else:
                            tla.load_gm_to_l1(
                                tla.view(Q + q_off, (32, 512), strides=(QH, 1)),
                                tla.subview(q_lo, (qs_idx * 32, 0, 0, 0), (32, 2, 16, 16)),
                            )
                            tla.load_gm_to_l1(
                                tla.view(Q + q_off + 32 * QH, (32, 512), strides=(QH, 1)),
                                tla.subview(q_hi, (qs_idx * 32, 0, 0, 0), (32, 2, 16, 16)),
                            )
                        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, EV_L1_Q_BASE + qs_idx)

                if USE_MMAD_DIR:
                    tla.set_ctrl(False, 51)  # asc_set_mmad_direction_m()
                if tile == 0:
                    tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, EV_L1_Q_BASE + q_slot)

                for part in tl.static_range(4):
                    if part == 0:
                        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, CC_L1_KV_BASE + kv_slot)
                    b_slot = part
                    a_slot = (base_a + part) & 3
                    q_base = q_slot * 32 + part * 8
                    k_base = kv_slot * 32 + part * 8

                    # Load K into L0B[b_slot]
                    b_buf = tla.subview(l0b, (b_slot * 8, 0, 0, 0), (8, 4, 16, 16))
                    tla.sync.mutex_lock(BUF_L0B_BASE + b_slot, tla.sync.PIPE.MTE1)
                    tla.copy_l1_to_l0(
                        tla.subview(kv_lo, (k_base, 0, 0, 0), (8, 2, 16, 16)),
                        tla.subview(b_buf, (0, 0, 0, 0), (8, 2, 16, 16)),
                        tla.CopyL1ToL0Params(is_transpose=True),
                    )
                    tla.copy_l1_to_l0(
                        tla.subview(kv_hi, (k_base, 0, 0, 0), (8, 2, 16, 16)),
                        tla.subview(b_buf, (0, 2, 0, 0), (8, 2, 16, 16)),
                        tla.CopyL1ToL0Params(is_transpose=True),
                    )
                    tla.sync.mutex_unlock(BUF_L0B_BASE + b_slot, tla.sync.PIPE.MTE1)

                    # Load Q into L0A[a_slot]
                    a_buf = tla.subview(l0a, (a_slot * 8, 0, 0, 0), (8, 4, 16, 16))
                    tla.sync.mutex_lock(BUF_L0A_BASE + a_slot, tla.sync.PIPE.MTE1)
                    tla.copy_l1_to_l0(
                        tla.subview(q_lo, (q_base, 0, 0, 0), (8, 2, 16, 16)),
                        tla.subview(a_buf, (0, 0, 0, 0), (8, 2, 16, 16)),
                    )
                    tla.copy_l1_to_l0(
                        tla.subview(q_hi, (q_base, 0, 0, 0), (8, 2, 16, 16)),
                        tla.subview(a_buf, (0, 2, 0, 0), (8, 2, 16, 16)),
                    )
                    tla.sync.mutex_unlock(BUF_L0A_BASE + a_slot, tla.sync.PIPE.MTE1)

                    if part == 3 and tile + 1 == TILES:
                        tla.sync.set_flag(tla.sync.PIPE.MTE1, tla.sync.PIPE.MTE2, EV_L1_Q_BASE + q_slot)

                    if part == 0 and not USE_UNIT_FLAG:
                        tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_P_BASE + qk_slot)

                    tla.sync.mutex_lock(BUF_L0A_BASE + a_slot, tla.sync.PIPE.M)
                    tla.sync.mutex_lock(BUF_L0B_BASE + b_slot, tla.sync.PIPE.M)
                    if USE_UNIT_FLAG:
                        if part == 3:
                            tla.cube.mmad_l0(
                                a_buf,
                                b_buf,
                                qk_cur,
                                m=64,
                                n=64,
                                k=128,
                                clear_accum=(part == 0),
                                unit_flag_ctrl=tla.UnitFlagMode.ENABLED_WITH_UPDATE,
                            )
                        else:
                            tla.cube.mmad_l0(
                                a_buf,
                                b_buf,
                                qk_cur,
                                m=64,
                                n=64,
                                k=128,
                                clear_accum=(part == 0),
                                unit_flag_ctrl=tla.UnitFlagMode.ENABLED_WITHOUT_UPDATE,
                            )
                    else:
                        tla.cube.mmad_l0(a_buf, b_buf, qk_cur, m=64, n=64, k=128, clear_accum=(part == 0))
                    tla.sync.mutex_unlock(BUF_L0A_BASE + a_slot, tla.sync.PIPE.M)
                    tla.sync.mutex_unlock(BUF_L0B_BASE + b_slot, tla.sync.PIPE.M)

                if not USE_UNIT_FLAG:
                    tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, EV_L0C_P_BASE + qk_slot)
                    tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, EV_L0C_P_BASE + qk_slot)
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_UBUF_P)
                if USE_UNIT_FLAG:
                    tla.copy_l0c_to_ub(
                        qk_cur, scores_nz,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2NZ,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                            unit_flag_ctrl=tla.UnitFlagMode.ENABLED_WITH_UPDATE,
                        ))
                else:
                    tla.copy_l0c_to_ub(
                        qk_cur, scores_nz,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2NZ,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ))
                    tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_P_BASE + qk_slot)
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_UBUF_P)

            # ----- 2) PV(g-1): prefetch V[0] -> load P -> check vote -> optional rebase O export -> 4x PV -> optional tail O export -----
            if tick > 0:
                if USE_MMAD_DIR:
                    tla.set_ctrl(True, 51)  # asc_set_mmad_direction_n()
                pg = tick - 1
                pkv_slot = pg & 3
                is_last = (ptile + 1 == TILES)

                s_slot = base_a
                s_l0a = tla.subview(l0a, (s_slot * 8, 0, 0, 0), (4, 4, 16, 16))
                rescale = False
                save_direct_pv = False

                for part in tl.static_range(4):
                    b_slot = part
                    k_base = pkv_slot * 32 + part * 8
                    v_buf = tla.subview(l0b_pv, (b_slot * 4, 0, 0, 0), (4, 8, 16, 16))

                    # Load V slice into L0B[b_slot]
                    tla.sync.mutex_lock(BUF_L0B_BASE + b_slot, tla.sync.PIPE.MTE1)
                    tla.copy_l1_to_l0(
                        tla.subview(kv_lo, (k_base, 0, 0, 0), (8, 2, 16, 16)),
                        tla.subview(v_buf, (0, 0, 0, 0), (2, 8, 16, 16)),
                    )
                    tla.copy_l1_to_l0(
                        tla.subview(kv_hi, (k_base, 0, 0, 0), (8, 2, 16, 16)),
                        tla.subview(v_buf, (2, 0, 0, 0), (2, 8, 16, 16)),
                    )
                    tla.sync.mutex_unlock(BUF_L0B_BASE + b_slot, tla.sync.PIPE.MTE1)
                    if part == 3:
                        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, CC_L1_KV_BASE + pkv_slot)

                    if part == 0:
                        # Load P into L0A[s_slot] and immediately return L1_S_EMPTY
                        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, CC_L1_S)
                        tla.sync.mutex_lock(BUF_L0A_BASE + s_slot, tla.sync.PIPE.MTE1)
                        tla.copy_l1_to_l0(p_l1, s_l0a)
                        tla.sync.mutex_unlock(BUF_L0A_BASE + s_slot, tla.sync.PIPE.MTE1)
                        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, CC_L1_S)
                        tla.sync.mutex_lock(BUF_L0A_BASE + s_slot, tla.sync.PIPE.M)

                        if ptile > 0:
                            vote_slot = tla.subview(vote_pairs, ((pjob & 7) * 8 + (ptile & 7), ), (1, ))
                            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_SSBUF)
                            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_SSBUF)
                            rescale = tla.load_scalar(vote_slot) != 0
                            if rescale:
                                # Export OLD L0C_O to partial scratch before clearing L0C_O
                                tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, EV_L0C_O)
                                tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, EV_L0C_O)
                                for frag in tl.static_range(4):
                                    tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_FRAG)
                                    tla.copy_l0c_to_ub(
                                        tla.subview(pv_l0c, (frag * 8, 0, 0, 0), (8, 4, 16, 16)),
                                        partial,
                                        tla.FixpipeL0C2UBParams(
                                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                            sub_block_idx=None,
                                        ),
                                    )
                                    tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_FRAG)
                                tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O)
                                tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O)
                                aic_saw = 1
                        else:
                            aic_saw = 0
                            if not USE_PER_FRAG_O:
                                # Wait for previous query's tail Fixpipe to finish draining L0C_O
                                tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O)
                        if USE_PER_FRAG_O and is_last:
                            save_direct_pv = (aic_saw == 0)

                    clear_o = (ptile == 0) | rescale
                    c_frag = tla.subview(pv_l0c, (part * 8, 0, 0, 0), (8, 4, 16, 16))
                    if USE_PER_FRAG_O and ptile == 0:
                        tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O_FRAG + part)
                    tla.sync.mutex_lock(BUF_L0B_BASE + b_slot, tla.sync.PIPE.M)
                    tla.cube.mmad_l0(s_l0a, v_buf, c_frag, m=64, n=128, k=64, clear_accum=clear_o)
                    tla.sync.mutex_unlock(BUF_L0B_BASE + b_slot, tla.sync.PIPE.M)

                    if USE_PER_FRAG_O and is_last:
                        tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, EV_L0C_O_FRAG + part)
                        tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, EV_L0C_O_FRAG + part)
                        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_ACCUM_BASE + part)
                        if save_direct_pv:
                            tla.copy_l0c_to_ub(
                                c_frag,
                                tla.subview(accumulated, (part * 32, 0), (32, 128)),
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_ACCUM_BASE + part)
                        else:
                            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_FRAG)
                            tla.copy_l0c_to_ub(
                                c_frag,
                                partial,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_FRAG)
                        tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O_FRAG + part)

                tla.sync.mutex_unlock(BUF_L0A_BASE + s_slot, tla.sync.PIPE.M)

                if (not USE_PER_FRAG_O) and is_last:
                    tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, EV_L0C_O)
                    tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, EV_L0C_O)
                    save_direct = (aic_saw == 0)
                    for frag in tl.static_range(4):
                        # Always consume UBUF_O_ACCUM_EMPTY[frag] (AIV always releases it after MTE3)
                        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_ACCUM_BASE + frag)
                        if save_direct:
                            tla.copy_l0c_to_ub(
                                tla.subview(pv_l0c, (frag * 8, 0, 0, 0), (8, 4, 16, 16)),
                                tla.subview(accumulated, (frag * 32, 0), (32, 128)),
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_ACCUM_BASE + frag)
                        else:
                            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_FRAG)
                            tla.copy_l0c_to_ub(
                                tla.subview(pv_l0c, (frag * 8, 0, 0, 0), (8, 4, 16, 16)),
                                partial,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, CC_O_FRAG)
                    tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O)

            pjob = job
            ptile = tile
            next_tile = tile + 1
            if next_tile == TILES:
                tile = 0
                job = job + 1
            else:
                tile = next_tile

        # Drain lingering intra-core events cleanly
        tla.sync.wait_flag(tla.sync.PIPE.MTE1, tla.sync.PIPE.MTE2, EV_L1_Q_BASE)
        tla.sync.wait_flag(tla.sync.PIPE.MTE1, tla.sync.PIPE.MTE2, EV_L1_Q_BASE + 1)
        if not USE_UNIT_FLAG:
            for i in tl.static_range(QK_L0C_SLOTS):
                tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_P_BASE + i)
        if USE_PER_FRAG_O:
            for i in tl.static_range(4):
                tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O_FRAG + i)
        else:
            tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, EV_L0C_O)
        tla.sync.barrier(tla.sync.PIPE.ALL)

    # =========================================================================
    # VECTOR CORE (AIV) — exact Ascend C systolic pipeline & NZ grouped softmax
    # =========================================================================
    with tla.scope.vector():
        lane = tla.sub_block_id()
        tla.set_ctrl(True, 49)  # Enable scalar DCache for UB reads

        # Load attn_sink ONCE at kernel start (each head tile's 32 heads into attn_sink[ht*32..])
        if HAS_SINK:
            for ht in tl.static_range(HEAD_TILES):
                tla.load_gm_to_ub(
                    tla.view(SINK + ht * 64 + lane * 32, (32, )),
                    tla.subview(attn_sink, (ht * 32, ), (32, )),
                )
            tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.V, EV_ATTN_SINK)

        # Initial cross-core credits (exact match to Ascend C lines 1324-1330)
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_UBUF_P)
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_O_FRAG)
        for i in tl.static_range(4):
            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_O_ACCUM_BASE + i)

        aiv_saw = 0
        aiv_bak = 0

        aiv_job0 = 0
        aiv_tile0 = 0
        for tick in tl.range(total_ticks + 6):
            # Derive (job, tile) for Ages 0, 4, 5, 6 without integer div/rem when TILES >= 6
            if TILES >= 6:
                job0 = aiv_job0
                tile0 = aiv_tile0
                t4_raw = tile0 - 4
                job4 = job0 - 1 if t4_raw < 0 else job0
                tile4 = t4_raw + TILES if t4_raw < 0 else t4_raw
                t5_raw = tile0 - 5
                job5 = job0 - 1 if t5_raw < 0 else job0
                tile5 = t5_raw + TILES if t5_raw < 0 else t5_raw
                t6_raw = tile0 - 6
                job6 = job0 - 1 if t6_raw < 0 else job0
                tile6 = t6_raw + TILES if t6_raw < 0 else t6_raw
            else:
                job0 = tick // TILES
                tile0 = tick % TILES
                job4 = (tick - 4) // TILES
                tile4 = (tick - 4) % TILES
                job5 = (tick - 5) // TILES
                tile5 = (tick - 5) % TILES
                job6 = (tick - 6) // TILES
                tile6 = (tick - 6) % TILES

            # ----- (A) Age 0 index fetch (early, like Ascend C ACTIVATE(7, run_issue_index_fetch)) -----
            if tick < total_ticks:
                tile0_in_grp = tile0 if INDEX_TILES == TILES else (tile0 % INDEX_TILES)
                if tile0_in_grp == 0:
                    tok0 = (pid + job0 * CORES) // HEAD_TILES
                    idx_base0 = tok0 * IS + tile0 * 64
                    tla.sync.mutex_lock(BUF_RAW_INDICES, tla.sync.PIPE.MTE2)
                    tla.load_gm_to_ub(
                        tla.view(IDS + idx_base0, (INDEX_BLOCK, )),
                        tla.subview(raw_indices, (0, ), (INDEX_BLOCK, )),
                    )
                    tla.sync.mutex_unlock(BUF_RAW_INDICES, tla.sync.PIPE.MTE2)

            # ----- (B) Age 2: KV ND2NZ pack + UB->L1 push -----
            if 2 <= tick and tick < total_ticks + 2:
                g2 = tick - 2
                kv_ub_slot = g2 & 1
                kv_l1_slot = g2 & 3
                tla.sync.mutex_lock(BUF_GATHERED_BASE + kv_ub_slot, tla.sync.PIPE.V)
                tla.sync.mutex_lock(BUF_KV_NZ, tla.sync.PIPE.V)
                with tla.scope.simd():
                    if USE_PAIRED_PACK:
                        # Column-major paired 256B bank-interleaved pack (matching Ascend C lines 295-327)
                        for col_pair in tl.static_range(2):
                            c0 = col_pair * 256
                            c1 = col_pair * 256 + 128
                            p0 = (col_pair * 2) * 8
                            p1 = (col_pair * 2 + 1) * 8
                            for r in tl.range(32):
                                k0 = tla.simd.vlds(gathered[kv_ub_slot * 32 + r, c0])
                                k1 = tla.simd.vlds(gathered[kv_ub_slot * 32 + r, c1])
                                tla.simd.vsstb(k0, packed[p0, r * 16], 528)
                                tla.simd.vsstb(k1, packed[p1, r * 16], 528)
                    else:
                        for r in tl.range(32):
                            for frag in tl.static_range(4):
                                key = tla.simd.vlds(gathered[kv_ub_slot * 32 + r, frag * 128])
                                tla.simd.vsstb(key, packed[frag * 8, r * 16], 528)
                tla.sync.mutex_unlock(BUF_KV_NZ, tla.sync.PIPE.V)
                tla.sync.mutex_unlock(BUF_GATHERED_BASE + kv_ub_slot, tla.sync.PIPE.V)

                tla.sync.mutex_lock(BUF_KV_NZ, tla.sync.PIPE.MTE3)
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, CC_L1_KV_BASE + kv_l1_slot)
                nz_src = tla.subview(packed, (0, 0), (32, 512))
                if lane == 0:
                    tla.copy_ub_to_l1(nz_src, tla.subview(kv_lo_flat, (kv_l1_slot * 32, 0), (32, 512)))
                else:
                    tla.copy_ub_to_l1(nz_src, tla.subview(kv_hi_flat, (kv_l1_slot * 32, 0), (32, 512)))
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, CC_L1_KV_BASE + kv_l1_slot)
                tla.sync.mutex_unlock(BUF_KV_NZ, tla.sync.PIPE.MTE3)

            # ----- (C) Age 4: NZ Grouped Softmax + P UB->L1 -----
            if 4 <= tick and tick < total_ticks + 4:
                g4 = tick - 4
                j4s = job4 & 1
                batch4 = job4 if INDEX_TILES == TILES else (g4 // INDEX_TILES)
                tile4_in_grp = tile4 if INDEX_TILES == TILES else (tile4 % INDEX_TILES)
                idx_slot4 = ((batch4 & 1) if INDEX_SLOTS == 2 else
                             (batch4 % INDEX_SLOTS)) * (RAW_ALLOC // 2) + tile4_in_grp * 32
                rm_off = j4s * 64
                rs_off = j4s * 256
                sc_off = (j4s * 2 + (tile4 & 1)) * 64
                md_off = j4s * 2 + (tile4 & 1)

                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_UBUF_P)
                tla.sync.mutex_lock(BUF_FINAL_LSE_BASE + j4s, tla.sync.PIPE.V)
                tla.sync.mutex_lock(BUF_P_NZ, tla.sync.PIPE.V)
                tla.dcci(max_delta)

                if tile4 == 0:
                    with tla.scope.simd():
                        vl8 = tla.simd.pset(32, "VL8")
                        m0 = tla.simd.vdup(-3.4028234663852886e38, tl.float32)
                        m1 = m0
                        m2 = m0
                        m3 = m0
                        for cg in tl.static_range(4):
                            sm = tla.simd.vlds(smaller_indices[idx_slot4 + cg * 8], dist="BLK")
                            lg = tla.simd.vlds(larger_indices[idx_slot4 + cg * 8], dist="BLK")
                            ve = tla.simd.vcmps(sm, SKV, op=tla.simd.CMP.ULT)
                            vo = tla.simd.vcmps(lg, SKV, op=tla.simd.CMP.ULT)
                            base_c = cg * 512
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c)
                            m0 = tla.simd.vsel(ve, tla.simd.vmax(m0, pe), m0)
                            m0 = tla.simd.vsel(vo, tla.simd.vmax(m0, po), m0)
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 128)
                            m1 = tla.simd.vsel(ve, tla.simd.vmax(m1, pe), m1)
                            m1 = tla.simd.vsel(vo, tla.simd.vmax(m1, po), m1)
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 256)
                            m2 = tla.simd.vsel(ve, tla.simd.vmax(m2, pe), m2)
                            m2 = tla.simd.vsel(vo, tla.simd.vmax(m2, po), m2)
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 384)
                            m3 = tla.simd.vsel(ve, tla.simd.vmax(m3, pe), m3)
                            m3 = tla.simd.vsel(vo, tla.simd.vmax(m3, po), m3)
                        tla.simd.vsts(row_max[rm_off + 0], tla.simd.vcgmax(m0), mask=vl8)
                        tla.simd.vsts(row_max[rm_off + 8], tla.simd.vcgmax(m1), mask=vl8)
                        tla.simd.vsts(row_max[rm_off + 16], tla.simd.vcgmax(m2), mask=vl8)
                        tla.simd.vsts(row_max[rm_off + 24], tla.simd.vcgmax(m3), mask=vl8)
                        tla.simd.membar("VST_VLD")
                        tla.simd.vsts(row_max_for_o[rm_off], tla.simd.vlds(row_max[rm_off]))
                        tla.simd.membar("VST_VLD")

                        mo0 = tla.simd.vmuls(tla.simd.vlds(row_max_for_o[rm_off + 0], dist="E2B_B32"), SCALE)
                        mo1 = tla.simd.vmuls(tla.simd.vlds(row_max_for_o[rm_off + 8], dist="E2B_B32"), SCALE)
                        mo2 = tla.simd.vmuls(tla.simd.vlds(row_max_for_o[rm_off + 16], dist="E2B_B32"), SCALE)
                        mo3 = tla.simd.vmuls(tla.simd.vlds(row_max_for_o[rm_off + 24], dist="E2B_B32"), SCALE)
                        s0 = tla.simd.vdup(0.0, tl.float32)
                        s1 = s0
                        s2 = s0
                        s3 = s0
                        for cg in tl.range(4):
                            sm = tla.simd.vlds(smaller_indices[idx_slot4 + cg * 8], dist="BLK")
                            lg = tla.simd.vlds(larger_indices[idx_slot4 + cg * 8], dist="BLK")
                            ve = tla.simd.vcmps(sm, SKV, op=tla.simd.CMP.ULT)
                            vo = tla.simd.vcmps(lg, SKV, op=tla.simd.CMP.ULT)
                            base_c = cg * 512
                            # rg 0
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c)
                            ee = tla.simd.vexpdif(tla.simd.vmuls(pe, SCALE), mo0, mask=ve)
                            eo = tla.simd.vexpdif(tla.simd.vmuls(po, SCALE), mo0, mask=vo)
                            s0 = tla.simd.vadd(s0, tla.simd.vadd(ee, eo))
                            ce = tla.simd.vcvt(ee, tl.bfloat16, part="part_even")
                            co = tla.simd.vcvt(eo, tl.bfloat16, part="part_odd")
                            tla.simd.vsts(
                                p_nz_flat[base_c],
                                tla.simd.vbitcast(
                                    tla.simd.vor(tla.simd.vbitcast(ce, "u16"), tla.simd.vbitcast(co, "u16")), "bf16"))
                            # rg 1
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 128)
                            ee = tla.simd.vexpdif(tla.simd.vmuls(pe, SCALE), mo1, mask=ve)
                            eo = tla.simd.vexpdif(tla.simd.vmuls(po, SCALE), mo1, mask=vo)
                            s1 = tla.simd.vadd(s1, tla.simd.vadd(ee, eo))
                            ce = tla.simd.vcvt(ee, tl.bfloat16, part="part_even")
                            co = tla.simd.vcvt(eo, tl.bfloat16, part="part_odd")
                            tla.simd.vsts(
                                p_nz_flat[base_c + 128],
                                tla.simd.vbitcast(
                                    tla.simd.vor(tla.simd.vbitcast(ce, "u16"), tla.simd.vbitcast(co, "u16")), "bf16"))
                            # rg 2
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 256)
                            ee = tla.simd.vexpdif(tla.simd.vmuls(pe, SCALE), mo2, mask=ve)
                            eo = tla.simd.vexpdif(tla.simd.vmuls(po, SCALE), mo2, mask=vo)
                            s2 = tla.simd.vadd(s2, tla.simd.vadd(ee, eo))
                            ce = tla.simd.vcvt(ee, tl.bfloat16, part="part_even")
                            co = tla.simd.vcvt(eo, tl.bfloat16, part="part_odd")
                            tla.simd.vsts(
                                p_nz_flat[base_c + 256],
                                tla.simd.vbitcast(
                                    tla.simd.vor(tla.simd.vbitcast(ce, "u16"), tla.simd.vbitcast(co, "u16")), "bf16"))
                            # rg 3
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 384)
                            ee = tla.simd.vexpdif(tla.simd.vmuls(pe, SCALE), mo3, mask=ve)
                            eo = tla.simd.vexpdif(tla.simd.vmuls(po, SCALE), mo3, mask=vo)
                            s3 = tla.simd.vadd(s3, tla.simd.vadd(ee, eo))
                            ce = tla.simd.vcvt(ee, tl.bfloat16, part="part_even")
                            co = tla.simd.vcvt(eo, tl.bfloat16, part="part_odd")
                            tla.simd.vsts(
                                p_nz_flat[base_c + 384],
                                tla.simd.vbitcast(
                                    tla.simd.vor(tla.simd.vbitcast(ce, "u16"), tla.simd.vbitcast(co, "u16")), "bf16"))
                        tla.simd.vsts(row_sum[rs_off + 0], s0)
                        tla.simd.vsts(row_sum[rs_off + 64], s1)
                        tla.simd.vsts(row_sum[rs_off + 128], s2)
                        tla.simd.vsts(row_sum[rs_off + 192], s3)
                else:
                    with tla.scope.simd():
                        vl8 = tla.simd.pset(32, "VL8")
                        vl32 = tla.simd.pset(32, "VL32")
                        m0 = tla.simd.vlds(row_max[rm_off + 0], dist="E2B_B32")
                        m1 = tla.simd.vlds(row_max[rm_off + 8], dist="E2B_B32")
                        m2 = tla.simd.vlds(row_max[rm_off + 16], dist="E2B_B32")
                        m3 = tla.simd.vlds(row_max[rm_off + 24], dist="E2B_B32")
                        for cg in tl.static_range(4):
                            sm = tla.simd.vlds(smaller_indices[idx_slot4 + cg * 8], dist="BLK")
                            lg = tla.simd.vlds(larger_indices[idx_slot4 + cg * 8], dist="BLK")
                            ve = tla.simd.vcmps(sm, SKV, op=tla.simd.CMP.ULT)
                            vo = tla.simd.vcmps(lg, SKV, op=tla.simd.CMP.ULT)
                            base_c = cg * 512
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c)
                            m0 = tla.simd.vsel(ve, tla.simd.vmax(m0, pe), m0)
                            m0 = tla.simd.vsel(vo, tla.simd.vmax(m0, po), m0)
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 128)
                            m1 = tla.simd.vsel(ve, tla.simd.vmax(m1, pe), m1)
                            m1 = tla.simd.vsel(vo, tla.simd.vmax(m1, po), m1)
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 256)
                            m2 = tla.simd.vsel(ve, tla.simd.vmax(m2, pe), m2)
                            m2 = tla.simd.vsel(vo, tla.simd.vmax(m2, po), m2)
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 384)
                            m3 = tla.simd.vsel(ve, tla.simd.vmax(m3, pe), m3)
                            m3 = tla.simd.vsel(vo, tla.simd.vmax(m3, po), m3)
                        tla.simd.vsts(row_max[rm_off + 0], tla.simd.vcgmax(m0), mask=vl8)
                        tla.simd.vsts(row_max[rm_off + 8], tla.simd.vcgmax(m1), mask=vl8)
                        tla.simd.vsts(row_max[rm_off + 16], tla.simd.vcgmax(m2), mask=vl8)
                        tla.simd.vsts(row_max[rm_off + 24], tla.simd.vcgmax(m3), mask=vl8)
                        tla.simd.membar("VST_VLD")

                        new_m = tla.simd.vlds(row_max[rm_off])
                        old_m = tla.simd.vlds(row_max_for_o[rm_off])
                        delta = tla.simd.vmuls(tla.simd.vsub(new_m, old_m), SCALE)
                        delta_max = tla.simd.vdupv(tla.simd.vcmax(delta, mask=vl32))
                        should_rescale = tla.simd.vcmps(delta_max, 6.0, op=tla.simd.CMP.GT)
                        new_m_o = tla.simd.vsel(should_rescale, new_m, old_m)
                        tla.simd.vsts(row_max_for_o[rm_off], new_m_o)
                        rescale_f = tla.simd.vexp(tla.simd.vmuls(tla.simd.vsub(old_m, new_m_o), SCALE))
                        tla.simd.vsts(row_rescale[sc_off], rescale_f)
                        tla.simd.membar("VST_VLD")
                        tla.simd.vsts(max_delta[md_off], delta_max, dist="ONEPT_B32")

                        mo0 = tla.simd.vmuls(tla.simd.vlds(row_max_for_o[rm_off + 0], dist="E2B_B32"), SCALE)
                        mo1 = tla.simd.vmuls(tla.simd.vlds(row_max_for_o[rm_off + 8], dist="E2B_B32"), SCALE)
                        mo2 = tla.simd.vmuls(tla.simd.vlds(row_max_for_o[rm_off + 16], dist="E2B_B32"), SCALE)
                        mo3 = tla.simd.vmuls(tla.simd.vlds(row_max_for_o[rm_off + 24], dist="E2B_B32"), SCALE)
                        s0 = tla.simd.vmul(tla.simd.vlds(row_sum[rs_off + 0]),
                                           tla.simd.vlds(row_rescale[sc_off + 0], dist="E2B_B32"))
                        s1 = tla.simd.vmul(tla.simd.vlds(row_sum[rs_off + 64]),
                                           tla.simd.vlds(row_rescale[sc_off + 8], dist="E2B_B32"))
                        s2 = tla.simd.vmul(tla.simd.vlds(row_sum[rs_off + 128]),
                                           tla.simd.vlds(row_rescale[sc_off + 16], dist="E2B_B32"))
                        s3 = tla.simd.vmul(tla.simd.vlds(row_sum[rs_off + 192]),
                                           tla.simd.vlds(row_rescale[sc_off + 24], dist="E2B_B32"))
                        for cg in tl.range(4):
                            sm = tla.simd.vlds(smaller_indices[idx_slot4 + cg * 8], dist="BLK")
                            lg = tla.simd.vlds(larger_indices[idx_slot4 + cg * 8], dist="BLK")
                            ve = tla.simd.vcmps(sm, SKV, op=tla.simd.CMP.ULT)
                            vo = tla.simd.vcmps(lg, SKV, op=tla.simd.CMP.ULT)
                            base_c = cg * 512
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c)
                            ee = tla.simd.vexpdif(tla.simd.vmuls(pe, SCALE), mo0, mask=ve)
                            eo = tla.simd.vexpdif(tla.simd.vmuls(po, SCALE), mo0, mask=vo)
                            s0 = tla.simd.vadd(s0, tla.simd.vadd(ee, eo))
                            ce = tla.simd.vcvt(ee, tl.bfloat16, part="part_even")
                            co = tla.simd.vcvt(eo, tl.bfloat16, part="part_odd")
                            tla.simd.vsts(
                                p_nz_flat[base_c],
                                tla.simd.vbitcast(
                                    tla.simd.vor(tla.simd.vbitcast(ce, "u16"), tla.simd.vbitcast(co, "u16")), "bf16"))
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 128)
                            ee = tla.simd.vexpdif(tla.simd.vmuls(pe, SCALE), mo1, mask=ve)
                            eo = tla.simd.vexpdif(tla.simd.vmuls(po, SCALE), mo1, mask=vo)
                            s1 = tla.simd.vadd(s1, tla.simd.vadd(ee, eo))
                            ce = tla.simd.vcvt(ee, tl.bfloat16, part="part_even")
                            co = tla.simd.vcvt(eo, tl.bfloat16, part="part_odd")
                            tla.simd.vsts(
                                p_nz_flat[base_c + 128],
                                tla.simd.vbitcast(
                                    tla.simd.vor(tla.simd.vbitcast(ce, "u16"), tla.simd.vbitcast(co, "u16")), "bf16"))
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 256)
                            ee = tla.simd.vexpdif(tla.simd.vmuls(pe, SCALE), mo2, mask=ve)
                            eo = tla.simd.vexpdif(tla.simd.vmuls(po, SCALE), mo2, mask=vo)
                            s2 = tla.simd.vadd(s2, tla.simd.vadd(ee, eo))
                            ce = tla.simd.vcvt(ee, tl.bfloat16, part="part_even")
                            co = tla.simd.vcvt(eo, tl.bfloat16, part="part_odd")
                            tla.simd.vsts(
                                p_nz_flat[base_c + 256],
                                tla.simd.vbitcast(
                                    tla.simd.vor(tla.simd.vbitcast(ce, "u16"), tla.simd.vbitcast(co, "u16")), "bf16"))
                            pe, po = tla.simd.vld2(scores_flat, dist="DINTLV_B32", off=base_c + 384)
                            ee = tla.simd.vexpdif(tla.simd.vmuls(pe, SCALE), mo3, mask=ve)
                            eo = tla.simd.vexpdif(tla.simd.vmuls(po, SCALE), mo3, mask=vo)
                            s3 = tla.simd.vadd(s3, tla.simd.vadd(ee, eo))
                            ce = tla.simd.vcvt(ee, tl.bfloat16, part="part_even")
                            co = tla.simd.vcvt(eo, tl.bfloat16, part="part_odd")
                            tla.simd.vsts(
                                p_nz_flat[base_c + 384],
                                tla.simd.vbitcast(
                                    tla.simd.vor(tla.simd.vbitcast(ce, "u16"), tla.simd.vbitcast(co, "u16")), "bf16"))
                        tla.simd.vsts(row_sum[rs_off + 0], s0)
                        tla.simd.vsts(row_sum[rs_off + 64], s1)
                        tla.simd.vsts(row_sum[rs_off + 128], s2)
                        tla.simd.vsts(row_sum[rs_off + 192], s3)

                # Separate p_nz -> release scores_nz immediately on PIPE_V!
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_UBUF_P)
                tla.sync.mutex_unlock(BUF_P_NZ, tla.sync.PIPE.V)
                tla.sync.mutex_unlock(BUF_FINAL_LSE_BASE + j4s, tla.sync.PIPE.V)
                if tile4 != 0:
                    tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.S, EV_DELTA_FULL)

                tla.sync.mutex_lock(BUF_P_NZ, tla.sync.PIPE.MTE3)
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, CC_L1_S)
                tla.copy_ub_to_l1(p_nz, tla.subview(p_l1_flat, (0, lane * 512), (4, 512)))
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, CC_L1_S)
                tla.sync.mutex_unlock(BUF_P_NZ, tla.sync.PIPE.MTE3)

            # ----- (D) Age 6: O copy-out stage 1 (BEFORE Age 5 so previous query releases O_ACCUM!) -----
            if 6 <= tick and tick < total_ticks + 6:
                if tile6 + 1 == TILES:
                    logical6 = pid + job6 * CORES
                    tok6 = logical6 // HEAD_TILES
                    head6 = (logical6 % HEAD_TILES) * 64 + lane * 32
                    den6_off = ((job6 & 1) if FACTOR_SLOTS == 2 else (job6 % FACTOR_SLOTS)) * 64
                    have_prev6 = (aiv_bak != 0)
                    start_f6 = 3 if have_prev6 else 2
                    for frag in tl.range(start_f6, 4):
                        ob_slot = frag & 1
                        tla.sync.mutex_lock(BUF_O_ACCUM_BASE + frag, tla.sync.PIPE.V)
                        tla.sync.mutex_lock(BUF_OUT_BF16_BASE + ob_slot, tla.sync.PIPE.V)
                        if have_prev6:
                            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_FRAG)
                            with tla.scope.simd():
                                for r in tl.range(32):
                                    inv = tla.simd.vlds(row_denorm[den6_off + r], dist="BRC_B32")
                                    a0 = tla.simd.vadd(tla.simd.vlds(accumulated[frag * 32 + r, 0]),
                                                       tla.simd.vlds(partial[r, 0]))
                                    a1 = tla.simd.vadd(tla.simd.vlds(accumulated[frag * 32 + r, 64]),
                                                       tla.simd.vlds(partial[r, 64]))
                                    b0 = tla.simd.vcvt(tla.simd.vmul(a0, inv), tl.bfloat16)
                                    b1 = tla.simd.vcvt(tla.simd.vmul(a1, inv), tl.bfloat16)
                                    bf, _ = tla.simd.vdintlv(b0, b1)
                                    tla.simd.vsts(out_bf16[ob_slot * 32 + r, 0], bf)
                            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_FRAG)
                        else:
                            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_ACCUM_BASE + frag)
                            with tla.scope.simd():
                                for r in tl.range(32):
                                    inv = tla.simd.vlds(row_denorm[den6_off + r], dist="BRC_B32")
                                    b0 = tla.simd.vcvt(tla.simd.vmul(tla.simd.vlds(accumulated[frag * 32 + r, 0]), inv),
                                                       tl.bfloat16)
                                    b1 = tla.simd.vcvt(
                                        tla.simd.vmul(tla.simd.vlds(accumulated[frag * 32 + r, 64]), inv), tl.bfloat16)
                                    bf, _ = tla.simd.vdintlv(b0, b1)
                                    tla.simd.vsts(out_bf16[ob_slot * 32 + r, 0], bf)
                        tla.sync.mutex_unlock(BUF_OUT_BF16_BASE + ob_slot, tla.sync.PIPE.V)
                        tla.sync.mutex_unlock(BUF_O_ACCUM_BASE + frag, tla.sync.PIPE.V)
                        # accumulated[frag] is already consumed by VF; release to Cube immediately on PIPE_V!
                        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_ACCUM_BASE + frag)

                        tla.sync.mutex_lock(BUF_OUT_BF16_BASE + ob_slot, tla.sync.PIPE.MTE3)
                        out_off = (tok6 * H + head6) * 512 + frag * 128
                        tla.store_ub_to_gm(
                            tla.subview(out_bf16, (ob_slot * 32, 0), (32, 128)),
                            tla.view(OUT + out_off, (32, 128), strides=(512, 1)),
                        )
                        tla.sync.mutex_unlock(BUF_OUT_BF16_BASE + ob_slot, tla.sync.PIPE.MTE3)

            # ----- (E) Age 5: run_scale_o + O copy-out stage 0 -----
            if 5 <= tick and tick < total_ticks + 5:
                if tile5 == 0:
                    aiv_saw = 0
                else:
                    vote_slot5 = tla.subview(vote_pairs, ((job5 & 7) * 8 + (tile5 & 7), ), (1, ))
                    tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_SSBUF)
                    rescale5 = tla.load_scalar(vote_slot5) != 0
                    if rescale5:
                        sc5_off = ((job5 & 1) * 2 + (tile5 & 1)) * 64
                        first_scale5 = (aiv_saw == 0)
                        for frag in tl.range(4):
                            tla.sync.mutex_lock(BUF_O_ACCUM_BASE + frag, tla.sync.PIPE.V)
                            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_FRAG)
                            if first_scale5:
                                with tla.scope.simd():
                                    for r in tl.range(32):
                                        al = tla.simd.vlds(row_rescale[sc5_off + r], dist="BRC_B32")
                                        tla.simd.vsts(accumulated[frag * 32 + r, 0],
                                                      tla.simd.vmul(tla.simd.vlds(partial[r, 0]), al))
                                        tla.simd.vsts(accumulated[frag * 32 + r, 64],
                                                      tla.simd.vmul(tla.simd.vlds(partial[r, 64]), al))
                            else:
                                with tla.scope.simd():
                                    for r in tl.range(32):
                                        al = tla.simd.vlds(row_rescale[sc5_off + r], dist="BRC_B32")
                                        v0 = tla.simd.vadd(tla.simd.vlds(accumulated[frag * 32 + r, 0]),
                                                           tla.simd.vlds(partial[r, 0]))
                                        v1 = tla.simd.vadd(tla.simd.vlds(accumulated[frag * 32 + r, 64]),
                                                           tla.simd.vlds(partial[r, 64]))
                                        tla.simd.vsts(accumulated[frag * 32 + r, 0], tla.simd.vmul(v0, al))
                                        tla.simd.vsts(accumulated[frag * 32 + r, 64], tla.simd.vmul(v1, al))
                            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_FRAG)
                            tla.sync.mutex_unlock(BUF_O_ACCUM_BASE + frag, tla.sync.PIPE.V)
                        aiv_saw = 1

                if tile5 + 1 == TILES:
                    saw5_val = aiv_saw
                    aiv_bak = saw5_val
                    logical5 = pid + job5 * CORES
                    tok5 = logical5 // HEAD_TILES
                    head5 = (logical5 % HEAD_TILES) * 64 + lane * 32
                    den5_off = ((job5 & 1) if FACTOR_SLOTS == 2 else (job5 % FACTOR_SLOTS)) * 64
                    have_prev5 = (saw5_val != 0)
                    end_f5 = 3 if have_prev5 else 2
                    for frag in tl.range(0, end_f5):
                        ob_slot = frag & 1
                        tla.sync.mutex_lock(BUF_O_ACCUM_BASE + frag, tla.sync.PIPE.V)
                        tla.sync.mutex_lock(BUF_OUT_BF16_BASE + ob_slot, tla.sync.PIPE.V)
                        if have_prev5:
                            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_FRAG)
                            with tla.scope.simd():
                                for r in tl.range(32):
                                    inv = tla.simd.vlds(row_denorm[den5_off + r], dist="BRC_B32")
                                    a0 = tla.simd.vadd(tla.simd.vlds(accumulated[frag * 32 + r, 0]),
                                                       tla.simd.vlds(partial[r, 0]))
                                    a1 = tla.simd.vadd(tla.simd.vlds(accumulated[frag * 32 + r, 64]),
                                                       tla.simd.vlds(partial[r, 64]))
                                    b0 = tla.simd.vcvt(tla.simd.vmul(a0, inv), tl.bfloat16)
                                    b1 = tla.simd.vcvt(tla.simd.vmul(a1, inv), tl.bfloat16)
                                    bf, _ = tla.simd.vdintlv(b0, b1)
                                    tla.simd.vsts(out_bf16[ob_slot * 32 + r, 0], bf)
                            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_FRAG)
                        else:
                            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_ACCUM_BASE + frag)
                            with tla.scope.simd():
                                for r in tl.range(32):
                                    inv = tla.simd.vlds(row_denorm[den5_off + r], dist="BRC_B32")
                                    b0 = tla.simd.vcvt(tla.simd.vmul(tla.simd.vlds(accumulated[frag * 32 + r, 0]), inv),
                                                       tl.bfloat16)
                                    b1 = tla.simd.vcvt(
                                        tla.simd.vmul(tla.simd.vlds(accumulated[frag * 32 + r, 64]), inv), tl.bfloat16)
                                    bf, _ = tla.simd.vdintlv(b0, b1)
                                    tla.simd.vsts(out_bf16[ob_slot * 32 + r, 0], bf)
                        tla.sync.mutex_unlock(BUF_OUT_BF16_BASE + ob_slot, tla.sync.PIPE.V)
                        tla.sync.mutex_unlock(BUF_O_ACCUM_BASE + frag, tla.sync.PIPE.V)
                        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.V, CC_O_ACCUM_BASE + frag)

                        tla.sync.mutex_lock(BUF_OUT_BF16_BASE + ob_slot, tla.sync.PIPE.MTE3)
                        out_off = (tok5 * H + head5) * 512 + frag * 128
                        tla.store_ub_to_gm(
                            tla.subview(out_bf16, (ob_slot * 32, 0), (32, 128)),
                            tla.view(OUT + out_off, (32, 128), strides=(512, 1)),
                        )
                        tla.sync.mutex_unlock(BUF_OUT_BF16_BASE + ob_slot, tla.sync.PIPE.MTE3)

            # ----- (F) Age 4 tail: Vectorized LSE, max_logits, and denorm (1 vector pass!) -----
            if 4 <= tick and tick < total_ticks + 4:
                if tile4 + 1 == TILES:
                    j4ts = job4 & 1
                    logical4t = pid + job4 * CORES
                    tok4t = logical4t // HEAD_TILES
                    head4t = (logical4t % HEAD_TILES) * 64 + lane * 32
                    rm_off4t = j4ts * 64
                    rs_off4t = j4ts * 256
                    den_off4t = ((job4 & 1) if FACTOR_SLOTS == 2 else (job4 % FACTOR_SLOTS)) * 64

                    if HAS_SINK:
                        if job4 == 0:
                            tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.V, EV_ATTN_SINK)
                    sink_off4t = (logical4t % HEAD_TILES) * 32

                    tla.sync.mutex_lock(BUF_FINAL_LSE_BASE + j4ts, tla.sync.PIPE.V)
                    with tla.scope.simd():
                        vl8 = tla.simd.pset(32, "VL8")
                        vl32 = tla.simd.pset(32, "VL32")
                        # Fold 4 row-groups of 8x8 partial sums into 32 row sums via vcgadd
                        for rg in tl.static_range(4):
                            gs = tla.simd.vcgadd(tla.simd.vlds(row_sum[rs_off4t + rg * 64]))
                            tla.simd.vsts(lse_out[rm_off4t + rg * 8], gs, mask=vl8)
                        rm = tla.simd.vlds(row_max[rm_off4t])
                        rmo = tla.simd.vlds(row_max_for_o[rm_off4t])
                        all_masked = tla.simd.vcmps(rm, -3.4028234663852886e38, op=tla.simd.CMP.EQ, mask=vl32)
                        valid_rows = tla.simd.pnot(all_masked, mask=vl32)
                        rm_s = tla.simd.vmuls(rm, SCALE)
                        rmo_s = tla.simd.vmuls(rmo, SCALE)
                        tla.simd.membar("VST_VLD")
                        rsum = tla.simd.vlds(lse_out[rm_off4t])

                        m_final = tla.simd.vsel(all_masked, tla.simd.vdup(float("-inf"), tl.float32), rm_s)
                        tla.simd.vsts(max_out[rm_off4t], m_final, mask=vl32)

                        lse_v = tla.simd.vadd(tla.simd.vln(rsum, mask=valid_rows), rmo_s)
                        lse_v = tla.simd.vsel(all_masked, tla.simd.vdup(float("inf"), tl.float32), lse_v)
                        tla.simd.vsts(lse_out[rm_off4t], lse_v, mask=vl32)

                        den_sum = rsum
                        if HAS_SINK:
                            sk = tla.simd.vlds(attn_sink[sink_off4t])
                            den_sum = tla.simd.vadd(den_sum, tla.simd.vexpdif(sk, rmo_s, mask=valid_rows))
                        inv = tla.simd.vdiv(tla.simd.vdup(1.0, tl.float32), den_sum, mask=valid_rows)
                        inv = tla.simd.vsel(all_masked, tla.simd.vdup(0.0, tl.float32), inv)
                        tla.simd.vsts(row_denorm[den_off4t], inv, mask=vl32)
                    tla.sync.mutex_unlock(BUF_FINAL_LSE_BASE + j4ts, tla.sync.PIPE.V)

                    tla.sync.mutex_lock(BUF_FINAL_LSE_BASE + j4ts, tla.sync.PIPE.MTE3)
                    tla.store_ub_to_gm(
                        tla.subview(max_out, (rm_off4t, ), (32, )),
                        tla.view(MAX + tok4t * H + head4t, (32, )),
                    )
                    tla.store_ub_to_gm(
                        tla.subview(lse_out, (rm_off4t, ), (32, )),
                        tla.view(LSE + tok4t * H + head4t, (32, )),
                    )
                    tla.sync.mutex_unlock(BUF_FINAL_LSE_BASE + j4ts, tla.sync.PIPE.MTE3)

            # ----- (G) Age 0: process_kv_index_vf (on batch start) -----
            issue_gather_later = False
            if tick < total_ticks:
                tile0p_in_grp = tile0 if INDEX_TILES == TILES else (tile0 % INDEX_TILES)
                if tile0p_in_grp == 0:
                    issue_gather_later = True
                    batch0p = job0 if INDEX_TILES == TILES else (tick // INDEX_TILES)
                    idx_dst_base = ((batch0p & 1) if INDEX_SLOTS == 2 else (batch0p % INDEX_SLOTS)) * (RAW_ALLOC // 2)
                    tla.dcci(raw_indices, entire=True)
                    tla.sync.mutex_lock(BUF_RAW_INDICES, tla.sync.PIPE.V)
                    tla.sync.mutex_lock(BUF_PROC_INDICES, tla.sync.PIPE.V)
                    with tla.scope.simd():
                        inv_idx = tla.simd.vdup(SKV, tl.int32)
                        zero = tla.simd.vdup(0, tl.int32)
                        for chunk in tl.range(INDEX_CHUNKS):
                            a, b = tla.simd.vld2(raw_indices, dist="DINTLV_B32", off=chunk * 128)
                            a = tla.simd.vsel(tla.simd.vcmps(a, SKV, op=tla.simd.CMP.ULT), a, inv_idx)
                            b = tla.simd.vsel(tla.simd.vcmps(b, SKV, op=tla.simd.CMP.ULT), b, inv_idx)
                            lo = tla.simd.vmin(a, b)
                            hi = tla.simd.vmax(a, b)
                            base = tla.simd.vsel(tla.simd.vcmps(lo, SKV, op=tla.simd.CMP.LT), lo, zero)
                            stride = tla.simd.vsel(tla.simd.vcmps(hi, SKV, op=tla.simd.CMP.LT), tla.simd.vsub(hi, lo),
                                                   zero)
                            tla.simd.vsts(smaller_indices[idx_dst_base + chunk * 64], lo)
                            tla.simd.vsts(larger_indices[idx_dst_base + chunk * 64], hi)
                            tla.simd.vsts(pair_offsets[chunk * 64], tla.simd.vshls(base, 9))
                            tla.simd.vsts(pair_strides[chunk * 64], tla.simd.vshls(stride, 9))
                    tla.sync.mutex_unlock(BUF_PROC_INDICES, tla.sync.PIPE.V)
                    tla.sync.mutex_unlock(BUF_RAW_INDICES, tla.sync.PIPE.V)

            # ----- (H) Conditional ordering of vote publish (Age 4) & KV gather (Age 0) -----
            if USE_REORDER_GATHER and issue_gather_later:
                if 4 <= tick and tick < total_ticks + 4:
                    if tile4 != 0:
                        md4v = (job4 & 1) * 2 + (tile4 & 1)
                        tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.S, EV_DELTA_FULL)
                        reb = tla.load_scalar(tla.subview(max_delta, (md4v, ), (1, )), bypass_dcache=False) > 6.0
                        tla.store_scalar(tla.subview(votes, ((job4 & 7) * 16 + (tile4 & 7) * 2 + lane, ), (1, )),
                                         reb.to(tl.int32))
                        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_SSBUF)

            if tick < total_ticks:
                kv_ub_slot0 = tick & 1
                tile_in_grp = tile0 if INDEX_TILES == TILES else (tile0 % INDEX_TILES)
                rec_base = tile_in_grp * 32 + lane * 16
                tla.sync.mutex_lock(BUF_GATHERED_BASE + kv_ub_slot0, tla.sync.PIPE.MTE2)
                tla.sync.mutex_lock(BUF_PROC_INDICES, tla.sync.PIPE.S)
                for pair_block in tl.range(16 // GATHER_UNROLL):
                    for lp in tl.static_range(GATHER_UNROLL):
                        pair = pair_block * GATHER_UNROLL + lp
                        rec = rec_base + pair
                        base = tla.load_scalar(tla.subview(pair_offsets, (rec, ), (1, )), bypass_dcache=False)
                        stride = tla.load_scalar(tla.subview(pair_strides, (rec, ), (1, )), bypass_dcache=False)
                        buf = tla.subview(gathered, (kv_ub_slot0 * 32 + pair * 2, 0), (2, 512))
                        tla.load_gm_to_ub(
                            tla.view(KV + base, (2, 512), strides=(stride, 1)),
                            buf,
                            tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_LV),
                        )
                tla.sync.mutex_unlock(BUF_PROC_INDICES, tla.sync.PIPE.S)
                tla.sync.mutex_unlock(BUF_GATHERED_BASE + kv_ub_slot0, tla.sync.PIPE.MTE2)

            if (not USE_REORDER_GATHER) or (not issue_gather_later):
                if 4 <= tick and tick < total_ticks + 4:
                    if tile4 != 0:
                        md4v = (job4 & 1) * 2 + (tile4 & 1)
                        tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.S, EV_DELTA_FULL)
                        reb = tla.load_scalar(tla.subview(max_delta, (md4v, ), (1, )), bypass_dcache=False) > 6.0
                        tla.store_scalar(tla.subview(votes, ((job4 & 7) * 16 + (tile4 & 7) * 2 + lane, ), (1, )),
                                         reb.to(tl.int32))
                        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, CC_SSBUF)

            if TILES >= 6:
                next_aiv_tile = aiv_tile0 + 1
                if next_aiv_tile == TILES:
                    aiv_tile0 = 0
                    aiv_job0 = aiv_job0 + 1
                else:
                    aiv_tile0 = next_aiv_tile

        tla.sync.barrier(tla.sync.PIPE.ALL)


def forward(q, kv, indices, scale, sink, *, gather_unroll=16, use_unit_flag=False, use_paired_pack=True,
            use_reorder_gather=True, double_qk_l0c=False, use_mmad_dir=False, use_per_frag_o=False, q_l2_hint=-1,
            extra_options=None, return_kernel=False):
    import torch
    sq, h, width = q.shape
    skv = kv.shape[0]
    if not sq or h not in (64, 128) or width != 512 or q.stride(-1) != 1:
        raise ValueError("expected Q [SQ, 64 or 128, 512] with contiguous rows")
    if not skv or kv.shape != (skv, 1, 512) or not kv.is_contiguous():
        raise ValueError("expected contiguous KV [SKV, 1, 512]")
    if q.dtype != torch.bfloat16 or kv.dtype != q.dtype:
        raise TypeError("Q and KV must be bfloat16")
    if indices.ndim != 3 or indices.shape[:2] != (sq, 1) or indices.stride(-1) != 1 or indices.dtype != torch.int32:
        raise ValueError("expected int32 indices [SQ, 1, TopK] with contiguous rows")
    topk = indices.shape[2]
    if not topk or topk % 64 or gather_unroll not in (1, 2, 4, 8, 16):
        raise ValueError("TopK must be a positive multiple of 64 and gather_unroll must divide 16")
    if sink is not None and (sink.shape != (h, ) or sink.dtype != torch.float32 or not sink.is_contiguous()):
        raise ValueError("expected a contiguous float32 sink per head")
    if any(t.device != q.device for t in (kv, indices, sink) if t is not None):
        raise ValueError("all inputs must be on the same device")
    cores = min(sq * (h // 64), driver.active.utils.get_device_properties(q.device.index)["num_aicore"])
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    maximum = torch.empty((sq, h), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(maximum)
    opts = dict(sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False)
    if extra_options:
        opts["npuir_extra_options"] = extra_options.split() if isinstance(extra_options, str) else list(extra_options)
    kernel = flashmla_ascendc_prefill[(cores, )](
        q,
        kv,
        indices,
        q if sink is None else sink,
        out,
        maximum,
        lse,
        sq,
        h,
        skv,
        topk,
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        scale,
        cores,
        sink is not None,
        gather_unroll,
        use_unit_flag,
        use_paired_pack,
        use_reorder_gather,
        double_qk_l0c,
        use_mmad_dir,
        use_per_frag_o,
        q_l2_hint,
        **opts,
    )
    outputs = out, maximum, lse
    return (outputs, kernel) if return_kernel else outputs
