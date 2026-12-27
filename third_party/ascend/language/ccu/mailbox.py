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
"""Coherent-L2 @triton.jit <-> IO-Die CCU pipelined mailbox (zero aclshmem / zero D2H).

Enables any ``@triton.jit`` compute kernel on Ascend A5 to publish dynamic
``(src_byte_offset, dst_byte_offset, nbytes)`` descriptors (or typed pointer slices via
:func:`put`) and wake a pre-launched IO-Die ``CCU`` DMA sidecar mid-kernel via
32B/64B-aligned ``PIPE_MTE3`` coherent-L2 writes, with zero host synchronization and
zero ``UB_MEM`` / ``aclshmem`` dependency.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from functools import lru_cache
from typing import TYPE_CHECKING, Any
import triton
import triton.language as tl

from .program import CCU_COND_EQ, CCU_COND_NE, CCU_NOTIFY_DONE, CCU_NOTIFY_P2P_READY, CcuProgramBuilder

if TYPE_CHECKING:
    import torch
    from .context import CcuContext, CcuWork

# Control header layout (words 0..7 = 64B cacheline 0, completely disjoint from descriptors at word 8+):
#   words 0..3 : wakeup flag line (0 = idle/reset, 1 = woken by producer, 2 = CCU spin timeout)
#   word  4    : packed ((num_local_slots << 32) | ready_base_word) read by commit(ctrl, epoch)
#   word  5    : device status code (0 = OK, 2 = timeout, 3 = >256 MiB chunk overflow, 4 = invalid target pe)
#   word  6    : num_chunks (chunked mode)
#   word  7    : requested chunk_bytes (chunked mode)
_META_CONFIG_WORD = 4
_STATUS_WORD = 5
_CHUNK_CONFIG_WORD = 6
_STEP_CONFIG_WORD = 7
_DESC_BASE_WORD = 8
_DESC_STRIDE_WORDS = 4
_READY_STRIDE_WORDS = 8  # 64 bytes per ready slot
_ERR_RING_SLOTS = 64
_ERR_GEN_BYTE_OFF = _ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8
_ERR_HAS_PREV_BYTE_OFF = _ERR_GEN_BYTE_OFF + 8
_ERR_PREV_RING_BYTE_OFF = _ERR_GEN_BYTE_OFF + 16
_ERR_EPOCH_MODE_BYTE_OFF = _ERR_GEN_BYTE_OFF + 24
_ERR_LAST_ACC_BYTE_OFF = _ERR_GEN_BYTE_OFF + 32
_ERR_INIT_SEED_BYTE_OFF = _ERR_GEN_BYTE_OFF + 40
_ERR_COMMIT_CNT_BYTE_OFF = _ERR_GEN_BYTE_OFF + 48
_ERR_SIG_BYTE_OFF = (_ERR_RING_SLOTS + 2) * _READY_STRIDE_WORDS * 8
_EPOCH_MODE_AUTO = 0
_EPOCH_MODE_PER_STAGE = 1
_EPOCH_MODE_GLOBAL = 2
_WAKE_EPOCH_WORD = 1
_NEG_HINT_WORD = 2
_STATUS_EPOCH_WORD = 3
# Negative pending-commit marker strictly outside the positive epoch domain [1, 2**63 - 1].
_DESC_PENDING_GEN = -2
_NEG_DESC_PENDING_U64 = -_DESC_PENDING_GEN
_LAUNCH_STATUS_POOL_CAP = 256
_READY_ERR_U64 = (1 << 64) - 1

STATUS_OK = 0
STATUS_TIMEOUT = 2
STATUS_CHUNK_OVERFLOW = 3
STATUS_INVALID_PEER = 4

READY_ERROR_SENTINEL = -1

MAX_CCU_WRITE_BYTES = 256 * 1024 * 1024  # CANN CCU_MAX_COMM_DATA
READY_STRIDE = tl.constexpr(_READY_STRIDE_WORDS)
_WAKE_EPOCH_CONFIG = tl.constexpr(_WAKE_EPOCH_WORD)
_META_CONFIG = tl.constexpr(_META_CONFIG_WORD)
_STATUS_CONFIG = tl.constexpr(_STATUS_WORD)
_STATUS_EPOCH_CONFIG = tl.constexpr(_STATUS_EPOCH_WORD)
_CHUNK_CONFIG = tl.constexpr(_CHUNK_CONFIG_WORD)
_STEP_CONFIG = tl.constexpr(_STEP_CONFIG_WORD)
_MAX_WRITE = tl.constexpr(MAX_CCU_WRITE_BYTES)
_PENDING_GEN = tl.constexpr(_DESC_PENDING_GEN)


def _u64_to_i64(val: int) -> int:
    return val - (1 << 64) if val >= (1 << 63) else val


def compute_ready_base_word(num_slices: int) -> int:
    """Return 64B-aligned ``ready_base_word`` (``72`` whenever ``num_slices <= 16``)."""
    padded_slices = max(16, ((int(num_slices) + 1) // 2) * 2)
    return _DESC_BASE_WORD + padded_slices * _DESC_STRIDE_WORDS


def compute_chunked_stage_words(n_peers: int) -> int:
    """Return 64B-aligned ``ctrl_stage_words`` for chunked mailboxes (``136`` for ``<= 17`` ranks)."""
    rbw = compute_ready_base_word(n_peers)
    padded_peers = max(16, ((int(n_peers) + 1) // 2) * 2)
    gen_lines = (padded_peers + _READY_STRIDE_WORDS - 1) // _READY_STRIDE_WORDS
    tail_lines = max(8, 2 + gen_lines)
    return rbw + tail_lines * _READY_STRIDE_WORDS


def plan_chunk_bytes(total_bytes: int, num_chunks: int, chunk_bytes: int | None = None) -> tuple[int, int]:
    """Validate and return ``(step_bytes, tail_bytes)`` ensuring every chunk is in ``[0, 256 MiB]``."""
    if type(num_chunks) is not int or not 1 <= num_chunks <= 8:
        raise ValueError("num_chunks must be an integer in [1, 8]")
    tb = int(total_bytes)
    if tb < 0:
        raise ValueError(f"total_bytes must be non-negative, got {tb}")
    if num_chunks == 1:
        if chunk_bytes is not None:
            raise ValueError("chunk_bytes requires num_chunks > 1")
        if tb > MAX_CCU_WRITE_BYTES:
            raise ValueError(f"Single-chunk put ({tb} B) exceeds MAX_CCU_WRITE_BYTES ({MAX_CCU_WRITE_BYTES} B)")
        return tb, 0
    if chunk_bytes is not None:
        cb = int(chunk_bytes)
        if not 1 <= cb <= MAX_CCU_WRITE_BYTES:
            raise ValueError(f"chunk_bytes ({cb}) must be in [1, {MAX_CCU_WRITE_BYTES}]")
        if tb == 0:
            return 0, 0
        if (num_chunks - 1) * cb > tb:
            raise ValueError(f"(num_chunks - 1) * chunk_bytes ({(num_chunks - 1) * cb}) exceeds total_bytes ({tb})")
        step = cb
    else:
        step_ceil = (tb + num_chunks - 1) // num_chunks
        step = step_ceil if (num_chunks - 1) * step_ceil <= tb else (tb // num_chunks)
    tail = tb - (num_chunks - 1) * step
    if step > MAX_CCU_WRITE_BYTES or tail > MAX_CCU_WRITE_BYTES or tail < 0:
        raise ValueError(f"Chunked put (total={tb} B, num_chunks={num_chunks}, step={step} B, tail={tail} B) "
                         f"exceeds MAX_CCU_WRITE_BYTES ({MAX_CCU_WRITE_BYTES} B) on head or tail chunk")
    return step, tail


def plan_chunk_rows(rows: int, row_bytes: int, tile_rows: int, num_chunks: int) -> tuple[int, int]:
    """Return ``(rows per chunk, actual chunks)`` for a contiguous, tile-aligned put (each ``<= 256 MiB``)."""
    if type(num_chunks) is not int or not 1 <= num_chunks <= 8:
        raise ValueError("num_chunks must be an integer in [1, 8]")
    if min(rows, row_bytes, tile_rows) < 1:
        raise ValueError("expected positive rows, row_bytes and tile_rows")
    step = min(rows, triton.cdiv(rows, tile_rows * num_chunks) * tile_rows)
    max_rows = MAX_CCU_WRITE_BYTES // row_bytes
    if step > max_rows:
        step = max_rows // tile_rows * tile_rows
    if step == 0 or rows > 8 * step:
        raise ValueError("a peer shard must fit in at most 8 tile-aligned CCU writes")
    actual_chunks = triton.cdiv(rows, step)
    plan_chunk_bytes(rows * row_bytes, actual_chunks, step * row_bytes if actual_chunks > 1 else None)
    return step, actual_chunks


@triton.jit
def ccu_publish_slice_desc(
    stage_ctrl_ptr,
    slice_idx,
    src_byte_off,
    dst_byte_off,
    nbytes,
    epoch=None,
):
    """Publish one logical put descriptor, tagging it with ``epoch`` (or pending-commit marker)."""
    lanes = tl.arange(0, 4)
    z64 = tl.zeros((), dtype=tl.int64)
    # Invalidate active wakeup generation handshake with negative `-1` (distinct from legacy `0`
    # unversioned wakeups and positive `wake_epoch >= 1`) and drain via `debug_barrier` before
    # mutating any producer status, chunked generation, or slice descriptor words.
    tl.store(stage_ctrl_ptr + _WAKE_EPOCH_CONFIG, tl.full((), -1, tl.int64))
    tl.debug_barrier()
    nb = nbytes + z64
    src_word = src_byte_off + z64
    chunks = tl.load(stage_ctrl_ptr + _CHUNK_CONFIG)
    step = nb
    tail = z64
    if chunks > 1:
        requested = tl.load(stage_ctrl_ptr + _STEP_CONFIG)
        if requested > 0:
            if nb > 0:
                step = requested
                tail = nb - (chunks - 1) * step
            else:
                step = z64
                tail = z64
        else:
            step_ceil = (nb + chunks - 1) // chunks
            if (chunks - 1) * step_ceil <= nb:
                step = step_ceil
            else:
                step = nb // chunks
            tail = nb - (chunks - 1) * step
        bad_size = (nb < 0) | (step > _MAX_WRITE) | (tail > _MAX_WRITE) | (tail < 0)
    else:
        if epoch is not None:
            tail = epoch + z64
        else:
            tail = _PENDING_GEN + z64
        bad_size = (nb < 0) | (step > _MAX_WRITE)
    if bad_size:
        if epoch is not None:
            st_ep = epoch + z64
        else:
            st_ep = _PENDING_GEN + z64
        tl.store(stage_ctrl_ptr + _STATUS_EPOCH_CONFIG, st_ep)
        tl.store(stage_ctrl_ptr + _STATUS_CONFIG, tl.full((), 3, tl.int64))
        step = z64
        tail = z64
    elif chunks > 1:
        if epoch is not None:
            meta = tl.load(stage_ctrl_ptr + _META_CONFIG)
            rbw = tl.where(meta > 0, meta & 0xFFFFFFFF, 72)
            tl.store(stage_ctrl_ptr + rbw + 8 + slice_idx, tl.where(nb > 0, epoch + z64, z64))
        else:
            # Mark pending chunked descriptor via negative complement `(-1 - src_byte_off) <= -1` so
            # both `commit` and `ccu_wakeup_stage` refresh its generation without reading `ctrl[4]` here.
            src_word = (z64 - 1) - src_word
    val = tl.zeros((4, ), dtype=tl.int64)
    val = tl.where(lanes == 0, src_word, val)
    val = tl.where(lanes == 1, dst_byte_off + z64, val)
    val = tl.where(lanes == 2, step, val)
    val = tl.where(lanes == 3, tail, val)
    base = 8 + slice_idx * 4
    tl.store(stage_ctrl_ptr + base + lanes, val)


@triton.jit
def ccu_publish_ready_value(
    stage_ctrl_ptr,
    local_slot_idx,
    epoch_val,
    READY_BASE_WORD: tl.constexpr = 72,
):
    """Stage a 64-byte aligned ready-epoch cacheline in ``stage_ctrl_ptr`` via ``PIPE_MTE3``."""
    lanes = tl.arange(0, READY_STRIDE)
    z64 = tl.zeros((), dtype=tl.int64)
    val = tl.where(lanes == 0, epoch_val + z64, z64)
    base = READY_BASE_WORD + local_slot_idx * READY_STRIDE
    tl.store(stage_ctrl_ptr + base + lanes, val)


@triton.jit
def ccu_wakeup_stage(stage_ctrl_ptr, neg_epoch=0, STAMP_PENDING: tl.constexpr = True, wake_epoch=0):
    """Drain preceding ``PIPE_MTE3`` descriptor stores and publish generation-matched coherent-L2 wakeup."""
    z64 = tl.zeros((), dtype=tl.int64)
    neg_val = neg_epoch + z64
    wake_val = wake_epoch + z64
    if STAMP_PENDING:
        d_lanes = tl.arange(0, 8)
        hdr = tl.load(stage_ctrl_ptr + d_lanes)
        meta = tl.sum(tl.where(d_lanes == 4, hdr, z64), axis=0)
        chunks = tl.sum(tl.where(d_lanes == 6, hdr, z64), axis=0)
        rbw = tl.where(meta > 0, meta & 0xFFFFFFFF, 72)
        rdy0 = tl.load(stage_ctrl_ptr + rbw + d_lanes)
        ep_auto = tl.sum(tl.where(d_lanes == 0, rdy0, z64), axis=0)
        ep_stamp = tl.where(ep_auto > 0, ep_auto, z64)
        if ep_auto > 0:
            if wake_val == 0:
                wake_val = ep_auto
            if neg_val == 0:
                neg_val = z64 - ep_auto
        st_cur = tl.sum(tl.where(d_lanes == 5, hdr, z64), axis=0)
        st_gen = tl.sum(tl.where(d_lanes == 3, hdr, z64), axis=0)
        if st_cur != 0:
            if (st_gen == _PENDING_GEN) | (st_gen == ep_stamp):
                tl.store(stage_ctrl_ptr + _STATUS_EPOCH_CONFIG, ep_stamp)
            elif (ep_stamp > 0) & (st_gen != 0):
                tl.store(stage_ctrl_ptr + _STATUS_CONFIG, z64)
                tl.store(stage_ctrl_ptr + _STATUS_EPOCH_CONFIG, z64)
        if chunks <= 1:
            is_gen_lane = (d_lanes == 3) | (d_lanes == 7)
            for w_off in range(8, rbw, 8):
                blk8 = tl.load(stage_ctrl_ptr + w_off + d_lanes)
                stamped = tl.where(is_gen_lane & (blk8 == _PENDING_GEN), ep_stamp, blk8)
                tl.store(stage_ctrl_ptr + w_off + d_lanes, stamped)
        else:
            n_peers_pad = (rbw - 8) // 4
            for p_idx in range(0, n_peers_pad):
                p_src = tl.load(stage_ctrl_ptr + 8 + p_idx * 4 + 0)
                p_step = tl.load(stage_ctrl_ptr + 8 + p_idx * 4 + 2)
                p_tail = tl.load(stage_ctrl_ptr + 8 + p_idx * 4 + 3)
                p_gen = tl.load(stage_ctrl_ptr + rbw + 8 + p_idx)
                has_bytes = (p_step > 0) | (p_tail > 0)
                is_pend_src = p_src < 0
                if is_pend_src:
                    tl.store(stage_ctrl_ptr + 8 + p_idx * 4 + 0, (z64 - 1) - p_src)
                if is_pend_src | (p_gen == _PENDING_GEN):
                    tl.store(stage_ctrl_ptr + rbw + 8 + p_idx, tl.where(has_bytes, ep_stamp, z64))
    tl.debug_barrier()
    lanes = tl.arange(0, 4)
    flag_line = tl.where(
        lanes == 0,
        1,
        tl.where(lanes == 1, wake_val, tl.where(lanes == 2, neg_val, 0)),
    ).to(tl.int64)
    tl.store(stage_ctrl_ptr + lanes, flag_line, mask=lanes < 3)
    tl.debug_barrier()


@triton.jit
def putmem_nbi(
    ctrl,
    dst_byte_off,
    src_byte_off,
    nbytes,
    pe,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SLOT: tl.constexpr = 0,
    epoch=None,
):
    """Low-level byte-offset CCU put primitive targeting remote rank ``pe`` (``pe != RANK``)."""
    tl.static_assert(WORLD_SIZE >= 2)
    tl.static_assert(0 <= SLOT)
    tl.static_assert(RANK >= 0 and RANK < WORLD_SIZE)
    z64 = tl.zeros((), dtype=tl.int64)
    pe64 = pe + z64
    meta = tl.load(ctrl + _META_CONFIG)
    nslots = tl.where(meta > 0, meta >> 32, 0)
    valid_pe = (pe64 >= 0) & (pe64 < WORLD_SIZE) & (pe64 != RANK)
    valid_slot = (SLOT >= 0) & ((nslots <= 0) | (SLOT < nslots))
    if valid_pe & valid_slot:
        peer_idx = (pe64 - RANK + WORLD_SIZE) % WORLD_SIZE - 1
        ccu_publish_slice_desc(ctrl,
                               SLOT * (WORLD_SIZE - 1) + peer_idx, src_byte_off, dst_byte_off, nbytes, epoch=epoch)
    else:
        tl.store(ctrl + _WAKE_EPOCH_CONFIG, tl.full((), -1, tl.int64))
        tl.debug_barrier()
        if epoch is not None:
            st_ep = epoch + z64
        else:
            st_ep = _PENDING_GEN + z64
        tl.store(ctrl + _STATUS_EPOCH_CONFIG, st_ep)
        tl.store(ctrl + _STATUS_CONFIG, tl.full((), 4, tl.int64))


@triton.jit
def put(
    ctrl,
    dst_ptr,
    dst_base_ptr,
    src_ptr,
    src_base_ptr,
    num_elems,
    pe,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SLOT: tl.constexpr = 0,
    epoch=None,
):
    """High-level pointer-expressed CCU put ``src_ptr[0:num_elems] -> dst_ptr[0:num_elems]`` on remote ``pe``.

    ``dst_base_ptr`` and ``src_base_ptr`` must be the kernel pointer arguments corresponding
    to the mailbox's registered ``dst_tensor`` and ``src_tensor`` (or ``src_tensors[SLOT]``),
    and ``dst_ptr`` / ``src_ptr`` must share the same contiguous byte-addressed element type.
    """
    tl.static_assert(dst_ptr.dtype.is_ptr() and dst_base_ptr.dtype.is_ptr())
    tl.static_assert(src_ptr.dtype.is_ptr() and src_base_ptr.dtype.is_ptr())
    tl.static_assert(dst_ptr.dtype.element_ty == src_ptr.dtype.element_ty)
    tl.static_assert(dst_ptr.dtype.element_ty == dst_base_ptr.dtype.element_ty)
    tl.static_assert(src_ptr.dtype.element_ty == src_base_ptr.dtype.element_ty)
    tl.static_assert(src_ptr.dtype.element_ty.primitive_bitwidth == 1
                     or src_ptr.dtype.element_ty.primitive_bitwidth % 8 == 0)
    elem_bytes: tl.constexpr = (src_ptr.dtype.element_ty.primitive_bitwidth + 7) // 8
    z64 = tl.zeros((), dtype=tl.int64)
    dst_byte_off = dst_ptr.to(tl.int64) - dst_base_ptr.to(tl.int64)
    src_byte_off = src_ptr.to(tl.int64) - src_base_ptr.to(tl.int64)
    nbytes = (num_elems + z64) * elem_bytes
    putmem_nbi(ctrl, dst_byte_off, src_byte_off, nbytes, pe, RANK=RANK, WORLD_SIZE=WORLD_SIZE, SLOT=SLOT, epoch=epoch)


@triton.jit
def commit(
    ctrl,
    epoch,
    READY_BASE_WORD: tl.constexpr = None,
    SLOTS: tl.constexpr = None,
    PUBLISH_READY: tl.constexpr = True,
):
    """Publish ``epoch`` across all configured mailbox slots and wake the IO-Die CCU sidecar.

    When ``READY_BASE_WORD`` or ``SLOTS`` are omitted, ``commit`` reads the exact
    ``(num_local_slots, ready_base_word)`` packed in ``ctrl[4]`` by :class:`CcuPipelinedMailbox`,
    so ``num_slices >= 17`` (``ready_base_word >= 80``) and multi-slot mailboxes never collide.
    Pending slice descriptors (``desc_epoch == -1``) are stamped with ``epoch`` so delayed
    descriptors from an earlier timed-out launch can never replay alongside a newer commit.
    """
    z64 = tl.zeros((), dtype=tl.int64)
    ep64 = epoch + z64
    d_lanes = tl.arange(0, READY_STRIDE)
    hdr = tl.load(ctrl + d_lanes)
    meta = tl.sum(tl.where(d_lanes == 4, hdr, z64), axis=0)
    chunks = tl.sum(tl.where(d_lanes == 6, hdr, z64), axis=0)
    st_cur = tl.sum(tl.where(d_lanes == 5, hdr, z64), axis=0)
    st_gen = tl.sum(tl.where(d_lanes == 3, hdr, z64), axis=0)
    if st_cur != 0:
        if (st_gen == _PENDING_GEN) | (st_gen == ep64):
            tl.store(ctrl + _STATUS_EPOCH_CONFIG, ep64)
        elif st_gen != 0:
            tl.store(ctrl + _STATUS_CONFIG, z64)
            tl.store(ctrl + _STATUS_EPOCH_CONFIG, z64)
    rbw = tl.where(meta > 0, meta & 0xFFFFFFFF, 72) if READY_BASE_WORD is None else READY_BASE_WORD
    if chunks <= 1:
        is_gen_lane = (d_lanes == 3) | (d_lanes == 7)
        for w_off in range(8, rbw, 8):
            blk8 = tl.load(ctrl + w_off + d_lanes)
            stamped = tl.where(is_gen_lane & (blk8 == _PENDING_GEN), ep64, blk8)
            tl.store(ctrl + w_off + d_lanes, stamped)
    else:
        n_peers_pad = (rbw - 8) // 4
        for p_idx in range(0, n_peers_pad):
            p_src = tl.load(ctrl + 8 + p_idx * 4 + 0)
            p_step = tl.load(ctrl + 8 + p_idx * 4 + 2)
            p_tail = tl.load(ctrl + 8 + p_idx * 4 + 3)
            p_gen = tl.load(ctrl + rbw + 8 + p_idx)
            has_bytes = (p_step > 0) | (p_tail > 0)
            is_pend_src = p_src < 0
            if is_pend_src:
                tl.store(ctrl + 8 + p_idx * 4 + 0, (z64 - 1) - p_src)
            if is_pend_src | (p_gen == _PENDING_GEN):
                tl.store(ctrl + rbw + 8 + p_idx, tl.where(has_bytes, ep64, z64))
    if PUBLISH_READY:
        if READY_BASE_WORD is not None and SLOTS is not None:
            for slot in tl.static_range(0, SLOTS):
                ccu_publish_ready_value(ctrl, slot, ep64, READY_BASE_WORD=READY_BASE_WORD)
        else:
            nslots = tl.where(meta > 0, meta >> 32, 1) if SLOTS is None else SLOTS
            val = tl.where(d_lanes == 0, ep64, z64)
            for slot in range(nslots):
                tl.store(ctrl + rbw + slot * READY_STRIDE + d_lanes, val)
    else:
        if READY_BASE_WORD is not None:
            tl.store(ctrl + READY_BASE_WORD, ep64)
        else:
            tl.store(ctrl + rbw, ep64)
    ccu_wakeup_stage(ctrl, z64 - ep64, STAMP_PENDING=False, wake_epoch=ep64)


@triton.jit
def ccu_wait_slot_ready(
    stage_ready_ptr,
    owner_rank,
    local_slot_idx,
    expected_epoch,
    NUM_LOCAL_SLOTS: tl.constexpr,
):
    """Spin-poll a 64B-aligned ready cacheline until ``>= expected_epoch`` or ``<= -expected_epoch``.

    Returns the observed ``int64`` ready word (``>= expected_epoch`` on normal wakeup, or a
    generation-matched negative error sentinel ``<= -expected_epoch`` when the current or a newer
    launch aborted/timed out). ``expected_epoch`` is cast to signed ``tl.int64`` before negation
    and comparison so unsigned device epoch counters (e.g. ``tl.uint32``) never wrap positively.
    """
    lanes = tl.arange(0, 8)
    z64 = tl.zeros((), dtype=tl.int64)
    exp64 = tl.sum((tl.zeros((1, ), dtype=tl.int64) + expected_epoch).to(tl.int64), axis=0)
    neg_exp64 = z64 - exp64
    slot_base = (owner_rank * NUM_LOCAL_SLOTS + local_slot_idx) * 8
    cur = tl.sum(tl.where(lanes == 0, tl.load(stage_ready_ptr + slot_base + lanes), z64), axis=0)
    while (cur > neg_exp64) & (cur < exp64):
        tl.debug_barrier()
        cur = tl.sum(tl.where(lanes == 0, tl.load(stage_ready_ptr + slot_base + lanes), z64), axis=0)
    return cur


class _LaunchStatusRecord:
    """Ref-counted launch status tracker shared between ``_stage_status_owners`` and ``CcuWork``."""

    def __init__(
        self,
        base_stage: int,
        stages_per_launch: int,
        spin_timeout_iters: int,
        *,
        status_tensor: Any = None,
        pool_slot: int | None = None,
    ):
        self.base_stage = base_stage
        self.stages_per_launch = stages_per_launch
        self.spin_timeout_iters = spin_timeout_iters
        self.status_tensor = status_tensor
        self.pool_slot = pool_slot
        self.refs = 1
        self.codes: list[int] | None = None

    def freeze_from_ctrl(self, mailbox: "CcuPipelinedMailbox", reset: bool = True) -> list[int]:
        if self.codes is not None:
            return self.codes
        s0 = self.base_stage
        s1 = s0 + self.stages_per_launch
        sub_ctrl = mailbox.ctrl_tensor[s0:s1, :8].cpu()
        out: list[int] = []
        any_err = False
        for off in range(self.stages_per_launch):
            flag_val = int(sub_ctrl[off, 0].item())
            status_val = int(sub_ctrl[off, _STATUS_WORD].item())
            code = status_val if status_val != 0 else (STATUS_TIMEOUT if flag_val == STATUS_TIMEOUT else 0)
            out.append(code)
            if code != STATUS_OK:
                any_err = True
        if any_err and reset:
            mailbox.ctrl_tensor[s0:s1, 0] = 0
            mailbox.ctrl_tensor[s0:s1, _STATUS_WORD] = 0
        self.codes = out
        return out

    def resolve_codes(self, mailbox: "CcuPipelinedMailbox", reset_ctrl: bool = True) -> list[int]:
        if self.codes is not None:
            return self.codes
        if self.status_tensor is not None:
            cpu_row = self.status_tensor.cpu()
            self.codes = [int(cpu_row[off].item()) for off in range(self.stages_per_launch)]
            return self.codes
        return self.freeze_from_ctrl(mailbox, reset=reset_ctrl)

    def check_and_raise(self, mailbox: "CcuPipelinedMailbox", reset_ctrl: bool = True) -> None:
        codes = self.resolve_codes(mailbox, reset_ctrl=reset_ctrl)
        for off, code in enumerate(codes):
            if code != STATUS_OK:
                mailbox._raise_for_status_code(code, self.base_stage + off)


class CcuPipelinedMailbox:
    """Ring-staged coherent-L2 mailbox pairing ``@triton.jit`` producers with IO-Die ``CCU`` DMA.

    ``src_tensor`` may be either a single ``torch.Tensor`` shared across all slots or a
    sequence of ``num_local_slots`` independent ``torch.Tensor`` allocations (one per slot).
    """

    def __init__(
        self,
        ctx: CcuContext,
        src_tensor: torch.Tensor | Sequence[torch.Tensor],
        dst_tensor: torch.Tensor,
        num_local_slots: int | None = None,
        num_stages: int = 4,
        sync_on_complete: bool = True,
        sync_on_start: bool | None = None,
        *,
        num_chunks: int = 1,
        chunk_bytes: int | None = None,
        max_put_bytes: int | None = None,
        num_channels: int = 1,
        publish_ready: bool = True,
        stages_per_launch: int = 1,
        spin_timeout_iters: int = 50_000_000,
        initial_epoch: int = 1,
        epoch_mode: str = "auto",
    ):
        import torch

        self.ctx = ctx
        if epoch_mode not in ("auto", "global", "per_stage"):
            raise ValueError(f"epoch_mode must be 'auto', 'global', or 'per_stage', got {epoch_mode!r}")
        self.epoch_mode = epoch_mode
        if type(num_chunks) is not int or not 1 <= num_chunks <= 8:
            raise ValueError("num_chunks must be an integer in [1, 8]")
        if chunk_bytes is not None and (num_chunks == 1 or type(chunk_bytes) is not int
                                        or not 1 <= chunk_bytes <= MAX_CCU_WRITE_BYTES):
            raise ValueError("chunk_bytes requires num_chunks > 1 and a size in [1, 256 MiB]")
        if max_put_bytes is not None:
            plan_chunk_bytes(int(max_put_bytes), num_chunks, chunk_bytes)
        if num_channels not in (1, 2):
            raise ValueError(f"num_channels must be 1 or 2, got {num_channels}")

        is_multi_src = isinstance(src_tensor, Sequence) and not isinstance(src_tensor, torch.Tensor)
        if is_multi_src:
            src_list = tuple(src_tensor)
            if not src_list:
                raise ValueError("src_tensor sequence must be non-empty")
            if num_local_slots is None:
                num_local_slots = len(src_list)
            elif int(num_local_slots) != len(src_list):
                raise ValueError(
                    f"Per-slot src_tensor sequence length ({len(src_list)}) must equal num_local_slots ({num_local_slots})"
                )
        else:
            src_list = (src_tensor, )  # type: ignore[assignment]
            if num_local_slots is None:
                num_local_slots = 1 if num_chunks > 1 else 4

        if num_chunks > 1 and int(num_local_slots) != 1:
            raise ValueError("chunked mode uses one logical put per peer, set num_local_slots=1")
        if type(stages_per_launch) is not int or not 1 <= stages_per_launch <= 8:
            raise ValueError("stages_per_launch must be an integer in [1, 8]")
        if num_chunks > 1 and stages_per_launch != 1:
            raise ValueError("stages_per_launch > 1 is only supported when num_chunks == 1")
        if int(spin_timeout_iters) < 1:
            raise ValueError(f"spin_timeout_iters must be >= 1, got {spin_timeout_iters}")
        if int(initial_epoch) < 1:
            raise ValueError(f"initial_epoch must be >= 1, got {initial_epoch}")

        self.num_chunks = num_chunks
        self.chunk_bytes = chunk_bytes
        self.num_channels = int(num_channels)
        self.publish_ready = bool(publish_ready)
        self.stages_per_launch = int(stages_per_launch)
        self.spin_timeout_iters = int(spin_timeout_iters)
        self.num_local_slots = int(num_local_slots)
        self.num_stages = int(num_stages)
        self.sync_on_complete = bool(sync_on_complete)
        self.sync_on_start = num_chunks > 1 if sync_on_start is None else bool(sync_on_start)
        if self.num_local_slots < 1:
            raise ValueError(f"num_local_slots must be >= 1, got {self.num_local_slots}")
        if self.num_stages < 1:
            raise ValueError(f"num_stages must be >= 1, got {self.num_stages}")
        if self.num_stages % self.stages_per_launch != 0:
            raise ValueError("num_stages must be divisible by stages_per_launch")

        self.src_tensors: tuple[torch.Tensor, ...] = src_list
        self._multi_src = len(self.src_tensors) > 1
        self.src_tensor = self.src_tensors[0]
        self.dst_tensor = dst_tensor

        self.n_peers = ctx.n_peers
        self.num_slices = self.num_local_slots * self.n_peers
        self._use_gm_peers = self.n_peers > ctx._max_inline_peers
        self.ready_base_word = compute_ready_base_word(self.num_slices)
        if num_chunks > 1:
            self.ctrl_stage_words = compute_chunked_stage_words(self.n_peers)
        else:
            self.ctrl_stage_words = self.ready_base_word + max(8, self.num_local_slots + 1) * _READY_STRIDE_WORDS

        self.ctrl_tensor = torch.zeros((self.num_stages, self.ctrl_stage_words), dtype=torch.int64, device=ctx.device)
        packed_meta = (self.num_local_slots << 32) | (self.ready_base_word & 0xFFFFFFFF)
        self.ctrl_tensor[:, _META_CONFIG_WORD] = packed_meta
        if num_chunks > 1:
            self.ctrl_tensor[:, _CHUNK_CONFIG_WORD] = num_chunks
            self.ctrl_tensor[:, _STEP_CONFIG_WORD] = chunk_bytes or 0

        ready_lines = num_chunks if num_chunks > 1 else ctx.world_size
        self.ready_tensor = torch.zeros(
            (self.num_stages, ready_lines, self.num_local_slots, _READY_STRIDE_WORDS),
            dtype=torch.int64,
            device=ctx.device,
        )
        # Per-launch peer error ring (rows 0..63), initial negative generation seed (row 64),
        # and CCU-owned double-buffered outgoing error-signal cachelines (rows 66+) so a delayed
        # producer modifying `ctrl_tensor` can never corrupt outgoing remote error signals.
        self._err_ring_slots = _ERR_RING_SLOTS
        err_sig_rows = 2 * self.num_local_slots
        shadow_desc_rows = (self.num_slices * _DESC_STRIDE_WORDS + _READY_STRIDE_WORDS - 1) // _READY_STRIDE_WORDS
        src_slot_rows = (2 * self.num_local_slots + _READY_STRIDE_WORDS - 1) // _READY_STRIDE_WORDS
        self._peer_err_ring = torch.zeros(
            (self._err_ring_slots + 2 + err_sig_rows + shadow_desc_rows + src_slot_rows, _READY_STRIDE_WORDS),
            dtype=torch.int64,
            device=ctx.device,
        )
        self._peer_err_ring[self._err_ring_slots, 0] = -int(initial_epoch)
        self._peer_err_ring[self._err_ring_slots,
                            3] = (_EPOCH_MODE_PER_STAGE if epoch_mode == "per_stage" else
                                  (_EPOCH_MODE_GLOBAL if epoch_mode == "global" else _EPOCH_MODE_AUTO))
        self._peer_err_ring[self._err_ring_slots, 5] = -int(initial_epoch)
        self._launch_status_pool = torch.zeros((_LAUNCH_STATUS_POOL_CAP, self.stages_per_launch), dtype=torch.int64,
                                               device=ctx.device)
        self._launch_status_base_ptr, _ = ctx.tensor_ptr_and_token(self._launch_status_pool)
        self._free_status_slots: list[int] = list(range(_LAUNCH_STATUS_POOL_CAP - 1, -1, -1))
        self._launch_seq = 0
        self._stage_status_owners: dict[int, _LaunchStatusRecord] = {}
        torch.npu.synchronize()

        self.slot_src_handles: tuple[tuple[int, int],
                                     ...] = tuple(ctx.tensor_ptr_and_token(t) for t in self.src_tensors)
        self.src_ptr, self.src_tok = self.slot_src_handles[0]
        self.ctrl_base_ptr, self.ctrl_tok = ctx.tensor_ptr_and_token(self.ctrl_tensor)
        self.ready_base_ptr, _ = ctx.tensor_ptr_and_token(self.ready_tensor)
        self._peer_err_base_ptr, self._peer_err_tok = ctx.tensor_ptr_and_token(self._peer_err_ring)

        # Force collective exchange during setup so asymmetrically replaced buffers never deadlock
        self.peer_dst_handles = ctx.exchange_tensor_handles(self.dst_tensor, cache=False)
        self.peer_ready_handles = (ctx.exchange_tensor_handles(self.ready_tensor, cache=False)
                                   if num_chunks == 1 else [])
        self.peer_err_handles = ctx.exchange_tensor_handles(self._peer_err_ring, cache=False)

        err_rows: list[list[int]] = []
        for peer in ctx.ordered_peers:
            ep, et = self.peer_err_handles[peer]
            err_rows.append([_u64_to_i64(ep), _u64_to_i64(et)])
        self._err_meta_tensor = torch.tensor(err_rows or [[0, 0]], dtype=torch.int64, device=ctx.device).contiguous()

        self._peer_meta_tensor: torch.Tensor | None = None
        self._peer_meta_ptr: int = 0
        if self._use_gm_peers:
            rows: list[list[int]] = []
            for peer in ctx.ordered_peers:
                dp, dt = self.peer_dst_handles[peer]
                rp, rt = self.peer_ready_handles[peer] if num_chunks == 1 else (0, 0)
                rows.append([_u64_to_i64(dp), _u64_to_i64(dt), _u64_to_i64(rp), _u64_to_i64(rt)])
            self._peer_meta_tensor = torch.tensor(rows, dtype=torch.int64, device=ctx.device).contiguous()
            self._peer_meta_ptr = int(self._peer_meta_tensor.data_ptr())
        torch.npu.synchronize()
        self._err_meta_ptr = int(self._err_meta_tensor.data_ptr())

        self._stage_args = [self._launch_args(s) for s in range(self.num_stages)]
        if num_chunks > 1:
            self._kernel_handle = self._register_chunked_kernel(
                ctx,
                num_chunks,
                self.sync_on_start,
                self.sync_on_complete,
                self.num_channels,
                self.spin_timeout_iters,
                track_peer_status=True,
                use_gm_peers=self._use_gm_peers,
            )
        else:
            self._kernel_handle = self._register_sidecar_kernel(
                ctx,
                self.num_local_slots,
                self.ready_base_word,
                self.ctrl_stage_words,
                self.sync_on_start,
                self.sync_on_complete,
                self.num_channels,
                self.publish_ready,
                self.stages_per_launch,
                self._use_gm_peers,
                self._multi_src,
                self.spin_timeout_iters,
                track_peer_status=True,
            )

    @property
    def commit_params(self) -> dict[str, int | bool]:
        """Return keyword arguments matching :func:`commit` for compile-time specialized callers."""
        return {
            "READY_BASE_WORD": self.ready_base_word,
            "SLOTS": self.num_local_slots,
            "PUBLISH_READY": self.publish_ready,
        }

    def stage_ctrl(self, stage: int) -> torch.Tensor:
        """Return the ``[ctrl_stage_words]`` ``int64`` control slice for ``stage`` to pass into ``@triton.jit``."""
        return self.ctrl_tensor[stage % self.num_stages]

    def stage_ready(self, stage: int) -> torch.Tensor:
        """Return ``int64`` ready lines indexed by ``[sender, slot, lane]`` or ``[chunk, 0, lane]``."""
        return self.ready_tensor[stage % self.num_stages]

    def peer_ordinal(self, target_rank: int) -> int:
        """Return ``0 .. n_peers - 1`` ordinal matching ``ctx.ordered_peers``."""
        return self.ctx.ordered_peers.index(target_rank)

    def slice_index(self, local_slot: int, peer_ord: int) -> int:
        """Return ``slice_idx`` expected by ``ccu_publish_slice_desc``."""
        return local_slot * self.n_peers + peer_ord

    def _raise_for_status_code(self, code: int, st_idx: int) -> None:
        tmo = getattr(self, "spin_timeout_iters", 50_000_000)
        if code == STATUS_TIMEOUT:
            raise TimeoutError(f"CCU mailbox timed out waiting for producer wakeup on stage {st_idx} "
                               f"(spin_timeout_iters={tmo})")
        if code == STATUS_CHUNK_OVERFLOW:
            raise RuntimeError(f"CCU mailbox rejected descriptor > MAX_CCU_WRITE_BYTES ({MAX_CCU_WRITE_BYTES} B) "
                               f"on stage {st_idx}")
        if code == STATUS_INVALID_PEER:
            raise RuntimeError(f"CCU mailbox received invalid target rank (self or out-of-range pe) on stage {st_idx}")
        raise RuntimeError(f"CCU mailbox failed with status={code} on stage {st_idx}")

    def check_stage_status(self, base_stage: int, reset: bool = True) -> None:
        """Inspect status for ``[base_stage .. base_stage + stages_per_launch)`` after completion."""
        s0 = int(base_stage) % self.num_stages
        owners = getattr(self, "_stage_status_owners", None)
        if isinstance(owners, dict) and s0 in owners:
            owners[s0].check_and_raise(self, reset_ctrl=reset)
            return
        tmo = getattr(self, "spin_timeout_iters", 50_000_000)
        rec = _LaunchStatusRecord(s0, self.stages_per_launch, tmo)
        rec.check_and_raise(self, reset_ctrl=reset)

    def _decref_status_record(self, rec: _LaunchStatusRecord) -> None:
        rec.refs -= 1
        if rec.refs <= 0 and rec.pool_slot is not None:
            slot, rec.pool_slot = rec.pool_slot, None
            self._free_status_slots.append(slot)

    def _acquire_launch_status_record(self, base_stage: int, *, add_work_ref: bool) -> tuple[_LaunchStatusRecord, int]:
        pool = getattr(self, "_launch_status_pool", None)
        tmo = getattr(self, "spin_timeout_iters", 50_000_000)
        owners = getattr(self, "_stage_status_owners", None)
        if owners is None:
            owners = {}
            self._stage_status_owners = owners
        prev = owners.get(base_stage)
        if pool is None:
            if prev is not None and prev.codes is None:
                prev.freeze_from_ctrl(self, reset=True)
            rec = _LaunchStatusRecord(base_stage, self.stages_per_launch, tmo)
            if add_work_ref:
                rec.refs += 1
            owners[base_stage] = rec
            return rec, 0

        if prev is not None:
            self._decref_status_record(prev)

        # Do NOT reset `row` on caller_stream here: CCU unconditionally writes every substage word
        # of `status_out_ptr` on `ccu_stream`, avoiding any asynchronous caller-stream zeroing race.
        if self._free_status_slots:
            slot = self._free_status_slots.pop()
            row = pool[slot]
            ptr = self._launch_status_base_ptr + slot * self.stages_per_launch * 8
            rec = _LaunchStatusRecord(
                base_stage,
                self.stages_per_launch,
                tmo,
                status_tensor=row,
                pool_slot=slot,
            )
        else:
            import contextlib
            import torch

            npu_mod = getattr(torch, "npu", None)
            stream_fn = getattr(npu_mod, "stream", None)
            stream_cls = getattr(npu_mod, "Stream", None)
            use_stream = callable(stream_fn) and (stream_cls is None or isinstance(self.ctx.ccu_stream, stream_cls))
            with stream_fn(self.ctx.ccu_stream) if use_stream else contextlib.nullcontext():
                extra = torch.empty((self.stages_per_launch, ), dtype=torch.int64, device=self.ctx.device)
            if hasattr(extra, "record_stream"):
                extra.record_stream(self.ctx.ccu_stream)
            ptr, _ = self.ctx.tensor_ptr_and_token(extra)
            rec = _LaunchStatusRecord(
                base_stage,
                self.stages_per_launch,
                tmo,
                status_tensor=extra,
                pool_slot=None,
            )
        if add_work_ref:
            rec.refs += 1
        owners[base_stage] = rec
        return rec, ptr

    def _launch_args(self, s: int) -> tuple[int, ...]:
        stage_ctrl_ptr = self.ctrl_base_ptr + s * self.ctrl_stage_words * 8
        if self.num_chunks > 1:
            ready_ptr = self.ready_base_ptr + s * self.num_chunks * _READY_STRIDE_WORDS * 8
            if self._use_gm_peers:
                return (stage_ctrl_ptr, self.src_ptr, self.src_tok, ready_ptr, self._peer_meta_ptr)
            args = [stage_ctrl_ptr, self.src_ptr, self.src_tok, ready_ptr]
            for peer in self.ctx.ordered_peers:
                args.extend(self.peer_dst_handles[peer])
            return tuple(args)
        stage_ready_byte_off = ((s * self.ctx.world_size + self.ctx.rank) * self.num_local_slots * _READY_STRIDE_WORDS *
                                8)
        if self._use_gm_peers:
            if not self._multi_src:
                return (stage_ctrl_ptr, self.src_ptr, self.src_tok, self.ctrl_tok, self._peer_meta_ptr,
                        stage_ready_byte_off)
            args = [stage_ctrl_ptr, self.ctrl_tok, self._peer_meta_ptr, stage_ready_byte_off]
            for sp, st in self.slot_src_handles:
                args.extend((sp, st))
            return tuple(args)
        if not self._multi_src:
            args = [stage_ctrl_ptr, self.src_ptr, self.src_tok, self.ctrl_tok]
        else:
            args = [stage_ctrl_ptr, self.ctrl_tok]
            for sp, st in self.slot_src_handles:
                args.extend((sp, st))
        for peer in self.ctx.ordered_peers:
            rp, rt = self.peer_ready_handles[peer]
            args.extend((*self.peer_dst_handles[peer], rp + stage_ready_byte_off, rt))
        return tuple(args)

    def prelaunch(
        self,
        stage: int,
        flush_host_queue: bool = False,
        record_event: bool = True,
        *,
        expected_epoch: int | None = None,
    ) -> CcuWork | None:
        """Launch the spinning IO-Die CCU sidecar on ``ctx.ccu_stream`` and optionally return a ``CcuWork`` handle."""
        stage_i = int(stage)
        if stage_i < 0:
            raise ValueError(f"stage must be non-negative, got {stage_i}")
        s = stage_i % self.num_stages
        if s + self.stages_per_launch > self.num_stages:
            raise ValueError(f"Multi-stage prelaunch(stage={stage_i} -> {s}) with stages_per_launch="
                             f"{self.stages_per_launch} exceeds num_stages={self.num_stages}; "
                             f"require (stage % num_stages) + stages_per_launch <= num_stages")
        if expected_epoch is not None:
            ep_i = int(expected_epoch)
            if ep_i < 1:
                raise ValueError(f"expected_epoch must be >= 1, got {ep_i}")
            ctrl_t = getattr(self, "ctrl_tensor", None)
            csw = getattr(self, "ctrl_stage_words", None)
            ring = getattr(self, "_peer_err_ring", None)
            if ctrl_t is not None and isinstance(csw, int) and hasattr(ctrl_t, "__setitem__"):
                import torch

                # Scope explicit `expected_epoch` strictly to the launched stage(s) without mutating
                # the mailbox-wide `initial_epoch` seed or erasing prior per-stage expiration state.
                npu_mod = getattr(torch, "npu", None)
                stream_fn = getattr(npu_mod, "stream", None)
                stream_cls = getattr(npu_mod, "Stream", None)
                if callable(stream_fn) and (stream_cls is None or isinstance(self.ctx.ccu_stream, stream_cls)):
                    with stream_fn(self.ctx.ccu_stream):
                        ctrl_t[s:s + self.stages_per_launch, csw - 1] = -ep_i
                        flush_fn = getattr(self.ctx, "_flush_host_task_queue", None)
                        if flush_fn is not None:
                            flush_fn(self.ctx.device_index)
                else:
                    ctrl_t[s:s + self.stages_per_launch, csw - 1] = -ep_i
                    flush_fn = getattr(self.ctx, "_flush_host_task_queue", None)
                    if flush_fn is not None:
                        flush_fn(self.ctx.device_index)
            elif ring is not None and hasattr(ring, "__setitem__"):
                ring[self._err_ring_slots, 0] = -ep_i

        rec, status_out_ptr = self._acquire_launch_status_record(s, add_work_ref=bool(record_event))
        if hasattr(self, "_err_meta_ptr"):
            seq = self._launch_seq
            self._launch_seq = seq + 1
            cur_err_off = (seq % self._err_ring_slots) * _READY_STRIDE_WORDS * 8
            clr_err_off = ((seq + self._err_ring_slots // 2) % self._err_ring_slots) * _READY_STRIDE_WORDS * 8
            stage_args = (
                *self._stage_args[s],
                self._peer_err_base_ptr,
                self._peer_err_tok,
                self._err_meta_ptr,
                cur_err_off,
                clr_err_off,
                status_out_ptr,
            )
        else:
            stage_args = self._stage_args[s]

        def _check_status() -> None:
            rec.check_and_raise(self)

        if record_event and not flush_host_queue:
            work = self.ctx.launch_and_record(self._kernel_handle, stage_args, status_check_cb=_check_status)
            orig_rel = work._release_cb

            def _rel(wait_streams: tuple[Any, ...] = ()) -> None:
                if orig_rel is not None:
                    try:
                        orig_rel(wait_streams)
                    except TypeError:
                        orig_rel()
                self._decref_status_record(rec)

            work._release_cb = _rel
            return work

        self.ctx.launch(self._kernel_handle, stage_args, flush_host_queue=flush_host_queue)
        if not record_event:
            return None
        ev, ptr = self.ctx._acquire_event_pair()
        ev.record(self.ctx.ccu_stream)
        work = self.ctx._make_work(ev, ptr, status_check_cb=_check_status)
        orig_rel2 = work._release_cb

        def _rel2(wait_streams: tuple[Any, ...] = ()) -> None:
            if orig_rel2 is not None:
                try:
                    orig_rel2(wait_streams)
                except TypeError:
                    orig_rel2()
            self._decref_status_record(rec)

        work._release_cb = _rel2
        return work

    @staticmethod
    @lru_cache(maxsize=None)
    def _register_sidecar_kernel(
        ctx: CcuContext,
        num_slots: int,
        ready_base_word: int,
        ctrl_stage_words: int,
        sync_on_start: bool,
        sync_on_complete: bool,
        num_channels: int = 1,
        publish_ready: bool = True,
        stages_per_launch: int = 1,
        use_gm_peers: bool = False,
        multi_src: bool = False,
        spin_timeout_iters: int = 50_000_000,
        *,
        track_peer_status: bool = False,
    ) -> int:
        n_peers = ctx.n_peers
        num_slices = num_slots * n_peers
        lanes = ctx.get_channel_lanes(num_channels)
        chs0 = lanes[0]
        pay_num_evs, pay_wave_cap = ctx._wave_params(max(1, num_slices))
        if track_peer_status and num_slices > 32 and pay_num_evs > 1:
            pay_num_evs = 1
            pay_wave_cap = 16
        sig_num_evs, sig_wave_cap = ctx._wave_params(max(1, n_peers))

        def _build(b: CcuProgramBuilder):
            extra_args = 6 if track_peer_status else 0
            if use_gm_peers and not multi_src:
                base_len = 6
                args = b.args(base_len + extra_args)
                a_ctrl_ptr, v_src_base, v_src_tok, v_ctrl_tok, v_meta_base, a_rdy_off = args[:6]
                v_src_bases = (v_src_base, ) * num_slots
                v_src_toks = (v_src_tok, ) * num_slots
                meta_blk = b.block_vars(4)
            elif use_gm_peers:
                base_len = 4 + 2 * num_slots
                args = b.args(base_len + extra_args)
                a_ctrl_ptr, v_ctrl_tok, v_meta_base, a_rdy_off = args[:4]
                v_src_bases = tuple(args[4 + 2 * s] for s in range(num_slots))
                v_src_toks = tuple(args[5 + 2 * s] for s in range(num_slots))
                meta_blk = b.block_vars(4)
            elif not multi_src:
                base_len = 4 + 4 * n_peers
                args = b.args(base_len + extra_args)
                a_ctrl_ptr, v_src_base, v_src_tok, v_ctrl_tok = args[:4]
                v_src_bases = (v_src_base, ) * num_slots
                v_src_toks = (v_src_tok, ) * num_slots
                p_args = args[4:base_len]
                v_pdst_base, v_pdst_tok = p_args[0::4], p_args[1::4]
                v_prdy_ptr, v_prdy_tok = p_args[2::4], p_args[3::4]
            else:
                hdr_len = 2 + 2 * num_slots
                base_len = hdr_len + 4 * n_peers
                args = b.args(base_len + extra_args)
                a_ctrl_ptr, v_ctrl_tok = args[0], args[1]
                v_src_bases = tuple(args[2 + 2 * s] for s in range(num_slots))
                v_src_toks = tuple(args[3 + 2 * s] for s in range(num_slots))
                p_args = args[hdr_len:base_len]
                v_pdst_base, v_pdst_tok = p_args[0::4], p_args[1::4]
                v_prdy_ptr, v_prdy_tok = p_args[2::4], p_args[3::4]

            if track_peer_status:
                my_err_base, my_err_tok, err_meta_ptr, cur_err_off, clr_err_off, status_out_ptr = args[base_len:]
                err_meta_blk = b.block_vars(2)
                evs_err = b.events(sig_num_evs)
                la_err = b.local_addr(my_err_tok)
                ra_err = b.remote_addr()
                v_eight = b.var(8)

            use_slot_loop = ((num_slots > 1) and (num_channels == 1) and (use_gm_peers or num_slices > 16)
                             and (not multi_src or track_peer_status))
            single_ev_pay = use_gm_peers or (track_peer_status and n_peers > 15)
            slot_num_evs, slot_wave_cap = ((1, 16) if single_ev_pay else ctx._wave_params(max(1, n_peers)))
            eff_pay_evs = (1 if single_ev_pay else (slot_num_evs if use_slot_loop else pay_num_evs))
            evs_pay = b.events(eff_pay_evs)
            evs_sig = b.events(sig_num_evs) if publish_ready else ()
            v_sig_bytes = b.var(num_slots * _READY_STRIDE_WORDS * 8)

            la_pay = b.local_addr(None if multi_src else v_src_toks[0])
            ra_pay = b.remote_addr()
            la_sig = b.local_addr(v_ctrl_tok)
            ra_sig = b.remote_addr()
            cap_slices = (0 if single_ev_pay else
                          (min(n_peers, slot_wave_cap) if use_slot_loop else min(num_slices, pay_wave_cap)))
            v_sent = [b.var(0) for _ in range(cap_slices)]

            v_off = b.var(0)
            v_dptr = b.var(0)
            v_eptr = b.var(0)
            v_tmp = b.var(0)
            v_zero = b.var(0)
            zeros2 = b.block_vars(2)
            for z_v in zeros2:
                b.assign_imm(z_v, 0)
            v_two = b.var(STATUS_TIMEOUT)
            v_neg_one = b.var(_READY_ERR_U64)
            v_err_sent = b.var(_READY_ERR_U64)
            v_spin_flag = b.var(0)
            v_spin_cnt = b.var(0)
            v_spin_one = b.var(1)
            v_sub_ok = b.var(1)
            v_prod_st = b.var(0)
            v_cand_ep = b.var(0)
            v_wake_ep = b.var(0)
            v_hint_ep = b.var(0)
            v_cand_neg = b.var(0)
            v_sn_st_gen = b.var(0)
            v_exp_neg = b.var(0)
            v_floor_neg = b.var(0)
            v_keep_old_exp = b.var(0)
            v_is_explicit = b.var(0)
            v_last_rej_neg = b.var(0)
            v_sn_torn = b.var(0)
            v_reject_late = b.var(0)
            v_rem_ep = b.var(0)
            v_neg_fwd = b.var(0)
            v_rem_zero = b.var(0)
            v_neg_zero = b.var(0)
            v_neg_done = b.var(0)
            v_auto_gen = b.var(0) if track_peer_status else 0
            v_res_gen = b.var(0) if track_peer_status else 0
            v_est_gl = b.var(0) if track_peer_status else 0
            v_sub_err = b.var(0)
            v_sub_rem = b.var(0) if stages_per_launch > 1 else 0
            v_sub_off = b.var(0) if stages_per_launch > 1 else 0
            v_eight_sub = (v_eight if track_peer_status else b.var(8)) if stages_per_launch > 1 else 0
            v_slot_desc = b.var(0) if use_slot_loop else 0
            v_slot_rem = b.var(0) if use_slot_loop else 0
            v_slot_srcp = b.var(0) if (use_slot_loop and multi_src) else 0
            src_pair = b.block_vars(2) if (use_slot_loop and multi_src) else ()
            blk = b.block_vars(4)
            v_ctrl_step = b.var(ctrl_stage_words * 8) if stages_per_launch > 1 else 0
            v_rdy_step = (b.var(ctx.world_size * num_slots * _READY_STRIDE_WORDS * 8) if
                          (stages_per_launch > 1 and publish_ready) else 0)
            stage_gen_byte_off = (ctrl_stage_words - 1) * 8
            stage_exp_byte_off = (ctrl_stage_words - 2) * 8
            stage_unver_byte_off = (ctrl_stage_words - 3) * 8
            stage_prev_ep_byte_off = (ctrl_stage_words - 4) * 8
            shadow_desc_base_off = _ERR_SIG_BYTE_OFF + 2 * num_slots * _READY_STRIDE_WORDS * 8
            src_table_off = shadow_desc_base_off + num_slices * _DESC_STRIDE_WORDS * 8
            if use_slot_loop and multi_src:
                for s_i in range(num_slots):
                    b.assign_var(src_pair[0], v_src_bases[s_i])
                    b.assign_var(src_pair[1], v_src_toks[s_i])
                    b.assign_imm(v_off, src_table_off + s_i * 16)
                    b.add(my_err_base, v_off, dst_var=v_dptr)
                    b.store_gm(v_dptr, src_pair[0], 2)

            def _fill_strided_gm(
                base_ptr_var: int,
                start_byte_off: int,
                stride_bytes: int,
                count: int,
                src_var: int,
                word_width: int,
                loop_label: str,
            ) -> None:
                if count <= 0:
                    return
                if count <= 2:
                    for idx in range(count):
                        b.assign_imm(v_off, start_byte_off + idx * stride_bytes)
                        b.add(base_ptr_var, v_off, dst_var=v_dptr)
                        b.store_gm(v_dptr, src_var, word_width)
                    return
                b.assign_imm(v_off, start_byte_off)
                b.add(base_ptr_var, v_off, dst_var=v_dptr)
                b.assign_imm(v_off, stride_bytes)
                b.assign_imm(v_eptr, count)
                b._ext.dowhile_begin(loop_label)
                b.store_gm(v_dptr, src_var, word_width)
                b.add(v_dptr, v_off, dst_var=v_dptr)
                b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                b._ext.dowhile_end(v_eptr, 0, CCU_COND_NE, loop_label)

            if track_peer_status:
                for sub_c in range(stages_per_launch):
                    b.assign_imm(v_off, sub_c * 8)
                    b.add(clr_err_off, v_off, dst_var=v_tmp)
                    b.add(my_err_base, v_tmp, dst_var=v_tmp)
                    b.store_gm(v_tmp, v_zero, 1)

            def _negate_epoch_u64(
                ep_var: int,
                hint_var: int,
                out_neg_var: int,
                tag: str,
                *,
                input_is_neg: bool = False,
            ) -> None:
                """Compute exact 64-bit ``out_neg_var = (-ep_var) mod 2**64`` in ``O(popcount) <= 64`` steps."""
                b.assign_imm(out_neg_var, 0)
                with b.if_block(ep_var, 0, CCU_COND_NE, label=f"mb_nep_{tag}"):
                    b.assign_imm(v_neg_done, 0)
                    if not input_is_neg:
                        b.add(ep_var, v_err_sent, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_neq_{tag}"):
                            b.assign_var(out_neg_var, v_err_sent)
                            b.assign_imm(v_neg_done, 1)
                        with b.if_block(v_neg_done, 0, CCU_COND_EQ, label=f"mb_nhc_{tag}"):
                            with b.if_block(hint_var, 0, CCU_COND_NE, label=f"mb_nhnz_{tag}"):
                                b.add(ep_var, hint_var, dst_var=v_tmp)
                                with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_nhok_{tag}"):
                                    b.assign_var(out_neg_var, hint_var)
                                    b.assign_imm(v_neg_done, 1)
                    with b.if_block(v_neg_done, 0, CCU_COND_EQ,
                                    label=f"mb_njm_{tag}") if not input_is_neg else nullcontext():
                        b.assign_var(v_rem_zero, ep_var)
                        b.assign_imm(out_neg_var, 0)
                        b.assign_imm(v_neg_fwd, 1 if input_is_neg else _READY_ERR_U64)
                        b.assign_imm(v_neg_zero, 0)
                        b._ext.dowhile_begin(f"mb_nlp_{tag}")
                        b.assign_var(v_dptr, v_rem_zero)
                        b.assign_imm(v_eptr, 64)
                        b._ext.dowhile_begin(f"mb_nct_{tag}")
                        b.add(v_dptr, v_dptr, dst_var=v_dptr)
                        b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                        b._ext.dowhile_end(v_dptr, 0, CCU_COND_NE, f"mb_nct_{tag}")
                        b.add(v_eptr, v_neg_zero, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_nsi_{tag}"):
                            b._ext.dowhile_begin(f"mb_nsh_{tag}")
                            b.add(v_neg_fwd, v_neg_fwd, dst_var=v_neg_fwd)
                            b.add(v_neg_zero, v_neg_one, dst_var=v_neg_zero)
                            b.add(v_tmp, v_neg_one, dst_var=v_tmp)
                            b._ext.dowhile_end(v_tmp, 0, CCU_COND_NE, f"mb_nsh_{tag}")
                        b.add(v_rem_zero, v_neg_fwd, dst_var=v_rem_zero)
                        b.add(out_neg_var, v_neg_fwd, dst_var=out_neg_var)
                        b._ext.dowhile_end(v_rem_zero, 0, CCU_COND_NE, f"mb_nlp_{tag}")

            def _test_msb_u64(
                diff_var: int,
                flag_out_var: int,
                loop_lbl: str,
                tag: str,
                *,
                fast_small: bool = True,
            ) -> None:
                """Set ``flag_out_var = 1`` if bit 63 (signed negative) of non-zero ``diff_var`` is ``1``."""
                b.assign_imm(v_neg_zero, 0)
                if fast_small:
                    b.assign_var(v_dptr, diff_var)
                    b.assign_var(v_rem_zero, diff_var)
                    b.assign_imm(v_eptr, 256)
                    b._ext.dowhile_begin(f"l2sm_{tag}")
                    b.add(v_dptr, v_spin_one, dst_var=v_dptr)
                    with b.if_block(v_dptr, 0, CCU_COND_EQ, label=f"l2sn_{tag}"):
                        b.assign_imm(flag_out_var, 1)
                        b.assign_imm(v_neg_zero, 1)
                        b.assign_imm(v_eptr, 1)
                    with b.if_block(v_neg_zero, 0, CCU_COND_EQ, label=f"l2sp_{tag}"):
                        b.add(v_rem_zero, v_neg_one, dst_var=v_rem_zero)
                        with b.if_block(v_rem_zero, 0, CCU_COND_EQ, label=f"l2spz_{tag}"):
                            b.assign_imm(v_neg_zero, 1)
                            b.assign_imm(v_eptr, 1)
                    b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                    b._ext.dowhile_end(v_eptr, 0, CCU_COND_NE, f"l2sm_{tag}")
                with b.if_block(v_neg_zero, 0, CCU_COND_EQ, label=f"l2lg_{tag}") if fast_small else nullcontext():
                    b.assign_var(v_rem_zero, diff_var)
                    b.assign_imm(v_neg_fwd, _READY_ERR_U64)
                    b.assign_imm(v_neg_zero, 0)
                    b._ext.dowhile_begin(loop_lbl)
                    b.assign_var(v_dptr, v_rem_zero)
                    b.assign_imm(v_eptr, 64)
                    b._ext.dowhile_begin(f"l2ct_{tag}")
                    b.add(v_dptr, v_dptr, dst_var=v_dptr)
                    b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                    b._ext.dowhile_end(v_dptr, 0, CCU_COND_NE, f"l2ct_{tag}")
                    with b.if_block(v_eptr, 63, CCU_COND_EQ, label=f"l2msb_{tag}"):
                        b.assign_imm(flag_out_var, 1)
                        b.assign_imm(v_rem_zero, 0)
                    with b.if_block(v_eptr, 63, CCU_COND_NE, label=f"l2clr_{tag}"):
                        b.add(v_eptr, v_neg_zero, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2shi_{tag}"):
                            b._ext.dowhile_begin(f"l2sh_{tag}")
                            b.add(v_neg_fwd, v_neg_fwd, dst_var=v_neg_fwd)
                            b.add(v_neg_zero, v_neg_one, dst_var=v_neg_zero)
                            b.add(v_tmp, v_neg_one, dst_var=v_tmp)
                            b._ext.dowhile_end(v_tmp, 0, CCU_COND_NE, f"l2sh_{tag}")
                        b.add(v_rem_zero, v_neg_fwd, dst_var=v_rem_zero)
                    b._ext.dowhile_end(v_rem_zero, 0, CCU_COND_NE, loop_lbl)

            def _spin_wait_reused(ptr_var: int, tag: str):
                b.assign_imm(v_err_sent, _READY_ERR_U64)
                b.assign_imm(v_last_rej_neg, 0)
                if track_peer_status:
                    b.assign_imm(v_auto_gen, 0)
                    # Resolve expected epoch: compute unwrapped global/per-stage automatic candidate first,
                    # then apply explicit `stage_gen_byte_off` override while advancing the global counter.
                    b.assign_imm(v_floor_neg, 0)
                    b.assign_imm(v_is_explicit, 0)
                    b.assign_imm(v_est_gl, 0)
                    b.assign_imm(v_off, _ERR_INIT_SEED_BYTE_OFF)
                    b.add(my_err_base, v_off, dst_var=v_eptr)
                    b.load_gm(v_eptr, v_tmp, 1)
                    with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_isd_{tag}"):
                        b.assign_imm(v_off, _ERR_GEN_BYTE_OFF)
                        b.add(my_err_base, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, v_tmp, 1)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_isz_{tag}"):
                            b.assign_imm(v_tmp, _READY_ERR_U64)
                        b.store_gm(v_eptr, v_tmp, 1)
                    b.assign_imm(v_off, _ERR_EPOCH_MODE_BYTE_OFF)
                    b.add(my_err_base, v_off, dst_var=v_dptr)
                    b.load_gm(v_dptr, v_rem_ep, 1)
                    with b.if_block(v_rem_ep, _EPOCH_MODE_GLOBAL, CCU_COND_EQ, label=f"mb_mglf_{tag}"):
                        b.assign_imm(v_est_gl, 1)
                    with b.if_block(v_rem_ep, _EPOCH_MODE_PER_STAGE, CCU_COND_EQ, label=f"mb_mps_{tag}"):
                        b.assign_imm(v_off, stage_prev_ep_byte_off)
                        b.add(ptr_var, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, v_exp_neg, 1)
                        with b.if_block(v_exp_neg, 0, CCU_COND_EQ, label=f"mb_p0_{tag}"):
                            b.load_gm(v_eptr, v_err_sent, 1)
                        with b.if_block(v_exp_neg, 0, CCU_COND_NE, label=f"mb_pn_{tag}"):
                            b.add(v_exp_neg, v_neg_one, dst_var=v_err_sent)
                    with b.if_block(v_rem_ep, _EPOCH_MODE_PER_STAGE, CCU_COND_NE, label=f"mb_mgl_{tag}"):
                        b.assign_imm(v_off, _ERR_GEN_BYTE_OFF)
                        b.add(my_err_base, v_off, dst_var=v_eptr)
                        b.load_gm(v_eptr, v_tmp, 1)
                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_inz_{tag}"):
                            b.assign_var(v_err_sent, v_tmp)
                        b.assign_imm(v_off, _ERR_HAS_PREV_BYTE_OFF)
                        b.add(my_err_base, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, v_exp_neg, 1)
                        with b.if_block(v_exp_neg, 0, CCU_COND_NE, label=f"mb_ghp_{tag}"):
                            b.assign_imm(v_est_gl, 1)
                            b.assign_imm(v_cand_neg, 0)
                            with b.if_block(cur_err_off, 0, CCU_COND_NE, label=f"mb_cof_{tag}"):
                                b.assign_var(v_tmp, cur_err_off)
                                b.assign_imm(v_off, (-_READY_STRIDE_WORDS * 8) & _READY_ERR_U64)
                                b._ext.dowhile_begin(f"mb_cfl_{tag}")
                                b.add(v_tmp, v_off, dst_var=v_tmp)
                                b.add(v_cand_neg, v_off, dst_var=v_cand_neg)
                                b._ext.dowhile_end(v_tmp, 0, CCU_COND_NE, f"mb_cfl_{tag}")
                            b.assign_imm(v_off, _ERR_PREV_RING_BYTE_OFF)
                            b.add(my_err_base, v_off, dst_var=v_dptr)
                            b.load_gm(v_dptr, v_rem_ep, 1)
                            b.add(v_rem_ep, v_cand_neg, dst_var=v_tmp)
                            with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_stn_{tag}"):
                                b.assign_imm(v_off, _READY_STRIDE_WORDS * 8)
                                b.add(v_rem_ep, v_off, dst_var=v_rem_ep)
                                with b.if_block(v_rem_ep, _ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8, CCU_COND_EQ,
                                                label=f"mb_stw0_{tag}"):
                                    b.assign_imm(v_rem_ep, 0)
                                b.add(v_rem_ep, v_cand_neg, dst_var=v_tmp)
                                with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_stsk_{tag}"):
                                    b._ext.dowhile_begin(f"mb_stlp_{tag}")
                                    b.add(v_rem_ep, v_off, dst_var=v_rem_ep)
                                    with b.if_block(v_rem_ep, _ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8, CCU_COND_EQ,
                                                    label=f"mb_stw_{tag}"):
                                        b.assign_imm(v_rem_ep, 0)
                                    b.add(v_err_sent, v_neg_one, dst_var=v_err_sent)
                                    b.add(v_rem_ep, v_cand_neg, dst_var=v_tmp)
                                    b._ext.dowhile_end(v_tmp, 0, CCU_COND_NE, f"mb_stlp_{tag}")
                    b.assign_var(v_res_gen, v_err_sent)
                    b.assign_imm(v_sn_torn, 0)
                    b.assign_imm(v_sub_err, 0)
                    b.assign_imm(v_off, stage_gen_byte_off)
                    b.add(ptr_var, v_off, dst_var=v_dptr)
                    b.load_gm(v_dptr, v_cand_ep, 1)
                    with b.if_block(v_cand_ep, 0, CCU_COND_NE, label=f"mb_sgen_{tag}"):
                        b.store_gm(v_dptr, v_zero, 1)
                        b.assign_imm(v_is_explicit, 1)
                        b.add(v_res_gen, v_spin_one, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_nng_{tag}"):
                            b.assign_imm(v_sn_torn, 1)
                        b.assign_var(v_err_sent, v_cand_ep)
                        b.add(v_err_sent, v_spin_one, dst_var=v_floor_neg)
                    b.assign_imm(v_keep_old_exp, 0)
                    b.assign_imm(v_off, stage_exp_byte_off)
                    b.add(ptr_var, v_off, dst_var=v_dptr)
                    b.load_gm(v_dptr, v_exp_neg, 1)
                    with b.if_block(v_exp_neg, 0, CCU_COND_NE, label=f"mb_hxp_{tag}"):
                        b.assign_imm(v_sn_torn, 1)

                    # Negate `-expected` (or `-auto`) once for both arbitrary-seed explicit->automatic
                    # counter progression (`expected >= auto`) and stage expiration checks (`cand > stage_exp`).
                    with b.if_block(v_sn_torn, 1, CCU_COND_EQ, label=f"mb_neg_{tag}"):
                        _negate_epoch_u64(v_err_sent, v_zero, v_cand_neg, f"kpo_{tag}", input_is_neg=True)
                        b.assign_var(v_sub_err, v_cand_neg)
                        with b.if_block(v_exp_neg, 0, CCU_COND_NE, label=f"mb_fxp_{tag}"):
                            b.add(v_cand_neg, v_exp_neg, dst_var=v_tmp)
                            with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_keq_{tag}"):
                                b.assign_imm(v_keep_old_exp, 1)
                            with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_kne_{tag}"):
                                _test_msb_u64(v_tmp, v_keep_old_exp, f"mb_kcm_{tag}", f"kp_{tag}", fast_small=False)
                            with b.if_block(v_keep_old_exp, 1, CCU_COND_EQ, label=f"mb_fkp_{tag}"):
                                b.assign_var(v_floor_neg, v_exp_neg)
                                with b.if_block(v_is_explicit, 0, CCU_COND_EQ, label=f"mb_fadv_{tag}"):
                                    b.add(v_exp_neg, v_neg_one, dst_var=v_err_sent)
                                    b.assign_imm(v_keep_old_exp, 0)
                            with b.if_block(v_keep_old_exp, 0, CCU_COND_EQ, label=f"mb_fgt_{tag}"):
                                with b.if_block(v_floor_neg, 0, CCU_COND_EQ, label=f"mb_fz0_{tag}"):
                                    b.assign_var(v_floor_neg, v_exp_neg)

                    with b.if_block(v_is_explicit, 0, CCU_COND_EQ, label=f"mb_waut_{tag}"):
                        b.assign_imm(v_off, _ERR_EPOCH_MODE_BYTE_OFF)
                        b.add(my_err_base, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, v_rem_ep, 1)
                        if stages_per_launch == 1:
                            with b.if_block(v_rem_ep, _EPOCH_MODE_AUTO, CCU_COND_EQ, label=f"mb_wau_{tag}"):
                                with b.if_block(v_est_gl, 1, CCU_COND_EQ, label=f"mb_waug_{tag}"):
                                    b.assign_var(v_auto_gen, v_err_sent)
                        with b.if_block(v_rem_ep, _EPOCH_MODE_GLOBAL, CCU_COND_EQ, label=f"mb_wglf_{tag}"):
                            b.add(v_err_sent, v_spin_one, dst_var=v_floor_neg)
                        with b.if_block(v_rem_ep, _EPOCH_MODE_PER_STAGE, CCU_COND_EQ, label=f"mb_wps_{tag}"):
                            b.assign_imm(v_off, stage_prev_ep_byte_off)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.store_gm(v_dptr, v_err_sent, 1)

                b.assign_imm(v_sub_ok, 1)
                if not track_peer_status:
                    b.assign_imm(v_sub_err, 0)
                b.assign_imm(v_spin_flag, 0)
                b.assign_imm(v_spin_cnt, 0)
                b._ext.dowhile_begin(f"l2s_{tag}")
                b.load_gm(ptr_var, v_spin_flag, 1)
                if track_peer_status:
                    with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"l2lt_{tag}"):
                        b.assign_imm(v_off, ready_base_word * 8)
                        b.add(ptr_var, v_off, dst_var=v_tmp)
                        b.load_gm(v_tmp, v_cand_ep, 1)
                        b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_tmp)
                        b.load_gm(v_tmp, v_wake_ep, 1)
                        b.assign_imm(v_off, _NEG_HINT_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_tmp)
                        b.load_gm(v_tmp, v_hint_ep, 1)
                        b.assign_imm(v_reject_late, 0)
                        b.assign_imm(v_cand_neg, 0)
                        with b.if_block(v_cand_ep, 0, CCU_COND_EQ, label=f"l2cz_{tag}"):
                            with b.if_block(v_is_explicit, 1, CCU_COND_EQ, label=f"l2cex_{tag}"):
                                b.assign_imm(v_reject_late, 1)
                            with b.if_block(v_floor_neg, 0, CCU_COND_NE, label=f"l2cfl_{tag}"):
                                b.assign_imm(v_reject_late, 1)
                            with b.if_block(v_wake_ep, 0, CCU_COND_NE, label=f"l2cwz_{tag}"):
                                b.assign_imm(v_reject_late, 1)
                            with b.if_block(v_hint_ep, 0, CCU_COND_NE, label=f"l2chz_{tag}"):
                                b.assign_imm(v_reject_late, 1)
                            with b.if_block(v_reject_late, 0, CCU_COND_EQ, label=f"l2cuz_{tag}"):
                                b.assign_imm(v_off, stage_unver_byte_off)
                                b.add(ptr_var, v_off, dst_var=v_eptr)
                                b.load_gm(v_eptr, v_exp_neg, 1)
                                with b.if_block(v_exp_neg, 0, CCU_COND_NE, label=f"l2uz_{tag}"):
                                    b.add(v_exp_neg, v_neg_one, dst_var=v_exp_neg)
                                    b.store_gm(v_eptr, v_exp_neg, 1)
                                    b.store_gm(ptr_var, v_zero, 1)
                                    b.assign_imm(v_reject_late, 2)
                        with b.if_block(v_cand_ep, 0, CCU_COND_NE, label=f"l2cn_{tag}"):
                            with b.if_block(v_last_rej_neg, 0, CCU_COND_NE, label=f"l2rc_{tag}"):
                                b.add(v_cand_ep, v_last_rej_neg, dst_var=v_tmp)
                                with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"l2rch_{tag}"):
                                    b.assign_var(v_cand_neg, v_last_rej_neg)
                                    b.assign_imm(v_reject_late, 3)
                            with b.if_block(v_reject_late, 0, CCU_COND_EQ, label=f"l2nc_{tag}"):
                                _negate_epoch_u64(v_cand_ep, v_hint_ep, v_cand_neg, tag)
                                with b.if_block(v_wake_ep, 0, CCU_COND_NE, label=f"l2wk_{tag}"):
                                    b.add(v_wake_ep, v_spin_one, dst_var=v_tmp)
                                    with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"l2wki_{tag}"):
                                        b.assign_imm(v_reject_late, 1)
                                    b.add(v_wake_ep, v_cand_neg, dst_var=v_tmp)
                                    with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2wkm_{tag}"):
                                        b.assign_imm(v_reject_late, 1)
                                with b.if_block(v_wake_ep, 0, CCU_COND_EQ, label=f"l2w0_{tag}"):
                                    with b.if_block(v_hint_ep, 0, CCU_COND_NE, label=f"l2hn_{tag}"):
                                        b.add(v_cand_ep, v_hint_ep, dst_var=v_tmp)
                                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2hnm_{tag}"):
                                            b.assign_imm(v_reject_late, 1)
                                with b.if_block(v_reject_late, 0, CCU_COND_EQ, label=f"l2fc_{tag}"):
                                    with b.if_block(v_floor_neg, 0, CCU_COND_NE, label=f"l2ex_{tag}"):
                                        b.add(v_cand_ep, v_floor_neg, dst_var=v_tmp)
                                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"l2eq_{tag}"):
                                            b.assign_imm(v_reject_late, 1)
                                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2ne_{tag}"):
                                            _test_msb_u64(v_tmp, v_reject_late, f"l2cm_{tag}", tag)
                                        with b.if_block(v_reject_late, 1, CCU_COND_EQ, label=f"l2sv_{tag}"):
                                            b.assign_var(v_last_rej_neg, v_cand_neg)

                        with b.if_block(v_reject_late, 0, CCU_COND_NE, label=f"l2rj_{tag}"):
                            # Non-destructive rejection for versioned (`v_reject_late == 1` or `3`) wakeups.
                            if num_slices > 0:
                                with b.if_block(v_reject_late, 3, CCU_COND_NE, label=f"l2rjf_{tag}"):
                                    b.assign_imm(v_off, (_DESC_BASE_WORD + 2) * 8)
                                    b.add(ptr_var, v_off, dst_var=v_dptr)
                                    b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                                    b.assign_imm(v_eptr, num_slices)
                                    b._ext.dowhile_begin(f"l2rjd_{tag}")
                                    b.load_gm(v_dptr, blk[0], 2)
                                    b.assign_var(v_tmp, blk[1])
                                    with b.if_block(blk[1], 0, CCU_COND_NE, label=f"l2rjg_{tag}"):
                                        b.add(blk[1], v_cand_neg, dst_var=v_tmp)
                                    with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"l2rjz_{tag}"):
                                        with b.if_block(v_reject_late, 2, CCU_COND_EQ, label=f"l2rjzw_{tag}"):
                                            b.store_gm(v_dptr, zeros2[0], 2)
                                    b.add(v_dptr, v_off, dst_var=v_dptr)
                                    b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                                    b._ext.dowhile_end(v_eptr, 0, CCU_COND_NE, f"l2rjd_{tag}")
                            b.assign_imm(v_spin_flag, 0)

                        with b.if_block(v_reject_late, 0, CCU_COND_EQ, label=f"l2okc_{tag}"):
                            # Capture generation-verified descriptors, status, and ready words BEFORE poll exit
                            # (`dowhile_end`), rejecting any uncommitted pending put (`blk[3] == -2`) as torn.
                            b.assign_imm(v_sn_torn, 0)
                            with b.if_block(v_cand_ep, 0, CCU_COND_EQ, label=f"mb_czn_{tag}"):
                                b.assign_imm(v_cand_neg, 0)
                            b.assign_var(v_rem_ep, v_cand_neg)
                            b.assign_imm(v_off, _STATUS_WORD * 8)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.load_gm(v_dptr, v_prod_st, 1)
                            b.assign_imm(v_off, _STATUS_EPOCH_WORD * 8)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.load_gm(v_dptr, v_sn_st_gen, 1)
                            if num_slices > 0:
                                b.assign_imm(v_off, _DESC_BASE_WORD * 8)
                                b.add(ptr_var, v_off, dst_var=v_dptr)
                                b.assign_imm(v_off, shadow_desc_base_off)
                                b.add(my_err_base, v_off, dst_var=v_eptr)
                                b.assign_imm(v_neg_fwd, num_slices)
                                b._ext.dowhile_begin(f"mb_dgl_{tag}")
                                b.load_gm(v_dptr, blk[0], 4)
                                b.assign_imm(v_neg_done, 1)
                                with b.if_block(blk[2], 0, CCU_COND_EQ, label=f"mb_dgz_{tag}"):
                                    b.assign_imm(v_neg_done, 0)
                                with b.if_block(blk[2], 0, CCU_COND_NE, label=f"mb_dgnz_{tag}"):
                                    b.add(blk[3], v_two, dst_var=v_tmp)
                                    with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_dgpt_{tag}"):
                                        b.assign_imm(v_neg_done, 0)
                                        b.assign_imm(v_sn_torn, 1)
                                    b.add(blk[3], v_rem_ep, dst_var=v_tmp)
                                    with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_dgm_{tag}"):
                                        b.assign_imm(v_neg_done, 0)
                                with b.if_block(v_neg_done, 1, CCU_COND_EQ, label=f"mb_dga2_{tag}"):
                                    b.store_gm(v_eptr, blk[0], 4)
                                with b.if_block(v_neg_done, 0, CCU_COND_EQ, label=f"mb_dgs_{tag}"):
                                    b.assign_imm(v_off, 16)
                                    b.add(v_eptr, v_off, dst_var=v_tmp)
                                    b.store_gm(v_tmp, zeros2[0], 2)
                                b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                                b.add(v_dptr, v_off, dst_var=v_dptr)
                                b.add(v_eptr, v_off, dst_var=v_eptr)
                                b.add(v_neg_fwd, v_neg_one, dst_var=v_neg_fwd)
                                b._ext.dowhile_end(v_neg_fwd, 0, CCU_COND_NE, f"mb_dgl_{tag}")
                            snap_sig_off = _ERR_SIG_BYTE_OFF
                            if publish_ready and n_peers > 0 and num_slots > 1:
                                b.assign_imm(v_off, (ready_base_word + _READY_STRIDE_WORDS) * 8)
                                b.add(ptr_var, v_off, dst_var=v_dptr)
                                b.assign_imm(v_off, snap_sig_off + _READY_STRIDE_WORDS * 8)
                                b.add(my_err_base, v_off, dst_var=v_eptr)
                                b.assign_imm(v_off, _READY_STRIDE_WORDS * 8)
                                b.assign_imm(v_neg_fwd, num_slots - 1)
                                b._ext.dowhile_begin(f"mb_rsn_{tag}")
                                b.load_gm(v_dptr, v_tmp, 1)
                                b.store_gm(v_eptr, v_tmp, 1)
                                b.add(v_dptr, v_off, dst_var=v_dptr)
                                b.add(v_eptr, v_off, dst_var=v_eptr)
                                b.add(v_neg_fwd, v_neg_one, dst_var=v_neg_fwd)
                                b._ext.dowhile_end(v_neg_fwd, 0, CCU_COND_NE, f"mb_rsn_{tag}")
                            b.assign_imm(v_off, ready_base_word * 8)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.load_gm(v_dptr, v_neg_done, 1)
                            b.add(v_neg_done, v_cand_neg, dst_var=v_neg_done)
                            with b.if_block(v_sn_torn, 1, CCU_COND_EQ, label=f"l2snt_{tag}"):
                                b.assign_imm(v_neg_done, 1)
                            b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.load_gm(v_dptr, v_tmp, 1)
                            b.assign_imm(v_eptr, 0)
                            with b.if_block(v_wake_ep, 0, CCU_COND_NE, label=f"l2wke_{tag}"):
                                b.assign_var(v_eptr, v_cand_neg)
                            b.add(v_tmp, v_eptr, dst_var=v_tmp)
                            with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2wkt_{tag}"):
                                b.assign_imm(v_neg_done, 1)
                            with b.if_block(v_neg_done, 0, CCU_COND_NE, label=f"l2torn_{tag}"):
                                b.assign_imm(v_spin_flag, 0)
                            with b.if_block(v_neg_done, 0, CCU_COND_EQ, label=f"l2snap_{tag}"):
                                b.assign_imm(v_sub_err, 0)
                                b.store_gm(ptr_var, v_zero, 1)
                                b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                                b.add(ptr_var, v_off, dst_var=v_dptr)
                                b.store_gm(v_dptr, v_zero, 1)
                                b.assign_imm(v_off, _NEG_HINT_WORD * 8)
                                b.add(ptr_var, v_off, dst_var=v_dptr)
                                b.store_gm(v_dptr, v_zero, 1)
                                b.assign_imm(v_off, stage_unver_byte_off)
                                b.add(ptr_var, v_off, dst_var=v_dptr)
                                b.store_gm(v_dptr, v_zero, 1)
                                _fill_strided_gm(
                                    ptr_var,
                                    (_DESC_BASE_WORD + 2) * 8,
                                    _DESC_STRIDE_WORDS * 8,
                                    num_slices,
                                    zeros2[0],
                                    2,
                                    f"l2clrd_{tag}",
                                )
                                if publish_ready and n_peers > 0:
                                    b.assign_imm(v_off, snap_sig_off)
                                    b.add(my_err_base, v_off, dst_var=v_eptr)
                                    b.store_gm(v_eptr, v_cand_ep, 1)
                                _fill_strided_gm(
                                    ptr_var,
                                    ready_base_word * 8,
                                    _READY_STRIDE_WORDS * 8,
                                    num_slots,
                                    v_zero,
                                    1,
                                    f"l2clrr_{tag}",
                                )
                                with b.if_block(v_prod_st, 0, CCU_COND_NE, label=f"l2pst_{tag}"):
                                    b.assign_imm(v_off, _STATUS_WORD * 8)
                                    b.add(ptr_var, v_off, dst_var=v_dptr)
                                    b.store_gm(v_dptr, v_zero, 1)
                                    b.assign_imm(v_off, _STATUS_EPOCH_WORD * 8)
                                    b.add(ptr_var, v_off, dst_var=v_dptr)
                                    b.store_gm(v_dptr, v_zero, 1)
                                    with b.if_block(v_sn_st_gen, 0, CCU_COND_NE, label=f"l2psg_{tag}"):
                                        b.add(v_sn_st_gen, v_rem_ep, dst_var=v_eptr)
                                        with b.if_block(v_eptr, 0, CCU_COND_NE, label=f"l2psm_{tag}"):
                                            b.assign_imm(v_prod_st, 0)
                                    with b.if_block(v_sn_st_gen, 0, CCU_COND_EQ, label=f"l2psz_{tag}"):
                                        b.assign_imm(v_off, stage_exp_byte_off)
                                        b.add(ptr_var, v_off, dst_var=v_dptr)
                                        b.load_gm(v_dptr, v_eptr, 1)
                                        with b.if_block(v_eptr, 0, CCU_COND_NE, label=f"l2pse_{tag}"):
                                            with b.if_block(v_cand_ep, 0, CCU_COND_NE, label=f"l2psc_{tag}"):
                                                b.assign_imm(v_prod_st, 0)
                                    with b.if_block(v_prod_st, 0, CCU_COND_NE, label=f"l2psf_{tag}"):
                                        b.assign_imm(v_sub_ok, 0)
                                        b.assign_var(v_sub_err, v_prod_st)
                                with b.if_block(v_cand_ep, 0, CCU_COND_NE, label=f"mb_cgen_{tag}"):
                                    b.assign_var(v_sn_st_gen, v_err_sent)
                                    b.assign_var(v_err_sent, v_cand_neg)
                                    b.assign_imm(v_off, stage_prev_ep_byte_off)
                                    b.add(ptr_var, v_off, dst_var=v_dptr)
                                    b.load_gm(v_dptr, v_eptr, 1)
                                    b.store_gm(v_dptr, v_cand_neg, 1)
                                    if stages_per_launch == 1:
                                        with b.if_block(v_is_explicit, 0, CCU_COND_EQ, label=f"mb_cga_{tag}"):
                                            with b.if_block(v_sub_ok, 1, CCU_COND_EQ, label=f"mb_cgok_{tag}"):
                                                b.assign_imm(v_off, _ERR_EPOCH_MODE_BYTE_OFF)
                                                b.add(my_err_base, v_off, dst_var=v_dptr)
                                                b.load_gm(v_dptr, v_rem_ep, 1)
                                                with b.if_block(v_rem_ep, _EPOCH_MODE_AUTO, CCU_COND_EQ,
                                                                label=f"mb_cgm_{tag}"):
                                                    with b.if_block(v_eptr, 0, CCU_COND_EQ, label=f"mb_cgf_{tag}"):
                                                        b.assign_imm(v_off, _ERR_LAST_ACC_BYTE_OFF)
                                                        b.add(my_err_base, v_off, dst_var=v_eptr)
                                                        b.load_gm(v_eptr, v_tmp, 1)
                                                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_cgl_{tag}"):
                                                            b.add(v_cand_ep, v_tmp, dst_var=v_tmp)
                                                            with b.if_block(v_tmp, 0, CCU_COND_EQ,
                                                                            label=f"mb_cgp_{tag}"):
                                                                b.assign_var(v_auto_gen, v_sn_st_gen)
                                                                b.assign_imm(v_rem_ep, _EPOCH_MODE_PER_STAGE)
                                                                b.store_gm(v_dptr, v_rem_ep, 1)
                                                            with b.if_block(v_tmp, 0, CCU_COND_NE,
                                                                            label=f"mb_cgn_{tag}"):
                                                                b.assign_imm(v_rem_ep, _EPOCH_MODE_GLOBAL)
                                                                b.store_gm(v_dptr, v_rem_ep, 1)

                b.add(v_spin_cnt, v_spin_one, dst_var=v_spin_cnt)
                with b.if_block(v_spin_flag, 0, CCU_COND_EQ, label=f"l2c_{tag}"):
                    with b.if_block(v_spin_cnt, int(spin_timeout_iters), CCU_COND_EQ, label=f"l2t_{tag}"):
                        b.assign_imm(v_spin_flag, STATUS_TIMEOUT)
                b._ext.dowhile_end(v_spin_flag, 0, CCU_COND_EQ, f"l2s_{tag}")

                if not track_peer_status:
                    with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"l2ok_{tag}"):
                        b.store_gm(ptr_var, v_zero, 1)
                        b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_tmp)
                        b.store_gm(v_tmp, v_zero, 1)
                        b.assign_imm(v_off, _NEG_HINT_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_tmp)
                        b.store_gm(v_tmp, v_zero, 1)
                        if not publish_ready:
                            b.assign_imm(v_off, ready_base_word * 8)
                            b.add(ptr_var, v_off, dst_var=v_tmp)
                            b.store_gm(v_tmp, v_zero, 1)
                        b.assign_imm(v_off, _STATUS_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_tmp)
                        b.load_gm(v_tmp, v_prod_st, 1)
                        with b.if_block(v_prod_st, 0, CCU_COND_NE, label=f"l2pst_{tag}"):
                            b.assign_imm(v_sub_ok, 0)
                            b.assign_var(v_sub_err, v_prod_st)

                if track_peer_status:
                    b.assign_var(v_wake_ep, v_sub_err)
                    with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"mb_gok_{tag}"):
                        b.assign_var(v_wake_ep, v_cand_ep)

                with b.if_block(v_spin_flag, STATUS_TIMEOUT, CCU_COND_EQ, label=f"l2er_{tag}"):
                    b.assign_imm(v_sub_ok, 0)
                    b.assign_imm(v_sub_err, STATUS_TIMEOUT)
                    if track_peer_status:
                        b.store_gm(ptr_var, v_zero, 1)
                        b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_dptr)
                        b.store_gm(v_dptr, v_zero, 1)
                        b.assign_imm(v_off, _NEG_HINT_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_dptr)
                        b.store_gm(v_dptr, v_zero, 1)
                        b.assign_imm(v_off, _STATUS_EPOCH_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_dptr)
                        b.store_gm(v_dptr, v_zero, 1)
                        b.assign_imm(v_off, _STATUS_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_dptr)
                        b.store_gm(v_dptr, v_zero, 1)
                        _fill_strided_gm(
                            ptr_var,
                            ready_base_word * 8,
                            _READY_STRIDE_WORDS * 8,
                            num_slots,
                            v_zero,
                            1,
                            f"l2err_{tag}",
                        )
                        with b.if_block(v_keep_old_exp, 0, CCU_COND_EQ, label=f"l2upx_{tag}"):
                            b.assign_imm(v_off, stage_exp_byte_off)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.store_gm(v_dptr, v_err_sent, 1)
                        b.assign_imm(v_off, stage_unver_byte_off)
                        b.add(ptr_var, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, v_tmp, 1)
                        b.add(v_tmp, v_spin_one, dst_var=v_tmp)
                        b.store_gm(v_dptr, v_tmp, 1)
                    else:
                        b.store_gm(ptr_var, v_two, 1)
                        b.assign_imm(v_off, _STATUS_WORD * 8)
                        b.add(ptr_var, v_off, dst_var=v_tmp)
                        b.store_gm(v_tmp, v_two, 1)

                if track_peer_status:
                    last_sub_cm = (b.if_block(v_sub_rem, 1, CCU_COND_EQ, label=f"mb_glst_{tag}")
                                   if stages_per_launch > 1 else nullcontext())
                    with last_sub_cm:
                        b.assign_imm(v_off, _ERR_EPOCH_MODE_BYTE_OFF)
                        b.add(my_err_base, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, v_rem_ep, 1)
                        with b.if_block(v_rem_ep, _EPOCH_MODE_PER_STAGE, CCU_COND_NE, label=f"mb_gup_{tag}"):
                            b.assign_imm(v_sn_torn, 1)
                            b.assign_var(v_sn_st_gen, v_err_sent)
                            with b.if_block(v_is_explicit, 1, CCU_COND_EQ, label=f"mb_gex_{tag}"):
                                b.add(v_res_gen, v_spin_one, dst_var=v_eptr)
                                with b.if_block(v_eptr, 0, CCU_COND_NE, label=f"mb_gn1_{tag}"):
                                    b.add(v_wake_ep, v_res_gen, dst_var=v_tmp)
                                    with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_gd0_{tag}"):
                                        b.assign_imm(v_prod_st, 0)
                                        _test_msb_u64(v_tmp, v_prod_st, f"mb_gcm_{tag}", f"cg_{tag}", fast_small=False)
                                        with b.if_block(v_prod_st, 1, CCU_COND_EQ, label=f"mb_gsk_{tag}"):
                                            b.assign_var(v_sn_torn, v_est_gl)
                                            b.assign_var(v_sn_st_gen, v_res_gen)
                            with b.if_block(v_sn_torn, 1, CCU_COND_EQ, label=f"mb_gwr_{tag}"):
                                with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"mb_gla_{tag}"):
                                    with b.if_block(v_cand_ep, 0, CCU_COND_NE, label=f"mb_glc_{tag}"):
                                        b.assign_imm(v_off, _ERR_LAST_ACC_BYTE_OFF)
                                        b.add(my_err_base, v_off, dst_var=v_dptr)
                                        b.store_gm(v_dptr, v_err_sent, 1)
                                b.assign_imm(v_off, _ERR_HAS_PREV_BYTE_OFF)
                                b.add(my_err_base, v_off, dst_var=v_dptr)
                                b.store_gm(v_dptr, v_spin_one, 1)
                                b.assign_imm(v_off, _ERR_PREV_RING_BYTE_OFF)
                                b.add(my_err_base, v_off, dst_var=v_dptr)
                                b.store_gm(v_dptr, cur_err_off, 1)
                                b.assign_imm(v_off, _ERR_GEN_BYTE_OFF)
                                b.add(my_err_base, v_off, dst_var=v_dptr)
                                b.add(v_sn_st_gen, v_neg_one, dst_var=v_tmp)
                                b.store_gm(v_dptr, v_tmp, 1)
                            b.assign_imm(v_sn_torn, 0)

                # Scrub cancelled staged descriptors on local failure while preserving newer-epoch puts
                with b.if_block(v_sub_ok, 0, CCU_COND_EQ, label=f"mb_dsc_{tag}"):
                    if track_peer_status and num_slices > 0:
                        b.assign_imm(v_rem_ep, _NEG_DESC_PENDING_U64)
                        b.assign_imm(v_off, (_DESC_BASE_WORD + 2) * 8)
                        b.add(ptr_var, v_off, dst_var=v_dptr)
                        b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                        b.assign_imm(v_eptr, num_slices)
                        b._ext.dowhile_begin(f"mb_dscl_{tag}")
                        b.load_gm(v_dptr, blk[0], 2)
                        b.assign_imm(v_neg_done, 0)
                        with b.if_block(blk[1], 0, CCU_COND_EQ, label=f"mb_dsz_{tag}"):
                            b.assign_imm(v_neg_done, 1)
                        with b.if_block(blk[1], 0, CCU_COND_NE, label=f"mb_dsn_{tag}"):
                            b.add(blk[1], v_err_sent, dst_var=v_tmp)
                            with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_dse_{tag}"):
                                b.assign_imm(v_neg_done, 1)
                            b.add(blk[1], v_rem_ep, dst_var=v_tmp)
                            with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_dsp_{tag}"):
                                b.assign_imm(v_neg_done, 1)
                        with b.if_block(v_neg_done, 1, CCU_COND_EQ, label=f"mb_dscw_{tag}"):
                            b.store_gm(v_dptr, zeros2[0], 2)
                        b.add(v_dptr, v_off, dst_var=v_dptr)
                        b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                        b._ext.dowhile_end(v_eptr, 0, CCU_COND_NE, f"mb_dscl_{tag}")
                    else:
                        _fill_strided_gm(
                            ptr_var,
                            (_DESC_BASE_WORD + 2) * 8,
                            _DESC_STRIDE_WORDS * 8,
                            num_slices,
                            zeros2[0],
                            2,
                            f"mb_dscl_{tag}",
                        )

                if track_peer_status:
                    with b.if_block(v_sub_ok, 0, CCU_COND_EQ, label=f"mb_perr_{tag}"):
                        if stages_per_launch > 1:
                            b.add(cur_err_off, v_sub_off, dst_var=v_eptr)
                        else:
                            b.assign_var(v_eptr, cur_err_off)
                        b.add(my_err_base, v_eptr, dst_var=v_tmp)
                        b.store_gm(v_tmp, v_sub_err, 1)
                        if n_peers > 0:
                            b.set_addr(la_err, v_tmp)
                            for w_start in range(0, n_peers, sig_wave_cap):
                                w_end = min(n_peers, w_start + sig_wave_cap)
                                err_masks = [0] * sig_num_evs
                                for pi in range(w_start, w_end):
                                    wi = pi - w_start
                                    gi = wi // 16
                                    bit = wi % 16
                                    b.assign_imm(v_off, pi * 16)
                                    b.add(err_meta_ptr, v_off, dst_var=v_dptr)
                                    b.load_gm(v_dptr, err_meta_blk[0], 2)
                                    b.add(err_meta_blk[0], v_eptr, dst_var=v_dptr)
                                    b.set_addr(ra_err, v_dptr, err_meta_blk[1])
                                    err_masks[gi] |= b.write_mem(chs0[pi], ra_err, la_err, v_eight, evs_err[gi], bit)
                                for gi, mask in enumerate(err_masks):
                                    b.wait_event(evs_err[gi], mask)

            def _check_peer_substage_err(tag: str) -> None:
                if stages_per_launch > 1:
                    b.add(cur_err_off, v_sub_off, dst_var=v_tmp)
                    b.add(my_err_base, v_tmp, dst_var=v_tmp)
                else:
                    b.add(my_err_base, cur_err_off, dst_var=v_tmp)
                b.load_gm(v_tmp, v_eptr, 1)
                with b.if_block(v_eptr, 0, CCU_COND_NE, label=f"mb_prchk_{tag}"):
                    b.assign_imm(v_sub_ok, 0)
                    if stages_per_launch == 1:
                        with b.if_block(v_auto_gen, 0, CCU_COND_NE, label=f"mb_prau_{tag}"):
                            b.assign_var(v_err_sent, v_auto_gen)
                            b.assign_imm(v_keep_old_exp, 0)
                            b.assign_imm(v_off, stage_prev_ep_byte_off)
                            b.add(a_ctrl_ptr, v_off, dst_var=v_dptr)
                            b.store_gm(v_dptr, v_auto_gen, 1)
                            b.assign_imm(v_off, _ERR_EPOCH_MODE_BYTE_OFF)
                            b.add(my_err_base, v_off, dst_var=v_dptr)
                            b.assign_imm(v_tmp, _EPOCH_MODE_GLOBAL)
                            b.store_gm(v_dptr, v_tmp, 1)
                            b.assign_imm(v_off, _ERR_HAS_PREV_BYTE_OFF)
                            b.add(my_err_base, v_off, dst_var=v_dptr)
                            b.store_gm(v_dptr, v_spin_one, 1)
                            b.assign_imm(v_off, _ERR_PREV_RING_BYTE_OFF)
                            b.add(my_err_base, v_off, dst_var=v_dptr)
                            b.store_gm(v_dptr, cur_err_off, 1)
                            b.assign_imm(v_off, _ERR_GEN_BYTE_OFF)
                            b.add(my_err_base, v_off, dst_var=v_dptr)
                            b.add(v_auto_gen, v_neg_one, dst_var=v_tmp)
                            b.store_gm(v_dptr, v_tmp, 1)
                        with b.if_block(v_auto_gen, 0, CCU_COND_EQ, label=f"mb_pra0_{tag}"):
                            with b.if_block(v_is_explicit, 0, CCU_COND_EQ, label=f"mb_prae_{tag}"):
                                b.assign_imm(v_off, _ERR_EPOCH_MODE_BYTE_OFF)
                                b.add(my_err_base, v_off, dst_var=v_dptr)
                                b.load_gm(v_dptr, v_tmp, 1)
                                with b.if_block(v_tmp, _EPOCH_MODE_AUTO, CCU_COND_EQ, label=f"mb_pram_{tag}"):
                                    b.assign_imm(v_off, stage_prev_ep_byte_off)
                                    b.add(a_ctrl_ptr, v_off, dst_var=v_eptr)
                                    b.store_gm(v_eptr, v_err_sent, 1)
                                    b.assign_imm(v_tmp, _EPOCH_MODE_GLOBAL)
                                    b.store_gm(v_dptr, v_tmp, 1)
                                    b.add(my_err_base, cur_err_off, dst_var=v_tmp)
                                    b.load_gm(v_tmp, v_eptr, 1)
                    with b.if_block(v_keep_old_exp, 0, CCU_COND_EQ, label=f"mb_prexp_{tag}"):
                        b.assign_imm(v_off, stage_exp_byte_off)
                        b.add(a_ctrl_ptr, v_off, dst_var=v_dptr)
                        b.store_gm(v_dptr, v_err_sent, 1)
                    with b.if_block(v_sub_err, 0, CCU_COND_EQ, label=f"mb_prset_{tag}"):
                        b.assign_var(v_sub_err, v_eptr)

            if stages_per_launch > 1:
                b.assign_imm(v_sub_rem, stages_per_launch)
                b.assign_imm(v_sub_off, 0)
                b._ext.dowhile_begin("mb_subl")

            _spin_wait_reused(a_ctrl_ptr, "s_0")
            if track_peer_status and n_peers > 0:
                b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY)
            elif sync_on_start:
                if stages_per_launch > 1:
                    with b.if_block(v_sub_off, 0, CCU_COND_EQ, label="mb_s0bar"):
                        b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY)
                else:
                    b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY)
            if track_peer_status:
                _check_peer_substage_err("0")

            with b.if_block(v_sub_ok, 1, CCU_COND_EQ, label="mb_ok_s0_0"):
                if num_slices > 0 and use_slot_loop:
                    if track_peer_status:
                        b.assign_imm(v_off, shadow_desc_base_off)
                        b.add(my_err_base, v_off, dst_var=v_slot_desc)
                    else:
                        b.assign_imm(v_off, _DESC_BASE_WORD * 8)
                        b.add(a_ctrl_ptr, v_off, dst_var=v_slot_desc)
                    if multi_src:
                        b.assign_imm(v_off, src_table_off)
                        b.add(my_err_base, v_off, dst_var=v_slot_srcp)
                    b.assign_imm(v_slot_rem, num_slots)
                    b._ext.dowhile_begin("mb_sllp")
                    if multi_src:
                        b.load_gm(v_slot_srcp, src_pair[0], 2)
                        cur_sbase, cur_stok = src_pair[0], src_pair[1]
                    else:
                        cur_sbase, cur_stok = v_src_bases[0], None
                    for w_start in range(0, n_peers, slot_wave_cap):
                        w_end = min(n_peers, w_start + slot_wave_cap)
                        if single_ev_pay:
                            for pi in range(w_start, w_end):
                                b.assign_imm(v_off, pi * _DESC_STRIDE_WORDS * 8)
                                b.add(v_slot_desc, v_off, dst_var=v_dptr)
                                b.load_gm(v_dptr, blk[0], 4)
                                with b.if_block(blk[2], 0, CCU_COND_NE, f"mb_w_sl_{pi}"):
                                    b.add(cur_sbase, blk[0], dst_var=v_tmp)
                                    if multi_src:
                                        b.set_addr(la_pay, v_tmp, cur_stok)
                                    else:
                                        b.set_addr(la_pay, v_tmp)
                                    if not use_gm_peers:
                                        d_base, d_tok = v_pdst_base[pi], v_pdst_tok[pi]
                                    else:
                                        b.assign_imm(v_off, pi * 32)
                                        b.add(v_meta_base, v_off, dst_var=v_tmp)
                                        b.load_gm(v_tmp, meta_blk[0], 4)
                                        d_base, d_tok = meta_blk[0], meta_blk[1]
                                    b.add(d_base, blk[1], dst_var=v_tmp)
                                    b.set_addr(ra_pay, v_tmp, d_tok)
                                    b.write_mem(chs0[pi], ra_pay, la_pay, blk[2], evs_pay[0], 0)
                                    b.wait_event(evs_pay[0], 1)
                                    if not track_peer_status:
                                        b.assign_imm(v_off, 16)
                                        b.add(v_dptr, v_off, dst_var=v_tmp)
                                        b.store_gm(v_tmp, zeros2[0], 2)
                        else:
                            for pi in range(w_start, w_end):
                                wi = pi - w_start
                                ev = evs_pay[wi // 16]
                                bit = wi % 16
                                b.assign_imm(v_sent[wi], 0)
                                b.assign_imm(v_off, pi * _DESC_STRIDE_WORDS * 8)
                                b.add(v_slot_desc, v_off, dst_var=v_dptr)
                                b.load_gm(v_dptr, blk[0], 4)
                                with b.if_block(blk[2], 0, CCU_COND_NE, f"mb_w_sl_{pi}"):
                                    b.assign_imm(v_sent[wi], 1)
                                    b.add(cur_sbase, blk[0], dst_var=v_tmp)
                                    if multi_src:
                                        b.set_addr(la_pay, v_tmp, cur_stok)
                                    else:
                                        b.set_addr(la_pay, v_tmp)
                                    b.add(v_pdst_base[pi], blk[1], dst_var=v_tmp)
                                    b.set_addr(ra_pay, v_tmp, v_pdst_tok[pi])
                                    b.write_mem(chs0[pi], ra_pay, la_pay, blk[2], ev, bit)
                                    if not track_peer_status:
                                        b.assign_imm(v_off, 16)
                                        b.add(v_dptr, v_off, dst_var=v_tmp)
                                        b.store_gm(v_tmp, zeros2[0], 2)
                            for pi in range(w_start, w_end):
                                wi = pi - w_start
                                ev = evs_pay[wi // 16]
                                bit = wi % 16
                                with b.if_block(v_sent[wi], 1, CCU_COND_EQ, f"mb_ew_sl_{pi}"):
                                    b.wait_event(ev, 1 << bit)
                    b.assign_imm(v_off, n_peers * _DESC_STRIDE_WORDS * 8)
                    b.add(v_slot_desc, v_off, dst_var=v_slot_desc)
                    if multi_src:
                        b.assign_imm(v_off, 16)
                        b.add(v_slot_srcp, v_off, dst_var=v_slot_srcp)
                    b.add(v_slot_rem, v_neg_one, dst_var=v_slot_rem)
                    b._ext.dowhile_end(v_slot_rem, 0, CCU_COND_NE, "mb_sllp")
                elif num_slices > 0:
                    for w_start in range(0, num_slices, pay_wave_cap):
                        w_end = min(num_slices, w_start + pay_wave_cap)
                        if single_ev_pay:
                            for slice_id in range(w_start, w_end):
                                slot = slice_id // n_peers
                                pi = slice_id % n_peers
                                ch = lanes[slot % num_channels][pi]
                                if track_peer_status:
                                    b.assign_imm(v_off, shadow_desc_base_off + slice_id * _DESC_STRIDE_WORDS * 8)
                                    b.add(my_err_base, v_off, dst_var=v_dptr)
                                else:
                                    b.assign_imm(v_off, (_DESC_BASE_WORD + slice_id * _DESC_STRIDE_WORDS) * 8)
                                    b.add(a_ctrl_ptr, v_off, dst_var=v_dptr)
                                b.load_gm(v_dptr, blk[0], 4)
                                with b.if_block(blk[2], 0, CCU_COND_NE, f"mb_w_s0_{slice_id}"):
                                    b.add(v_src_bases[slot], blk[0], dst_var=v_tmp)
                                    if multi_src:
                                        b.set_addr(la_pay, v_tmp, v_src_toks[slot])
                                    else:
                                        b.set_addr(la_pay, v_tmp)
                                    if not use_gm_peers:
                                        d_base, d_tok = v_pdst_base[pi], v_pdst_tok[pi]
                                    else:
                                        b.assign_imm(v_off, pi * 32)
                                        b.add(v_meta_base, v_off, dst_var=v_tmp)
                                        b.load_gm(v_tmp, meta_blk[0], 4)
                                        d_base, d_tok = meta_blk[0], meta_blk[1]
                                    b.add(d_base, blk[1], dst_var=v_tmp)
                                    b.set_addr(ra_pay, v_tmp, d_tok)
                                    b.write_mem(ch, ra_pay, la_pay, blk[2], evs_pay[0], 0)
                                    b.wait_event(evs_pay[0], 1)
                                    if not track_peer_status:
                                        b.assign_imm(v_off, 16)
                                        b.add(v_dptr, v_off, dst_var=v_tmp)
                                        b.store_gm(v_tmp, zeros2[0], 2)
                        else:
                            for slice_id in range(w_start, w_end):
                                wi = slice_id - w_start
                                ev = evs_pay[wi // 16]
                                bit = wi % 16
                                slot = slice_id // n_peers
                                pi = slice_id % n_peers
                                ch = lanes[slot % num_channels][pi]
                                b.assign_imm(v_sent[wi], 0)
                                if track_peer_status:
                                    b.assign_imm(v_off, shadow_desc_base_off + slice_id * _DESC_STRIDE_WORDS * 8)
                                    b.add(my_err_base, v_off, dst_var=v_dptr)
                                else:
                                    b.assign_imm(v_off, (_DESC_BASE_WORD + slice_id * _DESC_STRIDE_WORDS) * 8)
                                    b.add(a_ctrl_ptr, v_off, dst_var=v_dptr)
                                b.load_gm(v_dptr, blk[0], 4)
                                with b.if_block(blk[2], 0, CCU_COND_NE, f"mb_w_s0_{slice_id}"):
                                    b.assign_imm(v_sent[wi], 1)
                                    b.add(v_src_bases[slot], blk[0], dst_var=v_tmp)
                                    if multi_src:
                                        b.set_addr(la_pay, v_tmp, v_src_toks[slot])
                                    else:
                                        b.set_addr(la_pay, v_tmp)
                                    b.add(v_pdst_base[pi], blk[1], dst_var=v_tmp)
                                    b.set_addr(ra_pay, v_tmp, v_pdst_tok[pi])
                                    b.write_mem(ch, ra_pay, la_pay, blk[2], ev, bit)
                                    if not track_peer_status:
                                        b.assign_imm(v_off, 16)
                                        b.add(v_dptr, v_off, dst_var=v_tmp)
                                        b.store_gm(v_tmp, zeros2[0], 2)
                            for slice_id in range(w_start, w_end):
                                wi = slice_id - w_start
                                ev = evs_pay[wi // 16]
                                bit = wi % 16
                                with b.if_block(v_sent[wi], 1, CCU_COND_EQ, f"mb_ew_s0_{slice_id}"):
                                    b.wait_event(ev, 1 << bit)

            if publish_ready and n_peers > 0:
                if track_peer_status:
                    # Source both snapshotted ready epochs (`v_sub_ok == 1`) and error sentinels
                    # (`v_sub_ok == 0`) from CCU-owned `_peer_err_ring` (never producer-writable `ctrl_tensor`).
                    with b.if_block(v_sub_ok, 0, CCU_COND_EQ, label="mb_sigerr_0"):
                        _fill_strided_gm(
                            my_err_base,
                            _ERR_SIG_BYTE_OFF,
                            _READY_STRIDE_WORDS * 8,
                            num_slots,
                            v_err_sent,
                            1,
                            "mb_sige_0",
                        )
                    b.assign_imm(v_off, _ERR_SIG_BYTE_OFF)
                    b.add(my_err_base, v_off, dst_var=v_eptr)
                    b.set_addr(la_sig, v_eptr, my_err_tok)
                else:
                    b.assign_imm(v_off, ready_base_word * 8)
                    b.add(a_ctrl_ptr, v_off, dst_var=v_eptr)
                    b.set_addr(la_sig, v_eptr)
                for w_start in range(0, n_peers, sig_wave_cap):
                    w_end = min(n_peers, w_start + sig_wave_cap)
                    sig_masks = [0] * sig_num_evs
                    for pi in range(w_start, w_end):
                        wi = pi - w_start
                        gi = wi // 16
                        bit = wi % 16
                        if not use_gm_peers:
                            b.set_addr(ra_sig, v_prdy_ptr[pi], v_prdy_tok[pi])
                        else:
                            b.assign_imm(v_off, pi * 32)
                            b.add(v_meta_base, v_off, dst_var=v_tmp)
                            b.load_gm(v_tmp, meta_blk[0], 4)
                            b.add(meta_blk[2], a_rdy_off, dst_var=v_tmp)
                            b.set_addr(ra_sig, v_tmp, meta_blk[3])
                        sig_masks[gi] |= b.write_mem(chs0[pi], ra_sig, la_sig, v_sig_bytes, evs_sig[gi], bit)
                    for gi, mask in enumerate(sig_masks):
                        b.wait_event(evs_sig[gi], mask)

            if track_peer_status:
                if stages_per_launch > 1:
                    b.add(status_out_ptr, v_sub_off, dst_var=v_dptr)
                    b.store_gm(v_dptr, v_sub_err, 1)
                else:
                    b.store_gm(status_out_ptr, v_sub_err, 1)

            if stages_per_launch > 1:
                b.add(v_sub_rem, v_neg_one, dst_var=v_sub_rem)
                with b.if_block(v_sub_rem, 0, CCU_COND_NE, label="mb_snxt"):
                    b.add(a_ctrl_ptr, v_ctrl_step, dst_var=a_ctrl_ptr)
                    b.add(v_sub_off, v_eight_sub, dst_var=v_sub_off)
                    if publish_ready:
                        if not use_gm_peers:
                            for pi in range(n_peers):
                                b.add(v_prdy_ptr[pi], v_rdy_step, dst_var=v_prdy_ptr[pi])
                        else:
                            b.add(a_rdy_off, v_rdy_step, dst_var=a_rdy_off)
                b._ext.dowhile_end(v_sub_rem, 0, CCU_COND_NE, "mb_subl")

            if sync_on_complete or (track_peer_status and n_peers > 0):
                b.barrier_all(chs0, slot=CCU_NOTIFY_DONE)

        return ctx.register_program("pipelined_mailbox", _build)

    @staticmethod
    @lru_cache(maxsize=None)
    def _register_chunked_kernel(
        ctx: CcuContext,
        num_chunks: int,
        sync_on_start: bool,
        sync_on_complete: bool = False,
        num_channels: int = 1,
        spin_timeout_iters: int = 50_000_000,
        *,
        track_peer_status: bool = False,
        use_gm_peers: bool | None = None,
    ) -> int:
        """Pipeline one logical put per peer across ``num_chunks`` with multi-event wave support."""
        lanes = ctx.get_channel_lanes(num_channels)
        chs0 = lanes[0]
        n_peers = len(chs0)
        ready_base_word = compute_ready_base_word(n_peers)
        use_gm = (track_peer_status and
                  (n_peers > ctx._max_inline_peers)) if use_gm_peers is None else bool(use_gm_peers)
        pay_num_evs, pay_wave_cap = ctx._wave_params(max(1, n_peers))
        if track_peer_status and n_peers > 32 and pay_num_evs > 1:
            pay_num_evs = 1
            pay_wave_cap = 16

        def _build(b: CcuProgramBuilder):
            if track_peer_status and use_gm:
                base_len = 5
                extra_args = 6
                args = b.args(base_len + extra_args)
                ctrl, src_base, src_token, ready, v_meta_base = args[:5]
                v_pdst_base: tuple[int, ...] = ()
                v_pdst_tok: tuple[int, ...] = ()
                meta_blk = b.block_vars(2)
            else:
                base_len = 4 + 2 * n_peers
                extra_args = 6 if track_peer_status else 0
                args = b.args(base_len + extra_args)
                ctrl, src_base, src_token, ready = args[:4]
                v_pdst_base = args[4:base_len:2]
                v_pdst_tok = args[5:base_len:2]
                v_meta_base = 0
                meta_blk = ()
            if track_peer_status:
                my_err_base, my_err_tok, err_meta_ptr, cur_err_off, clr_err_off, status_out_ptr = args[base_len:]
                err_meta_blk = b.block_vars(2)
                la_err = b.local_addr(my_err_tok)
                ra_err = b.remote_addr()
                v_eight = b.var(8)

            double_buf = (n_peers <= pay_wave_cap) and (not track_peer_status or n_peers <= 8)
            events_pair = (b.events(pay_num_evs), b.events(pay_num_evs) if double_buf else ())
            offset, ptr, epoch = b.var(0), b.var(0), b.var(0)
            v_two = b.var(STATUS_TIMEOUT)
            v_neg_one = b.var(_READY_ERR_U64)
            v_err_sent = b.var(_READY_ERR_U64)
            v_local_ok = b.var(1)
            v_local_err = b.var(0)
            v_any_err = b.var(0)
            zeros = b.block_vars(2)
            for zero in zeros:
                b.assign_imm(zero, 0)

            if track_peer_status:
                b.add(my_err_base, clr_err_off, dst_var=ptr)
                b.store_gm(ptr, zeros[0], 1)

            v_one_c = b.var(1)
            v_cand_ep_c = b.var(0)
            v_wake_c = b.var(0)
            v_hint_c = b.var(0)
            v_cand_neg_c = b.var(0)
            v_sn_st_c = b.var(0)
            v_sn_st_gen_c = b.var(0)
            v_exp_neg_c = b.var(0)
            v_floor_neg_c = b.var(0)
            v_keep_old_exp_c = b.var(0)
            v_is_exp_c = b.var(0)
            v_last_rej_c = b.var(0)
            v_sn_torn_c = b.var(0)
            v_reject_c = b.var(0)
            v_dptr_c = b.var(0)
            v_eptr_c = b.var(0)
            v_rem_ep_c = b.var(0)
            v_neg_fwd_c = b.var(0)
            v_rem_zero_c = b.var(0)
            v_neg_zero_c = b.var(0)
            v_neg_done_c = b.var(0)
            v_dgen_c = b.var(0)
            v_auto_gen_c = b.var(0) if track_peer_status else 0
            v_res_gen_c = b.var(0) if track_peer_status else 0
            v_est_gl_c = b.var(0) if track_peer_status else 0
            chk_stage_words = compute_chunked_stage_words(n_peers)
            chk_gen_byte_off = (chk_stage_words - 1) * 8
            chk_exp_byte_off = (chk_stage_words - 2) * 8
            chk_unver_byte_off = (chk_stage_words - 3) * 8
            chk_prev_ep_byte_off = (chk_stage_words - 4) * 8
            shadow_desc_base_off = _ERR_SIG_BYTE_OFF + 2 * _READY_STRIDE_WORDS * 8

            def _chk_fill_strided_gm(
                base_ptr_var: int,
                start_byte_off: int,
                stride_bytes: int,
                count: int,
                src_var: int,
                word_width: int,
                loop_label: str,
            ) -> None:
                if count <= 0:
                    return
                if count <= 2:
                    for idx in range(count):
                        b.assign_imm(offset, start_byte_off + idx * stride_bytes)
                        b.add(base_ptr_var, offset, dst_var=ptr)
                        b.store_gm(ptr, src_var, word_width)
                    return
                b.assign_imm(offset, start_byte_off)
                b.add(base_ptr_var, offset, dst_var=v_dptr_c)
                b.assign_imm(offset, stride_bytes)
                b.assign_imm(ptr, count)
                b._ext.dowhile_begin(loop_label)
                b.store_gm(v_dptr_c, src_var, word_width)
                b.add(v_dptr_c, offset, dst_var=v_dptr_c)
                b.add(ptr, v_neg_one, dst_var=ptr)
                b._ext.dowhile_end(ptr, 0, CCU_COND_NE, loop_label)

            def _negate_chunked_u64(
                ep_var: int,
                hint_var: int,
                out_neg_var: int,
                tag: str,
                *,
                input_is_neg: bool = False,
            ) -> None:
                b.assign_imm(out_neg_var, 0)
                with b.if_block(ep_var, 0, CCU_COND_NE, label=f"chk_nep_{tag}"):
                    b.assign_imm(v_neg_done_c, 0)
                    if not input_is_neg:
                        b.add(ep_var, v_err_sent, dst_var=ptr)
                        with b.if_block(ptr, 0, CCU_COND_EQ, label=f"chk_neq_{tag}"):
                            b.assign_var(out_neg_var, v_err_sent)
                            b.assign_imm(v_neg_done_c, 1)
                        with b.if_block(v_neg_done_c, 0, CCU_COND_EQ, label=f"chk_nhc_{tag}"):
                            with b.if_block(hint_var, 0, CCU_COND_NE, label=f"chk_nhnz_{tag}"):
                                b.add(ep_var, hint_var, dst_var=ptr)
                                with b.if_block(ptr, 0, CCU_COND_EQ, label=f"chk_nhok_{tag}"):
                                    b.assign_var(out_neg_var, hint_var)
                                    b.assign_imm(v_neg_done_c, 1)
                    with b.if_block(v_neg_done_c, 0, CCU_COND_EQ,
                                    label=f"chk_njm_{tag}") if not input_is_neg else nullcontext():
                        b.assign_var(v_rem_zero_c, ep_var)
                        b.assign_imm(out_neg_var, 0)
                        b.assign_imm(v_neg_fwd_c, 1 if input_is_neg else _READY_ERR_U64)
                        b.assign_imm(v_neg_zero_c, 0)
                        b._ext.dowhile_begin(f"chk_nlp_{tag}")
                        b.assign_var(v_dptr_c, v_rem_zero_c)
                        b.assign_imm(v_eptr_c, 64)
                        b._ext.dowhile_begin(f"chk_nct_{tag}")
                        b.add(v_dptr_c, v_dptr_c, dst_var=v_dptr_c)
                        b.add(v_eptr_c, v_neg_one, dst_var=v_eptr_c)
                        b._ext.dowhile_end(v_dptr_c, 0, CCU_COND_NE, f"chk_nct_{tag}")
                        b.add(v_eptr_c, v_neg_zero_c, dst_var=ptr)
                        with b.if_block(ptr, 0, CCU_COND_NE, label=f"chk_nsi_{tag}"):
                            b._ext.dowhile_begin(f"chk_nsh_{tag}")
                            b.add(v_neg_fwd_c, v_neg_fwd_c, dst_var=v_neg_fwd_c)
                            b.add(v_neg_zero_c, v_neg_one, dst_var=v_neg_zero_c)
                            b.add(ptr, v_neg_one, dst_var=ptr)
                            b._ext.dowhile_end(ptr, 0, CCU_COND_NE, f"chk_nsh_{tag}")
                        b.add(v_rem_zero_c, v_neg_fwd_c, dst_var=v_rem_zero_c)
                        b.add(out_neg_var, v_neg_fwd_c, dst_var=out_neg_var)
                        b._ext.dowhile_end(v_rem_zero_c, 0, CCU_COND_NE, f"chk_nlp_{tag}")

            def _test_chunked_msb_u64(
                diff_var: int,
                flag_out_var: int,
                loop_lbl: str,
                tag: str,
                *,
                fast_small: bool = True,
            ) -> None:
                b.assign_imm(v_neg_zero_c, 0)
                if fast_small:
                    b.assign_var(v_dptr_c, diff_var)
                    b.assign_var(v_rem_zero_c, diff_var)
                    b.assign_imm(v_eptr_c, 256)
                    b._ext.dowhile_begin(f"chk_l2sm{tag}")
                    b.add(v_dptr_c, v_one_c, dst_var=v_dptr_c)
                    with b.if_block(v_dptr_c, 0, CCU_COND_EQ, label=f"chk_l2sn{tag}"):
                        b.assign_imm(flag_out_var, 1)
                        b.assign_imm(v_neg_zero_c, 1)
                        b.assign_imm(v_eptr_c, 1)
                    with b.if_block(v_neg_zero_c, 0, CCU_COND_EQ, label=f"chk_l2sp{tag}"):
                        b.add(v_rem_zero_c, v_neg_one, dst_var=v_rem_zero_c)
                        with b.if_block(v_rem_zero_c, 0, CCU_COND_EQ, label=f"chk_l2spz{tag}"):
                            b.assign_imm(v_neg_zero_c, 1)
                            b.assign_imm(v_eptr_c, 1)
                    b.add(v_eptr_c, v_neg_one, dst_var=v_eptr_c)
                    b._ext.dowhile_end(v_eptr_c, 0, CCU_COND_NE, f"chk_l2sm{tag}")
                with b.if_block(v_neg_zero_c, 0, CCU_COND_EQ, label=f"chk_l2lg{tag}") if fast_small else nullcontext():
                    b.assign_var(v_rem_zero_c, diff_var)
                    b.assign_imm(v_neg_fwd_c, _READY_ERR_U64)
                    b.assign_imm(v_neg_zero_c, 0)
                    b._ext.dowhile_begin(loop_lbl)
                    b.assign_var(v_dptr_c, v_rem_zero_c)
                    b.assign_imm(v_eptr_c, 64)
                    b._ext.dowhile_begin(f"chk_l2ct{tag}")
                    b.add(v_dptr_c, v_dptr_c, dst_var=v_dptr_c)
                    b.add(v_eptr_c, v_neg_one, dst_var=v_eptr_c)
                    b._ext.dowhile_end(v_dptr_c, 0, CCU_COND_NE, f"chk_l2ct{tag}")
                    with b.if_block(v_eptr_c, 63, CCU_COND_EQ, label=f"chk_l2msb{tag}"):
                        b.assign_imm(flag_out_var, 1)
                        b.assign_imm(v_rem_zero_c, 0)
                    with b.if_block(v_eptr_c, 63, CCU_COND_NE, label=f"chk_l2clr{tag}"):
                        b.add(v_eptr_c, v_neg_zero_c, dst_var=ptr)
                        with b.if_block(ptr, 0, CCU_COND_NE, label=f"chk_l2shi{tag}"):
                            b._ext.dowhile_begin(f"chk_l2sh{tag}")
                            b.add(v_neg_fwd_c, v_neg_fwd_c, dst_var=v_neg_fwd_c)
                            b.add(v_neg_zero_c, v_neg_one, dst_var=v_neg_zero_c)
                            b.add(ptr, v_neg_one, dst_var=ptr)
                            b._ext.dowhile_end(ptr, 0, CCU_COND_NE, f"chk_l2sh{tag}")
                        b.add(v_rem_zero_c, v_neg_fwd_c, dst_var=v_rem_zero_c)
                    b._ext.dowhile_end(v_rem_zero_c, 0, CCU_COND_NE, loop_lbl)

            if not track_peer_status:
                routes = []
                v_spin_flag = b.spin_wait_l2_flag(ctrl, timeout_iters=int(spin_timeout_iters))
                # Load producer ready epoch from dynamic ready_base_word (>= 80 for >= 18 ranks).
                b.assign_imm(offset, ready_base_word * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.load_gm(ptr, epoch)
                b.assign_imm(offset, _STATUS_WORD * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.load_gm(ptr, v_local_err, 1)
                with b.if_block(v_local_err, 0, CCU_COND_NE, label="chk_prod_st"):
                    b.assign_imm(v_local_ok, 0)
                with b.if_block(v_spin_flag, STATUS_TIMEOUT, CCU_COND_EQ, label="chk_tmo_st"):
                    b.assign_imm(v_local_ok, 0)
                    b.assign_imm(v_local_err, STATUS_TIMEOUT)
                    b.assign_imm(offset, _STATUS_WORD * 8)
                    b.add(ctrl, offset, dst_var=ptr)
                    b.store_gm(ptr, v_two, 1)
                for i in range(n_peers):
                    dst_base, dst_token = args[4 + 2 * i:6 + 2 * i]
                    sp, dp, step, tail = b.block_vars(4)
                    b.assign_imm(step, 0)
                    b.assign_imm(tail, 0)
                    with b.if_block(v_local_ok, 1, CCU_COND_EQ, label=f"chk_ld_{i}"):
                        b.assign_imm(offset, (_DESC_BASE_WORD + i * _DESC_STRIDE_WORDS) * 8)
                        b.add(ctrl, offset, dst_var=v_dptr_c)
                        b.load_gm(v_dptr_c, sp, 4)
                        b.assign_imm(offset, 16)
                        b.add(v_dptr_c, offset, dst_var=ptr)
                        b.store_gm(ptr, zeros[0], 2)
                        b.add(src_base, sp, dst_var=sp)
                        b.add(dst_base, dp, dst_var=dp)
                    routes.append((b.local_addr(src_token), b.remote_addr(dst_token), sp, dp, step, tail))
                with b.if_block(v_local_ok, 0, CCU_COND_EQ, label="chk_clr_all"):
                    for _, _, _, _, step_r, tail_r in routes:
                        b.assign_imm(step_r, 0)
                        b.assign_imm(tail_r, 0)
                    _chk_fill_strided_gm(
                        ctrl,
                        (_DESC_BASE_WORD + 2) * 8,
                        _DESC_STRIDE_WORDS * 8,
                        n_peers,
                        zeros[0],
                        2,
                        "chk_clrd",
                    )
                if sync_on_start:
                    b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY)

                def _publish_untracked_ready(chunk: int) -> None:
                    with b.if_block(v_local_ok, 1, CCU_COND_EQ, label=f"chunk_rdy_{chunk}"):
                        b.assign_imm(offset, chunk * _READY_STRIDE_WORDS * 8)
                        b.add(ready, offset, dst_var=ptr)
                        b.store_gm(ptr, epoch)

                if double_buf:
                    for tick in range(num_chunks + 1):
                        if tick < num_chunks:
                            tick_chs = lanes[tick % num_channels]
                            evs = events_pair[tick % 2]
                            for i, (local, remote, sp, dp, step, tail) in enumerate(routes):
                                ev = evs[i // 16]
                                bit = i % 16
                                length = tail if tick == num_chunks - 1 else step
                                with b.if_block(length, 0, CCU_COND_NE, f"chunk_put_{tick}_{i}"):
                                    b.set_addr(local, sp)
                                    b.set_addr(remote, dp)
                                    b.write_mem(tick_chs[i], remote, local, length, ev, bit)
                                    if tick + 1 < num_chunks:
                                        b.add(sp, step, dst_var=sp)
                                        b.add(dp, step, dst_var=dp)
                        if tick:
                            chunk = tick - 1
                            chunk_chs = lanes[chunk % num_channels]
                            evs = events_pair[chunk % 2]
                            for i, (_, _, _, _, step, tail) in enumerate(routes):
                                ev = evs[i // 16]
                                bit = i % 16
                                length = tail if chunk == num_chunks - 1 else step
                                with b.if_block(length, 0, CCU_COND_NE, f"chunk_ack_{chunk}_{i}"):
                                    b.wait_event(ev, 1 << bit)
                            for channel in chunk_chs:
                                b.notify_record(channel, CCU_NOTIFY_DONE, 1 << chunk)
                            for channel in chunk_chs:
                                b.notify_wait(channel, CCU_NOTIFY_DONE, 1 << chunk)
                            _publish_untracked_ready(chunk)
                else:
                    evs0 = events_pair[0]
                    for chunk in range(num_chunks):
                        chunk_chs = lanes[chunk % num_channels]
                        for w_start in range(0, n_peers, pay_wave_cap):
                            w_end = min(n_peers, w_start + pay_wave_cap)
                            for i in range(w_start, w_end):
                                wi = i - w_start
                                ev = evs0[wi // 16]
                                bit = wi % 16
                                local, remote, sp, dp, step, tail = routes[i]
                                length = tail if chunk == num_chunks - 1 else step
                                with b.if_block(length, 0, CCU_COND_NE, f"chunk_put_{chunk}_{i}"):
                                    b.set_addr(local, sp)
                                    b.set_addr(remote, dp)
                                    b.write_mem(chunk_chs[i], remote, local, length, ev, bit)
                                    if chunk + 1 < num_chunks:
                                        b.add(sp, step, dst_var=sp)
                                        b.add(dp, step, dst_var=dp)
                            for i in range(w_start, w_end):
                                wi = i - w_start
                                ev = evs0[wi // 16]
                                bit = wi % 16
                                _, _, _, _, step, tail = routes[i]
                                length = tail if chunk == num_chunks - 1 else step
                                with b.if_block(length, 0, CCU_COND_NE, f"chunk_ack_{chunk}_{i}"):
                                    b.wait_event(ev, 1 << bit)
                        for channel in chunk_chs:
                            b.notify_record(channel, CCU_NOTIFY_DONE, 1 << chunk)
                        for channel in chunk_chs:
                            b.notify_wait(channel, CCU_NOTIFY_DONE, 1 << chunk)
                        _publish_untracked_ready(chunk)
                if sync_on_complete:
                    b.barrier_all(chs0, slot=CCU_NOTIFY_DONE)
                return

            # Tracked chunked mode: stage verified peer descriptors in GM (`my_err_base + shadow_desc_base_off`)
            # using a single shared `(la_pay, ra_pay, blk)` tuple so 65+/66+ ranks stay well below 400 XNs.
            la_pay = b.local_addr(src_token)
            ra_pay = b.remote_addr()
            blk_c = b.block_vars(4)
            v_it_ctrl = b.var(0)
            v_it_gen = b.var(0)
            v_it_shd = b.var(0)
            v_it_cnt = b.var(0)
            v_len_off = b.var(16)
            single_ev_chk = (use_gm or n_peers > 15) and not double_buf
            cap_peers = 0 if single_ev_chk else min(n_peers, pay_wave_cap)
            v_sent_c = (
                [b.var(0) for _ in range(cap_peers)],
                [b.var(0) for _ in range(cap_peers)] if double_buf else [],
            )

            b.assign_imm(v_floor_neg_c, 0)
            b.assign_imm(v_is_exp_c, 0)
            b.assign_imm(v_auto_gen_c, 0)
            b.assign_imm(v_last_rej_c, 0)
            b.assign_imm(v_est_gl_c, 0)
            b.assign_imm(offset, _ERR_INIT_SEED_BYTE_OFF)
            b.add(my_err_base, offset, dst_var=v_eptr_c)
            b.load_gm(v_eptr_c, ptr, 1)
            with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_isd"):
                b.assign_imm(offset, _ERR_GEN_BYTE_OFF)
                b.add(my_err_base, offset, dst_var=v_dptr_c)
                b.load_gm(v_dptr_c, ptr, 1)
                with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_isz"):
                    b.assign_imm(ptr, _READY_ERR_U64)
                b.store_gm(v_eptr_c, ptr, 1)
            b.assign_imm(offset, _ERR_EPOCH_MODE_BYTE_OFF)
            b.add(my_err_base, offset, dst_var=v_dptr_c)
            b.load_gm(v_dptr_c, v_rem_ep_c, 1)
            with b.if_block(v_rem_ep_c, _EPOCH_MODE_GLOBAL, CCU_COND_EQ, label="chk_mglf"):
                b.assign_imm(v_est_gl_c, 1)
            with b.if_block(v_rem_ep_c, _EPOCH_MODE_PER_STAGE, CCU_COND_EQ, label="chk_mps"):
                b.assign_imm(offset, chk_prev_ep_byte_off)
                b.add(ctrl, offset, dst_var=v_dptr_c)
                b.load_gm(v_dptr_c, v_exp_neg_c, 1)
                with b.if_block(v_exp_neg_c, 0, CCU_COND_EQ, label="chk_p0"):
                    b.load_gm(v_eptr_c, v_err_sent, 1)
                with b.if_block(v_exp_neg_c, 0, CCU_COND_NE, label="chk_pn"):
                    b.add(v_exp_neg_c, v_neg_one, dst_var=v_err_sent)
            with b.if_block(v_rem_ep_c, _EPOCH_MODE_PER_STAGE, CCU_COND_NE, label="chk_mgl"):
                b.assign_imm(offset, _ERR_GEN_BYTE_OFF)
                b.add(my_err_base, offset, dst_var=v_eptr_c)
                b.load_gm(v_eptr_c, ptr, 1)
                with b.if_block(ptr, 0, CCU_COND_NE, label="chk_inz"):
                    b.assign_var(v_err_sent, ptr)
                b.assign_imm(offset, _ERR_HAS_PREV_BYTE_OFF)
                b.add(my_err_base, offset, dst_var=v_dptr_c)
                b.load_gm(v_dptr_c, v_exp_neg_c, 1)
                with b.if_block(v_exp_neg_c, 0, CCU_COND_NE, label="chk_ghp"):
                    b.assign_imm(v_est_gl_c, 1)
                    b.assign_imm(v_cand_neg_c, 0)
                    with b.if_block(cur_err_off, 0, CCU_COND_NE, label="chk_cof"):
                        b.assign_var(ptr, cur_err_off)
                        b.assign_imm(offset, (-_READY_STRIDE_WORDS * 8) & _READY_ERR_U64)
                        b._ext.dowhile_begin("chk_cfl")
                        b.add(ptr, offset, dst_var=ptr)
                        b.add(v_cand_neg_c, offset, dst_var=v_cand_neg_c)
                        b._ext.dowhile_end(ptr, 0, CCU_COND_NE, "chk_cfl")
                    b.assign_imm(offset, _ERR_PREV_RING_BYTE_OFF)
                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                    b.load_gm(v_dptr_c, v_rem_ep_c, 1)
                    b.add(v_rem_ep_c, v_cand_neg_c, dst_var=ptr)
                    with b.if_block(ptr, 0, CCU_COND_NE, label="chk_stn"):
                        b.assign_imm(offset, _READY_STRIDE_WORDS * 8)
                        b.add(v_rem_ep_c, offset, dst_var=v_rem_ep_c)
                        with b.if_block(v_rem_ep_c, _ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8, CCU_COND_EQ,
                                        label="chk_stw0"):
                            b.assign_imm(v_rem_ep_c, 0)
                        b.add(v_rem_ep_c, v_cand_neg_c, dst_var=ptr)
                        with b.if_block(ptr, 0, CCU_COND_NE, label="chk_stsk"):
                            b._ext.dowhile_begin("chk_stlp")
                            b.add(v_rem_ep_c, offset, dst_var=v_rem_ep_c)
                            with b.if_block(v_rem_ep_c, _ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8, CCU_COND_EQ,
                                            label="chk_stw"):
                                b.assign_imm(v_rem_ep_c, 0)
                            b.add(v_err_sent, v_neg_one, dst_var=v_err_sent)
                            b.add(v_rem_ep_c, v_cand_neg_c, dst_var=ptr)
                            b._ext.dowhile_end(ptr, 0, CCU_COND_NE, "chk_stlp")
            b.assign_var(v_res_gen_c, v_err_sent)
            b.assign_imm(v_sn_torn_c, 0)
            b.assign_imm(offset, chk_gen_byte_off)
            b.add(ctrl, offset, dst_var=v_dptr_c)
            b.load_gm(v_dptr_c, v_any_err, 1)
            with b.if_block(v_any_err, 0, CCU_COND_NE, label="chk_sgen"):
                b.store_gm(v_dptr_c, zeros[0], 1)
                b.assign_imm(v_is_exp_c, 1)
                b.add(v_res_gen_c, v_one_c, dst_var=ptr)
                with b.if_block(ptr, 0, CCU_COND_NE, label="chk_nng"):
                    b.assign_imm(v_sn_torn_c, 1)
                b.assign_var(v_err_sent, v_any_err)
                b.add(v_err_sent, v_one_c, dst_var=v_floor_neg_c)
            b.assign_imm(v_any_err, 0)

            b.assign_imm(v_keep_old_exp_c, 0)
            b.assign_imm(offset, chk_exp_byte_off)
            b.add(ctrl, offset, dst_var=v_dptr_c)
            b.load_gm(v_dptr_c, v_exp_neg_c, 1)
            with b.if_block(v_exp_neg_c, 0, CCU_COND_NE, label="chk_hxp"):
                b.assign_imm(v_sn_torn_c, 1)

            with b.if_block(v_sn_torn_c, 1, CCU_COND_EQ, label="chk_neg"):
                _negate_chunked_u64(v_err_sent, zeros[0], v_cand_neg_c, "kpo", input_is_neg=True)
                b.assign_var(v_any_err, v_cand_neg_c)
                with b.if_block(v_exp_neg_c, 0, CCU_COND_NE, label="chk_fxp"):
                    b.add(v_cand_neg_c, v_exp_neg_c, dst_var=ptr)
                    with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_keq"):
                        b.assign_imm(v_keep_old_exp_c, 1)
                    with b.if_block(ptr, 0, CCU_COND_NE, label="chk_kne"):
                        _test_chunked_msb_u64(ptr, v_keep_old_exp_c, "chk_kcm", "_kp", fast_small=False)
                    with b.if_block(v_keep_old_exp_c, 1, CCU_COND_EQ, label="chk_fkp"):
                        b.assign_var(v_floor_neg_c, v_exp_neg_c)
                        with b.if_block(v_is_exp_c, 0, CCU_COND_EQ, label="chk_fadv"):
                            b.add(v_exp_neg_c, v_neg_one, dst_var=v_err_sent)
                            b.assign_imm(v_keep_old_exp_c, 0)
                    with b.if_block(v_keep_old_exp_c, 0, CCU_COND_EQ, label="chk_fgt"):
                        with b.if_block(v_floor_neg_c, 0, CCU_COND_EQ, label="chk_fz0"):
                            b.assign_var(v_floor_neg_c, v_exp_neg_c)

            with b.if_block(v_is_exp_c, 0, CCU_COND_EQ, label="chk_waut"):
                b.assign_imm(offset, _ERR_EPOCH_MODE_BYTE_OFF)
                b.add(my_err_base, offset, dst_var=v_dptr_c)
                b.load_gm(v_dptr_c, v_rem_ep_c, 1)
                with b.if_block(v_rem_ep_c, _EPOCH_MODE_AUTO, CCU_COND_EQ, label="chk_wau"):
                    with b.if_block(v_est_gl_c, 1, CCU_COND_EQ, label="chk_waug"):
                        b.assign_var(v_auto_gen_c, v_err_sent)
                with b.if_block(v_rem_ep_c, _EPOCH_MODE_GLOBAL, CCU_COND_EQ, label="chk_wglf"):
                    b.add(v_err_sent, v_one_c, dst_var=v_floor_neg_c)
                with b.if_block(v_rem_ep_c, _EPOCH_MODE_PER_STAGE, CCU_COND_EQ, label="chk_wps"):
                    b.assign_imm(offset, chk_prev_ep_byte_off)
                    b.add(ctrl, offset, dst_var=v_dptr_c)
                    b.store_gm(v_dptr_c, v_err_sent, 1)

            v_spin_flag = b.var(0)
            v_spin_cnt_c = b.var(0)
            b._ext.dowhile_begin("chk_l2s")
            b.load_gm(ctrl, v_spin_flag, 1)
            with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label="chk_l2lt"):
                b.assign_imm(offset, ready_base_word * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.load_gm(ptr, v_cand_ep_c, 1)
                b.assign_imm(offset, _WAKE_EPOCH_WORD * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.load_gm(ptr, v_wake_c, 1)
                b.assign_imm(offset, _NEG_HINT_WORD * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.load_gm(ptr, v_hint_c, 1)
                b.assign_imm(v_reject_c, 0)
                b.assign_imm(v_cand_neg_c, 0)
                with b.if_block(v_cand_ep_c, 0, CCU_COND_EQ, label="chk_l2cz"):
                    with b.if_block(v_is_exp_c, 1, CCU_COND_EQ, label="chk_l2cex"):
                        b.assign_imm(v_reject_c, 1)
                    with b.if_block(v_floor_neg_c, 0, CCU_COND_NE, label="chk_l2cfl"):
                        b.assign_imm(v_reject_c, 1)
                    with b.if_block(v_wake_c, 0, CCU_COND_NE, label="chk_l2cwz"):
                        b.assign_imm(v_reject_c, 1)
                    with b.if_block(v_hint_c, 0, CCU_COND_NE, label="chk_l2chz"):
                        b.assign_imm(v_reject_c, 1)
                    with b.if_block(v_reject_c, 0, CCU_COND_EQ, label="chk_l2cuz"):
                        b.assign_imm(offset, chk_unver_byte_off)
                        b.add(ctrl, offset, dst_var=v_dptr_c)
                        b.load_gm(v_dptr_c, v_exp_neg_c, 1)
                        with b.if_block(v_exp_neg_c, 0, CCU_COND_NE, label="chk_l2uz"):
                            b.add(v_exp_neg_c, v_neg_one, dst_var=v_exp_neg_c)
                            b.store_gm(v_dptr_c, v_exp_neg_c, 1)
                            b.store_gm(ctrl, zeros[0], 1)
                            b.assign_imm(v_reject_c, 2)
                with b.if_block(v_cand_ep_c, 0, CCU_COND_NE, label="chk_l2cn"):
                    with b.if_block(v_last_rej_c, 0, CCU_COND_NE, label="chk_l2rc"):
                        b.add(v_cand_ep_c, v_last_rej_c, dst_var=ptr)
                        with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_l2rch"):
                            b.assign_var(v_cand_neg_c, v_last_rej_c)
                            b.assign_imm(v_reject_c, 3)
                    with b.if_block(v_reject_c, 0, CCU_COND_EQ, label="chk_l2nc"):
                        _negate_chunked_u64(v_cand_ep_c, v_hint_c, v_cand_neg_c, "loc")
                        with b.if_block(v_wake_c, 0, CCU_COND_NE, label="chk_l2wk"):
                            b.add(v_wake_c, v_one_c, dst_var=ptr)
                            with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_l2wki"):
                                b.assign_imm(v_reject_c, 1)
                            b.add(v_wake_c, v_cand_neg_c, dst_var=ptr)
                            with b.if_block(ptr, 0, CCU_COND_NE, label="chk_l2wkm"):
                                b.assign_imm(v_reject_c, 1)
                        with b.if_block(v_wake_c, 0, CCU_COND_EQ, label="chk_l2w0"):
                            with b.if_block(v_hint_c, 0, CCU_COND_NE, label="chk_l2hn"):
                                b.add(v_cand_ep_c, v_hint_c, dst_var=ptr)
                                with b.if_block(ptr, 0, CCU_COND_NE, label="chk_l2hnm"):
                                    b.assign_imm(v_reject_c, 1)
                        with b.if_block(v_reject_c, 0, CCU_COND_EQ, label="chk_l2fc"):
                            with b.if_block(v_floor_neg_c, 0, CCU_COND_NE, label="chk_l2ex"):
                                b.add(v_cand_ep_c, v_floor_neg_c, dst_var=ptr)
                                with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_l2eq"):
                                    b.assign_imm(v_reject_c, 1)
                                with b.if_block(ptr, 0, CCU_COND_NE, label="chk_l2ne"):
                                    _test_chunked_msb_u64(ptr, v_reject_c, "chk_l2cm", "")
                                with b.if_block(v_reject_c, 1, CCU_COND_EQ, label="chk_l2sv"):
                                    b.assign_var(v_last_rej_c, v_cand_neg_c)

                with b.if_block(v_reject_c, 0, CCU_COND_NE, label="chk_l2rj"):
                    # Non-destructive rejection for versioned (`v_reject_c == 1` or `3`) wakeups.
                    if n_peers > 0:
                        with b.if_block(v_reject_c, 3, CCU_COND_NE, label="chk_l2rjf"):
                            b.assign_imm(offset, (_DESC_BASE_WORD + 2) * 8)
                            b.add(ctrl, offset, dst_var=v_dptr_c)
                            b.assign_imm(offset, (ready_base_word + 8) * 8)
                            b.add(ctrl, offset, dst_var=v_rem_zero_c)
                            b.assign_imm(v_neg_zero_c, n_peers)
                            b._ext.dowhile_begin("chk_l2rjd")
                            b.load_gm(v_rem_zero_c, v_dgen_c, 1)
                            b.assign_var(ptr, v_dgen_c)
                            with b.if_block(v_dgen_c, 0, CCU_COND_NE, label="chk_l2rjg"):
                                b.add(v_dgen_c, v_cand_neg_c, dst_var=ptr)
                            with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_l2rjz"):
                                with b.if_block(v_reject_c, 2, CCU_COND_EQ, label="chk_l2rjzw"):
                                    b.store_gm(v_dptr_c, zeros[0], 2)
                                    b.store_gm(v_rem_zero_c, zeros[0], 1)
                            b.assign_imm(offset, _DESC_STRIDE_WORDS * 8)
                            b.add(v_dptr_c, offset, dst_var=v_dptr_c)
                            b.assign_imm(offset, 8)
                            b.add(v_rem_zero_c, offset, dst_var=v_rem_zero_c)
                            b.add(v_neg_zero_c, v_neg_one, dst_var=v_neg_zero_c)
                            b._ext.dowhile_end(v_neg_zero_c, 0, CCU_COND_NE, "chk_l2rjd")
                    b.assign_imm(v_spin_flag, 0)

                with b.if_block(v_reject_c, 0, CCU_COND_EQ, label="chk_l2okc"):
                    b.assign_imm(v_sn_torn_c, 0)
                    with b.if_block(v_cand_ep_c, 0, CCU_COND_EQ, label="chk_czn"):
                        b.assign_imm(v_cand_neg_c, 0)
                    b.assign_var(v_rem_ep_c, v_cand_neg_c)
                    b.assign_imm(offset, _STATUS_WORD * 8)
                    b.add(ctrl, offset, dst_var=ptr)
                    b.load_gm(ptr, v_sn_st_c, 1)
                    b.assign_imm(offset, _STATUS_EPOCH_WORD * 8)
                    b.add(ctrl, offset, dst_var=ptr)
                    b.load_gm(ptr, v_sn_st_gen_c, 1)
                    if n_peers > 0:
                        b.assign_imm(offset, _DESC_BASE_WORD * 8)
                        b.add(ctrl, offset, dst_var=v_it_ctrl)
                        b.assign_imm(offset, (ready_base_word + 8) * 8)
                        b.add(ctrl, offset, dst_var=v_it_gen)
                        b.assign_imm(offset, shadow_desc_base_off)
                        b.add(my_err_base, offset, dst_var=v_it_shd)
                        b.assign_imm(v_it_cnt, n_peers)
                        b._ext.dowhile_begin("chk_dgl")
                        b.load_gm(v_it_ctrl, blk_c[0], 4)
                        b.load_gm(v_it_gen, v_dgen_c, 1)
                        b.assign_imm(v_neg_done_c, 0)
                        with b.if_block(blk_c[2], 0, CCU_COND_NE, label="chk_dgs1"):
                            b.assign_imm(v_neg_done_c, 1)
                        with b.if_block(blk_c[3], 0, CCU_COND_NE, label="chk_dgt1"):
                            b.assign_imm(v_neg_done_c, 1)
                        with b.if_block(v_neg_done_c, 1, CCU_COND_EQ, label="chk_dghb"):
                            with b.if_block(blk_c[0], 0, CCU_COND_NE, label="chk_dgsnz"):
                                _test_chunked_msb_u64(blk_c[0], v_sn_torn_c, "chk_spcm", "_sp", fast_small=False)
                                with b.if_block(v_sn_torn_c, 1, CCU_COND_EQ, label="chk_dgspt"):
                                    b.assign_imm(v_neg_done_c, 0)
                            b.add(v_dgen_c, v_rem_ep_c, dst_var=ptr)
                            with b.if_block(ptr, 0, CCU_COND_NE, label="chk_dgm"):
                                b.assign_imm(v_neg_done_c, 0)
                        with b.if_block(v_neg_done_c, 1, CCU_COND_EQ, label="chk_dgst"):
                            b.add(src_base, blk_c[0], dst_var=blk_c[0])
                            b.store_gm(v_it_shd, blk_c[0], 4)
                        with b.if_block(v_neg_done_c, 0, CCU_COND_EQ, label="chk_dgsk"):
                            b.assign_imm(offset, 16)
                            b.add(v_it_shd, offset, dst_var=ptr)
                            b.store_gm(ptr, zeros[0], 2)
                        b.assign_imm(offset, _DESC_STRIDE_WORDS * 8)
                        b.add(v_it_ctrl, offset, dst_var=v_it_ctrl)
                        b.add(v_it_shd, offset, dst_var=v_it_shd)
                        b.assign_imm(offset, 8)
                        b.add(v_it_gen, offset, dst_var=v_it_gen)
                        b.add(v_it_cnt, v_neg_one, dst_var=v_it_cnt)
                        b._ext.dowhile_end(v_it_cnt, 0, CCU_COND_NE, "chk_dgl")
                    b.assign_imm(offset, ready_base_word * 8)
                    b.add(ctrl, offset, dst_var=ptr)
                    b.load_gm(ptr, v_neg_done_c, 1)
                    b.add(v_neg_done_c, v_cand_neg_c, dst_var=v_neg_done_c)
                    with b.if_block(v_sn_torn_c, 1, CCU_COND_EQ, label="chk_snt"):
                        b.assign_imm(v_neg_done_c, 1)
                    b.assign_imm(offset, _WAKE_EPOCH_WORD * 8)
                    b.add(ctrl, offset, dst_var=ptr)
                    b.load_gm(ptr, v_dgen_c, 1)
                    b.assign_imm(v_eptr_c, 0)
                    with b.if_block(v_wake_c, 0, CCU_COND_NE, label="chk_wke"):
                        b.assign_var(v_eptr_c, v_cand_neg_c)
                    b.add(v_dgen_c, v_eptr_c, dst_var=v_dgen_c)
                    with b.if_block(v_dgen_c, 0, CCU_COND_NE, label="chk_wkt"):
                        b.assign_imm(v_neg_done_c, 1)
                    with b.if_block(v_neg_done_c, 0, CCU_COND_NE, label="chk_torn"):
                        b.assign_imm(v_spin_flag, 0)
                    with b.if_block(v_neg_done_c, 0, CCU_COND_EQ, label="chk_snap"):
                        b.assign_var(epoch, v_cand_ep_c)
                        b.store_gm(ctrl, zeros[0], 1)
                        b.assign_imm(offset, _WAKE_EPOCH_WORD * 8)
                        b.add(ctrl, offset, dst_var=ptr)
                        b.store_gm(ptr, zeros[0], 1)
                        b.assign_imm(offset, ready_base_word * 8)
                        b.add(ctrl, offset, dst_var=ptr)
                        b.store_gm(ptr, zeros[0], 1)
                        b.assign_imm(offset, _NEG_HINT_WORD * 8)
                        b.add(ctrl, offset, dst_var=ptr)
                        b.store_gm(ptr, zeros[0], 1)
                        b.assign_imm(offset, chk_unver_byte_off)
                        b.add(ctrl, offset, dst_var=ptr)
                        b.store_gm(ptr, zeros[0], 1)
                        _chk_fill_strided_gm(
                            ctrl,
                            (_DESC_BASE_WORD + 2) * 8,
                            _DESC_STRIDE_WORDS * 8,
                            n_peers,
                            zeros[0],
                            2,
                            "chk_clrsd",
                        )
                        _chk_fill_strided_gm(
                            ctrl,
                            (ready_base_word + 8) * 8,
                            8,
                            n_peers,
                            zeros[0],
                            1,
                            "chk_clrsg",
                        )
                        with b.if_block(v_sn_st_c, 0, CCU_COND_NE, label="chk_prod_st"):
                            b.assign_var(v_local_err, v_sn_st_c)
                            b.assign_imm(offset, _STATUS_WORD * 8)
                            b.add(ctrl, offset, dst_var=ptr)
                            b.store_gm(ptr, zeros[0], 1)
                            b.assign_imm(offset, _STATUS_EPOCH_WORD * 8)
                            b.add(ctrl, offset, dst_var=v_dptr_c)
                            b.store_gm(v_dptr_c, zeros[0], 1)
                            with b.if_block(v_sn_st_gen_c, 0, CCU_COND_NE, label="chk_psg"):
                                b.add(v_sn_st_gen_c, v_rem_ep_c, dst_var=ptr)
                                with b.if_block(ptr, 0, CCU_COND_NE, label="chk_psm"):
                                    b.assign_imm(v_local_err, 0)
                            with b.if_block(v_sn_st_gen_c, 0, CCU_COND_EQ, label="chk_psz"):
                                b.assign_imm(offset, chk_exp_byte_off)
                                b.add(ctrl, offset, dst_var=v_dptr_c)
                                b.load_gm(v_dptr_c, ptr, 1)
                                with b.if_block(ptr, 0, CCU_COND_NE, label="chk_pse"):
                                    with b.if_block(epoch, 0, CCU_COND_NE, label="chk_psc"):
                                        b.assign_imm(v_local_err, 0)
                            with b.if_block(v_local_err, 0, CCU_COND_NE, label="chk_psf"):
                                b.assign_imm(v_local_ok, 0)
                        with b.if_block(epoch, 0, CCU_COND_NE, label="chk_cgen"):
                            b.assign_var(v_sn_st_gen_c, v_err_sent)
                            b.assign_var(v_err_sent, v_cand_neg_c)
                            b.assign_imm(offset, chk_prev_ep_byte_off)
                            b.add(ctrl, offset, dst_var=v_dptr_c)
                            b.load_gm(v_dptr_c, v_eptr_c, 1)
                            b.store_gm(v_dptr_c, v_cand_neg_c, 1)
                            with b.if_block(v_is_exp_c, 0, CCU_COND_EQ, label="chk_cga"):
                                with b.if_block(v_local_ok, 1, CCU_COND_EQ, label="chk_cgok"):
                                    b.assign_imm(offset, _ERR_EPOCH_MODE_BYTE_OFF)
                                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                                    b.load_gm(v_dptr_c, v_rem_ep_c, 1)
                                    with b.if_block(v_rem_ep_c, _EPOCH_MODE_AUTO, CCU_COND_EQ, label="chk_cgm"):
                                        with b.if_block(v_eptr_c, 0, CCU_COND_EQ, label="chk_cgf"):
                                            b.assign_imm(offset, _ERR_LAST_ACC_BYTE_OFF)
                                            b.add(my_err_base, offset, dst_var=v_eptr_c)
                                            b.load_gm(v_eptr_c, ptr, 1)
                                            with b.if_block(ptr, 0, CCU_COND_NE, label="chk_cgl"):
                                                b.add(epoch, ptr, dst_var=ptr)
                                                with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_cgp"):
                                                    b.assign_var(v_auto_gen_c, v_sn_st_gen_c)
                                                    b.assign_imm(v_rem_ep_c, _EPOCH_MODE_PER_STAGE)
                                                    b.store_gm(v_dptr_c, v_rem_ep_c, 1)
                                                with b.if_block(ptr, 0, CCU_COND_NE, label="chk_cgn"):
                                                    b.assign_imm(v_rem_ep_c, _EPOCH_MODE_GLOBAL)
                                                    b.store_gm(v_dptr_c, v_rem_ep_c, 1)

            b.add(v_spin_cnt_c, v_one_c, dst_var=v_spin_cnt_c)
            with b.if_block(v_spin_flag, 0, CCU_COND_EQ, label="chk_l2c"):
                with b.if_block(v_spin_cnt_c, int(spin_timeout_iters), CCU_COND_EQ, label="chk_l2t"):
                    b.assign_imm(v_spin_flag, STATUS_TIMEOUT)
            b._ext.dowhile_end(v_spin_flag, 0, CCU_COND_EQ, "chk_l2s")

            b.assign_var(v_wake_c, v_any_err)
            with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label="chk_gok"):
                b.assign_var(v_wake_c, epoch)

            with b.if_block(v_spin_flag, STATUS_TIMEOUT, CCU_COND_EQ, label="chk_tmo_st"):
                b.assign_imm(v_local_ok, 0)
                b.assign_imm(v_local_err, STATUS_TIMEOUT)
                b.store_gm(ctrl, zeros[0], 1)
                b.assign_imm(offset, _WAKE_EPOCH_WORD * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.store_gm(ptr, zeros[0], 1)
                b.assign_imm(offset, _NEG_HINT_WORD * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.store_gm(ptr, zeros[0], 1)
                b.assign_imm(offset, _STATUS_EPOCH_WORD * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.store_gm(ptr, zeros[0], 1)
                b.assign_imm(offset, _STATUS_WORD * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.store_gm(ptr, zeros[0], 1)
                b.assign_imm(offset, ready_base_word * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.store_gm(ptr, zeros[0], 1)
                with b.if_block(v_keep_old_exp_c, 0, CCU_COND_EQ, label="chk_upx"):
                    b.assign_imm(offset, chk_exp_byte_off)
                    b.add(ctrl, offset, dst_var=ptr)
                    b.store_gm(ptr, v_err_sent, 1)
                b.assign_imm(offset, chk_unver_byte_off)
                b.add(ctrl, offset, dst_var=ptr)
                b.load_gm(ptr, v_exp_neg_c, 1)
                b.add(v_exp_neg_c, v_one_c, dst_var=v_exp_neg_c)
                b.store_gm(ptr, v_exp_neg_c, 1)

            b.assign_imm(offset, _ERR_EPOCH_MODE_BYTE_OFF)
            b.add(my_err_base, offset, dst_var=v_dptr_c)
            b.load_gm(v_dptr_c, v_rem_ep_c, 1)
            with b.if_block(v_rem_ep_c, _EPOCH_MODE_PER_STAGE, CCU_COND_NE, label="chk_gup"):
                b.assign_imm(v_sn_torn_c, 1)
                b.assign_var(v_sn_st_gen_c, v_err_sent)
                with b.if_block(v_is_exp_c, 1, CCU_COND_EQ, label="chk_gex"):
                    b.add(v_res_gen_c, v_one_c, dst_var=v_eptr_c)
                    with b.if_block(v_eptr_c, 0, CCU_COND_NE, label="chk_gn1"):
                        b.add(v_wake_c, v_res_gen_c, dst_var=ptr)
                        with b.if_block(ptr, 0, CCU_COND_NE, label="chk_gd0"):
                            b.assign_imm(v_sn_st_c, 0)
                            _test_chunked_msb_u64(ptr, v_sn_st_c, "chk_gcm", "_cg", fast_small=False)
                            with b.if_block(v_sn_st_c, 1, CCU_COND_EQ, label="chk_gsk"):
                                b.assign_var(v_sn_torn_c, v_est_gl_c)
                                b.assign_var(v_sn_st_gen_c, v_res_gen_c)
                with b.if_block(v_sn_torn_c, 1, CCU_COND_EQ, label="chk_gwr"):
                    with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label="chk_gla"):
                        with b.if_block(epoch, 0, CCU_COND_NE, label="chk_glc"):
                            b.assign_imm(offset, _ERR_LAST_ACC_BYTE_OFF)
                            b.add(my_err_base, offset, dst_var=v_dptr_c)
                            b.store_gm(v_dptr_c, v_err_sent, 1)
                    b.assign_imm(offset, _ERR_HAS_PREV_BYTE_OFF)
                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                    b.store_gm(v_dptr_c, v_one_c, 1)
                    b.assign_imm(offset, _ERR_PREV_RING_BYTE_OFF)
                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                    b.store_gm(v_dptr_c, cur_err_off, 1)
                    b.assign_imm(offset, _ERR_GEN_BYTE_OFF)
                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                    b.add(v_sn_st_gen_c, v_neg_one, dst_var=ptr)
                    b.store_gm(v_dptr_c, ptr, 1)
                b.assign_imm(v_sn_torn_c, 0)

            if n_peers > 0:
                with b.if_block(v_local_ok, 0, CCU_COND_EQ, label="chk_clr_all"):
                    b.assign_imm(v_rem_ep_c, _NEG_DESC_PENDING_U64)
                    b.assign_imm(offset, _DESC_BASE_WORD * 8)
                    b.add(ctrl, offset, dst_var=v_dptr_c)
                    b.assign_imm(offset, (ready_base_word + 8) * 8)
                    b.add(ctrl, offset, dst_var=v_rem_zero_c)
                    b.assign_imm(v_neg_zero_c, n_peers)
                    b._ext.dowhile_begin("chk_clrd")
                    b.load_gm(v_rem_zero_c, v_dgen_c, 1)
                    b.assign_imm(v_neg_done_c, 0)
                    with b.if_block(v_dgen_c, 0, CCU_COND_EQ, label="chk_clrz"):
                        b.assign_imm(v_neg_done_c, 1)
                    with b.if_block(v_dgen_c, 0, CCU_COND_NE, label="chk_clrn"):
                        b.add(v_dgen_c, v_err_sent, dst_var=ptr)
                        with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_clre"):
                            b.assign_imm(v_neg_done_c, 1)
                        b.add(v_dgen_c, v_rem_ep_c, dst_var=ptr)
                        with b.if_block(ptr, 0, CCU_COND_EQ, label="chk_clrp"):
                            b.assign_imm(v_neg_done_c, 1)
                    with b.if_block(v_neg_done_c, 1, CCU_COND_EQ, label="chk_clrw"):
                        b.store_gm(v_dptr_c, zeros[0], 2)
                        b.assign_imm(offset, 16)
                        b.add(v_dptr_c, offset, dst_var=ptr)
                        b.store_gm(ptr, zeros[0], 2)
                        b.store_gm(v_rem_zero_c, zeros[0], 1)
                    b.assign_imm(offset, _DESC_STRIDE_WORDS * 8)
                    b.add(v_dptr_c, offset, dst_var=v_dptr_c)
                    b.assign_imm(offset, 8)
                    b.add(v_rem_zero_c, offset, dst_var=v_rem_zero_c)
                    b.add(v_neg_zero_c, v_neg_one, dst_var=v_neg_zero_c)
                    b._ext.dowhile_end(v_neg_zero_c, 0, CCU_COND_NE, "chk_clrd")

            evs0 = events_pair[0]
            with b.if_block(v_local_ok, 0, CCU_COND_EQ, label="chk_prop_err"):
                b.add(my_err_base, cur_err_off, dst_var=ptr)
                b.store_gm(ptr, v_local_err, 1)
                if n_peers > 0:
                    b.set_addr(la_err, ptr)
                    for w_start in range(0, n_peers, pay_wave_cap):
                        w_end = min(n_peers, w_start + pay_wave_cap)
                        err_masks = [0] * pay_num_evs
                        for pi in range(w_start, w_end):
                            wi = pi - w_start
                            gi = wi // 16
                            bit = wi % 16
                            b.assign_imm(offset, pi * 16)
                            b.add(err_meta_ptr, offset, dst_var=ptr)
                            b.load_gm(ptr, err_meta_blk[0], 2)
                            b.add(err_meta_blk[0], cur_err_off, dst_var=ptr)
                            b.set_addr(ra_err, ptr, err_meta_blk[1])
                            err_masks[gi] |= b.write_mem(chs0[pi], ra_err, la_err, v_eight, evs0[gi], bit)
                        for gi, mask in enumerate(err_masks):
                            b.wait_event(evs0[gi], mask)

            if sync_on_start or n_peers > 0:
                b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY)

            b.add(my_err_base, cur_err_off, dst_var=ptr)
            b.load_gm(ptr, v_any_err, 1)
            with b.if_block(v_any_err, 0, CCU_COND_NE, label="chk_prchk"):
                b.assign_imm(v_local_ok, 0)
                with b.if_block(v_auto_gen_c, 0, CCU_COND_NE, label="chk_prau"):
                    b.assign_var(v_err_sent, v_auto_gen_c)
                    b.assign_imm(v_keep_old_exp_c, 0)
                    b.assign_imm(offset, chk_prev_ep_byte_off)
                    b.add(ctrl, offset, dst_var=v_dptr_c)
                    b.store_gm(v_dptr_c, v_auto_gen_c, 1)
                    b.assign_imm(offset, _ERR_EPOCH_MODE_BYTE_OFF)
                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                    b.assign_imm(ptr, _EPOCH_MODE_GLOBAL)
                    b.store_gm(v_dptr_c, ptr, 1)
                    b.assign_imm(offset, _ERR_HAS_PREV_BYTE_OFF)
                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                    b.store_gm(v_dptr_c, v_one_c, 1)
                    b.assign_imm(offset, _ERR_PREV_RING_BYTE_OFF)
                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                    b.store_gm(v_dptr_c, cur_err_off, 1)
                    b.assign_imm(offset, _ERR_GEN_BYTE_OFF)
                    b.add(my_err_base, offset, dst_var=v_dptr_c)
                    b.add(v_auto_gen_c, v_neg_one, dst_var=ptr)
                    b.store_gm(v_dptr_c, ptr, 1)
                with b.if_block(v_auto_gen_c, 0, CCU_COND_EQ, label="chk_pra0"):
                    with b.if_block(v_is_exp_c, 0, CCU_COND_EQ, label="chk_prae"):
                        b.assign_imm(offset, _ERR_EPOCH_MODE_BYTE_OFF)
                        b.add(my_err_base, offset, dst_var=v_dptr_c)
                        b.load_gm(v_dptr_c, ptr, 1)
                        with b.if_block(ptr, _EPOCH_MODE_AUTO, CCU_COND_EQ, label="chk_pram"):
                            b.assign_imm(offset, chk_prev_ep_byte_off)
                            b.add(ctrl, offset, dst_var=v_eptr_c)
                            b.store_gm(v_eptr_c, v_err_sent, 1)
                            b.assign_imm(ptr, _EPOCH_MODE_GLOBAL)
                            b.store_gm(v_dptr_c, ptr, 1)
                with b.if_block(v_keep_old_exp_c, 0, CCU_COND_EQ, label="chk_prexp"):
                    b.assign_imm(offset, chk_exp_byte_off)
                    b.add(ctrl, offset, dst_var=ptr)
                    b.store_gm(ptr, v_err_sent, 1)

            with b.if_block(v_local_ok, 0, CCU_COND_EQ, label="chk_err_out"):
                _chk_fill_strided_gm(ready, 0, _READY_STRIDE_WORDS * 8, num_chunks, v_err_sent, 1, "chk_err_all")

            with b.if_block(v_local_ok, 1, CCU_COND_EQ, label="chk_dma_ok"):
                if double_buf:
                    for tick in range(num_chunks + 1):
                        if tick < num_chunks:
                            tick_chs = lanes[tick % num_channels]
                            evs = events_pair[tick % 2]
                            v_sent_cur = v_sent_c[tick % 2]
                            for i in range(n_peers):
                                ev = evs[i // 16]
                                bit = i % 16
                                b.assign_imm(v_sent_cur[i], 0)
                                b.assign_imm(offset, shadow_desc_base_off + i * _DESC_STRIDE_WORDS * 8)
                                b.add(my_err_base, offset, dst_var=v_it_shd)
                                b.load_gm(v_it_shd, blk_c[0], 4)
                                length = blk_c[3] if tick == num_chunks - 1 else blk_c[2]
                                with b.if_block(length, 0, CCU_COND_NE, f"chunk_put_{tick}_{i}"):
                                    b.assign_imm(v_sent_cur[i], 1)
                                    b.set_addr(la_pay, blk_c[0])
                                    if not use_gm:
                                        d_base, d_tok = v_pdst_base[i], v_pdst_tok[i]
                                    else:
                                        b.assign_imm(offset, i * 32)
                                        b.add(v_meta_base, offset, dst_var=ptr)
                                        b.load_gm(ptr, meta_blk[0], 2)
                                        d_base, d_tok = meta_blk[0], meta_blk[1]
                                    b.add(d_base, blk_c[1], dst_var=ptr)
                                    b.set_addr(ra_pay, ptr, d_tok)
                                    b.write_mem(tick_chs[i], ra_pay, la_pay, length, ev, bit)
                                    if tick + 1 < num_chunks:
                                        b.add(blk_c[0], blk_c[2], dst_var=blk_c[0])
                                        b.add(blk_c[1], blk_c[2], dst_var=blk_c[1])
                                        b.store_gm(v_it_shd, blk_c[0], 2)
                        if tick:
                            chunk = tick - 1
                            chunk_chs = lanes[chunk % num_channels]
                            evs = events_pair[chunk % 2]
                            v_sent_prev = v_sent_c[chunk % 2]
                            for i in range(n_peers):
                                ev = evs[i // 16]
                                bit = i % 16
                                with b.if_block(v_sent_prev[i], 1, CCU_COND_EQ, f"chunk_ack_{chunk}_{i}"):
                                    b.wait_event(ev, 1 << bit)
                            for channel in chunk_chs:
                                b.notify_record(channel, CCU_NOTIFY_DONE, 1 << chunk)
                            for channel in chunk_chs:
                                b.notify_wait(channel, CCU_NOTIFY_DONE, 1 << chunk)
                            b.assign_imm(offset, chunk * _READY_STRIDE_WORDS * 8)
                            b.add(ready, offset, dst_var=ptr)
                            b.store_gm(ptr, epoch, 1)
                else:
                    evs0 = events_pair[0]
                    v_sent0 = v_sent_c[0]
                    b.assign_imm(v_it_cnt, num_chunks)
                    b.assign_var(v_it_gen, ready)
                    b._ext.dowhile_begin("chk_loop")
                    b.assign_imm(v_len_off, 16)
                    with b.if_block(v_it_cnt, 1, CCU_COND_EQ, label="chk_istl"):
                        b.assign_imm(v_len_off, 24)
                    for w_start in range(0, n_peers, pay_wave_cap):
                        w_end = min(n_peers, w_start + pay_wave_cap)
                        if single_ev_chk:
                            for i in range(w_start, w_end):
                                b.assign_imm(offset, shadow_desc_base_off + i * _DESC_STRIDE_WORDS * 8)
                                b.add(my_err_base, offset, dst_var=v_it_shd)
                                b.load_gm(v_it_shd, blk_c[0], 3)
                                b.add(v_it_shd, v_len_off, dst_var=ptr)
                                b.load_gm(ptr, v_it_ctrl, 1)
                                with b.if_block(v_it_ctrl, 0, CCU_COND_NE, f"chunk_put_{i}"):
                                    b.set_addr(la_pay, blk_c[0])
                                    if not use_gm:
                                        d_base, d_tok = v_pdst_base[i], v_pdst_tok[i]
                                    else:
                                        b.assign_imm(offset, i * 32)
                                        b.add(v_meta_base, offset, dst_var=ptr)
                                        b.load_gm(ptr, meta_blk[0], 2)
                                        d_base, d_tok = meta_blk[0], meta_blk[1]
                                    b.add(d_base, blk_c[1], dst_var=ptr)
                                    b.set_addr(ra_pay, ptr, d_tok)
                                    b.write_mem(chs0[i], ra_pay, la_pay, v_it_ctrl, evs0[0], 0)
                                    b.wait_event(evs0[0], 1)
                                    b.add(blk_c[0], blk_c[2], dst_var=blk_c[0])
                                    b.add(blk_c[1], blk_c[2], dst_var=blk_c[1])
                                    b.store_gm(v_it_shd, blk_c[0], 2)
                        else:
                            for i in range(w_start, w_end):
                                wi = i - w_start
                                ev = evs0[wi // 16]
                                bit = wi % 16
                                b.assign_imm(v_sent0[wi], 0)
                                b.assign_imm(offset, shadow_desc_base_off + i * _DESC_STRIDE_WORDS * 8)
                                b.add(my_err_base, offset, dst_var=v_it_shd)
                                b.load_gm(v_it_shd, blk_c[0], 3)
                                b.add(v_it_shd, v_len_off, dst_var=ptr)
                                b.load_gm(ptr, v_it_ctrl, 1)
                                with b.if_block(v_it_ctrl, 0, CCU_COND_NE, f"chunk_put_{i}"):
                                    b.assign_imm(v_sent0[wi], 1)
                                    b.set_addr(la_pay, blk_c[0])
                                    d_base, d_tok = v_pdst_base[i], v_pdst_tok[i]
                                    b.add(d_base, blk_c[1], dst_var=ptr)
                                    b.set_addr(ra_pay, ptr, d_tok)
                                    b.write_mem(chs0[i], ra_pay, la_pay, v_it_ctrl, ev, bit)
                                    b.add(blk_c[0], blk_c[2], dst_var=blk_c[0])
                                    b.add(blk_c[1], blk_c[2], dst_var=blk_c[1])
                                    b.store_gm(v_it_shd, blk_c[0], 2)
                            for i in range(w_start, w_end):
                                wi = i - w_start
                                ev = evs0[wi // 16]
                                bit = wi % 16
                                with b.if_block(v_sent0[wi], 1, CCU_COND_EQ, f"chunk_ack_{i}"):
                                    b.wait_event(ev, 1 << bit)
                    b.barrier_all(chs0, slot=CCU_NOTIFY_DONE)
                    b.store_gm(v_it_gen, epoch, 1)
                    b.assign_imm(offset, _READY_STRIDE_WORDS * 8)
                    b.add(v_it_gen, offset, dst_var=v_it_gen)
                    b.add(v_it_cnt, v_neg_one, dst_var=v_it_cnt)
                    b._ext.dowhile_end(v_it_cnt, 0, CCU_COND_NE, "chk_loop")

            if sync_on_complete:
                b.barrier_all(chs0, slot=CCU_NOTIFY_DONE)

            with b.if_block(v_local_err, 0, CCU_COND_NE, label="chk_st_loc"):
                b.store_gm(status_out_ptr, v_local_err, 1)
            with b.if_block(v_local_err, 0, CCU_COND_EQ, label="chk_st_pr"):
                b.store_gm(status_out_ptr, v_any_err, 1)

        return ctx.register_program("chunked_mailbox", _build)
