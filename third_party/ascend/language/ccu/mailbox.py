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
from functools import lru_cache
from typing import TYPE_CHECKING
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
_READY_SRC_BASE_WORD = 72
_READY_STRIDE_WORDS = 8  # 64 bytes per ready slot

STATUS_OK = 0
STATUS_TIMEOUT = 2
STATUS_CHUNK_OVERFLOW = 3
STATUS_INVALID_PEER = 4

MAX_CCU_WRITE_BYTES = 256 * 1024 * 1024  # CANN CCU_MAX_COMM_DATA
READY_STRIDE = tl.constexpr(_READY_STRIDE_WORDS)
_META_CONFIG = tl.constexpr(_META_CONFIG_WORD)
_STATUS_CONFIG = tl.constexpr(_STATUS_WORD)
_CHUNK_CONFIG = tl.constexpr(_CHUNK_CONFIG_WORD)
_STEP_CONFIG = tl.constexpr(_STEP_CONFIG_WORD)
_MAX_WRITE = tl.constexpr(MAX_CCU_WRITE_BYTES)


def compute_ready_base_word(num_slices: int) -> int:
    """Return 64B-aligned ``ready_base_word`` (``72`` whenever ``num_slices <= 16``)."""
    padded_slices = max(16, ((int(num_slices) + 1) // 2) * 2)
    return _DESC_BASE_WORD + padded_slices * _DESC_STRIDE_WORDS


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
        if (num_chunks - 1) * cb > tb:
            raise ValueError(f"(num_chunks - 1) * chunk_bytes ({(num_chunks - 1) * cb}) exceeds total_bytes ({tb})")
        step = cb
    else:
        step = (tb + num_chunks - 1) // num_chunks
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
):
    """Publish one logical put descriptor, enforcing ``<= 256 MiB`` on both head and tail chunks."""
    lanes = tl.arange(0, 4)
    z64 = tl.zeros((), dtype=tl.int64)
    nb = nbytes + z64
    chunks = tl.load(stage_ctrl_ptr + _CHUNK_CONFIG)
    step = nb
    tail = z64
    if chunks > 1:
        requested = tl.load(stage_ctrl_ptr + _STEP_CONFIG)
        req_ok = ((requested > 0) & ((chunks - 1) * requested <= nb) & (nb - (chunks - 1) * requested <= _MAX_WRITE))
        if req_ok:
            step = requested
        else:
            step = (nb + chunks - 1) // chunks
        tail = nb - (chunks - 1) * step
    bad_size = (nb < 0) | (step > _MAX_WRITE) | (tail > _MAX_WRITE) | (tail < 0)
    if bad_size:
        tl.store(stage_ctrl_ptr + _STATUS_CONFIG, tl.full((), 3, tl.int64))
        step = z64
        tail = z64
    val = tl.zeros((4, ), dtype=tl.int64)
    val = tl.where(lanes == 0, src_byte_off + z64, val)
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
def ccu_wakeup_stage(stage_ctrl_ptr):
    """Drain preceding ``PIPE_MTE3`` descriptor stores and set coherent-L2 ``flag = 1`` to wake IO-Die CCU."""
    tl.debug_barrier()
    lanes = tl.arange(0, 4)
    flag_line = tl.where(lanes == 0, 1, 0).to(tl.int64)
    tl.store(stage_ctrl_ptr + lanes, flag_line)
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
):
    """Low-level byte-offset CCU put primitive targeting remote rank ``pe`` (``pe != RANK``)."""
    tl.static_assert(WORLD_SIZE >= 2)
    tl.static_assert(0 <= SLOT)
    tl.static_assert(RANK >= 0 and RANK < WORLD_SIZE)
    z64 = tl.zeros((), dtype=tl.int64)
    pe64 = pe + z64
    valid_pe = (pe64 >= 0) & (pe64 < WORLD_SIZE) & (pe64 != RANK)
    if valid_pe:
        peer_idx = (pe64 - RANK + WORLD_SIZE) % WORLD_SIZE - 1
        ccu_publish_slice_desc(ctrl, SLOT * (WORLD_SIZE - 1) + peer_idx, src_byte_off, dst_byte_off, nbytes)
    else:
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
):
    """High-level pointer-expressed CCU put ``src_ptr[0:num_elems] -> dst_ptr[0:num_elems]`` on remote ``pe``.

    ``dst_base_ptr`` and ``src_base_ptr`` must be the kernel pointer arguments corresponding
    to the mailbox's registered ``dst_tensor`` and ``src_tensor`` (or ``src_tensors[SLOT]``),
    and ``dst_ptr`` / ``src_ptr`` must share the same contiguous element type.
    """
    tl.static_assert(dst_ptr.dtype.is_ptr() and dst_base_ptr.dtype.is_ptr())
    tl.static_assert(src_ptr.dtype.is_ptr() and src_base_ptr.dtype.is_ptr())
    tl.static_assert(dst_ptr.dtype.element_ty == src_ptr.dtype.element_ty)
    tl.static_assert(dst_ptr.dtype.element_ty == dst_base_ptr.dtype.element_ty)
    tl.static_assert(src_ptr.dtype.element_ty == src_base_ptr.dtype.element_ty)
    elem_bytes: tl.constexpr = src_ptr.dtype.element_ty.primitive_bitwidth // 8
    z64 = tl.zeros((), dtype=tl.int64)
    dst_byte_off = dst_ptr.to(tl.int64) - dst_base_ptr.to(tl.int64)
    src_byte_off = src_ptr.to(tl.int64) - src_base_ptr.to(tl.int64)
    nbytes = (num_elems + z64) * elem_bytes
    putmem_nbi(ctrl, dst_byte_off, src_byte_off, nbytes, pe, RANK=RANK, WORLD_SIZE=WORLD_SIZE, SLOT=SLOT)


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
    """
    if PUBLISH_READY:
        if READY_BASE_WORD is not None and SLOTS is not None:
            for slot in tl.static_range(0, SLOTS):
                ccu_publish_ready_value(ctrl, slot, epoch, READY_BASE_WORD=READY_BASE_WORD)
        else:
            meta = tl.load(ctrl + _META_CONFIG)
            rbw = tl.where(meta > 0, meta & 0xFFFFFFFF, 72) if READY_BASE_WORD is None else READY_BASE_WORD
            nslots = tl.where(meta > 0, meta >> 32, 1) if SLOTS is None else SLOTS
            lanes = tl.arange(0, READY_STRIDE)
            z64 = tl.zeros((), dtype=tl.int64)
            val = tl.where(lanes == 0, epoch + z64, z64)
            for slot in range(nslots):
                tl.store(ctrl + rbw + slot * READY_STRIDE + lanes, val)
    ccu_wakeup_stage(ctrl)


@triton.jit
def ccu_wait_slot_ready(
    stage_ready_ptr,
    owner_rank,
    local_slot_idx,
    expected_epoch,
    NUM_LOCAL_SLOTS: tl.constexpr,
):
    """Spin-poll a 64B-aligned ready cacheline via ``PIPE_MTE2`` vector load until ``>= expected_epoch``."""
    lanes = tl.arange(0, 8)
    slot_base = (owner_rank * NUM_LOCAL_SLOTS + local_slot_idx) * 8
    cur = tl.sum(tl.where(lanes == 0, tl.load(stage_ready_ptr + slot_base + lanes), 0), axis=0)
    while cur < expected_epoch:
        tl.debug_barrier()
        cur = tl.sum(tl.where(lanes == 0, tl.load(stage_ready_ptr + slot_base + lanes), 0), axis=0)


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
    ):
        import torch

        self.ctx = ctx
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
        if type(stages_per_launch) is not int or stages_per_launch < 1:
            raise ValueError("stages_per_launch must be a positive integer")
        if num_chunks > 1 and stages_per_launch != 1:
            raise ValueError("stages_per_launch > 1 is only supported when num_chunks == 1")
        if int(spin_timeout_iters) < 1:
            raise ValueError(f"spin_timeout_iters must be >= 1, got {spin_timeout_iters}")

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
        self._use_gm_peers = (num_chunks == 1) and (not self._multi_src) and (self.n_peers > ctx._max_inline_peers)
        self.ready_base_word = compute_ready_base_word(self.num_slices)
        self.ctrl_stage_words = self.ready_base_word + max(8, self.num_local_slots) * _READY_STRIDE_WORDS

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
        torch.npu.synchronize()

        self.slot_src_handles: tuple[tuple[int, int],
                                     ...] = tuple(ctx.tensor_ptr_and_token(t) for t in self.src_tensors)
        self.src_ptr, self.src_tok = self.slot_src_handles[0]
        self.ctrl_base_ptr, self.ctrl_tok = ctx.tensor_ptr_and_token(self.ctrl_tensor)
        self.ready_base_ptr, _ = ctx.tensor_ptr_and_token(self.ready_tensor)

        self.peer_dst_handles = ctx.exchange_tensor_handles(self.dst_tensor, cache=True, collective_register=True)
        self.peer_ready_handles = (ctx.exchange_tensor_handles(self.ready_tensor, cache=True, collective_register=True)
                                   if num_chunks == 1 else [])

        self._peer_meta_tensor: torch.Tensor | None = None
        self._peer_meta_ptr: int = 0
        if self._use_gm_peers:
            rows: list[list[int]] = []
            for peer in ctx.ordered_peers:
                dp, dt = self.peer_dst_handles[peer]
                rp, rt = self.peer_ready_handles[peer]
                rows.append([
                    dp - (1 << 64) if dp >= (1 << 63) else dp,
                    dt - (1 << 64) if dt >= (1 << 63) else dt,
                    rp - (1 << 64) if rp >= (1 << 63) else rp,
                    rt - (1 << 64) if rt >= (1 << 63) else rt,
                ])
            self._peer_meta_tensor = torch.tensor(rows, dtype=torch.int64, device=ctx.device).contiguous()
            torch.npu.synchronize()
            self._peer_meta_ptr = int(self._peer_meta_tensor.data_ptr())

        self._stage_args = [self._launch_args(s) for s in range(self.num_stages)]
        if num_chunks > 1:
            self._kernel_handle = self._register_chunked_kernel(
                ctx,
                num_chunks,
                self.sync_on_start,
                self.sync_on_complete,
                self.num_channels,
                self.spin_timeout_iters,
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

    def check_stage_status(self, base_stage: int, reset: bool = True) -> None:
        """Inspect device status words for ``[base_stage .. base_stage + stages_per_launch)`` after completion."""
        s0 = int(base_stage) % self.num_stages
        s1 = s0 + self.stages_per_launch
        sub_ctrl = self.ctrl_tensor[s0:s1, :8].cpu()
        for off in range(self.stages_per_launch):
            st_idx = s0 + off
            flag_val = int(sub_ctrl[off, 0].item())
            status_val = int(sub_ctrl[off, _STATUS_WORD].item())
            code = status_val if status_val != 0 else (STATUS_TIMEOUT if flag_val == STATUS_TIMEOUT else 0)
            if code != STATUS_OK:
                if reset:
                    self.ctrl_tensor[s0:s1, 0] = 0
                    self.ctrl_tensor[s0:s1, _STATUS_WORD] = 0
                if code == STATUS_TIMEOUT:
                    raise TimeoutError(f"CCU mailbox timed out waiting for producer wakeup on stage {st_idx} "
                                       f"(spin_timeout_iters={self.spin_timeout_iters})")
                if code == STATUS_CHUNK_OVERFLOW:
                    raise RuntimeError(
                        f"CCU mailbox rejected descriptor > MAX_CCU_WRITE_BYTES ({MAX_CCU_WRITE_BYTES} B) "
                        f"on stage {st_idx}")
                if code == STATUS_INVALID_PEER:
                    raise RuntimeError(
                        f"CCU mailbox received invalid target rank (self or out-of-range pe) on stage {st_idx}")
                raise RuntimeError(f"CCU mailbox failed with status={code} on stage {st_idx}")

    def _launch_args(self, s: int) -> tuple[int, ...]:
        stage_ctrl_ptr = self.ctrl_base_ptr + s * self.ctrl_stage_words * 8
        if self.num_chunks > 1:
            ready_ptr = self.ready_base_ptr + s * self.num_chunks * _READY_STRIDE_WORDS * 8
            args = [stage_ctrl_ptr, self.src_ptr, self.src_tok, ready_ptr]
            for peer in self.ctx.ordered_peers:
                args.extend(self.peer_dst_handles[peer])
            return tuple(args)
        stage_ready_byte_off = ((s * self.ctx.world_size + self.ctx.rank) * self.num_local_slots * _READY_STRIDE_WORDS *
                                8)
        if self._use_gm_peers:
            return (stage_ctrl_ptr, self.src_ptr, self.src_tok, self.ctrl_tok, self._peer_meta_ptr,
                    stage_ready_byte_off)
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

    def prelaunch(self, stage: int, flush_host_queue: bool = False, record_event: bool = True) -> CcuWork | None:
        """Launch the spinning IO-Die CCU sidecar on ``ctx.ccu_stream`` and optionally return a ``CcuWork`` handle."""
        stage_i = int(stage)
        if stage_i < 0:
            raise ValueError(f"stage must be non-negative, got {stage_i}")
        s = stage_i % self.num_stages
        if s + self.stages_per_launch > self.num_stages:
            raise ValueError(f"Multi-stage prelaunch(stage={stage_i} -> {s}) with stages_per_launch="
                             f"{self.stages_per_launch} exceeds num_stages={self.num_stages}; "
                             f"require (stage % num_stages) + stages_per_launch <= num_stages")
        stage_args = self._stage_args[s]

        def _check_status() -> None:
            self.check_stage_status(s)

        if record_event and not flush_host_queue:
            return self.ctx.launch_and_record(self._kernel_handle, stage_args, status_check_cb=_check_status)

        self.ctx.launch(self._kernel_handle, stage_args, flush_host_queue=flush_host_queue)
        if not record_event:
            return None
        ev, ptr = self.ctx._acquire_event_pair()
        ev.record(self.ctx.ccu_stream)
        return self.ctx._make_work(ev, ptr, status_check_cb=_check_status)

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
    ) -> int:
        n_peers = ctx.n_peers
        num_slices = num_slots * n_peers
        lanes = ctx.get_channel_lanes(num_channels)
        chs0 = lanes[0]
        pay_num_evs, pay_wave_cap = ctx._wave_params(num_slices)
        sig_num_evs, sig_wave_cap = ctx._wave_params(n_peers)

        def _build(b: CcuProgramBuilder):
            if use_gm_peers:
                a_ctrl_ptr, v_src_base, v_src_tok, v_ctrl_tok, v_meta_base, a_rdy_off = b.args(6)
                v_src_bases = (v_src_base, ) * num_slots
                v_src_toks = (v_src_tok, ) * num_slots
                meta_blk = b.block_vars(4)
            elif not multi_src:
                args = b.args(4 + 4 * n_peers)
                a_ctrl_ptr, v_src_base, v_src_tok, v_ctrl_tok = args[:4]
                v_src_bases = (v_src_base, ) * num_slots
                v_src_toks = (v_src_tok, ) * num_slots
                v_pdst_base, v_pdst_tok = args[4::4], args[5::4]
                v_prdy_ptr, v_prdy_tok = args[6::4], args[7::4]
            else:
                hdr_len = 2 + 2 * num_slots
                args = b.args(hdr_len + 4 * n_peers)
                a_ctrl_ptr, v_ctrl_tok = args[0], args[1]
                v_src_bases = tuple(args[2 + 2 * s] for s in range(num_slots))
                v_src_toks = tuple(args[3 + 2 * s] for s in range(num_slots))
                v_pdst_base, v_pdst_tok = args[hdr_len::4], args[hdr_len + 1::4]
                v_prdy_ptr, v_prdy_tok = args[hdr_len + 2::4], args[hdr_len + 3::4]

            double_pay = (not publish_ready) and (stages_per_launch > 1) and (num_slices <= pay_wave_cap)
            evs_pay_pair = (b.events(pay_num_evs), b.events(pay_num_evs) if double_pay else ())
            evs_sig_pair = ((b.events(sig_num_evs), b.events(sig_num_evs)) if
                            (publish_ready and stages_per_launch > 1) else (b.events(sig_num_evs) if publish_ready else
                                                                            (), ()))
            v_sig_bytes = b.var(num_slots * _READY_STRIDE_WORDS * 8)

            la_pay = b.local_addr(None if multi_src else v_src_toks[0])
            ra_pay = b.remote_addr()
            la_sig = b.local_addr(v_ctrl_tok)
            ra_sig = b.remote_addr()
            cap_slices = min(num_slices, pay_wave_cap)
            v_sent_pair = (
                [b.var(0) for _ in range(cap_slices)],
                [b.var(0) for _ in range(cap_slices)] if double_pay else [],
            )

            v_off = b.var(0)
            v_dptr = b.var(0)
            v_eptr = b.var(0)
            v_tmp = b.var(0)
            v_zero = b.var(0)
            v_two = b.var(STATUS_TIMEOUT)
            v_spin_flag = b.var(0)
            v_spin_cnt = b.var(0)
            v_spin_one = b.var(1)
            blk = b.block_vars(3)
            v_ctrl_step = b.var(ctrl_stage_words * 8) if stages_per_launch > 1 else 0
            v_rdy_step = (b.var(ctx.world_size * num_slots * _READY_STRIDE_WORDS * 8) if
                          (stages_per_launch > 1 and publish_ready) else 0)

            def _spin_wait_reused(ptr_var: int, tag: str):
                b.assign_imm(v_spin_flag, 0)
                b.assign_imm(v_spin_cnt, 0)
                b._ext.dowhile_begin(f"l2s_{tag}")
                b.load_gm(ptr_var, v_spin_flag, 1)
                b.add(v_spin_cnt, v_spin_one, dst_var=v_spin_cnt)
                with b.if_block(v_spin_cnt, int(spin_timeout_iters), CCU_COND_EQ, label=f"l2t_{tag}"):
                    b.assign_imm(v_spin_flag, STATUS_TIMEOUT)
                b._ext.dowhile_end(v_spin_flag, 0, CCU_COND_EQ, f"l2s_{tag}")
                with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"l2ok_{tag}"):
                    b.store_gm(ptr_var, v_zero, 1)
                with b.if_block(v_spin_flag, STATUS_TIMEOUT, CCU_COND_EQ, label=f"l2er_{tag}"):
                    b.store_gm(ptr_var, v_two, 1)
                    b.assign_imm(v_off, _STATUS_WORD * 8)
                    b.add(ptr_var, v_off, dst_var=v_tmp)
                    b.store_gm(v_tmp, v_two, 1)

            def _issue_wave_slices(evs_pay, v_sent, w_start: int, w_end: int, tag: str):
                for slice_id in range(w_start, w_end):
                    b.assign_imm(v_sent[slice_id - w_start], 0)
                with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"mb_ok_{tag}_{w_start}"):
                    for slice_id in range(w_start, w_end):
                        wi = slice_id - w_start
                        ev = evs_pay[wi // 16]
                        bit = wi % 16
                        slot = slice_id // n_peers
                        pi = slice_id % n_peers
                        ch = lanes[slot % num_channels][pi]
                        desc_byte_off = (_DESC_BASE_WORD + slice_id * _DESC_STRIDE_WORDS) * 8
                        b.assign_imm(v_off, desc_byte_off)
                        b.add(a_ctrl_ptr, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, blk[0], 3)
                        with b.if_block(blk[2], 0, CCU_COND_NE, f"mb_w_{tag}_{slice_id}"):
                            b.assign_imm(v_sent[wi], 1)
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
                            b.write_mem(ch, ra_pay, la_pay, blk[2], ev, bit)
                            b.assign_imm(v_off, 16)
                            b.add(v_dptr, v_off, dst_var=v_tmp)
                            b.store_gm(v_tmp, v_zero, 1)

            def _wait_wave_slices(evs_pay, v_sent, w_start: int, w_end: int, tag: str):
                for slice_id in range(w_start, w_end):
                    wi = slice_id - w_start
                    ev = evs_pay[wi // 16]
                    bit = wi % 16
                    with b.if_block(v_sent[wi], 1, CCU_COND_EQ, f"mb_ew_{tag}_{slice_id}"):
                        b.wait_event(ev, 1 << bit)

            if double_pay:
                for tick in range(stages_per_launch + 1):
                    if tick < stages_per_launch:
                        cur = tick & 1
                        if tick > 0:
                            b.add(a_ctrl_ptr, v_ctrl_step, dst_var=a_ctrl_ptr)
                        _spin_wait_reused(a_ctrl_ptr, f"nr_{tick}")
                        if sync_on_start and tick == 0:
                            b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY)
                        _issue_wave_slices(evs_pay_pair[cur], v_sent_pair[cur], 0, num_slices, f"nr_{tick}")
                    if tick > 0:
                        prev = (tick - 1) & 1
                        _wait_wave_slices(evs_pay_pair[prev], v_sent_pair[prev], 0, num_slices, f"nr_{tick - 1}")
            else:
                prev_sig_saved: list[tuple[int, int, int]] = []
                v_sig_issued = [b.var(0) for _ in range(max(1, stages_per_launch))]
                for sub in range(stages_per_launch):
                    if sub > 0:
                        b.add(a_ctrl_ptr, v_ctrl_step, dst_var=a_ctrl_ptr)
                        if publish_ready:
                            if not use_gm_peers:
                                for pi in range(n_peers):
                                    b.add(v_prdy_ptr[pi], v_rdy_step, dst_var=v_prdy_ptr[pi])
                            else:
                                b.add(a_rdy_off, v_rdy_step, dst_var=a_rdy_off)
                    _spin_wait_reused(a_ctrl_ptr, f"s_{sub}")
                    if sync_on_start and sub == 0:
                        b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY)

                    for w_start in range(0, num_slices, pay_wave_cap):
                        w_end = min(num_slices, w_start + pay_wave_cap)
                        _issue_wave_slices(evs_pay_pair[0], v_sent_pair[0], w_start, w_end, f"s{sub}")
                        if w_start == 0 and prev_sig_saved:
                            for flag_v, ev_h, msk in prev_sig_saved:
                                with b.if_block(flag_v, 1, CCU_COND_EQ, label=f"mb_psig_{sub}_{ev_h}"):
                                    b.wait_event(ev_h, msk)
                            prev_sig_saved = []
                        _wait_wave_slices(evs_pay_pair[0], v_sent_pair[0], w_start, w_end, f"s{sub}")

                    if publish_ready:
                        cur_sigs = evs_sig_pair[sub & 1] if stages_per_launch > 1 else evs_sig_pair[0]
                        b.assign_imm(v_sig_issued[sub], 0)
                        with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"mb_sigok_{sub}"):
                            b.assign_imm(v_sig_issued[sub], 1)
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
                                    sig_masks[gi] |= b.write_mem(chs0[pi], ra_sig, la_sig, v_sig_bytes, cur_sigs[gi],
                                                                 bit)
                                if stages_per_launch > 1 and sub + 1 < stages_per_launch and w_end == n_peers:
                                    prev_sig_saved = [(v_sig_issued[sub], cur_sigs[gi], mask)
                                                      for gi, mask in enumerate(sig_masks)
                                                      if mask]
                                else:
                                    for gi, mask in enumerate(sig_masks):
                                        b.wait_event(cur_sigs[gi], mask)

                for flag_v, ev_h, msk in prev_sig_saved:
                    with b.if_block(flag_v, 1, CCU_COND_EQ, label=f"mb_fsig_{ev_h}"):
                        b.wait_event(ev_h, msk)

            if sync_on_complete:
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
    ) -> int:
        """Pipeline one logical put per peer across ``num_chunks`` with multi-event wave support."""
        lanes = ctx.get_channel_lanes(num_channels)
        chs0 = lanes[0]
        n_peers = len(chs0)
        pay_num_evs, pay_wave_cap = ctx._wave_params(max(1, n_peers))

        def _build(b: CcuProgramBuilder):
            args = b.args(4 + 2 * n_peers)
            ctrl, src_base, src_token, ready = args[:4]
            double_buf = n_peers <= pay_wave_cap
            events_pair = (b.events(pay_num_evs), b.events(pay_num_evs) if double_buf else ())
            offset, ptr, epoch = b.var(0), b.var(0), b.var(0)
            v_two = b.var(STATUS_TIMEOUT)
            zeros = b.block_vars(2)
            for zero in zeros:
                b.assign_imm(zero, 0)

            v_spin_flag = b.spin_wait_l2_flag(ctrl, timeout_iters=int(spin_timeout_iters))
            with b.if_block(v_spin_flag, STATUS_TIMEOUT, CCU_COND_EQ, label="chk_tmo_st"):
                b.assign_imm(offset, _STATUS_WORD * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.store_gm(ptr, v_two, 1)

            if sync_on_start:
                b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY)

            b.assign_imm(offset, _READY_SRC_BASE_WORD * 8)
            b.add(ctrl, offset, dst_var=ptr)
            b.load_gm(ptr, epoch)

            routes = []
            for i in range(n_peers):
                dst_base, dst_token = args[4 + 2 * i:6 + 2 * i]
                sp, dp, step, tail = b.block_vars(4)
                b.assign_imm(step, 0)
                b.assign_imm(tail, 0)
                with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"chk_ld_{i}"):
                    b.assign_imm(offset, (_DESC_BASE_WORD + i * _DESC_STRIDE_WORDS) * 8)
                    b.add(ctrl, offset, dst_var=ptr)
                    b.load_gm(ptr, sp, 4)
                    b.add(src_base, sp, dst_var=sp)
                    b.add(dst_base, dp, dst_var=dp)
                    b.assign_imm(offset, 16)
                    b.add(ptr, offset, dst_var=ptr)
                    b.store_gm(ptr, zeros[0], 2)
                routes.append((b.local_addr(src_token), b.remote_addr(dst_token), sp, dp, step, tail))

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
                        with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"chunk_rdy_{chunk}"):
                            b.assign_imm(offset, chunk * _READY_STRIDE_WORDS * 8)
                            b.add(ready, offset, dst_var=ptr)
                            b.store_gm(ptr, epoch)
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
                    with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"chunk_rdy_{chunk}"):
                        b.assign_imm(offset, chunk * _READY_STRIDE_WORDS * 8)
                        b.add(ready, offset, dst_var=ptr)
                        b.store_gm(ptr, epoch)

            if sync_on_complete:
                b.barrier_all(chs0, slot=CCU_NOTIFY_DONE)

        return ctx.register_program("chunked_mailbox", _build)
