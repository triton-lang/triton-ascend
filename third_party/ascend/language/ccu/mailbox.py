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

from .program import (
    CCU_COND_EQ,
    CCU_COND_NE,
    CCU_NOTIFY_DONE,
    CCU_NOTIFY_P2P_READY,
    CCU_NOTIFY_REDUCE_READY,
    CcuProgramBuilder,
)

if TYPE_CHECKING:
    import torch
    from .context import CcuContext, CcuWork

# Control header layout (words 0..7 = 64B cacheline 0, completely disjoint from descriptors at word 8+):
#   words 0..3 : wakeup flag line (0 = idle/reset, 1 = woken by producer, 2 = CCU spin timeout)
#   word  4    : packed ((num_local_slots << 32) | ready_base_word) read by commit(ctrl, epoch)
#   word  5    : device status code (0 = OK, 2 = timeout, 3 = >256 MiB chunk overflow, 4 = invalid target pe)
#   words 6..7 : num_chunks and requested chunk_bytes (chunked mode)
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
_ERR_LAUNCH_HAS_ACC_BYTE_OFF = _ERR_GEN_BYTE_OFF + 48
_ERR_LAUNCH_LAST_ACC_BYTE_OFF = _ERR_GEN_BYTE_OFF + 56
_ERR_SPLIT_STATE_BYTE_OFF = (_ERR_RING_SLOTS + 1) * _READY_STRIDE_WORDS * 8
_ERR_SPIN_ITERS_BYTE_OFF = (_ERR_RING_SLOTS + 2) * _READY_STRIDE_WORDS * 8
_ERR_SPLIT_SUB_BYTE_OFF = _ERR_SPIN_ITERS_BYTE_OFF + 32
_ERR_EXCH_BASE_BYTE_OFF = (_ERR_RING_SLOTS + 3) * _READY_STRIDE_WORDS * 8
_ERR_SIG_BYTE_OFF = _ERR_EXCH_BASE_BYTE_OFF
_CANN91_MAX_XNS = 400
_SPLIT_TILE_PEERS = 16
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
_MAX_EPOCH_POS_U64 = (1 << 63) - 1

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


def _use_gm_src_table(num_slots: int, n_peers: int, use_gm_peers: bool, multi_src: bool) -> bool:
    """Stage ``multi_src`` ``(ptr, token)`` pairs in a setup GM table for large argument lists."""
    return bool(multi_src and (num_slots > 4 or (not use_gm_peers and (2 * num_slots + 4 * n_peers > 64))))


class _XnEstimatorExt:
    """Dry-run CCU instruction sink computing the exact branch-inclusive CANN 9.1 XN estimate."""

    __slots__ = ("vars", "jumps", "labels")

    def __init__(self) -> None:
        self.vars = 0
        self.jumps = 0
        self.labels: set[str] = set()

    def var_alloc(self) -> int:
        self.vars += 1
        return self.vars

    def block_var_alloc(self, count: int) -> tuple[int, ...]:
        base = self.vars + 1
        self.vars += int(count)
        return tuple(range(base, base + int(count)))

    def event_alloc(self) -> int:
        return 1

    def local_addr_alloc(self) -> tuple[int, int, int]:
        self.vars += 1
        return (1, 2, 3)

    def remote_addr_alloc(self) -> tuple[int, int, int]:
        self.vars += 1
        return (4, 5, 6)

    def _record_label(self, lbl: str) -> None:
        if lbl in self.labels:
            raise RuntimeError(f"Duplicate CCU jump label {lbl!r} in program")
        self.labels.add(lbl)

    def if_begin(self, *_a: Any) -> None:
        self.jumps += 1
        if len(_a) >= 4:
            self._record_label(str(_a[3]))

    def dowhile_begin(self, *_a: Any) -> None:
        self.jumps += 1
        if _a:
            self._record_label(str(_a[0]))

    def __getattr__(self, _name: str) -> Any:
        return self._noop

    @staticmethod
    def _noop(*_a: Any, **_k: Any) -> int:
        return 0


def _estimate_program_xns91(build_fn: Any) -> int:
    est = _XnEstimatorExt()
    build_fn(CcuProgramBuilder(ext=est))
    return est.vars + est.jumps


def _register_checked_program(ctx: CcuContext, name: str, build_fn: Any, *, max_xns: int = _CANN91_MAX_XNS) -> int:
    xn91 = _estimate_program_xns91(build_fn)
    if xn91 >= max_xns:
        raise RuntimeError(f"CCU program {name!r} estimated {xn91} CANN 9.1 XNs (>= {max_xns})")
    return ctx.register_program(name, build_fn)


class _TrackedEpochHelper:
    """Shared epoch resolution, two-barrier cancelled-epoch agreement, and cursor writeback builder."""

    def __init__(
        self,
        b: CcuProgramBuilder,
        ctx: CcuContext,
        *,
        my_err_base: int,
        my_err_tok: int,
        err_meta_ptr: int,
        cur_err_off: int,
        clr_err_off: int,
        chs0: Sequence[int],
        stages_per_launch: int,
        exch_base_off: int,
        is_chunked: bool,
    ) -> None:
        self.b = b
        self.ctx = ctx
        self.n_peers = len(chs0)
        self.world_size = int(getattr(ctx, "world_size", self.n_peers + 1))
        self.my_rank = int(getattr(ctx, "rank", 0))
        self.ordered_peers = list(getattr(ctx, "ordered_peers", range(1, self.world_size)))
        self.my_err_base = my_err_base
        self.my_err_tok = my_err_tok
        self.err_meta_ptr = err_meta_ptr
        self.cur_err_off = cur_err_off
        self.clr_err_off = clr_err_off
        self.chs0 = chs0
        self.stages_per_launch = stages_per_launch
        self.exch_base_off = exch_base_off
        self.exch_bank_stride = (_ERR_RING_SLOTS * _READY_STRIDE_WORDS *
                                 8 if stages_per_launch == 1 else _ERR_RING_SLOTS * 8 * 32)
        self.is_chunked = is_chunked
        self.sig_num_evs, self.sig_wave_cap = ctx._wave_params(max(1, self.n_peers))

        self.v_off = b.var()
        self.v_dptr = b.var()
        self.v_eptr = b.var()
        self.v_tmp = b.var()
        self.v_zero = b.var(0)
        self.zeros4 = b.block_vars(4)
        for zv in self.zeros4:
            b.assign_imm(zv, 0)
        self.zeros2 = self.zeros4
        self.v_one = b.var(1)
        self.v_two = b.var(STATUS_TIMEOUT)
        self.v_neg_one = b.var(_READY_ERR_U64)
        self.v_eight = b.var(8)
        self.v_rec_bytes = b.var(32)

        self.v_rem_zero = b.var()
        self.v_neg_fwd = b.var()
        self.v_neg_zero = b.var()
        self.v_neg_done = b.var()
        self.v_bit_cur = b.var()
        self.v_bit_cnt = b.var()
        self.v_bit_sh = b.var()

        self.v_init_seed = b.var()
        self.v_cur_mode = b.var()
        self.v_has_hist = b.var()
        self.v_res_gen = b.var()
        self.v_launch_max_pos = b.var()
        self.v_launch_max_neg = b.var()
        self.v_launch_has_acc = b.var()
        self.v_launch_last_acc_neg = b.var()
        self.v_launch_non_below = b.var()

        self.v_is_explicit = b.var()
        self.v_old_exp_neg = b.var()
        self.v_old_prev_neg = b.var()
        self.v_exp_pos = b.var()
        self.v_exp_neg = b.var()
        self.v_poll_floor_neg = b.var()
        self.v_last_rej_neg = b.var()
        self.v_ver_pos = b.var()
        self.v_ver_neg = b.var()
        self.v_sub_ok = b.var()
        self.v_local_err = b.var()
        self.v_loc_cand_pos = b.var()
        self.v_loc_cand_neg = b.var()
        self.v_agreed_err = b.var()
        self.v_wire_sent = b.var()
        self.v_do_track = b.var()

        self.err_meta_blk = b.block_vars(2)
        self.rec_blk = b.block_vars(4)
        self.evs_err = b.events(self.sig_num_evs)
        self.la_err = b.local_addr(my_err_tok)
        self.ra_err = b.remote_addr()

    def fill_strided_gm(
        self,
        base_ptr_var: int,
        start_byte_off: int,
        stride_bytes: int,
        count: int,
        src_var: int,
        word_width: int,
        loop_label: str,
    ) -> None:
        b = self.b
        if count <= 0:
            return
        if count <= 2:
            for idx in range(count):
                b.assign_imm(self.v_off, start_byte_off + idx * stride_bytes)
                b.add(base_ptr_var, self.v_off, dst_var=self.v_dptr)
                b.store_gm(self.v_dptr, src_var, word_width)
            return
        b.assign_imm(self.v_off, start_byte_off)
        b.add(base_ptr_var, self.v_off, dst_var=self.v_dptr)
        b.assign_imm(self.v_off, stride_bytes)
        b.assign_imm(self.v_eptr, count)
        b._ext.dowhile_begin(loop_label)
        b.store_gm(self.v_dptr, src_var, word_width)
        b.add(self.v_dptr, self.v_off, dst_var=self.v_dptr)
        b.add(self.v_eptr, self.v_neg_one, dst_var=self.v_eptr)
        b._ext.dowhile_end(self.v_eptr, 0, CCU_COND_NE, loop_label)

    def fill_strided_gm_var(
        self,
        base_ptr_var: int,
        start_byte_off: int,
        stride_bytes: int,
        count_var: int,
        src_var: int,
        word_width: int,
        loop_label: str,
    ) -> None:
        b = self.b
        with b.if_block(count_var, 0, CCU_COND_NE, label=f"{loop_label}g"):
            b.assign_imm(self.v_off, start_byte_off)
            b.add(base_ptr_var, self.v_off, dst_var=self.v_dptr)
            b.assign_imm(self.v_off, stride_bytes)
            b.assign_var(self.v_eptr, count_var)
            b._ext.dowhile_begin(loop_label)
            b.store_gm(self.v_dptr, src_var, word_width)
            b.add(self.v_dptr, self.v_off, dst_var=self.v_dptr)
            b.add(self.v_eptr, self.v_neg_one, dst_var=self.v_eptr)
            b._ext.dowhile_end(self.v_eptr, 0, CCU_COND_NE, loop_label)

    def negate_u64(
        self,
        ep_var: int,
        hint_var: int,
        out_neg_var: int,
        tag: str,
        *,
        input_is_neg: bool = False,
    ) -> None:
        """Compute exact 64-bit ``out_neg_var = (-ep_var) mod 2**64`` in ``O(popcount) <= 64`` steps."""
        b = self.b
        pfx = "chk" if self.is_chunked else "mb"
        b.assign_imm(out_neg_var, 0)
        with b.if_block(ep_var, 0, CCU_COND_NE, label=f"{pfx}_nep_{tag}"):
            b.assign_imm(self.v_neg_done, 0)
            if not input_is_neg:
                b.add(ep_var, self.v_exp_neg, dst_var=self.v_bit_sh)
                with b.if_block(self.v_bit_sh, 0, CCU_COND_EQ, label=f"{pfx}_neq_{tag}"):
                    b.assign_var(out_neg_var, self.v_exp_neg)
                    b.assign_imm(self.v_neg_done, 1)
                with b.if_block(self.v_neg_done, 0, CCU_COND_EQ, label=f"{pfx}_nhc_{tag}"):
                    with b.if_block(hint_var, 0, CCU_COND_NE, label=f"{pfx}_nhnz_{tag}"):
                        b.add(ep_var, hint_var, dst_var=self.v_bit_sh)
                        with b.if_block(self.v_bit_sh, 0, CCU_COND_EQ, label=f"{pfx}_nhok_{tag}"):
                            b.assign_var(out_neg_var, hint_var)
                            b.assign_imm(self.v_neg_done, 1)
            else:
                b.assign_var(self.v_bit_cur, ep_var)
                b.assign_imm(out_neg_var, 0)
                b.assign_imm(self.v_bit_cnt, 128)
                b._ext.dowhile_begin(f"{pfx}_nsm_{tag}")
                b.add(self.v_bit_cur, self.v_one, dst_var=self.v_bit_cur)
                b.add(out_neg_var, self.v_one, dst_var=out_neg_var)
                with b.if_block(self.v_bit_cur, 0, CCU_COND_EQ, label=f"{pfx}_nsz_{tag}"):
                    b.assign_imm(self.v_neg_done, 1)
                    b.assign_imm(self.v_bit_cnt, 1)
                b.add(self.v_bit_cnt, self.v_neg_one, dst_var=self.v_bit_cnt)
                b._ext.dowhile_end(self.v_bit_cnt, 0, CCU_COND_NE, f"{pfx}_nsm_{tag}")
            with b.if_block(self.v_neg_done, 0, CCU_COND_EQ, label=f"{pfx}_njm_{tag}"):
                b.assign_var(self.v_rem_zero, ep_var)
                b.assign_imm(out_neg_var, 0)
                b.assign_imm(self.v_neg_fwd, 1 if input_is_neg else _READY_ERR_U64)
                b.assign_imm(self.v_neg_zero, 0)
                b._ext.dowhile_begin(f"{pfx}_nlp_{tag}")
                b.assign_var(self.v_bit_cur, self.v_rem_zero)
                b.assign_imm(self.v_bit_cnt, 64)
                b._ext.dowhile_begin(f"{pfx}_nct_{tag}")
                b.add(self.v_bit_cur, self.v_bit_cur, dst_var=self.v_bit_cur)
                b.add(self.v_bit_cnt, self.v_neg_one, dst_var=self.v_bit_cnt)
                b._ext.dowhile_end(self.v_bit_cur, 0, CCU_COND_NE, f"{pfx}_nct_{tag}")
                b.add(self.v_bit_cnt, self.v_neg_zero, dst_var=self.v_bit_sh)
                with b.if_block(self.v_bit_sh, 0, CCU_COND_NE, label=f"{pfx}_nsi_{tag}"):
                    b._ext.dowhile_begin(f"{pfx}_nsh_{tag}")
                    b.add(self.v_neg_fwd, self.v_neg_fwd, dst_var=self.v_neg_fwd)
                    b.add(self.v_neg_zero, self.v_neg_one, dst_var=self.v_neg_zero)
                    b.add(self.v_bit_sh, self.v_neg_one, dst_var=self.v_bit_sh)
                    b._ext.dowhile_end(self.v_bit_sh, 0, CCU_COND_NE, f"{pfx}_nsh_{tag}")
                b.add(self.v_rem_zero, self.v_neg_fwd, dst_var=self.v_rem_zero)
                b.add(out_neg_var, self.v_neg_fwd, dst_var=out_neg_var)
                b._ext.dowhile_end(self.v_rem_zero, 0, CCU_COND_NE, f"{pfx}_nlp_{tag}")

    def test_msb_u64(
        self,
        diff_var: int,
        flag_out_var: int,
        loop_lbl: str,
        tag: str,
        *,
        fast_small: bool = True,
    ) -> None:
        """Set ``flag_out_var = 1`` if bit 63 (signed negative) of non-zero ``diff_var`` is ``1``."""
        b = self.b
        p = "chk_l2" if self.is_chunked else "l2"
        sep = "" if self.is_chunked else "_"
        b.assign_imm(self.v_neg_zero, 0)
        if fast_small:
            b.assign_var(self.v_bit_cur, diff_var)
            b.assign_var(self.v_rem_zero, diff_var)
            b.assign_imm(self.v_bit_cnt, 256)
            b._ext.dowhile_begin(f"{p}sm{sep}{tag}")
            b.add(self.v_bit_cur, self.v_one, dst_var=self.v_bit_cur)
            with b.if_block(self.v_bit_cur, 0, CCU_COND_EQ, label=f"{p}sn{sep}{tag}"):
                b.assign_imm(flag_out_var, 1)
                b.assign_imm(self.v_neg_zero, 1)
                b.assign_imm(self.v_bit_cnt, 1)
            with b.if_block(self.v_neg_zero, 0, CCU_COND_EQ, label=f"{p}sp{sep}{tag}"):
                b.add(self.v_rem_zero, self.v_neg_one, dst_var=self.v_rem_zero)
                with b.if_block(self.v_rem_zero, 0, CCU_COND_EQ, label=f"{p}spz{sep}{tag}"):
                    b.assign_imm(self.v_neg_zero, 1)
                    b.assign_imm(self.v_bit_cnt, 1)
            b.add(self.v_bit_cnt, self.v_neg_one, dst_var=self.v_bit_cnt)
            b._ext.dowhile_end(self.v_bit_cnt, 0, CCU_COND_NE, f"{p}sm{sep}{tag}")
        with b.if_block(self.v_neg_zero, 0, CCU_COND_EQ, label=f"{p}lg{sep}{tag}") if fast_small else nullcontext():
            b.assign_var(self.v_rem_zero, diff_var)
            b.assign_imm(self.v_neg_fwd, _READY_ERR_U64)
            b.assign_imm(self.v_neg_zero, 0)
            b._ext.dowhile_begin(loop_lbl)
            b.assign_var(self.v_bit_cur, self.v_rem_zero)
            b.assign_imm(self.v_bit_cnt, 64)
            b._ext.dowhile_begin(f"{p}ct{sep}{tag}")
            b.add(self.v_bit_cur, self.v_bit_cur, dst_var=self.v_bit_cur)
            b.add(self.v_bit_cnt, self.v_neg_one, dst_var=self.v_bit_cnt)
            b._ext.dowhile_end(self.v_bit_cur, 0, CCU_COND_NE, f"{p}ct{sep}{tag}")
            with b.if_block(self.v_bit_cnt, 63, CCU_COND_EQ, label=f"{p}msb{sep}{tag}"):
                b.assign_imm(flag_out_var, 1)
                b.assign_imm(self.v_rem_zero, 0)
            with b.if_block(self.v_bit_cnt, 63, CCU_COND_NE, label=f"{p}clr{sep}{tag}"):
                b.add(self.v_bit_cnt, self.v_neg_zero, dst_var=self.v_bit_sh)
                with b.if_block(self.v_bit_sh, 0, CCU_COND_NE, label=f"{p}shi{sep}{tag}"):
                    b._ext.dowhile_begin(f"{p}sh{sep}{tag}")
                    b.add(self.v_neg_fwd, self.v_neg_fwd, dst_var=self.v_neg_fwd)
                    b.add(self.v_neg_zero, self.v_neg_one, dst_var=self.v_neg_zero)
                    b.add(self.v_bit_sh, self.v_neg_one, dst_var=self.v_bit_sh)
                    b._ext.dowhile_end(self.v_bit_sh, 0, CCU_COND_NE, f"{p}sh{sep}{tag}")
                b.add(self.v_rem_zero, self.v_neg_fwd, dst_var=self.v_rem_zero)
            b._ext.dowhile_end(self.v_rem_zero, 0, CCU_COND_NE, loop_lbl)

    def _compute_rec_off(self, base_ring_off_var: int, sub_off_var: int | None, dst_var: int) -> None:
        b = self.b
        if self.stages_per_launch == 1:
            b.assign_var(dst_var, base_ring_off_var)
        else:
            if sub_off_var is not None:
                b.add(base_ring_off_var, sub_off_var, dst_var=dst_var)
            else:
                b.assign_var(dst_var, base_ring_off_var)
            b.add(dst_var, dst_var, dst_var=dst_var)
            b.add(dst_var, dst_var, dst_var=dst_var)

    def _dec_neg_epoch_sat(
        self,
        src_var: int,
        dst_var: int,
        lbl: str,
        *,
        sat_flag_var: int | None = None,
        sat_val: int = 2,
    ) -> None:
        """Advance negated epoch ``src_var`` by ``-1`` while clamping at ``-INT64_MAX``."""
        b = self.b
        b.assign_var(self.v_bit_cur, src_var)
        b.assign_imm(self.v_bit_sh, _MAX_EPOCH_POS_U64)
        b.add(self.v_bit_cur, self.v_bit_sh, dst_var=self.v_bit_sh)
        with b.if_block(self.v_bit_sh, 0, CCU_COND_NE, label=lbl):
            b.add(self.v_bit_cur, self.v_neg_one, dst_var=self.v_bit_cur)
        if sat_flag_var is not None:
            with b.if_block(self.v_bit_sh, 0, CCU_COND_EQ, label=f"{lbl}s"):
                b.assign_imm(sat_flag_var, sat_val)
        b.assign_var(dst_var, self.v_bit_cur)

    def emit_launch_entry(self) -> None:
        """Clear recycling ring slots and resolve ``(v_cur_mode, v_has_hist, v_res_gen)`` once per launch."""
        b = self.b
        pfx = "chk" if self.is_chunked else "mb"
        b.add(self.my_err_base, self.clr_err_off, dst_var=self.v_dptr)
        if self.stages_per_launch <= 4:
            b.store_gm(self.v_dptr, self.zeros4[0], self.stages_per_launch)
        else:
            self.fill_strided_gm(self.v_dptr, 0, 8, self.stages_per_launch, self.v_zero, 1, f"{pfx}_clre")
        if self.stages_per_launch == 1:
            b.assign_var(self.v_tmp, self.clr_err_off)
        else:
            b.add(self.clr_err_off, self.clr_err_off, dst_var=self.v_tmp)
            b.add(self.v_tmp, self.v_tmp, dst_var=self.v_tmp)
        b.assign_imm(self.v_off, self.exch_base_off)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.add(self.v_dptr, self.v_tmp, dst_var=self.v_dptr)
        b.assign_imm(self.v_eptr, self.world_size)
        b._ext.dowhile_begin(f"{pfx}_clrx_0")
        if self.stages_per_launch == 1:
            b.store_gm(self.v_dptr, self.zeros4[0], 2)
        else:
            b.assign_var(self.v_bit_cur, self.v_dptr)
            b.assign_imm(self.v_bit_cnt, self.stages_per_launch)
            b.assign_imm(self.v_off, 32)
            b._ext.dowhile_begin(f"{pfx}_clrs_0")
            b.store_gm(self.v_bit_cur, self.zeros4[0], 2)
            b.add(self.v_bit_cur, self.v_off, dst_var=self.v_bit_cur)
            b.add(self.v_bit_cnt, self.v_neg_one, dst_var=self.v_bit_cnt)
            b._ext.dowhile_end(self.v_bit_cnt, 0, CCU_COND_NE, f"{pfx}_clrs_0")
        b.assign_imm(self.v_off, self.exch_bank_stride)
        b.add(self.v_dptr, self.v_off, dst_var=self.v_dptr)
        b.add(self.v_eptr, self.v_neg_one, dst_var=self.v_eptr)
        b._ext.dowhile_end(self.v_eptr, 0, CCU_COND_NE, f"{pfx}_clrx_0")

        b.assign_imm(self.v_res_gen, _READY_ERR_U64)
        b.assign_imm(self.v_has_hist, 0)
        b.assign_imm(self.v_launch_max_pos, 0)
        b.assign_imm(self.v_launch_max_neg, 0)
        b.assign_imm(self.v_launch_has_acc, 0)
        b.assign_imm(self.v_launch_last_acc_neg, 0)
        b.assign_imm(self.v_launch_non_below, 0)

        b.assign_imm(self.v_off, _ERR_GEN_BYTE_OFF)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.load_gm(self.v_dptr, self.rec_blk[0], 4)
        b.assign_var(self.v_cur_mode, self.rec_blk[3])

        b.assign_imm(self.v_off, _ERR_INIT_SEED_BYTE_OFF)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_eptr)
        b.load_gm(self.v_eptr, self.v_init_seed, 1)
        with b.if_block(self.v_init_seed, 0, CCU_COND_EQ, label=f"{pfx}_isd"):
            b.assign_var(self.v_init_seed, self.rec_blk[0])
            with b.if_block(self.v_init_seed, 0, CCU_COND_EQ, label=f"{pfx}_isz"):
                b.assign_imm(self.v_init_seed, _READY_ERR_U64)
            b.store_gm(self.v_eptr, self.v_init_seed, 1)

        with b.if_block(self.v_cur_mode, _EPOCH_MODE_PER_STAGE, CCU_COND_NE, label=f"{pfx}_mgl"):
            with b.if_block(self.rec_blk[0], 0, CCU_COND_NE, label=f"{pfx}_inz"):
                b.assign_var(self.v_res_gen, self.rec_blk[0])
            with b.if_block(self.rec_blk[1], 0, CCU_COND_NE, label=f"{pfx}_ghp"):
                b.assign_var(self.v_has_hist, self.rec_blk[1])
                b.assign_imm(self.v_neg_done, 0)
                with b.if_block(self.cur_err_off, 0, CCU_COND_NE, label=f"{pfx}_cof"):
                    b.assign_var(self.v_tmp, self.cur_err_off)
                    b.assign_imm(self.v_off, (-_READY_STRIDE_WORDS * 8) & _READY_ERR_U64)
                    b._ext.dowhile_begin(f"{pfx}_cfl")
                    b.add(self.v_tmp, self.v_off, dst_var=self.v_tmp)
                    b.add(self.v_neg_done, self.v_off, dst_var=self.v_neg_done)
                    b._ext.dowhile_end(self.v_tmp, 0, CCU_COND_NE, f"{pfx}_cfl")
                b.assign_var(self.v_eptr, self.rec_blk[2])
                b.add(self.v_eptr, self.v_neg_done, dst_var=self.v_tmp)
                with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_stn"):
                    b.assign_imm(self.v_off, _READY_STRIDE_WORDS * 8)
                    b.add(self.v_eptr, self.v_off, dst_var=self.v_eptr)
                    with b.if_block(self.v_eptr, _ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8, CCU_COND_EQ,
                                    label=f"{pfx}_stw0"):
                        b.assign_imm(self.v_eptr, 0)
                    b.add(self.v_eptr, self.v_neg_done, dst_var=self.v_tmp)
                    with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_stsk"):
                        b._ext.dowhile_begin(f"{pfx}_stlp")
                        b.add(self.v_eptr, self.v_off, dst_var=self.v_eptr)
                        with b.if_block(self.v_eptr, _ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8, CCU_COND_EQ,
                                        label=f"{pfx}_stw"):
                            b.assign_imm(self.v_eptr, 0)
                        self._dec_neg_epoch_sat(
                            self.v_res_gen,
                            self.v_res_gen,
                            f"{pfx}_stdec",
                            sat_flag_var=self.v_has_hist,
                            sat_val=2,
                        )
                        b.add(self.v_eptr, self.v_neg_done, dst_var=self.v_tmp)
                        b._ext.dowhile_end(self.v_tmp, 0, CCU_COND_NE, f"{pfx}_stlp")

    def save_split_launch_state(self) -> None:
        b = self.b
        b.assign_imm(self.v_off, _ERR_SPLIT_STATE_BYTE_OFF + 24)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.assign_var(self.rec_blk[0], self.v_has_hist)
        b.assign_var(self.rec_blk[1], self.v_res_gen)
        b.assign_var(self.rec_blk[2], self.v_launch_max_pos)
        b.assign_var(self.rec_blk[3], self.v_launch_max_neg)
        b.store_gm(self.v_dptr, self.rec_blk[0], 4)
        b.assign_imm(self.v_off, _ERR_SPLIT_STATE_BYTE_OFF + 56)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.store_gm(self.v_dptr, self.v_launch_non_below, 1)
        b.assign_imm(self.v_off, _ERR_LAUNCH_HAS_ACC_BYTE_OFF)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.assign_var(self.rec_blk[0], self.v_launch_has_acc)
        b.assign_var(self.rec_blk[1], self.v_launch_last_acc_neg)
        b.store_gm(self.v_dptr, self.rec_blk[0], 2)

    def load_split_launch_state(self) -> None:
        b = self.b
        b.assign_imm(self.v_off, _ERR_EPOCH_MODE_BYTE_OFF)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.load_gm(self.v_dptr, self.rec_blk[0], 4)
        b.assign_var(self.v_cur_mode, self.rec_blk[0])
        b.assign_var(self.v_init_seed, self.rec_blk[2])
        b.assign_var(self.v_launch_has_acc, self.rec_blk[3])
        b.assign_imm(self.v_off, _ERR_LAUNCH_LAST_ACC_BYTE_OFF)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.load_gm(self.v_dptr, self.v_launch_last_acc_neg, 1)
        b.assign_imm(self.v_off, _ERR_SPLIT_STATE_BYTE_OFF + 24)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.load_gm(self.v_dptr, self.rec_blk[0], 4)
        b.assign_var(self.v_has_hist, self.rec_blk[0])
        b.assign_var(self.v_res_gen, self.rec_blk[1])
        b.assign_var(self.v_launch_max_pos, self.rec_blk[2])
        b.assign_var(self.v_launch_max_neg, self.rec_blk[3])
        b.assign_imm(self.v_off, _ERR_SPLIT_STATE_BYTE_OFF + 56)
        b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
        b.load_gm(self.v_dptr, self.v_launch_non_below, 1)

    def emit_substage_pre_poll(
        self,
        ctrl_ptr: int,
        *,
        stage_gen_off: int,
        stage_exp_off: int,
        stage_prev_off: int,
        tag: str,
    ) -> None:
        """Latch pre-launch expectation and prior stage floor without mutating persistent state."""
        b = self.b
        pfx = "chk" if self.is_chunked else "mb"
        _ = stage_exp_off
        b.assign_imm(self.v_is_explicit, 0)
        b.assign_imm(self.v_poll_floor_neg, 0)
        b.assign_imm(self.v_last_rej_neg, 0)
        b.assign_imm(self.v_ver_pos, 0)
        b.assign_imm(self.v_ver_neg, 0)
        b.assign_imm(self.v_sub_ok, 1)
        b.assign_imm(self.v_local_err, 0)

        b.assign_imm(self.v_off, stage_prev_off)
        b.add(ctrl_ptr, self.v_off, dst_var=self.v_dptr)
        b.load_gm(self.v_dptr, self.rec_blk[0], 4)
        b.assign_var(self.v_old_prev_neg, self.rec_blk[0])
        b.assign_var(self.v_old_exp_neg, self.rec_blk[2])
        b.assign_var(self.v_tmp, self.rec_blk[3])

        b.assign_var(self.v_exp_neg, self.v_res_gen)
        with b.if_block(self.v_cur_mode, _EPOCH_MODE_PER_STAGE, CCU_COND_EQ, label=f"{pfx}_mps_{tag}"):
            with b.if_block(self.v_old_prev_neg, 0, CCU_COND_EQ, label=f"{pfx}_p0_{tag}"):
                b.assign_var(self.v_exp_neg, self.v_init_seed)
            with b.if_block(self.v_old_prev_neg, 0, CCU_COND_NE, label=f"{pfx}_pn_{tag}"):
                self._dec_neg_epoch_sat(self.v_old_prev_neg, self.v_exp_neg, f"{pfx}_pnd_{tag}")

        with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_sgen_{tag}"):
            b.assign_imm(self.v_off, stage_gen_off)
            b.add(ctrl_ptr, self.v_off, dst_var=self.v_dptr)
            b.store_gm(self.v_dptr, self.v_zero, 1)
            b.assign_imm(self.v_is_explicit, 1)
            b.assign_var(self.v_exp_neg, self.v_tmp)
            b.add(self.v_exp_neg, self.v_one, dst_var=self.v_poll_floor_neg)

        with b.if_block(self.v_is_explicit, 0, CCU_COND_EQ, label=f"{pfx}_waut_{tag}"):
            with b.if_block(self.v_cur_mode, _EPOCH_MODE_GLOBAL, CCU_COND_EQ, label=f"{pfx}_wglf_{tag}"):
                b.add(self.v_exp_neg, self.v_one, dst_var=self.v_poll_floor_neg)
                with b.if_block(self.v_has_hist, 2, CCU_COND_EQ, label=f"{pfx}_wgex_{tag}"):
                    b.assign_var(self.v_poll_floor_neg, self.v_exp_neg)
            with b.if_block(self.v_cur_mode, _EPOCH_MODE_GLOBAL, CCU_COND_NE, label=f"{pfx}_wauf_{tag}"):
                with b.if_block(self.v_old_prev_neg, 0, CCU_COND_NE, label=f"{pfx}_waup_{tag}"):
                    b.assign_var(self.v_poll_floor_neg, self.v_old_prev_neg)
                with b.if_block(self.v_old_prev_neg, 0, CCU_COND_EQ, label=f"{pfx}_waus_{tag}"):
                    b.add(self.v_init_seed, self.v_one, dst_var=self.v_poll_floor_neg)

        self.negate_u64(self.v_exp_neg, self.v_zero, self.v_exp_pos, f"kpo_{tag}", input_is_neg=True)

        with b.if_block(self.v_old_prev_neg, 0, CCU_COND_NE, label=f"{pfx}_fxp_{tag}"):
            b.assign_imm(self.v_neg_done, 0)
            b.add(self.v_exp_pos, self.v_old_prev_neg, dst_var=self.v_tmp)
            with b.if_block(self.v_tmp, 0, CCU_COND_EQ, label=f"{pfx}_keq_{tag}"):
                b.assign_imm(self.v_neg_done, 1)
            with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_kne_{tag}"):
                self.test_msb_u64(self.v_tmp, self.v_neg_done, f"{pfx}_kcm_{tag}", f"kp_{tag}", fast_small=False)
            with b.if_block(self.v_neg_done, 1, CCU_COND_EQ, label=f"{pfx}_fkp_{tag}"):
                b.assign_var(self.v_poll_floor_neg, self.v_old_prev_neg)
                with b.if_block(self.v_is_explicit, 0, CCU_COND_EQ, label=f"{pfx}_fadv_{tag}"):
                    self._dec_neg_epoch_sat(self.v_old_prev_neg, self.v_exp_neg, f"{pfx}_fad_{tag}")
                    self.negate_u64(self.v_exp_neg, self.v_zero, self.v_exp_pos, f"kpa_{tag}", input_is_neg=True)
            with b.if_block(self.v_neg_done, 0, CCU_COND_EQ, label=f"{pfx}_fgt_{tag}"):
                with b.if_block(self.v_poll_floor_neg, 0, CCU_COND_EQ, label=f"{pfx}_fz0_{tag}"):
                    b.assign_var(self.v_poll_floor_neg, self.v_old_prev_neg)

    def _update_launch_trackers(self, cand_pos: int, cand_neg: int, tag: str) -> None:
        b = self.b
        pfx = "chk" if self.is_chunked else "mb"
        with b.if_block(self.v_launch_max_pos, 0, CCU_COND_EQ, label=f"{pfx}_lm0_{tag}"):
            b.assign_var(self.v_launch_max_pos, cand_pos)
            b.assign_var(self.v_launch_max_neg, cand_neg)
        with b.if_block(self.v_launch_max_pos, 0, CCU_COND_NE, label=f"{pfx}_lmn_{tag}"):
            b.add(self.v_launch_max_pos, cand_neg, dst_var=self.v_tmp)
            with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_lmd_{tag}"):
                b.assign_imm(self.v_neg_done, 0)
                self.test_msb_u64(self.v_tmp, self.v_neg_done, f"{pfx}_lmc_{tag}", f"lm_{tag}", fast_small=False)
                with b.if_block(self.v_neg_done, 1, CCU_COND_EQ, label=f"{pfx}_lmu_{tag}"):
                    b.assign_var(self.v_launch_max_pos, cand_pos)
                    b.assign_var(self.v_launch_max_neg, cand_neg)

        with b.if_block(self.v_is_explicit, 0, CCU_COND_EQ, label=f"{pfx}_nba_{tag}"):
            b.assign_imm(self.v_launch_non_below, 1)
        with b.if_block(self.v_is_explicit, 1, CCU_COND_EQ, label=f"{pfx}_nbe_{tag}"):
            b.add(cand_pos, self.v_res_gen, dst_var=self.v_tmp)
            b.assign_imm(self.v_neg_done, 0)
            with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_nbd_{tag}"):
                self.test_msb_u64(self.v_tmp, self.v_neg_done, f"{pfx}_nbc_{tag}", f"nb_{tag}", fast_small=True)
            with b.if_block(self.v_neg_done, 0, CCU_COND_EQ, label=f"{pfx}_nbs_{tag}"):
                b.assign_imm(self.v_launch_non_below, 1)

    def _emit_substage_barrier(
        self,
        slot: int,
        *,
        sub_off_var: int | None,
        fixed_sub_idx: int | None,
        sub_idx_choices: tuple[int, ...] | None,
        lbl_pfx: str,
    ) -> None:
        b = self.b
        if self.stages_per_launch <= 1 or fixed_sub_idx is not None:
            idx = 0 if fixed_sub_idx is None else int(fixed_sub_idx)
            b.barrier_all(self.chs0, slot=slot, mask=1 << idx)
            return
        assert sub_off_var is not None
        choices = sub_idx_choices if sub_idx_choices is not None else tuple(range(self.stages_per_launch))
        for s_i in choices:
            with b.if_block(sub_off_var, s_i * 8, CCU_COND_EQ, label=f"{lbl_pfx}_{s_i}"):
                b.barrier_all(self.chs0, slot=slot, mask=1 << s_i)

    def emit_substage_post_poll_and_agree(
        self,
        ctrl_ptr: int,
        *,
        sub_off_var: int | None,
        sync_on_start: bool,
        stage_exp_off: int,
        stage_prev_off: int,
        scrub_fn: Any,
        tag: str,
        fixed_sub_idx: int | None = None,
        sub_idx_choices: tuple[int, ...] | None = None,
    ) -> None:
        """Execute pre-DMA failure agreement, all-ranks sender-indexed epoch exchange, and substage writeback."""
        b = self.b
        pfx = "chk" if self.is_chunked else "mb"

        # local_candidate = max(launch_expectation, verified_commit_if_present)
        b.assign_var(self.v_loc_cand_pos, self.v_exp_pos)
        b.assign_var(self.v_loc_cand_neg, self.v_exp_neg)
        with b.if_block(self.v_ver_pos, 0, CCU_COND_NE, label=f"{pfx}_lcv_{tag}"):
            b.add(self.v_exp_pos, self.v_ver_neg, dst_var=self.v_tmp)
            with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_lcd_{tag}"):
                b.assign_imm(self.v_neg_done, 0)
                self.test_msb_u64(self.v_tmp, self.v_neg_done, f"{pfx}_lcc_{tag}", f"lc_{tag}", fast_small=False)
                with b.if_block(self.v_neg_done, 1, CCU_COND_EQ, label=f"{pfx}_lcu_{tag}"):
                    b.assign_var(self.v_loc_cand_pos, self.v_ver_pos)
                    b.assign_var(self.v_loc_cand_neg, self.v_ver_neg)

        with b.if_block(self.v_sub_ok, 0, CCU_COND_EQ, label=f"{pfx}_dsc_{tag}"):
            if sub_off_var is not None:
                b.add(self.cur_err_off, sub_off_var, dst_var=self.v_eptr)
            else:
                b.assign_var(self.v_eptr, self.cur_err_off)
            b.add(self.my_err_base, self.v_eptr, dst_var=self.v_tmp)
            b.store_gm(self.v_tmp, self.v_local_err, 1)
            if self.n_peers > 0:
                b.set_addr(self.la_err, self.v_tmp)
                for w_start in range(0, self.n_peers, self.sig_wave_cap):
                    w_end = min(self.n_peers, w_start + self.sig_wave_cap)
                    err_masks = [0] * self.sig_num_evs
                    for pi in range(w_start, w_end):
                        wi = pi - w_start
                        gi = wi // 16
                        bit = wi % 16
                        b.assign_imm(self.v_off, pi * 16)
                        b.add(self.err_meta_ptr, self.v_off, dst_var=self.v_dptr)
                        b.load_gm(self.v_dptr, self.err_meta_blk[0], 2)
                        b.add(self.err_meta_blk[0], self.v_eptr, dst_var=self.v_dptr)
                        b.set_addr(self.ra_err, self.v_dptr, self.err_meta_blk[1])
                        err_masks[gi] |= b.write_mem(self.chs0[pi], self.ra_err, self.la_err, self.v_eight,
                                                     self.evs_err[gi], bit)
                    for gi, mask in enumerate(err_masks):
                        b.wait_event(self.evs_err[gi], mask)

        if self.n_peers > 0 or sync_on_start:
            self._emit_substage_barrier(
                CCU_NOTIFY_P2P_READY,
                sub_off_var=sub_off_var,
                fixed_sub_idx=fixed_sub_idx,
                sub_idx_choices=sub_idx_choices,
                lbl_pfx=f"{pfx}_bp2p_{tag}",
            )

        if sub_off_var is not None:
            b.add(self.cur_err_off, sub_off_var, dst_var=self.v_tmp)
            b.add(self.my_err_base, self.v_tmp, dst_var=self.v_tmp)
        else:
            b.add(self.my_err_base, self.cur_err_off, dst_var=self.v_tmp)
        b.load_gm(self.v_tmp, self.v_agreed_err, 1)
        b.assign_imm(self.v_do_track, 0)

        with b.if_block(self.v_agreed_err, 0, CCU_COND_EQ, label=f"{pfx}_prok_{tag}"):
            b.assign_var(self.v_wire_sent, self.v_ver_pos)
            with b.if_block(self.v_ver_pos, 0, CCU_COND_NE, label=f"{pfx}_cgen_{tag}"):
                b.assign_imm(self.v_off, stage_prev_off)
                b.add(ctrl_ptr, self.v_off, dst_var=self.v_dptr)
                b.store_gm(self.v_dptr, self.v_ver_neg, 1)
                with b.if_block(self.v_is_explicit, 0, CCU_COND_EQ, label=f"{pfx}_cga_{tag}"):
                    with b.if_block(self.v_cur_mode, _EPOCH_MODE_AUTO, CCU_COND_EQ, label=f"{pfx}_cgm_{tag}"):
                        with b.if_block(self.v_old_prev_neg, 0, CCU_COND_EQ, label=f"{pfx}_cgf_{tag}"):
                            b.assign_imm(self.v_off, _ERR_LAST_ACC_BYTE_OFF)
                            b.add(self.my_err_base, self.v_off, dst_var=self.v_eptr)
                            b.load_gm(self.v_eptr, self.v_tmp, 1)
                            with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_cgl_{tag}"):
                                b.add(self.v_ver_pos, self.v_tmp, dst_var=self.v_tmp)
                                b.assign_imm(self.v_cur_mode, _EPOCH_MODE_GLOBAL)
                                with b.if_block(self.v_tmp, 0, CCU_COND_EQ, label=f"{pfx}_cgp_{tag}"):
                                    b.assign_imm(self.v_cur_mode, _EPOCH_MODE_PER_STAGE)
                                with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_cgn_{tag}"):
                                    b.assign_imm(self.v_neg_done, 0)
                                    self.test_msb_u64(
                                        self.v_tmp,
                                        self.v_neg_done,
                                        f"{pfx}_cgm2_{tag}",
                                        f"cg_{tag}",
                                        fast_small=True,
                                    )
                                    with b.if_block(self.v_neg_done, 1, CCU_COND_EQ, label=f"{pfx}_cgs_{tag}"):
                                        b.assign_imm(self.v_cur_mode, _EPOCH_MODE_PER_STAGE)
                                b.assign_imm(self.v_off, _ERR_EPOCH_MODE_BYTE_OFF)
                                b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
                                b.store_gm(self.v_dptr, self.v_cur_mode, 1)
                b.assign_imm(self.v_launch_has_acc, 1)
                b.assign_var(self.v_launch_last_acc_neg, self.v_ver_neg)
                b.assign_var(self.v_loc_cand_pos, self.v_ver_pos)
                b.assign_var(self.v_loc_cand_neg, self.v_ver_neg)
                b.assign_imm(self.v_do_track, 1)
            with b.if_block(self.v_ver_pos, 0, CCU_COND_EQ, label=f"{pfx}_cgu_{tag}"):
                with b.if_block(self.v_is_explicit, 0, CCU_COND_EQ, label=f"{pfx}_cgua_{tag}"):
                    b.assign_var(self.v_loc_cand_pos, self.v_exp_pos)
                    b.assign_var(self.v_loc_cand_neg, self.v_exp_neg)
                    b.assign_imm(self.v_do_track, 1)

        with b.if_block(self.v_agreed_err, 0, CCU_COND_NE, label=f"{pfx}_prchk_{tag}"):
            b.assign_imm(self.v_sub_ok, 0)
            # Synchronized all-ranks sender-indexed epoch & status exchange across a distinct barrier.
            self._compute_rec_off(self.cur_err_off, sub_off_var, self.v_eptr)
            b.assign_imm(self.v_off, self.exch_base_off)
            b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
            b.add(self.v_dptr, self.v_eptr, dst_var=self.v_dptr)
            b.assign_var(self.rec_blk[0], self.v_local_err)
            b.assign_var(self.rec_blk[1], self.v_loc_cand_pos)
            b.assign_var(self.rec_blk[2], self.v_loc_cand_neg)
            b.assign_imm(self.rec_blk[3], 0)
            b.store_gm(self.v_dptr, self.rec_blk[0], 4)
            if self.n_peers > 0:
                b.set_addr(self.la_err, self.v_dptr)
                for w_start in range(0, self.n_peers, self.sig_wave_cap):
                    w_end = min(self.n_peers, w_start + self.sig_wave_cap)
                    ex_masks = [0] * self.sig_num_evs
                    for pi in range(w_start, w_end):
                        wi = pi - w_start
                        gi = wi // 16
                        bit = wi % 16
                        peer_rk = self.ordered_peers[pi] if pi < len(self.ordered_peers) else (pi + 1)
                        bank_on_peer = (self.my_rank - int(peer_rk)) % self.world_size
                        if bank_on_peer <= 0:
                            bank_on_peer = pi + 1
                        b.assign_imm(self.v_off, pi * 16)
                        b.add(self.err_meta_ptr, self.v_off, dst_var=self.v_tmp)
                        b.load_gm(self.v_tmp, self.err_meta_blk[0], 2)
                        b.assign_imm(self.v_off, self.exch_base_off + bank_on_peer * self.exch_bank_stride)
                        b.add(self.err_meta_blk[0], self.v_off, dst_var=self.v_tmp)
                        b.add(self.v_tmp, self.v_eptr, dst_var=self.v_tmp)
                        b.set_addr(self.ra_err, self.v_tmp, self.err_meta_blk[1])
                        ex_masks[gi] |= b.write_mem(self.chs0[pi], self.ra_err, self.la_err, self.v_rec_bytes,
                                                    self.evs_err[gi], bit)
                    for gi, mask in enumerate(ex_masks):
                        b.wait_event(self.evs_err[gi], mask)
                self._emit_substage_barrier(
                    CCU_NOTIFY_REDUCE_READY,
                    sub_off_var=sub_off_var,
                    fixed_sub_idx=fixed_sub_idx,
                    sub_idx_choices=sub_idx_choices,
                    lbl_pfx=f"{pfx}_bred_{tag}",
                )

            # Bounded CCU loop scanning all `world_size` sender rows (self bank 0 + peer banks 1..n_peers).
            b.assign_imm(self.v_off, self.exch_base_off)
            b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
            b.add(self.v_dptr, self.v_eptr, dst_var=self.v_dptr)
            b.assign_imm(self.v_eptr, self.world_size)
            b._ext.dowhile_begin(f"{pfx}_xsc_{tag}")
            b.load_gm(self.v_dptr, self.rec_blk[0], 4)
            with b.if_block(self.rec_blk[0], 0, CCU_COND_NE, label=f"{pfx}_xse_{tag}"):
                with b.if_block(self.v_agreed_err, 0, CCU_COND_EQ, label=f"{pfx}_xe0_{tag}"):
                    b.assign_var(self.v_agreed_err, self.rec_blk[0])
                with b.if_block(self.rec_blk[0], STATUS_INVALID_PEER, CCU_COND_EQ, label=f"{pfx}_xe4_{tag}"):
                    b.assign_imm(self.v_agreed_err, STATUS_INVALID_PEER)
                with b.if_block(self.rec_blk[0], STATUS_CHUNK_OVERFLOW, CCU_COND_EQ, label=f"{pfx}_xe3_{tag}"):
                    with b.if_block(self.v_agreed_err, STATUS_TIMEOUT, CCU_COND_EQ, label=f"{pfx}_xe32_{tag}"):
                        b.assign_imm(self.v_agreed_err, STATUS_CHUNK_OVERFLOW)
            with b.if_block(self.rec_blk[1], 0, CCU_COND_NE, label=f"{pfx}_xsp_{tag}"):
                b.add(self.v_loc_cand_pos, self.rec_blk[2], dst_var=self.v_tmp)
                with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_xsd_{tag}"):
                    b.assign_imm(self.v_neg_done, 0)
                    self.test_msb_u64(self.v_tmp, self.v_neg_done, f"{pfx}_xcm_{tag}", f"xs_{tag}", fast_small=False)
                    with b.if_block(self.v_neg_done, 1, CCU_COND_EQ, label=f"{pfx}_xsu_{tag}"):
                        b.assign_var(self.v_loc_cand_pos, self.rec_blk[1])
                        b.assign_var(self.v_loc_cand_neg, self.rec_blk[2])
            b.assign_imm(self.v_off, self.exch_bank_stride)
            b.add(self.v_dptr, self.v_off, dst_var=self.v_dptr)
            b.add(self.v_eptr, self.v_neg_one, dst_var=self.v_eptr)
            b._ext.dowhile_end(self.v_eptr, 0, CCU_COND_NE, f"{pfx}_xsc_{tag}")

            scrub_fn()

            # ready = -cancelled; stage_expired = max(old_stage_expired, cancelled)
            b.assign_var(self.v_wire_sent, self.v_loc_cand_neg)
            b.assign_var(self.v_ver_neg, self.v_loc_cand_neg)
            with b.if_block(self.v_old_exp_neg, 0, CCU_COND_NE, label=f"{pfx}_mxe_{tag}"):
                b.assign_imm(self.v_neg_done, 0)
                b.add(self.v_loc_cand_pos, self.v_old_exp_neg, dst_var=self.v_tmp)
                with b.if_block(self.v_tmp, 0, CCU_COND_EQ, label=f"{pfx}_mxq_{tag}"):
                    b.assign_imm(self.v_neg_done, 1)
                with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_mxn_{tag}"):
                    self.test_msb_u64(self.v_tmp, self.v_neg_done, f"{pfx}_mxc_{tag}", f"mx_{tag}", fast_small=False)
                with b.if_block(self.v_neg_done, 1, CCU_COND_EQ, label=f"{pfx}_mxk_{tag}"):
                    b.assign_var(self.v_ver_neg, self.v_old_exp_neg)

            b.assign_imm(self.v_off, stage_exp_off)
            b.add(ctrl_ptr, self.v_off, dst_var=self.v_dptr)
            b.store_gm(self.v_dptr, self.v_ver_neg, 1)
            b.assign_var(self.v_eptr, self.v_loc_cand_neg)
            with b.if_block(self.v_old_prev_neg, 0, CCU_COND_NE, label=f"{pfx}_mxp_{tag}"):
                b.assign_imm(self.v_neg_done, 0)
                b.add(self.v_loc_cand_pos, self.v_old_prev_neg, dst_var=self.v_tmp)
                with b.if_block(self.v_tmp, 0, CCU_COND_EQ, label=f"{pfx}_mpq_{tag}"):
                    b.assign_imm(self.v_neg_done, 1)
                with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_mpn_{tag}"):
                    self.test_msb_u64(self.v_tmp, self.v_neg_done, f"{pfx}_mpc_{tag}", f"mp_{tag}", fast_small=False)
                with b.if_block(self.v_neg_done, 1, CCU_COND_EQ, label=f"{pfx}_mpk_{tag}"):
                    b.assign_var(self.v_eptr, self.v_old_prev_neg)
            b.assign_imm(self.v_off, stage_prev_off)
            b.add(ctrl_ptr, self.v_off, dst_var=self.v_dptr)
            b.store_gm(self.v_dptr, self.v_eptr, 1)

            with b.if_block(self.v_is_explicit, 0, CCU_COND_EQ, label=f"{pfx}_fau_{tag}"):
                with b.if_block(self.v_cur_mode, _EPOCH_MODE_AUTO, CCU_COND_EQ, label=f"{pfx}_faum_{tag}"):
                    b.assign_imm(self.v_cur_mode, _EPOCH_MODE_GLOBAL)
                    b.assign_imm(self.v_off, _ERR_EPOCH_MODE_BYTE_OFF)
                    b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
                    b.store_gm(self.v_dptr, self.v_cur_mode, 1)

            b.assign_imm(self.v_do_track, 1)

        with b.if_block(self.v_do_track, 1, CCU_COND_EQ, label=f"{pfx}_trk_{tag}"):
            self._update_launch_trackers(self.v_loc_cand_pos, self.v_loc_cand_neg, tag)

    def emit_launch_cursor_writeback(self) -> None:
        """Advance an established global cursor once per logical launch."""
        b = self.b
        pfx = "chk" if self.is_chunked else "mb"
        with b.if_block(self.v_cur_mode, _EPOCH_MODE_PER_STAGE, CCU_COND_NE, label=f"{pfx}_gup"):
            b.assign_var(self.v_eptr, self.v_has_hist)
            with b.if_block(self.v_launch_non_below, 1, CCU_COND_EQ, label=f"{pfx}_gnb"):
                b.assign_imm(self.v_eptr, 1)
            with b.if_block(self.v_eptr, 0, CCU_COND_NE, label=f"{pfx}_gwr"):
                with b.if_block(self.v_launch_has_acc, 1, CCU_COND_EQ, label=f"{pfx}_gla"):
                    b.assign_imm(self.v_off, _ERR_LAST_ACC_BYTE_OFF)
                    b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
                    b.store_gm(self.v_dptr, self.v_launch_last_acc_neg, 1)
                b.assign_var(self.v_ver_neg, self.v_res_gen)
                with b.if_block(self.v_launch_max_pos, 0, CCU_COND_NE, label=f"{pfx}_gmx"):
                    b.add(self.v_launch_max_pos, self.v_res_gen, dst_var=self.v_tmp)
                    with b.if_block(self.v_tmp, 0, CCU_COND_NE, label=f"{pfx}_gmd"):
                        b.assign_imm(self.v_neg_done, 0)
                        self.test_msb_u64(self.v_tmp, self.v_neg_done, f"{pfx}_gmc", "gm", fast_small=True)
                        with b.if_block(self.v_neg_done, 0, CCU_COND_EQ, label=f"{pfx}_gmu"):
                            b.assign_var(self.v_ver_neg, self.v_launch_max_neg)
                b.assign_imm(self.v_off, _ERR_GEN_BYTE_OFF)
                b.add(self.my_err_base, self.v_off, dst_var=self.v_dptr)
                b.assign_imm(self.rec_blk[1], 1)
                with b.if_block(self.v_has_hist, 2, CCU_COND_EQ, label=f"{pfx}_gex"):
                    b.assign_imm(self.rec_blk[1], 2)
                self._dec_neg_epoch_sat(
                    self.v_ver_neg,
                    self.rec_blk[0],
                    f"{pfx}_gwd",
                    sat_flag_var=self.rec_blk[1],
                    sat_val=2,
                )
                b.assign_var(self.rec_blk[2], self.cur_err_off)
                b.store_gm(self.v_dptr, self.rec_blk[0], 3)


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
    tl.store(stage_ctrl_ptr + _WAKE_EPOCH_CONFIG, tl.full((), -1, tl.int64))
    tl.debug_barrier()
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
    """Low-level byte-offset CCU put primitive targeting remote rank ``pe`` (``pe != RANK``).

    Pass ``epoch=...`` to associate the descriptor with a specific producer generation at
    publication time so late uncommitted writes from an expired producer can never be
    adopted by a newer ``commit(ctrl, next_epoch)``. If ``epoch=None`` is used and a stage
    times out, synchronize the timed-out producer stream and call
    :meth:`CcuPipelinedMailbox.reset_stage_descriptors` before reusing that stage.
    """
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
    Pass ``epoch=...`` to tag the descriptor at publication time whenever asynchronous
    producers may outlive a stage timeout; with untagged ``epoch=None``, drain the timed-out
    producer stream and call :meth:`CcuPipelinedMailbox.reset_stage_descriptors` before reuse.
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
    Untagged pending slice descriptors (published with ``epoch=None``) are stamped with ``epoch``
    at commit time, whereas generation-tagged descriptors (``put(..., epoch=E)``) retain ``E`` so
    late tagged descriptors from an earlier timed-out launch never join a newer commit. When using
    untagged ``epoch=None`` puts, callers must drain any timed-out producer stream and clear pending
    writes via :meth:`CcuPipelinedMailbox.reset_stage_descriptors` before reusing a timed-out stage.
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
        self.launch_error: Exception | None = None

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
        if self.launch_error is not None:
            raise self.launch_error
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
        _force_split: bool = False,
        _split_tile_peers: int = _SPLIT_TILE_PEERS,
    ):
        import torch
        if not hasattr(torch, "npu"):
            import torch_npu  # noqa: F401

        import inspect
        import torch.distributed as dist

        self.ctx = ctx
        ex_mb_params = inspect.signature(ctx.exchange_tensor_handles).parameters
        has_mb_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_mb_params.values())
        can_collective_err = dist.is_initialized() and ("local_err" in ex_mb_params or has_mb_kw)
        max_i64 = (1 << 63) - 1
        max_i32 = (1 << 31) - 1

        def _check_mb_tensor(t: Any, lbl: str, *, writable: bool) -> None:
            if not hasattr(t, "data_ptr"):
                raise TypeError(f"{lbl} must be a tensor")
            uninit_cls = getattr(getattr(torch.nn, "parameter", None), "UninitializedTensorMixin", None)
            if uninit_cls is not None and isinstance(t, uninit_cls):
                raise ValueError(f"{lbl} cannot be an uninitialized lazy parameter or buffer; materialize first")
            layout = getattr(t, "layout", torch.strided)
            if layout is not None and layout is not torch.strided:
                raise TypeError(f"{lbl} requires a dense strided tensor, got layout={layout}")
            for flag_attr in ("is_sparse", "is_sparse_csr", "is_quantized", "is_nested", "is_mkldnn"):
                if bool(getattr(t, flag_attr, False)):
                    raise TypeError(f"{lbl} requires a dense strided tensor ({flag_attr}=True is unsupported)")
            if writable:
                is_inf_fn = getattr(t, "is_inference", None)
                if callable(is_inf_fn) and is_inf_fn() and not torch.is_inference_mode_enabled():
                    raise RuntimeError(f"{lbl} cannot write to an inference tensor outside InferenceMode")
            is_neg_fn = getattr(t, "is_neg", None)
            if callable(is_neg_fn) and is_neg_fn():
                raise RuntimeError(f"{lbl} has an unresolved negative view bit; materialize before mailbox setup")
            is_conj_fn = getattr(t, "is_conj", None)
            if callable(is_conj_fn) and is_conj_fn():
                raise RuntimeError(f"{lbl} has an unresolved conjugate view bit; materialize before mailbox setup")
            has_names_fn = getattr(t, "has_names", None)
            if callable(has_names_fn) and has_names_fn():
                raise RuntimeError(f"{lbl} does not support named tensors; drop names with rename(None) first")

        setup_err: str | None = None
        setup_err_cls: type[Exception] = RuntimeError
        self.num_chunks = 1
        self.stages_per_launch = 1
        self.publish_ready = True
        self.num_local_slots = 1
        self.num_stages = 1
        self.dst_tensor = dst_tensor
        self._launch_status_base_ptr = 0
        self.slot_src_handles: tuple[tuple[int, int], ...] = ()
        self.src_ptr, self.src_tok = 0, 0
        self.ctrl_base_ptr, self.ctrl_tok = 0, 0
        self.ready_base_ptr = 0
        self._peer_err_base_ptr, self._peer_err_tok = 0, 0
        self._kernel_handle: int | tuple[int, ...] = 0
        eff_sync_start = False
        eff_sync_done = False
        eff_req_channels = 1

        # Stage 1: Validate all arguments (including signed 64-bit bounds), allocate/initialize local
        # control/ready/error-ring/status buffers, and acquire local memory tokens BEFORE acquiring
        # secondary UBC channels (`HcclChannelAcquire`) so any rank-local config/allocation/token failure
        # or protocol/channel mismatch fails collectively on the first gather without deadlocking peers.
        try:
            if epoch_mode not in ("auto", "global", "per_stage"):
                raise ValueError(f"epoch_mode must be 'auto', 'global', or 'per_stage', got {epoch_mode!r}")
            self.epoch_mode = epoch_mode
            if type(num_chunks) is not int or not 1 <= num_chunks <= 8:
                raise ValueError("num_chunks must be an integer in [1, 8]")
            if chunk_bytes is not None and (num_chunks == 1 or type(chunk_bytes) is not int
                                            or not 1 <= chunk_bytes <= MAX_CCU_WRITE_BYTES):
                raise ValueError("chunk_bytes requires num_chunks > 1 and a size in [1, 256 MiB]")
            if max_put_bytes is not None:
                if type(max_put_bytes) is bool:
                    raise TypeError("max_put_bytes must be an integer")
                plan_chunk_bytes(int(max_put_bytes), num_chunks, chunk_bytes)
            if type(num_channels) is not int or num_channels not in (1, 2):
                raise ValueError(f"num_channels must be 1 or 2, got {num_channels}")

            is_multi_src = isinstance(src_tensor, Sequence) and not isinstance(src_tensor, torch.Tensor)
            if is_multi_src:
                src_list = tuple(src_tensor)
                if not src_list:
                    raise ValueError("src_tensor sequence must be non-empty")
                if num_local_slots is None:
                    num_local_slots = len(src_list)
                elif type(num_local_slots) is bool or int(num_local_slots) != len(src_list):
                    raise ValueError(
                        f"Per-slot src_tensor sequence length ({len(src_list)}) must equal num_local_slots ({num_local_slots})"
                    )
            else:
                src_list = (src_tensor, )  # type: ignore[assignment]
                if num_local_slots is None:
                    num_local_slots = 1 if num_chunks > 1 else 4

            if type(num_local_slots) is bool or not (1 <= int(num_local_slots) <= max_i32):
                raise ValueError(f"num_local_slots must be in [1, {max_i32}], got {num_local_slots}")
            if num_chunks > 1 and int(num_local_slots) != 1:
                raise ValueError("chunked mode uses one logical put per peer, set num_local_slots=1")
            if type(stages_per_launch) is not int or not 1 <= stages_per_launch <= 8:
                raise ValueError("stages_per_launch must be an integer in [1, 8]")
            if num_chunks > 1 and stages_per_launch != 1:
                raise ValueError("stages_per_launch > 1 is only supported when num_chunks == 1")
            if type(spin_timeout_iters) is bool or not (1 <= int(spin_timeout_iters) <= max_i64):
                raise ValueError(f"spin_timeout_iters must be in [1, {max_i64}], got {spin_timeout_iters}")
            if type(initial_epoch) is bool or not (1 <= int(initial_epoch) <= max_i64):
                raise ValueError(f"initial_epoch must be in [1, {max_i64}], got {initial_epoch}")
            if type(num_stages) is bool or not (1 <= int(num_stages) <= max_i32):
                raise ValueError(f"num_stages must be in [1, {max_i32}], got {num_stages}")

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
            if self.num_stages % self.stages_per_launch != 0:
                raise ValueError("num_stages must be divisible by stages_per_launch")

            for s_idx, s_t in enumerate(src_list):
                _check_mb_tensor(s_t, f"CcuPipelinedMailbox src_tensor[{s_idx}]", writable=False)
            _check_mb_tensor(dst_tensor, "CcuPipelinedMailbox dst_tensor", writable=True)

            self.src_tensors: tuple[torch.Tensor, ...] = src_list
            self._multi_src = len(self.src_tensors) > 1
            self.src_tensor = self.src_tensors[0]
            self.dst_tensor = dst_tensor

            self.n_peers = ctx.n_peers
            self.num_slices = self.num_local_slots * self.n_peers
            self._use_gm_peers = self.n_peers > ctx._max_inline_peers
            self.ready_base_word = compute_ready_base_word(self.num_slices)
            if self.ready_base_word > 0xFFFFFFFF or self.num_slices > max_i64:
                raise ValueError(f"Mailbox slice metadata exceeds packed 32/64-bit bounds ({self.num_slices} slices)")
            if num_chunks > 1:
                self.ctrl_stage_words = compute_chunked_stage_words(self.n_peers)
            else:
                self.ctrl_stage_words = self.ready_base_word + max(8, self.num_local_slots + 1) * _READY_STRIDE_WORDS

            with torch.inference_mode(False), torch.no_grad():
                self.ctrl_tensor = torch.zeros((self.num_stages, self.ctrl_stage_words), dtype=torch.int64,
                                               device=ctx.device)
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
                # Per-launch peer error ring (rows 0..63), metadata rows (rows 64..66), fixed-offset
                # sender-indexed cancellation exchange banks (rows 67+), and CCU-owned outgoing ready/error
                # signal + shadow descriptor scratch rows so mixed-slot/GM/multi-source peers agree on
                # exchange bank offsets and delayed producers modifying `ctrl_tensor` never corrupt signals.
                self._err_ring_slots = _ERR_RING_SLOTS
                pad_slots = max(4, self.num_local_slots)
                pad_slices = pad_slots * self.n_peers
                err_sig_rows = 2 * pad_slots
                shadow_desc_rows = (pad_slices * _DESC_STRIDE_WORDS + _READY_STRIDE_WORDS - 1) // _READY_STRIDE_WORDS
                src_slot_rows = (2 * pad_slots + _READY_STRIDE_WORDS - 1) // _READY_STRIDE_WORDS
                exch_bank_stride = (_ERR_RING_SLOTS * _READY_STRIDE_WORDS *
                                    8 if self.stages_per_launch == 1 else _ERR_RING_SLOTS * 8 * 32)
                exch_rows = ((ctx.world_size * exch_bank_stride + _READY_STRIDE_WORDS * 8 - 1) //
                             (_READY_STRIDE_WORDS * 8))
                self._peer_err_ring = torch.zeros(
                    (self._err_ring_slots + 3 + exch_rows + err_sig_rows + shadow_desc_rows + src_slot_rows,
                     _READY_STRIDE_WORDS),
                    dtype=torch.int64,
                    device=ctx.device,
                )
                self._peer_err_ring[self._err_ring_slots, 0] = -int(initial_epoch)
                self._peer_err_ring[self._err_ring_slots,
                                    3] = (_EPOCH_MODE_PER_STAGE if epoch_mode == "per_stage" else
                                          (_EPOCH_MODE_GLOBAL if epoch_mode == "global" else _EPOCH_MODE_AUTO))
                self._peer_err_ring[self._err_ring_slots, 5] = -int(initial_epoch)
                self._peer_err_ring[self._err_ring_slots + 2, 0] = self.spin_timeout_iters
                self._peer_err_ring[self._err_ring_slots + 2, 1] = self.num_local_slots
                self._peer_err_ring[self._err_ring_slots + 2, 2] = self.num_slices
                self._peer_err_ring[self._err_ring_slots + 2, 3] = self.num_local_slots * _READY_STRIDE_WORDS * 8
                self._launch_status_pool = torch.zeros((_LAUNCH_STATUS_POOL_CAP, self.stages_per_launch),
                                                       dtype=torch.int64, device=ctx.device)
            self._free_status_slots: list[int] = list(range(_LAUNCH_STATUS_POOL_CAP - 1, -1, -1))
            self._launch_seq = 0
            self._stage_status_owners: dict[int, _LaunchStatusRecord] = {}
            torch.npu.synchronize()

            eff_sync_start = bool(self.sync_on_start or ctx.n_peers > 0)
            eff_sync_done = (bool(self.sync_on_complete)
                             if num_chunks > 1 else bool(self.sync_on_complete or ctx.n_peers > 0))
            eff_req_channels = (min(self.num_channels, num_chunks) if num_chunks > 1 else min(
                self.num_channels, self.num_local_slots))

            self._launch_status_base_ptr, _ = ctx.tensor_ptr_and_token(self._launch_status_pool)
            self.slot_src_handles = tuple(ctx.tensor_ptr_and_token(t) for t in self.src_tensors)
            self.src_ptr, self.src_tok = self.slot_src_handles[0]
            self.ctrl_base_ptr, self.ctrl_tok = ctx.tensor_ptr_and_token(self.ctrl_tensor)
            self.ready_base_ptr, _ = ctx.tensor_ptr_and_token(self.ready_tensor)
            self._peer_err_base_ptr, self._peer_err_tok = ctx.tensor_ptr_and_token(self._peer_err_ring)
            ctx.tensor_ptr_and_token(self.dst_tensor)
            from .collectives import _clear_staged_dma_storages, _record_dma_tensors_on_ccu_stream

            _record_dma_tensors_on_ccu_stream(
                ctx,
                self.dst_tensor,
                *self.src_tensors,
                self.ctrl_tensor,
                self.ready_tensor,
                self._peer_err_ring,
                self._launch_status_pool,
                retain_storage=False,
            )
            _clear_staged_dma_storages(ctx)
        except Exception as exc:
            setup_err = str(exc) or type(exc).__name__
            setup_err_cls = (TypeError if isinstance(exc, TypeError) else
                             (ValueError if isinstance(exc, (ValueError, OverflowError)) else RuntimeError))
            if not can_collective_err:
                if isinstance(exc, OverflowError):
                    raise ValueError(setup_err) from exc
                raise

        mb_meta = (
            "ccu_mailbox",
            int(self.num_chunks),
            int(self.stages_per_launch),
            bool(self.publish_ready),
            int(self.num_local_slots) if (self.publish_ready and self.num_chunks == 1) else 0,
            int(self.num_stages) if (self.publish_ready and self.num_chunks == 1) else 0,
            eff_sync_start,
            eff_sync_done,
            int(eff_req_channels),
        )
        if "local_err" in ex_mb_params or has_mb_kw:
            dst_kw: dict[str, object] = {"local_err": setup_err}
            if "err_cls" in ex_mb_params or has_mb_kw:
                dst_kw["err_cls"] = setup_err_cls
            if "meta" in ex_mb_params or has_mb_kw:
                dst_kw["meta"] = mb_meta
            self.peer_dst_handles = ctx.exchange_tensor_handles(
                self.dst_tensor if setup_err is None else None,
                cache=False,
                **dst_kw,
            )
        else:
            if setup_err is not None:
                raise setup_err_cls(setup_err)
            self.peer_dst_handles = ctx.exchange_tensor_handles(self.dst_tensor, cache=False)
        self.peer_ready_handles = (ctx.exchange_tensor_handles(self.ready_tensor, cache=False)
                                   if self.num_chunks == 1 else [])

        # Stage 2: All ranks have validated tokens and agreed on `eff_req_channels`, so secondary UBC
        # channel acquisition (`HcclChannelAcquire`) executes symmetrically across all peers; any channel
        # or CCU program registration failure is propagated collectively on the final error-ring exchange.
        # Roll back newly cached channel lanes + kernel LRU entries if Stage 2/3 fails on any rank so
        # subsequent constructor retries re-enter channel acquisition symmetrically across all peers.
        raw_lanes_ref = getattr(ctx, "_channel_lanes", None)
        prev_lane_count = len(raw_lanes_ref) if isinstance(raw_lanes_ref, list) else None

        def _rollback_uncommitted_channels() -> None:
            lanes_now = getattr(ctx, "_channel_lanes", None)
            if prev_lane_count is not None and isinstance(lanes_now, list) and len(lanes_now) > prev_lane_count:
                del lanes_now[prev_lane_count:]
                self._register_sidecar_kernel.cache_clear()
                self._register_chunked_kernel.cache_clear()

        reg_err: str | None = None
        reg_err_cls: type[Exception] = RuntimeError
        try:
            if eff_req_channels > 1 and callable(getattr(ctx, "get_channel_lanes", None)):
                ctx.get_channel_lanes(eff_req_channels)
            if self.num_chunks > 1:
                self._kernel_handle = self._register_chunked_kernel(
                    ctx,
                    self.num_chunks,
                    eff_sync_start,
                    self.sync_on_complete,
                    eff_req_channels,
                    0,
                    track_peer_status=True,
                    use_gm_peers=self._use_gm_peers,
                    force_split=_force_split,
                    split_tile_peers=_split_tile_peers,
                )
            else:
                use_rt_slots = (not self._multi_src and eff_req_channels == 1 and self.stages_per_launch == 1
                                and self.publish_ready and not _force_split and self.ready_base_word == 72
                                and self.ctrl_stage_words == 136 and not self._use_gm_peers and self.n_peers <= 8)
                self._kernel_handle = self._register_sidecar_kernel(
                    ctx,
                    0 if use_rt_slots else self.num_local_slots,
                    self.ready_base_word,
                    self.ctrl_stage_words,
                    eff_sync_start,
                    eff_sync_done,
                    eff_req_channels,
                    self.publish_ready,
                    self.stages_per_launch,
                    self._use_gm_peers,
                    self._multi_src,
                    0,
                    track_peer_status=True,
                    force_split=_force_split,
                    split_tile_peers=_split_tile_peers,
                )
        except Exception as exc:
            reg_err = str(exc) or type(exc).__name__
            reg_err_cls = (TypeError if isinstance(exc, TypeError) else
                           (ValueError if isinstance(exc, ValueError) else RuntimeError))

        try:
            if "local_err" in ex_mb_params or has_mb_kw:
                err_ring_kw: dict[str, object] = {"local_err": reg_err}
                if "err_cls" in ex_mb_params or has_mb_kw:
                    err_ring_kw["err_cls"] = reg_err_cls
                self.peer_err_handles = ctx.exchange_tensor_handles(
                    self._peer_err_ring if reg_err is None else None,
                    cache=False,
                    **err_ring_kw,
                )
            else:
                if reg_err is not None:
                    raise reg_err_cls(reg_err)
                self.peer_err_handles = ctx.exchange_tensor_handles(self._peer_err_ring, cache=False)
        except Exception:
            _rollback_uncommitted_channels()
            raise

        meta_err: str | None = None
        meta_err_cls: type[Exception] = RuntimeError
        try:
            with torch.inference_mode(False), torch.no_grad():
                err_rows: list[list[int]] = []
                for peer in ctx.ordered_peers:
                    ep, et = self.peer_err_handles[peer]
                    err_rows.append([_u64_to_i64(ep), _u64_to_i64(et)])
                self._err_meta_tensor = torch.tensor(err_rows or [[0, 0]], dtype=torch.int64,
                                                     device=ctx.device).contiguous()

                self._use_gm_srcs = _use_gm_src_table(
                    self.num_local_slots,
                    self.n_peers,
                    self._use_gm_peers,
                    self._multi_src,
                )
                self._src_meta_tensor: torch.Tensor | None = None
                self._src_meta_ptr: int = 0
                if self._use_gm_srcs:
                    src_rows = [[_u64_to_i64(sp), _u64_to_i64(st)] for sp, st in self.slot_src_handles]
                    self._src_meta_tensor = torch.tensor(src_rows, dtype=torch.int64, device=ctx.device).contiguous()
                    self._src_meta_ptr = int(self._src_meta_tensor.data_ptr())

                self._peer_meta_tensor: torch.Tensor | None = None
                self._peer_meta_ptr: int = 0
                if self._use_gm_peers:
                    rows: list[list[int]] = []
                    for peer in ctx.ordered_peers:
                        dp, dt = self.peer_dst_handles[peer]
                        rp, rt = self.peer_ready_handles[peer] if self.num_chunks == 1 else (0, 0)
                        rows.append([_u64_to_i64(dp), _u64_to_i64(dt), _u64_to_i64(rp), _u64_to_i64(rt)])
                    self._peer_meta_tensor = torch.tensor(rows, dtype=torch.int64, device=ctx.device).contiguous()
                    self._peer_meta_ptr = int(self._peer_meta_tensor.data_ptr())
            torch.npu.synchronize()
            from .collectives import _clear_staged_dma_storages, _record_dma_tensors_on_ccu_stream

            _record_dma_tensors_on_ccu_stream(
                ctx,
                self._err_meta_tensor,
                self._src_meta_tensor,
                self._peer_meta_tensor,
                retain_storage=False,
            )
            _clear_staged_dma_storages(ctx)
            self._err_meta_ptr = int(self._err_meta_tensor.data_ptr())
            self._stage_args = [self._launch_args(s) for s in range(self.num_stages)]
        except Exception as exc:
            meta_err = str(exc) or type(exc).__name__
            meta_err_cls = (TypeError if isinstance(exc, TypeError) else
                            (ValueError if isinstance(exc, ValueError) else RuntimeError))

        try:
            if can_collective_err and callable(getattr(dist, "all_gather_object", None)):
                post_meta_status: list[object] = [None] * ctx.world_size
                my_post_meta = None if meta_err is None else ("__ccu_err__", meta_err_cls.__name__, meta_err)
                dist.all_gather_object(post_meta_status, my_post_meta, group=getattr(ctx, "parent_group", None))
                if meta_err is not None:
                    raise meta_err_cls(meta_err)
                for peer_r, item in enumerate(post_meta_status):
                    if isinstance(item, tuple) and len(item) == 3 and item[0] == "__ccu_err__":
                        _, cls_nm, msg = item
                        peer_cls = (TypeError if cls_nm == "TypeError" else
                                    (ValueError if cls_nm == "ValueError" else RuntimeError))
                        raise peer_cls(f"Peer rank {peer_r} failed mailbox metadata setup: {msg}")
            elif meta_err is not None:
                raise meta_err_cls(meta_err)
        except Exception:
            _rollback_uncommitted_channels()
            raise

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

    def reset_stage_descriptors(self, base_stage: int) -> None:
        """Clear transient wakeup, producer-status, and pending slice descriptors on ``base_stage`` while preserving config and epoch history."""
        import contextlib
        import torch

        s0 = int(base_stage) % self.num_stages
        if s0 + self.stages_per_launch > self.num_stages:
            raise ValueError(
                f"reset_stage_descriptors(stage={base_stage} -> {s0}) exceeds num_stages={self.num_stages}")
        s1 = s0 + self.stages_per_launch
        csw = int(getattr(self, "ctrl_stage_words", 136))
        npu_mod = getattr(torch, "npu", None)
        stream_fn = getattr(npu_mod, "stream", None)
        stream_cls = getattr(npu_mod, "Stream", None)
        ccu_s = getattr(self.ctx, "ccu_stream", None)
        use_s = callable(stream_fn) and ccu_s is not None and (stream_cls is None or isinstance(ccu_s, stream_cls))
        with stream_fn(ccu_s) if use_s else contextlib.nullcontext():
            self.ctrl_tensor[s0:s1, 0:4] = 0
            self.ctrl_tensor[s0:s1, _STATUS_WORD] = 0
            self.ctrl_tensor[s0:s1, 8:max(8, csw - 4)] = 0
            flush_fn = getattr(self.ctx, "_flush_host_task_queue", None)
            if flush_fn is not None:
                flush_fn(self.ctx.device_index)

    def check_stage_status(self, base_stage: int, reset: bool = True) -> None:
        """Inspect status for ``[base_stage .. base_stage + stages_per_launch)`` after completion."""
        s0 = int(base_stage) % self.num_stages
        owners = getattr(self, "_stage_status_owners", None)
        if isinstance(owners, dict) and s0 in owners:
            owners[s0].check_and_raise(self, reset_ctrl=reset)
            return
        if getattr(self, "_launch_status_pool", None) is not None:
            raise RuntimeError(f"CCU mailbox stage {s0} has no committed launch to check")
        tmo = getattr(self, "spin_timeout_iters", 50_000_000)
        rec = _LaunchStatusRecord(s0, self.stages_per_launch, tmo)
        rec.check_and_raise(self, reset_ctrl=reset)

    def _decref_status_record(self, rec: _LaunchStatusRecord) -> None:
        rec.refs -= 1
        if rec.refs <= 0 and rec.pool_slot is not None:
            slot, rec.pool_slot = rec.pool_slot, None
            self._free_status_slots.append(slot)

    def _commit_launch_status_record(self, base_stage: int, rec: _LaunchStatusRecord) -> None:
        pool = getattr(self, "_launch_status_pool", None)
        owners = getattr(self, "_stage_status_owners", None)
        if owners is None:
            owners = {}
            self._stage_status_owners = owners
        prev = owners.get(base_stage)
        if pool is None:
            if prev is not None and prev.codes is None:
                prev.freeze_from_ctrl(self, reset=True)
        elif prev is not None:
            self._decref_status_record(prev)
        owners[base_stage] = rec

    def _abort_uncommitted_status_record(self, rec: _LaunchStatusRecord) -> None:
        rec.refs = 0
        if rec.pool_slot is not None:
            slot, rec.pool_slot = rec.pool_slot, None
            self._free_status_slots.append(slot)

    def _acquire_launch_status_record(
        self,
        base_stage: int,
        *,
        add_work_ref: bool,
        commit_owner: bool = True,
    ) -> tuple[_LaunchStatusRecord, int]:
        pool = getattr(self, "_launch_status_pool", None)
        tmo = getattr(self, "spin_timeout_iters", 50_000_000)
        if pool is None:
            rec = _LaunchStatusRecord(base_stage, self.stages_per_launch, tmo)
            if add_work_ref:
                rec.refs += 1
            if commit_owner:
                self._commit_launch_status_record(base_stage, rec)
            return rec, 0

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
        elif isinstance(pool, list) and getattr(self.ctx, "device", None) is None:
            ov_idx = len(pool)
            pool.append(0)
            ptr = self._launch_status_base_ptr + ov_idx * self.stages_per_launch * 8
            rec = _LaunchStatusRecord(
                base_stage,
                self.stages_per_launch,
                tmo,
                status_tensor=None,
                pool_slot=None,
            )
        else:
            import contextlib
            import torch
            from .collectives import _record_dma_tensors_on_ccu_stream

            npu_mod = getattr(torch, "npu", None)
            stream_fn = getattr(npu_mod, "stream", None)
            stream_cls = getattr(npu_mod, "Stream", None)
            use_stream = callable(stream_fn) and (stream_cls is None or isinstance(self.ctx.ccu_stream, stream_cls))
            with torch.inference_mode(False):
                with stream_fn(self.ctx.ccu_stream) if use_stream else contextlib.nullcontext():
                    extra = torch.empty((self.stages_per_launch, ), dtype=torch.int64, device=self.ctx.device)
            _record_dma_tensors_on_ccu_stream(self.ctx, extra, retain_storage=False)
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
        if commit_owner:
            self._commit_launch_status_record(base_stage, rec)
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
        use_gm_srcs = getattr(self, "_use_gm_srcs", False)
        if self._use_gm_peers:
            if not self._multi_src:
                return (stage_ctrl_ptr, self.src_ptr, self.src_tok, self.ctrl_tok, self._peer_meta_ptr,
                        stage_ready_byte_off)
            if use_gm_srcs:
                return (stage_ctrl_ptr, self.ctrl_tok, self._peer_meta_ptr, stage_ready_byte_off, self._src_meta_ptr)
            args = [stage_ctrl_ptr, self.ctrl_tok, self._peer_meta_ptr, stage_ready_byte_off]
            for sp, st in self.slot_src_handles:
                args.extend((sp, st))
            return tuple(args)
        if not self._multi_src:
            args = [stage_ctrl_ptr, self.src_ptr, self.src_tok, self.ctrl_tok]
        elif use_gm_srcs:
            args = [stage_ctrl_ptr, self.ctrl_tok, self._src_meta_ptr]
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
        poisoned = getattr(self, "_incomplete_split_stages", None)
        if isinstance(poisoned, set) and any((s + off) in poisoned for off in range(self.stages_per_launch)):
            raise RuntimeError(f"CCU mailbox stage {s} cannot be reused after an incomplete split launch")
        ep_i: int | None = None
        if expected_epoch is not None:
            max_i64 = (1 << 63) - 1
            if type(expected_epoch) is bool:
                raise ValueError(f"expected_epoch must be in [1, {max_i64}], got {expected_epoch!r}")
            ep_i = int(expected_epoch)
            if not (1 <= ep_i <= max_i64):
                raise ValueError(f"expected_epoch must be in [1, {max_i64}], got {ep_i}")

        rec, status_out_ptr = self._acquire_launch_status_record(
            s,
            add_work_ref=bool(record_event),
            commit_owner=False,
        )
        ctrl_t = getattr(self, "ctrl_tensor", None)
        csw = getattr(self, "ctrl_stage_words", None)
        ring = getattr(self, "_peer_err_ring", None)
        wrote_ctrl_epoch = False
        prev_ctrl_epoch: Any = 0
        wrote_ring_epoch = False
        prev_ring_epoch: Any = 0

        def _snapshot_and_write_ctrl_stage_gen(neg_ep: int) -> None:
            nonlocal prev_ctrl_epoch, wrote_ctrl_epoch
            import contextlib
            import torch

            npu_mod = getattr(torch, "npu", None)
            stream_fn = getattr(npu_mod, "stream", None)
            stream_cls = getattr(npu_mod, "Stream", None)
            ccu_s = getattr(self.ctx, "ccu_stream", None)
            use_s = callable(stream_fn) and ccu_s is not None and (stream_cls is None or isinstance(ccu_s, stream_cls))
            with stream_fn(ccu_s) if use_s else contextlib.nullcontext():
                if hasattr(ctrl_t, "__getitem__"):
                    try:
                        cur_slice = ctrl_t[s:s + self.stages_per_launch, csw - 1]  # type: ignore[index]
                        prev_ctrl_epoch = cur_slice.clone() if hasattr(cur_slice, "clone") else cur_slice
                    except Exception:
                        prev_ctrl_epoch = 0
                wrote_ctrl_epoch = True
                ctrl_t[s:s + self.stages_per_launch, csw - 1] = neg_ep  # type: ignore[index]
                flush_fn = getattr(self.ctx, "_flush_host_task_queue", None)
                if flush_fn is not None:
                    flush_fn(self.ctx.device_index)

        def _restore_ctrl_stage_gen(val: Any) -> None:
            import contextlib
            import torch

            npu_mod = getattr(torch, "npu", None)
            stream_fn = getattr(npu_mod, "stream", None)
            stream_cls = getattr(npu_mod, "Stream", None)
            ccu_s = getattr(self.ctx, "ccu_stream", None)
            use_s = callable(stream_fn) and ccu_s is not None and (stream_cls is None or isinstance(ccu_s, stream_cls))
            try:
                with stream_fn(ccu_s) if use_s else contextlib.nullcontext():
                    ctrl_t[s:s + self.stages_per_launch, csw - 1] = val  # type: ignore[index]
                    flush_fn = getattr(self.ctx, "_flush_host_task_queue", None)
                    if flush_fn is not None:
                        flush_fn(self.ctx.device_index)
            except Exception:
                try:
                    ctrl_t[s:s + self.stages_per_launch, csw - 1] = 0  # type: ignore[index]
                except Exception:
                    pass

        has_err_meta = hasattr(self, "_err_meta_ptr")
        seq = self._launch_seq if has_err_meta else 0
        if has_err_meta:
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

        dst_t = getattr(self, "dst_tensor", None)
        has_peers = bool(getattr(self.ctx, "ordered_peers", None)) or int(getattr(self.ctx, "n_peers", 0)) > 0
        need_ver_bump = bool(has_peers and dst_t is not None and callable(getattr(dst_t, "numel", None))
                             and int(dst_t.numel()) > 0)
        ov_mb: list[tuple[torch.Tensor, int]] = []
        if need_ver_bump:
            from .collectives import _record_overlapping_versions

            ov_mb = _record_overlapping_versions(dst_t, *getattr(self, "src_tensors", ()))

        handles = self._kernel_handle if isinstance(self._kernel_handle, tuple) else (self._kernel_handle, )
        launch_dispatched = False
        state_committed = False
        cb_installed = False

        def _commit_dispatched_launch() -> None:
            nonlocal state_committed
            if state_committed:
                return
            state_committed = True
            if has_err_meta:
                self._launch_seq = seq + 1
            self._commit_launch_status_record(s, rec)
            if need_ver_bump and dst_t is not None:
                from .collectives import _finish_mutation_versions

                _finish_mutation_versions(dst_t, ov_mb, dst_already_bumped=False)

        def _mark_incomplete_split_launch(done_count: int, total_count: int, cause: BaseException) -> None:
            p_set = getattr(self, "_incomplete_split_stages", None)
            if not isinstance(p_set, set):
                p_set = set()
                self._incomplete_split_stages = p_set
            for off in range(self.stages_per_launch):
                p_set.add(s + off)
            rec.launch_error = RuntimeError(f"Incomplete split CCU mailbox launch on stage {s} "
                                            f"({done_count}/{total_count} subprograms submitted): {cause}")

        def _wrap_work_release(work_obj: Any) -> Any:
            nonlocal cb_installed
            orig_rel = work_obj._release_cb

            def _rel(wait_streams: tuple[Any, ...] = (), retained: tuple[Any, ...] = ()) -> None:
                if orig_rel is not None:
                    try:
                        orig_rel(wait_streams, retained)
                    except TypeError:
                        try:
                            orig_rel(wait_streams)
                        except TypeError:
                            orig_rel()
                self._decref_status_record(rec)

            work_obj._release_cb = _rel
            retain_fn = getattr(work_obj, "_retain_dma_refs", None)
            if callable(retain_fn):
                refs_mb: list[Any] = []
                for t_mb in (dst_t, *getattr(self, "src_tensors", ())):
                    untyped_fn = getattr(t_mb, "untyped_storage", None)
                    if callable(untyped_fn):
                        try:
                            refs_mb.append(untyped_fn())
                        except Exception:
                            pass
                if refs_mb:
                    retain_fn(refs_mb)
            cb_installed = True
            return work_obj

        pre_ev: Any = None
        pre_ev_ptr = 0
        pre_work: Any = None
        is_split = len(handles) > 1
        try:
            if ep_i is not None:
                if ctrl_t is not None and isinstance(csw, int) and hasattr(ctrl_t, "__setitem__"):
                    # Scope explicit `expected_epoch` strictly to the launched stage(s) without mutating
                    # the mailbox-wide `initial_epoch` seed or erasing prior per-stage expiration state.
                    _snapshot_and_write_ctrl_stage_gen(-ep_i)
                elif ring is not None and hasattr(ring, "__setitem__"):
                    if hasattr(ring, "__getitem__"):
                        try:
                            cur_ring_v = ring[self._err_ring_slots, 0]
                            prev_ring_epoch = cur_ring_v.clone() if hasattr(cur_ring_v, "clone") else cur_ring_v
                        except Exception:
                            prev_ring_epoch = 0
                    wrote_ring_epoch = True
                    ring[self._err_ring_slots, 0] = -ep_i

            if is_split:
                # Reserve all host completion resources and perform host queue draining BEFORE submitting
                # subprogram 0 so host queue / event query / work wrapper failures never submit a partial
                # split kernel sequence lacking its final barrier and status writeback subprogram.
                flush_fn_sp = getattr(self.ctx, "_flush_host_task_queue", None)
                if flush_host_queue and flush_fn_sp is not None:
                    import torch

                    flush_fn_sp(self.ctx.device_index)
                    npu_mod_sp = getattr(torch, "npu", None)
                    stream_ctx_sp = getattr(npu_mod_sp, "stream", None)
                    if callable(stream_ctx_sp) and getattr(self.ctx, "ccu_stream", None) is not None:
                        with stream_ctx_sp(self.ctx.ccu_stream):
                            flush_fn_sp(self.ctx.device_index)
                if record_event:
                    next_ev_cnt = (int(getattr(self.ctx, "_events_since_flush", 0)) + 1) & 63
                    if next_ev_cnt == 0 and flush_fn_sp is not None:
                        flush_fn_sp(self.ctx.device_index)
                    self.ctx._events_since_flush = next_ev_cnt
                    pre_ev, pre_ev_ptr = self.ctx._acquire_event_pair()
                    try:
                        pre_work = self.ctx._make_work(pre_ev, pre_ev_ptr, status_check_cb=_check_status)
                    except Exception:
                        free_ev_sp = getattr(self.ctx, "_free_events", None)
                        if isinstance(free_ev_sp, list):
                            free_ev_sp.append((pre_ev, pre_ev_ptr))
                        pre_ev = None
                        raise

                submitted_cnt = 0
                for sub_h in handles[:-1]:
                    try:
                        self.ctx.launch(sub_h, stage_args, flush_host_queue=False)
                    except Exception as exc:
                        if submitted_cnt > 0:
                            _mark_incomplete_split_launch(submitted_cnt, len(handles), exc)
                            setattr(exc, "_ccu_launched", True)
                        if pre_ev is not None:
                            free_ev_sp = getattr(self.ctx, "_free_events", None)
                            if isinstance(free_ev_sp, list):
                                free_ev_sp.append((pre_ev, pre_ev_ptr))
                            pre_ev = None
                        raise
                    submitted_cnt += 1
                    launch_dispatched = True
                    _commit_dispatched_launch()

                last_h = handles[-1]
                if not record_event:
                    try:
                        self.ctx.launch(last_h, stage_args, flush_host_queue=False)
                    except Exception as exc:
                        if not bool(getattr(exc, "_ccu_launched", False)):
                            _mark_incomplete_split_launch(submitted_cnt, len(handles), exc)
                        setattr(exc, "_ccu_launched", True)
                        raise
                    return None

                has_rec_sp = bool(
                    getattr(self.ctx.ext, "has_record_event",
                            lambda: bool(getattr(self.ctx, "_has_c_record_event", False)))())
                if pre_ev_ptr and has_rec_sp:
                    try:
                        recorded_sp = bool(
                            self.ctx.ext.launch(
                                self.ctx.thread_handle,
                                int(last_h),
                                stage_args,
                                pre_ev_ptr,
                                self.ctx._ccu_stream_ptr,
                            ))
                    except Exception as exc:
                        did_c_launch = bool(getattr(exc, "_ccu_launched", False)) or "aclrtRecordEvent" in str(exc)
                        if not did_c_launch:
                            _mark_incomplete_split_launch(submitted_cnt, len(handles), exc)
                            free_ev_sp = getattr(self.ctx, "_free_events", None)
                            if isinstance(free_ev_sp, list):
                                free_ev_sp.append((pre_ev, pre_ev_ptr))
                            pre_ev = None
                        setattr(exc, "_ccu_launched", True)
                        raise
                    if not recorded_sp:
                        try:
                            if flush_fn_sp is not None:
                                flush_fn_sp(self.ctx.device_index)
                            pre_ev.record(self.ctx.ccu_stream)
                        except Exception as exc:
                            setattr(exc, "_ccu_launched", True)
                            raise
                else:
                    try:
                        self.ctx.launch(last_h, stage_args, flush_host_queue=True)
                    except Exception as exc:
                        if not bool(getattr(exc, "_ccu_launched", False)):
                            _mark_incomplete_split_launch(submitted_cnt, len(handles), exc)
                            free_ev_sp = getattr(self.ctx, "_free_events", None)
                            if isinstance(free_ev_sp, list):
                                free_ev_sp.append((pre_ev, pre_ev_ptr))
                            pre_ev = None
                        setattr(exc, "_ccu_launched", True)
                        raise
                    try:
                        pre_ev.record(self.ctx.ccu_stream)
                    except Exception as exc:
                        setattr(exc, "_ccu_launched", True)
                        raise
                return _wrap_work_release(pre_work)

            last_h = handles[-1]
            last_flush = flush_host_queue

            if record_event and not last_flush:
                try:
                    work = self.ctx.launch_and_record(last_h, stage_args, status_check_cb=_check_status)
                except Exception as exc:
                    if bool(getattr(exc, "_ccu_launched", False)):
                        launch_dispatched = True
                        _commit_dispatched_launch()
                    raise
                launch_dispatched = True
                _commit_dispatched_launch()
                return _wrap_work_release(work)

            self.ctx.launch(last_h, stage_args, flush_host_queue=last_flush)
            launch_dispatched = True
            _commit_dispatched_launch()
            if not record_event:
                return None
            ev, ptr = self.ctx._acquire_event_pair()
            ev.record(self.ctx.ccu_stream)
            work = self.ctx._make_work(ev, ptr, status_check_cb=_check_status)
            return _wrap_work_release(work)
        finally:
            if not launch_dispatched:
                if wrote_ctrl_epoch:
                    _restore_ctrl_stage_gen(prev_ctrl_epoch)
                elif wrote_ring_epoch and ring is not None:
                    try:
                        ring[self._err_ring_slots, 0] = prev_ring_epoch
                    except Exception:
                        pass
                self._abort_uncommitted_status_record(rec)
            elif record_event and not cb_installed:
                self._decref_status_record(rec)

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
        force_split: bool = False,
        split_tile_peers: int = _SPLIT_TILE_PEERS,
    ) -> int | tuple[int, ...]:
        n_peers = ctx.n_peers
        rt_slots = num_slots == 0
        pad_slots = 4 if rt_slots else num_slots
        pad_slices = pad_slots * n_peers
        num_slices = num_slots * n_peers
        lanes = ctx.get_channel_lanes(num_channels)
        chs0 = lanes[0]
        use_gm_srcs = _use_gm_src_table(pad_slots, n_peers, use_gm_peers, multi_src)
        sig_num_evs, sig_wave_cap = ctx._wave_params(max(1, n_peers))

        if use_gm_peers and not multi_src:
            base_len = 6
            src_base_idx, src_tok_idx, ctrl_tok_idx, meta_idx, rdy_off_idx = 1, 2, 3, 4, 5
            src_meta_idx, slot_arg_base, peer_arg_base = -1, -1, -1
        elif use_gm_peers and use_gm_srcs:
            base_len = 5
            src_base_idx, src_tok_idx, ctrl_tok_idx, meta_idx, rdy_off_idx, src_meta_idx = -1, -1, 1, 2, 3, 4
            slot_arg_base, peer_arg_base = -1, -1
        elif use_gm_peers:
            base_len = 4 + 2 * num_slots
            src_base_idx, src_tok_idx, ctrl_tok_idx, meta_idx, rdy_off_idx = -1, -1, 1, 2, 3
            src_meta_idx, slot_arg_base, peer_arg_base = -1, 4, -1
        elif not multi_src:
            base_len = 4 + 4 * n_peers
            src_base_idx, src_tok_idx, ctrl_tok_idx = 1, 2, 3
            meta_idx, rdy_off_idx, src_meta_idx, slot_arg_base, peer_arg_base = -1, -1, -1, -1, 4
        elif use_gm_srcs:
            base_len = 3 + 4 * n_peers
            src_base_idx, src_tok_idx, ctrl_tok_idx, src_meta_idx = -1, -1, 1, 2
            meta_idx, rdy_off_idx, slot_arg_base, peer_arg_base = -1, -1, -1, 3
        else:
            hdr_len = 2 + 2 * num_slots
            base_len = hdr_len + 4 * n_peers
            src_base_idx, src_tok_idx, ctrl_tok_idx = -1, -1, 1
            meta_idx, rdy_off_idx, src_meta_idx, slot_arg_base, peer_arg_base = -1, -1, -1, 2, hdr_len

        stage_gen_byte_off = (ctrl_stage_words - 1) * 8
        stage_exp_byte_off = (ctrl_stage_words - 2) * 8
        stage_unver_byte_off = (ctrl_stage_words - 3) * 8
        stage_prev_ep_byte_off = (ctrl_stage_words - 4) * 8
        exch_base_off = _ERR_EXCH_BASE_BYTE_OFF
        exch_bank_stride = (_ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8 if stages_per_launch == 1 else _ERR_RING_SLOTS *
                            8 * 32)
        err_sig_base_off = exch_base_off + ctx.world_size * exch_bank_stride
        shadow_desc_base_off = err_sig_base_off + 2 * pad_slots * _READY_STRIDE_WORDS * 8
        shadow_desc_rows = (pad_slices * _DESC_STRIDE_WORDS + _READY_STRIDE_WORDS - 1) // _READY_STRIDE_WORDS
        src_table_off = shadow_desc_base_off + shadow_desc_rows * _READY_STRIDE_WORDS * 8

        def _emit_tracked_poll_and_agree(
            b: CcuProgramBuilder,
            helper: _TrackedEpochHelper,
            ptr_var: int,
            sub_off_var: int | None,
            sub_sync_start: bool,
            blk: tuple[int, ...],
            v_rt_slots: int = 0,
            v_rt_slices: int = 0,
            fixed_sub_idx: int | None = None,
            sub_idx_choices: tuple[int, ...] | None = None,
        ) -> None:
            v_off = helper.v_off
            v_dptr = helper.v_dptr
            v_eptr = helper.v_eptr
            v_tmp = helper.v_tmp
            v_zero = helper.v_zero
            zeros2 = helper.zeros2
            v_one = helper.v_one
            v_two = helper.v_two
            v_neg_one = helper.v_neg_one

            v_spin_flag = b.var()
            v_spin_cnt = b.var()
            v_cand_ep = b.var()
            v_wake_ep = b.var()
            v_hint_ep = b.var()
            v_cand_neg = b.var()
            v_reject_late = b.var()
            v_sn_torn = b.var()
            v_prod_st = b.var()
            v_sn_st_gen = b.var()
            v_it_cnt = b.var()

            tag = "s_0"
            helper.emit_substage_pre_poll(
                ptr_var,
                stage_gen_off=stage_gen_byte_off,
                stage_exp_off=stage_exp_byte_off,
                stage_prev_off=stage_prev_ep_byte_off,
                tag=tag,
            )

            b.assign_imm(v_spin_flag, 0)
            if int(spin_timeout_iters) > 0:
                b.assign_imm(v_spin_cnt, int(spin_timeout_iters))
            else:
                b.assign_imm(v_off, _ERR_SPIN_ITERS_BYTE_OFF)
                b.add(helper.my_err_base, v_off, dst_var=v_tmp)
                b.load_gm(v_tmp, v_spin_cnt, 1)
                with b.if_block(v_spin_cnt, 0, CCU_COND_EQ, label=f"l2si_{tag}"):
                    b.assign_imm(v_spin_cnt, 50_000_000)
            b._ext.dowhile_begin(f"l2s_{tag}")
            b.load_gm(ptr_var, v_spin_flag, 1)
            with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label=f"l2lt_{tag}"):
                b.assign_imm(v_off, ready_base_word * 8)
                b.add(ptr_var, v_off, dst_var=v_tmp)
                b.load_gm(v_tmp, v_cand_ep, 1)
                b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                b.add(ptr_var, v_off, dst_var=v_tmp)
                b.load_gm(v_tmp, blk[0], 2)
                b.assign_var(v_wake_ep, blk[0])
                b.assign_var(v_hint_ep, blk[1])
                b.assign_imm(v_reject_late, 0)
                b.assign_imm(v_cand_neg, 0)
                with b.if_block(v_cand_ep, 0, CCU_COND_EQ, label=f"l2cz_{tag}"):
                    with b.if_block(helper.v_is_explicit, 1, CCU_COND_EQ, label=f"l2cex_{tag}"):
                        b.assign_imm(v_reject_late, 1)
                    with b.if_block(helper.v_poll_floor_neg, 0, CCU_COND_NE, label=f"l2cfl_{tag}"):
                        b.assign_imm(v_reject_late, 1)
                    with b.if_block(v_wake_ep, 0, CCU_COND_NE, label=f"l2cwz_{tag}"):
                        b.assign_imm(v_reject_late, 1)
                    with b.if_block(v_hint_ep, 0, CCU_COND_NE, label=f"l2chz_{tag}"):
                        b.assign_imm(v_reject_late, 1)
                    with b.if_block(v_reject_late, 0, CCU_COND_EQ, label=f"l2cuz_{tag}"):
                        b.assign_imm(v_off, stage_unver_byte_off)
                        b.add(ptr_var, v_off, dst_var=v_eptr)
                        b.load_gm(v_eptr, v_tmp, 1)
                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2uz_{tag}"):
                            b.add(v_tmp, v_neg_one, dst_var=v_tmp)
                            b.store_gm(v_eptr, v_tmp, 1)
                            b.store_gm(ptr_var, v_zero, 1)
                            b.assign_imm(v_reject_late, 2)
                with b.if_block(v_cand_ep, 0, CCU_COND_NE, label=f"l2cn_{tag}"):
                    with b.if_block(helper.v_last_rej_neg, 0, CCU_COND_NE, label=f"l2rc_{tag}"):
                        b.add(v_cand_ep, helper.v_last_rej_neg, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"l2rch_{tag}"):
                            b.assign_var(v_cand_neg, helper.v_last_rej_neg)
                            b.assign_imm(v_reject_late, 3)
                    with b.if_block(v_reject_late, 0, CCU_COND_EQ, label=f"l2nc_{tag}"):
                        helper.negate_u64(v_cand_ep, v_hint_ep, v_cand_neg, tag)
                        b.add(v_wake_ep, v_one, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"l2wki_{tag}"):
                            b.assign_imm(v_reject_late, 1)
                        b.add(v_wake_ep, v_cand_neg, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2wkm_{tag}"):
                            b.assign_imm(v_reject_late, 1)
                        with b.if_block(v_reject_late, 0, CCU_COND_EQ, label=f"l2fc_{tag}"):
                            with b.if_block(helper.v_poll_floor_neg, 0, CCU_COND_NE, label=f"l2ex_{tag}"):
                                b.add(v_cand_ep, helper.v_poll_floor_neg, dst_var=v_tmp)
                                with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"l2eq_{tag}"):
                                    b.assign_imm(v_reject_late, 1)
                                with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2ne_{tag}"):
                                    helper.test_msb_u64(v_tmp, v_reject_late, f"l2cm_{tag}", tag, fast_small=True)
                                with b.if_block(v_reject_late, 1, CCU_COND_EQ, label=f"l2sv_{tag}"):
                                    b.assign_var(helper.v_last_rej_neg, v_cand_neg)

                with b.if_block(v_reject_late, 0, CCU_COND_NE, label=f"l2rj_{tag}"):
                    if rt_slots or num_slices > 0:
                        with b.if_block(v_reject_late, 3, CCU_COND_NE, label=f"l2rjf_{tag}"):
                            with (b.if_block(v_rt_slices, 0, CCU_COND_NE, label=f"l2rjn_{tag}")
                                  if rt_slots else nullcontext()):
                                b.assign_imm(v_off, (_DESC_BASE_WORD + 2) * 8)
                                b.add(ptr_var, v_off, dst_var=v_dptr)
                                b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                                if rt_slots:
                                    b.assign_var(v_eptr, v_rt_slices)
                                else:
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
                    b.assign_imm(v_sn_torn, 0)
                    with b.if_block(v_cand_ep, 0, CCU_COND_EQ, label=f"mb_czn_{tag}"):
                        b.assign_imm(v_cand_neg, 0)
                    b.assign_imm(v_off, _STATUS_EPOCH_WORD * 8)
                    b.add(ptr_var, v_off, dst_var=v_dptr)
                    b.load_gm(v_dptr, blk[0], 3)
                    b.assign_var(v_sn_st_gen, blk[0])
                    b.assign_var(v_prod_st, blk[2])
                    if rt_slots or num_slices > 0:
                        with (b.if_block(v_rt_slices, 0, CCU_COND_NE, label=f"mb_dgn_{tag}")
                              if rt_slots else nullcontext()):
                            b.assign_imm(v_off, _DESC_BASE_WORD * 8)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.assign_imm(v_off, shadow_desc_base_off)
                            b.add(helper.my_err_base, v_off, dst_var=v_eptr)
                            if rt_slots:
                                b.assign_var(v_it_cnt, v_rt_slices)
                            else:
                                b.assign_imm(v_it_cnt, num_slices)
                            b._ext.dowhile_begin(f"mb_dgl_{tag}")
                            b.load_gm(v_dptr, blk[0], 4)
                            b.assign_imm(helper.v_neg_done, 1)
                            with b.if_block(blk[2], 0, CCU_COND_EQ, label=f"mb_dgz_{tag}"):
                                b.assign_imm(helper.v_neg_done, 0)
                            with b.if_block(blk[2], 0, CCU_COND_NE, label=f"mb_dgnz_{tag}"):
                                b.add(blk[3], v_two, dst_var=v_tmp)
                                with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_dgpt_{tag}"):
                                    b.assign_imm(helper.v_neg_done, 0)
                                    b.assign_imm(v_sn_torn, 1)
                                b.add(blk[3], v_cand_neg, dst_var=v_tmp)
                                with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"mb_dgm_{tag}"):
                                    b.assign_imm(helper.v_neg_done, 0)
                            with b.if_block(helper.v_neg_done, 1, CCU_COND_EQ, label=f"mb_dga2_{tag}"):
                                b.store_gm(v_eptr, blk[0], 4)
                            with b.if_block(helper.v_neg_done, 0, CCU_COND_EQ, label=f"mb_dgs_{tag}"):
                                b.assign_imm(v_off, 16)
                                b.add(v_eptr, v_off, dst_var=v_tmp)
                                b.store_gm(v_tmp, zeros2[0], 2)
                            b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                            b.add(v_dptr, v_off, dst_var=v_dptr)
                            b.add(v_eptr, v_off, dst_var=v_eptr)
                            b.add(v_it_cnt, v_neg_one, dst_var=v_it_cnt)
                            b._ext.dowhile_end(v_it_cnt, 0, CCU_COND_NE, f"mb_dgl_{tag}")
                    if publish_ready and n_peers > 0 and (rt_slots or num_slots > 1):
                        if rt_slots:
                            b.assign_imm(v_off, ready_base_word * 8)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.assign_imm(v_off, err_sig_base_off)
                            b.add(helper.my_err_base, v_off, dst_var=v_eptr)
                            b.assign_imm(v_off, _READY_STRIDE_WORDS * 8)
                            b.assign_var(v_it_cnt, v_rt_slots)
                        else:
                            b.assign_imm(v_off, (ready_base_word + _READY_STRIDE_WORDS) * 8)
                            b.add(ptr_var, v_off, dst_var=v_dptr)
                            b.assign_imm(v_off, err_sig_base_off + _READY_STRIDE_WORDS * 8)
                            b.add(helper.my_err_base, v_off, dst_var=v_eptr)
                            b.assign_imm(v_off, _READY_STRIDE_WORDS * 8)
                            b.assign_imm(v_it_cnt, num_slots - 1)
                        b._ext.dowhile_begin(f"mb_rsn_{tag}")
                        b.load_gm(v_dptr, v_tmp, 1)
                        b.store_gm(v_eptr, v_tmp, 1)
                        b.add(v_dptr, v_off, dst_var=v_dptr)
                        b.add(v_eptr, v_off, dst_var=v_eptr)
                        b.add(v_it_cnt, v_neg_one, dst_var=v_it_cnt)
                        b._ext.dowhile_end(v_it_cnt, 0, CCU_COND_NE, f"mb_rsn_{tag}")
                    b.assign_imm(v_off, ready_base_word * 8)
                    b.add(ptr_var, v_off, dst_var=v_dptr)
                    b.load_gm(v_dptr, helper.v_neg_done, 1)
                    b.add(helper.v_neg_done, v_cand_neg, dst_var=helper.v_neg_done)
                    with b.if_block(v_sn_torn, 1, CCU_COND_EQ, label=f"l2snt_{tag}"):
                        b.assign_imm(helper.v_neg_done, 1)
                    b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                    b.add(ptr_var, v_off, dst_var=v_dptr)
                    b.load_gm(v_dptr, v_tmp, 1)
                    b.add(v_tmp, v_cand_neg, dst_var=v_tmp)
                    with b.if_block(v_tmp, 0, CCU_COND_NE, label=f"l2wkt_{tag}"):
                        b.assign_imm(helper.v_neg_done, 1)
                    with b.if_block(helper.v_neg_done, 0, CCU_COND_NE, label=f"l2torn_{tag}"):
                        b.assign_imm(v_spin_flag, 0)
                    with b.if_block(helper.v_neg_done, 0, CCU_COND_EQ, label=f"l2snap_{tag}"):
                        # Latch verified commit epoch even if producer status is invalid.
                        b.assign_var(helper.v_ver_pos, v_cand_ep)
                        b.assign_var(helper.v_ver_neg, v_cand_neg)
                        b.store_gm(ptr_var, helper.zeros4[0], 3)
                        b.assign_imm(v_off, stage_unver_byte_off)
                        b.add(ptr_var, v_off, dst_var=v_dptr)
                        b.store_gm(v_dptr, v_zero, 1)
                        if rt_slots:
                            helper.fill_strided_gm_var(
                                ptr_var,
                                (_DESC_BASE_WORD + 2) * 8,
                                _DESC_STRIDE_WORDS * 8,
                                v_rt_slices,
                                zeros2[0],
                                2,
                                f"l2clrd_{tag}",
                            )
                        else:
                            helper.fill_strided_gm(
                                ptr_var,
                                (_DESC_BASE_WORD + 2) * 8,
                                _DESC_STRIDE_WORDS * 8,
                                num_slices,
                                zeros2[0],
                                2,
                                f"l2clrd_{tag}",
                            )
                        if publish_ready and n_peers > 0:
                            b.assign_imm(v_off, err_sig_base_off)
                            b.add(helper.my_err_base, v_off, dst_var=v_eptr)
                            b.store_gm(v_eptr, v_cand_ep, 1)
                        if rt_slots:
                            helper.fill_strided_gm_var(
                                ptr_var,
                                ready_base_word * 8,
                                _READY_STRIDE_WORDS * 8,
                                v_rt_slots,
                                v_zero,
                                1,
                                f"l2clrr_{tag}",
                            )
                        else:
                            helper.fill_strided_gm(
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
                                b.add(v_sn_st_gen, v_cand_neg, dst_var=v_eptr)
                                with b.if_block(v_eptr, 0, CCU_COND_NE, label=f"l2psm_{tag}"):
                                    b.assign_imm(v_prod_st, 0)
                            with b.if_block(v_sn_st_gen, 0, CCU_COND_EQ, label=f"l2psz_{tag}"):
                                with b.if_block(helper.v_old_exp_neg, 0, CCU_COND_NE, label=f"l2pse_{tag}"):
                                    with b.if_block(v_cand_ep, 0, CCU_COND_NE, label=f"l2psc_{tag}"):
                                        b.assign_imm(v_prod_st, 0)
                            with b.if_block(v_prod_st, 0, CCU_COND_NE, label=f"l2psf_{tag}"):
                                b.assign_imm(helper.v_sub_ok, 0)
                                b.assign_var(helper.v_local_err, v_prod_st)

            b.add(v_spin_cnt, v_neg_one, dst_var=v_spin_cnt)
            with b.if_block(v_spin_flag, 0, CCU_COND_EQ, label=f"l2c_{tag}"):
                with b.if_block(v_spin_cnt, 0, CCU_COND_EQ, label=f"l2t_{tag}"):
                    b.assign_imm(v_spin_flag, STATUS_TIMEOUT)
            b._ext.dowhile_end(v_spin_flag, 0, CCU_COND_EQ, f"l2s_{tag}")

            with b.if_block(v_spin_flag, STATUS_TIMEOUT, CCU_COND_EQ, label=f"l2er_{tag}"):
                b.assign_imm(helper.v_sub_ok, 0)
                b.assign_imm(helper.v_local_err, STATUS_TIMEOUT)
                b.store_gm(ptr_var, helper.zeros4[0], 4)
                b.assign_imm(v_off, _STATUS_WORD * 8)
                b.add(ptr_var, v_off, dst_var=v_dptr)
                b.store_gm(v_dptr, v_zero, 1)
                if rt_slots:
                    helper.fill_strided_gm_var(
                        ptr_var,
                        ready_base_word * 8,
                        _READY_STRIDE_WORDS * 8,
                        v_rt_slots,
                        v_zero,
                        1,
                        f"l2err_{tag}",
                    )
                else:
                    helper.fill_strided_gm(
                        ptr_var,
                        ready_base_word * 8,
                        _READY_STRIDE_WORDS * 8,
                        num_slots,
                        v_zero,
                        1,
                        f"l2err_{tag}",
                    )
                b.assign_imm(v_off, stage_unver_byte_off)
                b.add(ptr_var, v_off, dst_var=v_dptr)
                b.load_gm(v_dptr, v_tmp, 1)
                b.add(v_tmp, v_one, dst_var=v_tmp)
                b.store_gm(v_dptr, v_tmp, 1)

            def _scrub_ord() -> None:
                if not rt_slots and num_slices <= 0:
                    return
                with (b.if_block(v_rt_slices, 0, CCU_COND_NE, label=f"mb_dsg_{tag}") if rt_slots else nullcontext()):
                    b.assign_imm(v_off, (_DESC_BASE_WORD + 2) * 8)
                    b.add(ptr_var, v_off, dst_var=v_dptr)
                    if rt_slots:
                        b.assign_var(v_eptr, v_rt_slices)
                    else:
                        b.assign_imm(v_eptr, num_slices)
                    b._ext.dowhile_begin(f"mb_dscl_{tag}")
                    b.load_gm(v_dptr, blk[0], 2)
                    b.assign_imm(helper.v_neg_done, 0)
                    with b.if_block(blk[1], 0, CCU_COND_EQ, label=f"mb_dsz_{tag}"):
                        b.assign_imm(helper.v_neg_done, 1)
                    with b.if_block(blk[1], 0, CCU_COND_NE, label=f"mb_dsn_{tag}"):
                        b.add(blk[1], v_two, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_dsp_{tag}"):
                            b.assign_imm(helper.v_neg_done, 1)
                        b.add(blk[1], helper.v_exp_neg, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_dse_{tag}"):
                            b.assign_imm(helper.v_neg_done, 1)
                        with b.if_block(helper.v_ver_neg, 0, CCU_COND_NE, label=f"mb_dsv_{tag}"):
                            b.add(blk[1], helper.v_ver_neg, dst_var=v_tmp)
                            with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_dsvq_{tag}"):
                                b.assign_imm(helper.v_neg_done, 1)
                        b.add(blk[1], helper.v_loc_cand_neg, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label=f"mb_dsk_{tag}"):
                            b.assign_imm(helper.v_neg_done, 1)
                    with b.if_block(helper.v_neg_done, 1, CCU_COND_EQ, label=f"mb_dscw_{tag}"):
                        b.store_gm(v_dptr, zeros2[0], 2)
                    b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                    b.add(v_dptr, v_off, dst_var=v_dptr)
                    b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                    b._ext.dowhile_end(v_eptr, 0, CCU_COND_NE, f"mb_dscl_{tag}")

            helper.emit_substage_post_poll_and_agree(
                ptr_var,
                sub_off_var=sub_off_var,
                sync_on_start=sub_sync_start,
                stage_exp_off=stage_exp_byte_off,
                stage_prev_off=stage_prev_ep_byte_off,
                scrub_fn=_scrub_ord,
                tag=tag,
                fixed_sub_idx=fixed_sub_idx,
                sub_idx_choices=sub_idx_choices,
            )

        def _emit_ord_payload_waves(
            b: CcuProgramBuilder,
            *,
            desc_base_var: int,
            desc_base_off: int,
            p_start: int,
            p_end: int,
            lane_indices: Sequence[int],
            v_src_base_single: int,
            v_src_tok_single: int | None,
            src_tbl_base_var: int,
            src_tbl_base_off: int,
            v_src_bases_inline: Sequence[int],
            v_src_toks_inline: Sequence[int],
            v_meta_base: int,
            meta_blk: Sequence[int],
            v_pdst_base: Sequence[int],
            v_pdst_tok: Sequence[int],
            blk: Sequence[int],
            v_off: int,
            v_dptr: int,
            v_tmp: int,
            v_neg_one: int,
            zeros2: Sequence[int],
            clear_ctrl_descs: bool,
            tag_pfx: str,
            v_dyn_slots: int = 0,
        ) -> None:
            tile_n = p_end - p_start
            if tile_n <= 0 or (v_dyn_slots == 0 and num_slots <= 0):
                return
            compact_wave = use_gm_peers or tile_n > 32 or num_channels > 1
            w_num_evs, w_cap = (1, 16) if compact_wave else ctx._wave_params(max(1, tile_n))
            evs_pay = b.events(w_num_evs)
            la_pay = b.local_addr(None if multi_src else v_src_tok_single)
            ra_pay = b.remote_addr()
            v_sent = [b.var(0) for _ in range(min(tile_n, w_cap))]
            use_tbl_src = multi_src and src_tbl_base_var != 0
            v_slot_desc = b.var(0)
            v_slot_rem = b.var(0)
            v_slot_srcp = b.var(0) if use_tbl_src else 0
            src_pair = b.block_vars(2) if use_tbl_src else ()

            for ln in lane_indices:
                cnt_ln = 1 if v_dyn_slots != 0 else len(range(ln, num_slots, num_channels))
                if cnt_ln <= 0:
                    continue
                if multi_src and not use_tbl_src:
                    for slot in range(ln, num_slots, num_channels):
                        b.assign_imm(v_off, desc_base_off + (slot * n_peers + p_start) * _DESC_STRIDE_WORDS * 8)
                        b.add(desc_base_var, v_off, dst_var=v_slot_desc)
                        for w_off in range(0, tile_n, w_cap):
                            w_end = min(tile_n, w_off + w_cap)
                            for rel_i in range(w_off, w_end):
                                pi = p_start + rel_i
                                wi = rel_i - w_off
                                ev = evs_pay[wi // 16]
                                bit = wi % 16
                                b.assign_imm(v_sent[wi], 0)
                                b.assign_imm(v_off, rel_i * _DESC_STRIDE_WORDS * 8)
                                b.add(v_slot_desc, v_off, dst_var=v_dptr)
                                b.load_gm(v_dptr, blk[0], 4)
                                with b.if_block(blk[2], 0, CCU_COND_NE, f"{tag_pfx}_w_s{slot}_{pi}"):
                                    b.assign_imm(v_sent[wi], 1)
                                    b.add(v_src_bases_inline[slot], blk[0], dst_var=v_tmp)
                                    b.set_addr(la_pay, v_tmp, v_src_toks_inline[slot])
                                    if use_gm_peers:
                                        b.assign_imm(v_off, pi * 32)
                                        b.add(v_meta_base, v_off, dst_var=v_tmp)
                                        b.load_gm(v_tmp, meta_blk[0], 2)
                                        d_base, d_tok = meta_blk[0], meta_blk[1]
                                    else:
                                        d_base, d_tok = v_pdst_base[rel_i], v_pdst_tok[rel_i]
                                    b.add(d_base, blk[1], dst_var=v_tmp)
                                    b.set_addr(ra_pay, v_tmp, d_tok)
                                    b.write_mem(lanes[ln][pi], ra_pay, la_pay, blk[2], ev, bit)
                                    if clear_ctrl_descs:
                                        b.assign_imm(v_off, 16)
                                        b.add(v_dptr, v_off, dst_var=v_tmp)
                                        b.store_gm(v_tmp, zeros2[0], 2)
                            for rel_i in range(w_off, w_end):
                                pi = p_start + rel_i
                                wi = rel_i - w_off
                                ev = evs_pay[wi // 16]
                                bit = wi % 16
                                with b.if_block(v_sent[wi], 1, CCU_COND_EQ, f"{tag_pfx}_ew_s{slot}_{pi}"):
                                    b.wait_event(ev, 1 << bit)
                    continue

                b.assign_imm(v_off, desc_base_off + (ln * n_peers + p_start) * _DESC_STRIDE_WORDS * 8)
                b.add(desc_base_var, v_off, dst_var=v_slot_desc)
                if use_tbl_src:
                    b.assign_imm(v_off, src_tbl_base_off + ln * 16)
                    b.add(src_tbl_base_var, v_off, dst_var=v_slot_srcp)
                if v_dyn_slots != 0:
                    b.assign_var(v_slot_rem, v_dyn_slots)
                    b._ext.dowhile_begin(f"{tag_pfx}_sllp_{ln}")
                elif cnt_ln > 1:
                    b.assign_imm(v_slot_rem, cnt_ln)
                    b._ext.dowhile_begin(f"{tag_pfx}_sllp_{ln}")
                if use_tbl_src:
                    b.load_gm(v_slot_srcp, src_pair[0], 2)
                    cur_sbase, cur_stok = src_pair[0], src_pair[1]
                else:
                    cur_sbase, cur_stok = v_src_base_single, None
                for w_off in range(0, tile_n, w_cap):
                    w_end = min(tile_n, w_off + w_cap)
                    for rel_i in range(w_off, w_end):
                        pi = p_start + rel_i
                        wi = rel_i - w_off
                        ev = evs_pay[wi // 16]
                        bit = wi % 16
                        b.assign_imm(v_sent[wi], 0)
                        b.assign_imm(v_off, rel_i * _DESC_STRIDE_WORDS * 8)
                        b.add(v_slot_desc, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, blk[0], 4)
                        with b.if_block(blk[2], 0, CCU_COND_NE, f"{tag_pfx}_w_l{ln}_{pi}"):
                            b.assign_imm(v_sent[wi], 1)
                            b.add(cur_sbase, blk[0], dst_var=v_tmp)
                            if use_tbl_src:
                                b.set_addr(la_pay, v_tmp, cur_stok)
                            else:
                                b.set_addr(la_pay, v_tmp)
                            if use_gm_peers:
                                b.assign_imm(v_off, pi * 32)
                                b.add(v_meta_base, v_off, dst_var=v_tmp)
                                b.load_gm(v_tmp, meta_blk[0], 2)
                                d_base, d_tok = meta_blk[0], meta_blk[1]
                            else:
                                d_base, d_tok = v_pdst_base[rel_i], v_pdst_tok[rel_i]
                            b.add(d_base, blk[1], dst_var=v_tmp)
                            b.set_addr(ra_pay, v_tmp, d_tok)
                            b.write_mem(lanes[ln][pi], ra_pay, la_pay, blk[2], ev, bit)
                            if clear_ctrl_descs:
                                b.assign_imm(v_off, 16)
                                b.add(v_dptr, v_off, dst_var=v_tmp)
                                b.store_gm(v_tmp, zeros2[0], 2)
                    for rel_i in range(w_off, w_end):
                        pi = p_start + rel_i
                        wi = rel_i - w_off
                        ev = evs_pay[wi // 16]
                        bit = wi % 16
                        with b.if_block(v_sent[wi], 1, CCU_COND_EQ, f"{tag_pfx}_ew_l{ln}_{pi}"):
                            b.wait_event(ev, 1 << bit)
                if v_dyn_slots != 0 or cnt_ln > 1:
                    b.assign_imm(v_off, num_channels * n_peers * _DESC_STRIDE_WORDS * 8)
                    b.add(v_slot_desc, v_off, dst_var=v_slot_desc)
                    if use_tbl_src:
                        b.assign_imm(v_off, num_channels * 16)
                        b.add(v_slot_srcp, v_off, dst_var=v_slot_srcp)
                    b.add(v_slot_rem, v_neg_one, dst_var=v_slot_rem)
                    b._ext.dowhile_end(v_slot_rem, 0, CCU_COND_NE, f"{tag_pfx}_sllp_{ln}")

        def _build_monolithic(b: CcuProgramBuilder) -> None:
            extra_args = 6 if track_peer_status else 0
            args = b.args(base_len + extra_args)
            a_ctrl_ptr = args[0]
            v_ctrl_tok = args[ctrl_tok_idx]
            v_src_base = args[src_base_idx] if src_base_idx >= 0 else 0
            v_src_tok = args[src_tok_idx] if src_tok_idx >= 0 else 0
            v_meta_base = args[meta_idx] if meta_idx >= 0 else 0
            a_rdy_off = args[rdy_off_idx] if rdy_off_idx >= 0 else 0
            v_src_meta_ptr = args[src_meta_idx] if src_meta_idx >= 0 else 0
            v_src_bases = (tuple(args[slot_arg_base + 2 * s] for s in range(num_slots)) if slot_arg_base >= 0 else ())
            v_src_toks = (tuple(args[slot_arg_base + 1 + 2 * s] for s in range(num_slots)) if slot_arg_base >= 0 else
                          ())
            if peer_arg_base >= 0:
                p_args = args[peer_arg_base:base_len]
                v_pdst_base, v_pdst_tok = p_args[0::4], p_args[1::4]
                v_prdy_ptr, v_prdy_tok = p_args[2::4], p_args[3::4]
            else:
                v_pdst_base = v_pdst_tok = v_prdy_ptr = v_prdy_tok = ()
            meta_blk = b.block_vars(4) if use_gm_peers else ()
            blk = b.block_vars(4)

            if not track_peer_status:
                v_off = b.var(0)
                v_dptr = b.var(0)
                v_eptr = b.var(0)
                v_tmp = b.var(0)
                v_zero = b.var(0)
                zeros2 = b.block_vars(2)
                for zv in zeros2:
                    b.assign_imm(zv, 0)
                v_one = b.var(1)
                v_two = b.var(STATUS_TIMEOUT)
                v_neg_one = b.var(_READY_ERR_U64)
                v_sub_ok = b.var(1)
                v_prod_st = b.var(0)
                v_spin_flag = b.var(0)
                v_spin_cnt = b.var(0)
                v_sub_rem = b.var(0) if stages_per_launch > 1 else 0
                v_ctrl_step = b.var(ctrl_stage_words * 8) if stages_per_launch > 1 else 0
                v_rdy_step = (b.var(ctx.world_size * num_slots * _READY_STRIDE_WORDS * 8) if
                              (stages_per_launch > 1 and publish_ready) else 0)
                evs_sig = b.events(sig_num_evs) if publish_ready else ()
                v_sig_bytes = b.var(num_slots * _READY_STRIDE_WORDS * 8) if publish_ready else 0
                la_sig = b.local_addr(v_ctrl_tok) if publish_ready else (0, 0, 0)
                ra_sig = b.remote_addr() if publish_ready else (0, 0, 0)

                if stages_per_launch > 1:
                    b.assign_imm(v_sub_rem, stages_per_launch)
                    b._ext.dowhile_begin("mb_subl")

                b.assign_imm(v_sub_ok, 1)
                b.assign_imm(v_spin_flag, 0)
                b.assign_imm(v_spin_cnt, 0)
                b._ext.dowhile_begin("l2s_s_0")
                b.load_gm(a_ctrl_ptr, v_spin_flag, 1)
                b.add(v_spin_cnt, v_one, dst_var=v_spin_cnt)
                with b.if_block(v_spin_flag, 0, CCU_COND_EQ, label="l2c_s_0"):
                    with b.if_block(v_spin_cnt, int(spin_timeout_iters), CCU_COND_EQ, label="l2t_s_0"):
                        b.assign_imm(v_spin_flag, STATUS_TIMEOUT)
                b._ext.dowhile_end(v_spin_flag, 0, CCU_COND_EQ, "l2s_s_0")

                with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label="l2ok_s_0"):
                    b.store_gm(a_ctrl_ptr, v_zero, 1)
                    b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                    b.add(a_ctrl_ptr, v_off, dst_var=v_tmp)
                    b.store_gm(v_tmp, v_zero, 1)
                    b.assign_imm(v_off, _NEG_HINT_WORD * 8)
                    b.add(a_ctrl_ptr, v_off, dst_var=v_tmp)
                    b.store_gm(v_tmp, v_zero, 1)
                    if not publish_ready:
                        b.assign_imm(v_off, ready_base_word * 8)
                        b.add(a_ctrl_ptr, v_off, dst_var=v_tmp)
                        b.store_gm(v_tmp, v_zero, 1)
                    b.assign_imm(v_off, _STATUS_WORD * 8)
                    b.add(a_ctrl_ptr, v_off, dst_var=v_tmp)
                    b.load_gm(v_tmp, v_prod_st, 1)
                    with b.if_block(v_prod_st, 0, CCU_COND_NE, label="l2pst_s_0"):
                        b.assign_imm(v_sub_ok, 0)

                with b.if_block(v_spin_flag, STATUS_TIMEOUT, CCU_COND_EQ, label="l2er_s_0"):
                    b.assign_imm(v_sub_ok, 0)
                    b.store_gm(a_ctrl_ptr, v_two, 1)
                    b.assign_imm(v_off, _STATUS_WORD * 8)
                    b.add(a_ctrl_ptr, v_off, dst_var=v_tmp)
                    b.store_gm(v_tmp, v_two, 1)

                if num_slices > 0:
                    with b.if_block(v_sub_ok, 0, CCU_COND_EQ, label="mb_dsc_s_0"):
                        b.assign_imm(v_off, (_DESC_BASE_WORD + 2) * 8)
                        b.add(a_ctrl_ptr, v_off, dst_var=v_dptr)
                        b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                        b.assign_imm(v_eptr, num_slices)
                        b._ext.dowhile_begin("mb_dscl_s_0")
                        b.store_gm(v_dptr, zeros2[0], 2)
                        b.add(v_dptr, v_off, dst_var=v_dptr)
                        b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                        b._ext.dowhile_end(v_eptr, 0, CCU_COND_NE, "mb_dscl_s_0")

                if sync_on_start:
                    if stages_per_launch <= 1:
                        b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY, mask=1)
                    else:
                        for s_u in range(stages_per_launch):
                            with b.if_block(v_sub_rem, stages_per_launch - s_u, CCU_COND_EQ, label=f"mb_ubp_{s_u}"):
                                b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY, mask=1 << s_u)

                with b.if_block(v_sub_ok, 1, CCU_COND_EQ, label="mb_ok_s0_0"):
                    _emit_ord_payload_waves(
                        b,
                        desc_base_var=a_ctrl_ptr,
                        desc_base_off=_DESC_BASE_WORD * 8,
                        p_start=0,
                        p_end=n_peers,
                        lane_indices=tuple(range(num_channels)),
                        v_src_base_single=v_src_base,
                        v_src_tok_single=v_src_tok,
                        src_tbl_base_var=v_src_meta_ptr,
                        src_tbl_base_off=0,
                        v_src_bases_inline=v_src_bases,
                        v_src_toks_inline=v_src_toks,
                        v_meta_base=v_meta_base,
                        meta_blk=meta_blk,
                        v_pdst_base=v_pdst_base,
                        v_pdst_tok=v_pdst_tok,
                        blk=blk,
                        v_off=v_off,
                        v_dptr=v_dptr,
                        v_tmp=v_tmp,
                        v_neg_one=v_neg_one,
                        zeros2=zeros2,
                        clear_ctrl_descs=True,
                        tag_pfx="mb",
                    )

                if publish_ready and n_peers > 0:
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

                if stages_per_launch > 1:
                    b.add(v_sub_rem, v_neg_one, dst_var=v_sub_rem)
                    with b.if_block(v_sub_rem, 0, CCU_COND_NE, label="mb_snxt"):
                        b.add(a_ctrl_ptr, v_ctrl_step, dst_var=a_ctrl_ptr)
                        if publish_ready:
                            if not use_gm_peers:
                                for pi in range(n_peers):
                                    b.add(v_prdy_ptr[pi], v_rdy_step, dst_var=v_prdy_ptr[pi])
                            else:
                                b.add(a_rdy_off, v_rdy_step, dst_var=a_rdy_off)
                    b._ext.dowhile_end(v_sub_rem, 0, CCU_COND_NE, "mb_subl")

                if sync_on_complete:
                    b.barrier_all(chs0, slot=CCU_NOTIFY_DONE)
                return

            my_err_base, my_err_tok, err_meta_ptr, cur_err_off, clr_err_off, status_out_ptr = args[base_len:]
            helper = _TrackedEpochHelper(
                b,
                ctx,
                my_err_base=my_err_base,
                my_err_tok=my_err_tok,
                err_meta_ptr=err_meta_ptr,
                cur_err_off=cur_err_off,
                clr_err_off=clr_err_off,
                chs0=chs0,
                stages_per_launch=stages_per_launch,
                exch_base_off=exch_base_off,
                is_chunked=False,
            )

            if multi_src and not use_gm_srcs:
                for s_i in range(num_slots):
                    b.assign_var(blk[0], v_src_bases[s_i])
                    b.assign_var(blk[1], v_src_toks[s_i])
                    b.assign_imm(helper.v_off, src_table_off + s_i * 16)
                    b.add(my_err_base, helper.v_off, dst_var=helper.v_dptr)
                    b.store_gm(helper.v_dptr, blk[0], 2)

            evs_sig = b.events(sig_num_evs) if publish_ready else ()
            v_rt_slots = b.var(0) if rt_slots else 0
            v_rt_slices = b.var(0) if rt_slots else 0
            v_sig_bytes = b.var(num_slots * _READY_STRIDE_WORDS * 8) if publish_ready else 0
            la_sig = b.local_addr(my_err_tok) if publish_ready else (0, 0, 0)
            ra_sig = b.remote_addr() if publish_ready else (0, 0, 0)

            v_sub_rem = b.var(0) if stages_per_launch > 1 else 0
            v_sub_off = b.var(0) if stages_per_launch > 1 else 0
            v_ctrl_step = b.var(ctrl_stage_words * 8) if stages_per_launch > 1 else 0
            v_rdy_step = (b.var(ctx.world_size * num_slots * _READY_STRIDE_WORDS * 8) if
                          (stages_per_launch > 1 and publish_ready) else 0)

            helper.emit_launch_entry()
            if rt_slots:
                b.assign_imm(helper.v_off, _ERR_SPIN_ITERS_BYTE_OFF)
                b.add(my_err_base, helper.v_off, dst_var=helper.v_dptr)
                b.load_gm(helper.v_dptr, blk[0], 4)
                b.assign_var(v_rt_slots, blk[1])
                b.assign_var(v_rt_slices, blk[2])
                if publish_ready:
                    b.assign_var(v_sig_bytes, blk[3])

            if stages_per_launch > 1:
                b.assign_imm(v_sub_rem, stages_per_launch)
                b.assign_imm(v_sub_off, 0)
                b._ext.dowhile_begin("mb_subl")

            _emit_tracked_poll_and_agree(
                b,
                helper,
                a_ctrl_ptr,
                v_sub_off if stages_per_launch > 1 else None,
                sync_on_start,
                blk,
                v_rt_slots=v_rt_slots,
                v_rt_slices=v_rt_slices,
            )

            with b.if_block(helper.v_sub_ok, 1, CCU_COND_EQ, label="mb_ok_s0_0"):
                _emit_ord_payload_waves(
                    b,
                    desc_base_var=my_err_base,
                    desc_base_off=shadow_desc_base_off,
                    p_start=0,
                    p_end=n_peers,
                    lane_indices=tuple(range(num_channels)),
                    v_src_base_single=v_src_base,
                    v_src_tok_single=v_src_tok,
                    src_tbl_base_var=(v_src_meta_ptr if use_gm_srcs else (my_err_base if multi_src else 0)),
                    src_tbl_base_off=(0 if use_gm_srcs else src_table_off),
                    v_src_bases_inline=(),
                    v_src_toks_inline=(),
                    v_meta_base=v_meta_base,
                    meta_blk=meta_blk,
                    v_pdst_base=v_pdst_base,
                    v_pdst_tok=v_pdst_tok,
                    blk=blk,
                    v_off=helper.v_off,
                    v_dptr=helper.v_dptr,
                    v_tmp=helper.v_tmp,
                    v_neg_one=helper.v_neg_one,
                    zeros2=helper.zeros2,
                    clear_ctrl_descs=False,
                    tag_pfx="mb",
                    v_dyn_slots=v_rt_slots,
                )

            if publish_ready and n_peers > 0:
                with b.if_block(helper.v_sub_ok, 0, CCU_COND_EQ, label="mb_sigerr_0"):
                    if rt_slots:
                        helper.fill_strided_gm_var(
                            my_err_base,
                            err_sig_base_off,
                            _READY_STRIDE_WORDS * 8,
                            v_rt_slots,
                            helper.v_wire_sent,
                            1,
                            "mb_sige_0",
                        )
                    else:
                        helper.fill_strided_gm(
                            my_err_base,
                            err_sig_base_off,
                            _READY_STRIDE_WORDS * 8,
                            num_slots,
                            helper.v_wire_sent,
                            1,
                            "mb_sige_0",
                        )
                b.assign_imm(helper.v_off, err_sig_base_off)
                b.add(my_err_base, helper.v_off, dst_var=helper.v_eptr)
                b.set_addr(la_sig, helper.v_eptr)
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
                            b.assign_imm(helper.v_off, pi * 32)
                            b.add(v_meta_base, helper.v_off, dst_var=helper.v_tmp)
                            b.load_gm(helper.v_tmp, meta_blk[0], 4)
                            b.add(meta_blk[2], a_rdy_off, dst_var=helper.v_tmp)
                            b.set_addr(ra_sig, helper.v_tmp, meta_blk[3])
                        sig_masks[gi] |= b.write_mem(chs0[pi], ra_sig, la_sig, v_sig_bytes, evs_sig[gi], bit)
                    for gi, mask in enumerate(sig_masks):
                        b.wait_event(evs_sig[gi], mask)

            if stages_per_launch > 1:
                b.add(status_out_ptr, v_sub_off, dst_var=helper.v_dptr)
                b.store_gm(helper.v_dptr, helper.v_agreed_err, 1)
                b.add(v_sub_rem, helper.v_neg_one, dst_var=v_sub_rem)
                with b.if_block(v_sub_rem, 0, CCU_COND_NE, label="mb_snxt"):
                    b.add(a_ctrl_ptr, v_ctrl_step, dst_var=a_ctrl_ptr)
                    b.add(v_sub_off, helper.v_eight, dst_var=v_sub_off)
                    if publish_ready:
                        if not use_gm_peers:
                            for pi in range(n_peers):
                                b.add(v_prdy_ptr[pi], v_rdy_step, dst_var=v_prdy_ptr[pi])
                        else:
                            b.add(a_rdy_off, v_rdy_step, dst_var=a_rdy_off)
                b._ext.dowhile_end(v_sub_rem, 0, CCU_COND_NE, "mb_subl")
            else:
                b.store_gm(status_out_ptr, helper.v_agreed_err, 1)

            helper.emit_launch_cursor_writeback()

            if sync_on_complete or n_peers > 0:
                b.barrier_all(chs0, slot=CCU_NOTIFY_DONE)

        if not force_split and _estimate_program_xns91(_build_monolithic) < _CANN91_MAX_XNS:
            return _register_checked_program(ctx, "pipelined_mailbox", _build_monolithic)

        if not track_peer_status:
            return _register_checked_program(ctx, "pipelined_mailbox", _build_monolithic)

        tile_step = max(1, min(16, int(split_tile_peers)))
        total_split_args = base_len + 6
        rdy_sub_stride = ctx.world_size * num_slots * _READY_STRIDE_WORDS * 8
        ctrl_sub_stride = ctrl_stage_words * 8

        def _make_prep_mode(mode: str):
            is_first = mode == "first"
            is_last = (mode == "last") or (is_first and stages_per_launch == 1)

            def _build_prep(b: CcuProgramBuilder) -> None:
                used_p = [0, *(base_len + k for k in range(5))]
                if is_first and multi_src and not use_gm_srcs:
                    used_p.extend(slot_arg_base + k for k in range(2 * num_slots))
                amap = b.bind_arg_subset(total_split_args, used_p)
                a_ctrl_ptr = amap[0]
                my_err_base, my_err_tok, err_meta_ptr, cur_err_off, clr_err_off = (amap[base_len + k] for k in range(5))
                blk = b.block_vars(4)
                helper = _TrackedEpochHelper(
                    b,
                    ctx,
                    my_err_base=my_err_base,
                    my_err_tok=my_err_tok,
                    err_meta_ptr=err_meta_ptr,
                    cur_err_off=cur_err_off,
                    clr_err_off=clr_err_off,
                    chs0=chs0,
                    stages_per_launch=stages_per_launch,
                    exch_base_off=exch_base_off,
                    is_chunked=False,
                )
                v_sub_off: int | None = None
                if is_first:
                    if multi_src and not use_gm_srcs:
                        for s_i in range(num_slots):
                            b.assign_var(blk[0], amap[slot_arg_base + 2 * s_i])
                            b.assign_var(blk[1], amap[slot_arg_base + 1 + 2 * s_i])
                            b.assign_imm(helper.v_off, src_table_off + s_i * 16)
                            b.add(my_err_base, helper.v_off, dst_var=helper.v_dptr)
                            b.store_gm(helper.v_dptr, blk[0], 2)
                    helper.emit_launch_entry()
                    if stages_per_launch > 1:
                        b.assign_imm(helper.v_off, _ERR_SPLIT_SUB_BYTE_OFF)
                        b.add(my_err_base, helper.v_off, dst_var=helper.v_dptr)
                        b.store_gm(helper.v_dptr, helper.zeros4[0], 4)
                        v_sub_off = b.var(0)
                else:
                    helper.load_split_launch_state()
                    b.assign_imm(helper.v_off, _ERR_SPLIT_SUB_BYTE_OFF)
                    b.add(my_err_base, helper.v_off, dst_var=helper.v_dptr)
                    b.load_gm(helper.v_dptr, blk[0], 4)
                    b.assign_imm(helper.v_off, ctrl_sub_stride)
                    b.add(blk[0], helper.v_off, dst_var=blk[0])
                    b.add(blk[1], helper.v_eight, dst_var=blk[1])
                    b.assign_imm(helper.v_off, rdy_sub_stride)
                    b.add(blk[2], helper.v_off, dst_var=blk[2])
                    b.add(blk[3], helper.v_one, dst_var=blk[3])
                    b.store_gm(helper.v_dptr, blk[0], 4)
                    b.add(a_ctrl_ptr, blk[0], dst_var=a_ctrl_ptr)
                    v_sub_off = b.var(0)
                    b.assign_var(v_sub_off, blk[1])

                _emit_tracked_poll_and_agree(
                    b,
                    helper,
                    a_ctrl_ptr,
                    v_sub_off,
                    sync_on_start,
                    blk,
                    fixed_sub_idx=(0 if is_first else (stages_per_launch - 1 if is_last else None)),
                    sub_idx_choices=(tuple(range(1, stages_per_launch - 1)) if
                                     (not is_first and not is_last) else None),
                )

                b.assign_imm(helper.v_off, _ERR_SPLIT_STATE_BYTE_OFF)
                b.add(my_err_base, helper.v_off, dst_var=helper.v_dptr)
                b.assign_var(blk[0], helper.v_sub_ok)
                b.assign_var(blk[1], helper.v_agreed_err)
                b.assign_var(blk[2], helper.v_wire_sent)
                b.assign_imm(blk[3], 0)
                b.store_gm(helper.v_dptr, blk[0], 4)

                if is_last:
                    helper.emit_launch_cursor_writeback()
                else:
                    helper.save_split_launch_state()

            return _build_prep

        prep_first_h = _register_checked_program(ctx, "pipelined_mailbox_prep_s0", _make_prep_mode("first"))
        prep_mid_h = (_register_checked_program(ctx, "pipelined_mailbox_prep_mid", _make_prep_mode("mid"))
                      if stages_per_launch > 2 else 0)
        prep_last_h = (_register_checked_program(ctx, "pipelined_mailbox_prep_last", _make_prep_mode("last"))
                       if stages_per_launch > 1 else prep_first_h)

        tile_handles: list[int] = []
        if num_slices > 0:
            for ln_i in range(num_channels):
                if len(range(ln_i, num_slots, num_channels)) <= 0:
                    continue
                for p0 in range(0, n_peers, tile_step):
                    p1 = min(n_peers, p0 + tile_step)

                    def _make_tile(ln: int, ps: int, pe: int):

                        def _build_tile(b: CcuProgramBuilder) -> None:
                            used_t = [
                                base_len + 0,
                                *(idx for idx in (src_base_idx, src_tok_idx, meta_idx, src_meta_idx) if idx >= 0),
                            ]
                            if peer_arg_base >= 0:
                                for pi in range(ps, pe):
                                    used_t.extend((peer_arg_base + 4 * pi, peer_arg_base + 4 * pi + 1))
                            amap = b.bind_arg_subset(total_split_args, used_t)
                            my_err_base = amap[base_len + 0]
                            v_src_base = amap[src_base_idx] if src_base_idx >= 0 else 0
                            v_src_tok = amap[src_tok_idx] if src_tok_idx >= 0 else 0
                            v_meta_base = amap[meta_idx] if meta_idx >= 0 else 0
                            v_src_meta_ptr = amap[src_meta_idx] if src_meta_idx >= 0 else 0
                            if peer_arg_base >= 0:
                                v_pdst_base = tuple(amap[peer_arg_base + 4 * pi] for pi in range(ps, pe))
                                v_pdst_tok = tuple(amap[peer_arg_base + 4 * pi + 1] for pi in range(ps, pe))
                            else:
                                v_pdst_base = v_pdst_tok = ()
                            meta_blk = b.block_vars(2) if use_gm_peers else ()
                            blk = b.block_vars(4)
                            v_off = b.var(0)
                            v_dptr = b.var(0)
                            v_tmp = b.var(0)
                            v_sub_ok = b.var(0)
                            v_neg_one = b.var(_READY_ERR_U64)
                            zeros2 = b.block_vars(2)
                            for zv in zeros2:
                                b.assign_imm(zv, 0)

                            b.assign_imm(v_off, _ERR_SPLIT_STATE_BYTE_OFF)
                            b.add(my_err_base, v_off, dst_var=v_dptr)
                            b.load_gm(v_dptr, v_sub_ok, 1)
                            with b.if_block(v_sub_ok, 1, CCU_COND_EQ, label=f"mb_ok_l{ln}_{ps}"):
                                _emit_ord_payload_waves(
                                    b,
                                    desc_base_var=my_err_base,
                                    desc_base_off=shadow_desc_base_off,
                                    p_start=ps,
                                    p_end=pe,
                                    lane_indices=(ln, ),
                                    v_src_base_single=v_src_base,
                                    v_src_tok_single=v_src_tok,
                                    src_tbl_base_var=(v_src_meta_ptr if use_gm_srcs else
                                                      (my_err_base if multi_src else 0)),
                                    src_tbl_base_off=(0 if use_gm_srcs else src_table_off),
                                    v_src_bases_inline=(),
                                    v_src_toks_inline=(),
                                    v_meta_base=v_meta_base,
                                    meta_blk=meta_blk,
                                    v_pdst_base=v_pdst_base,
                                    v_pdst_tok=v_pdst_tok,
                                    blk=blk,
                                    v_off=v_off,
                                    v_dptr=v_dptr,
                                    v_tmp=v_tmp,
                                    v_neg_one=v_neg_one,
                                    zeros2=zeros2,
                                    clear_ctrl_descs=False,
                                    tag_pfx=f"mb_t{ps}",
                                )

                        return _build_tile

                    tile_handles.append(
                        _register_checked_program(
                            ctx,
                            f"pipelined_mailbox_tile_l{ln_i}_{p0}",
                            _make_tile(ln_i, p0, p1),
                        ))

        def _make_fini_mode(is_last: bool):

            def _build_fini(b: CcuProgramBuilder) -> None:
                used_f = [base_len + 0, base_len + 1, base_len + 5]
                if publish_ready and n_peers > 0:
                    used_f.extend(idx for idx in (meta_idx, rdy_off_idx) if idx >= 0)
                    if peer_arg_base >= 0:
                        for pi in range(n_peers):
                            used_f.extend((peer_arg_base + 4 * pi + 2, peer_arg_base + 4 * pi + 3))
                amap = b.bind_arg_subset(total_split_args, used_f)
                my_err_base = amap[base_len + 0]
                my_err_tok = amap[base_len + 1]
                status_out_ptr = amap[base_len + 5]
                v_meta_base = amap[meta_idx] if (publish_ready and n_peers > 0 and meta_idx >= 0) else 0
                a_rdy_off = amap[rdy_off_idx] if (publish_ready and n_peers > 0 and rdy_off_idx >= 0) else 0
                if publish_ready and n_peers > 0 and peer_arg_base >= 0:
                    v_prdy_ptr = tuple(amap[peer_arg_base + 4 * pi + 2] for pi in range(n_peers))
                    v_prdy_tok = tuple(amap[peer_arg_base + 4 * pi + 3] for pi in range(n_peers))
                else:
                    v_prdy_ptr = v_prdy_tok = ()
                meta_blk = b.block_vars(4) if (publish_ready and n_peers > 0 and use_gm_peers) else ()
                st_blk = b.block_vars(4)
                sub_blk = b.block_vars(4) if stages_per_launch > 1 else ()
                v_off = b.var(0)
                v_dptr = b.var(0)
                v_eptr = b.var(0)
                v_tmp = b.var(0)
                v_neg_one = b.var(_READY_ERR_U64)

                b.assign_imm(v_off, _ERR_SPLIT_STATE_BYTE_OFF)
                b.add(my_err_base, v_off, dst_var=v_dptr)
                b.load_gm(v_dptr, st_blk[0], 4)
                if stages_per_launch > 1:
                    b.assign_imm(v_off, _ERR_SPLIT_SUB_BYTE_OFF)
                    b.add(my_err_base, v_off, dst_var=v_dptr)
                    b.load_gm(v_dptr, sub_blk[0], 4)

                if publish_ready and n_peers > 0:
                    evs_sig = b.events(sig_num_evs)
                    v_sig_bytes = b.var(num_slots * _READY_STRIDE_WORDS * 8)
                    la_sig = b.local_addr(my_err_tok)
                    ra_sig = b.remote_addr()
                    with b.if_block(st_blk[0], 0, CCU_COND_EQ, label="mb_sigerr_f"):
                        b.assign_imm(v_off, err_sig_base_off)
                        b.add(my_err_base, v_off, dst_var=v_dptr)
                        b.assign_imm(v_off, _READY_STRIDE_WORDS * 8)
                        b.assign_imm(v_eptr, num_slots)
                        b._ext.dowhile_begin("mb_sige_f")
                        b.store_gm(v_dptr, st_blk[2], 1)
                        b.add(v_dptr, v_off, dst_var=v_dptr)
                        b.add(v_eptr, v_neg_one, dst_var=v_eptr)
                        b._ext.dowhile_end(v_eptr, 0, CCU_COND_NE, "mb_sige_f")
                    b.assign_imm(v_off, err_sig_base_off)
                    b.add(my_err_base, v_off, dst_var=v_eptr)
                    b.set_addr(la_sig, v_eptr)
                    if stages_per_launch > 1 and use_gm_peers:
                        b.add(a_rdy_off, sub_blk[2], dst_var=a_rdy_off)
                    for w_start in range(0, n_peers, sig_wave_cap):
                        w_end = min(n_peers, w_start + sig_wave_cap)
                        sig_masks = [0] * sig_num_evs
                        for pi in range(w_start, w_end):
                            wi = pi - w_start
                            gi = wi // 16
                            bit = wi % 16
                            if not use_gm_peers:
                                r_ptr = v_prdy_ptr[pi]
                                if stages_per_launch > 1:
                                    b.add(r_ptr, sub_blk[2], dst_var=v_tmp)
                                    r_ptr = v_tmp
                                b.set_addr(ra_sig, r_ptr, v_prdy_tok[pi])
                            else:
                                b.assign_imm(v_off, pi * 32)
                                b.add(v_meta_base, v_off, dst_var=v_tmp)
                                b.load_gm(v_tmp, meta_blk[0], 4)
                                b.add(meta_blk[2], a_rdy_off, dst_var=v_tmp)
                                b.set_addr(ra_sig, v_tmp, meta_blk[3])
                            sig_masks[gi] |= b.write_mem(chs0[pi], ra_sig, la_sig, v_sig_bytes, evs_sig[gi], bit)
                        for gi, mask in enumerate(sig_masks):
                            b.wait_event(evs_sig[gi], mask)

                if stages_per_launch > 1:
                    b.add(status_out_ptr, sub_blk[1], dst_var=v_dptr)
                    b.store_gm(v_dptr, st_blk[1], 1)
                else:
                    b.store_gm(status_out_ptr, st_blk[1], 1)

                if is_last and (sync_on_complete or n_peers > 0):
                    b.barrier_all(chs0, slot=CCU_NOTIFY_DONE)

            return _build_fini

        fini_mid_h = (_register_checked_program(ctx, "pipelined_mailbox_fini_mid", _make_fini_mode(False))
                      if stages_per_launch > 1 else 0)
        fini_last_h = _register_checked_program(ctx, "pipelined_mailbox_fini_last", _make_fini_mode(True))

        handles: list[int] = []
        for sub_idx in range(stages_per_launch):
            prep_h = (prep_first_h if sub_idx == 0 else
                      (prep_last_h if sub_idx + 1 == stages_per_launch else prep_mid_h))
            fini_h = fini_last_h if sub_idx + 1 == stages_per_launch else fini_mid_h
            handles.append(prep_h)
            handles.extend(tile_handles)
            handles.append(fini_h)

        return tuple(handles)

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
        force_split: bool = False,
        split_tile_peers: int = _SPLIT_TILE_PEERS,
    ) -> int | tuple[int, ...]:
        """Pipeline one logical put per peer across ``num_chunks`` with parallel waves and CANN 9.1 XN enforcement."""
        lanes = ctx.get_channel_lanes(num_channels)
        chs0 = lanes[0]
        n_peers = len(chs0)
        ready_base_word = compute_ready_base_word(n_peers)
        use_gm = (track_peer_status and
                  (n_peers > ctx._max_inline_peers)) if use_gm_peers is None else bool(use_gm_peers)
        base_len = 5 if (track_peer_status and use_gm) else (4 + 2 * n_peers)

        chk_stage_words = compute_chunked_stage_words(n_peers)
        chk_gen_byte_off = (chk_stage_words - 1) * 8
        chk_exp_byte_off = (chk_stage_words - 2) * 8
        chk_unver_byte_off = (chk_stage_words - 3) * 8
        chk_prev_ep_byte_off = (chk_stage_words - 4) * 8
        exch_base_off = _ERR_EXCH_BASE_BYTE_OFF
        err_sig_base_off = exch_base_off + ctx.world_size * _ERR_RING_SLOTS * _READY_STRIDE_WORDS * 8
        shadow_desc_base_off = err_sig_base_off + 2 * _READY_STRIDE_WORDS * 8

        def _emit_chk_poll_and_agree(
            b: CcuProgramBuilder,
            helper: _TrackedEpochHelper,
            ctrl: int,
            src_base: int,
            ready: int,
            blk_c: tuple[int, ...],
        ) -> None:
            v_off = helper.v_off
            v_dptr = helper.v_dptr
            v_eptr = helper.v_eptr
            v_tmp = helper.v_tmp
            v_zero = helper.v_zero
            zeros2 = helper.zeros2
            v_one = helper.v_one
            v_two = helper.v_two
            v_neg_one = helper.v_neg_one

            v_spin_flag = b.var()
            v_spin_cnt = b.var()
            v_cand_ep = b.var()
            v_wake_c = b.var()
            v_hint_c = b.var()
            v_cand_neg = b.var()
            v_reject_c = b.var()
            v_sn_torn = b.var()
            v_sn_st = b.var()
            v_sn_st_gen = b.var()
            v_dgen_c = b.var()
            v_it_ctrl = b.var()
            v_it_gen = b.var()
            v_it_shd = b.var()
            v_it_cnt = b.var()

            helper.emit_substage_pre_poll(
                ctrl,
                stage_gen_off=chk_gen_byte_off,
                stage_exp_off=chk_exp_byte_off,
                stage_prev_off=chk_prev_ep_byte_off,
                tag="c0",
            )

            b.assign_imm(v_spin_flag, 0)
            if int(spin_timeout_iters) > 0:
                b.assign_imm(v_spin_cnt, int(spin_timeout_iters))
            else:
                b.assign_imm(v_off, _ERR_SPIN_ITERS_BYTE_OFF)
                b.add(helper.my_err_base, v_off, dst_var=v_tmp)
                b.load_gm(v_tmp, v_spin_cnt, 1)
                with b.if_block(v_spin_cnt, 0, CCU_COND_EQ, label="chk_l2si"):
                    b.assign_imm(v_spin_cnt, 50_000_000)
            b._ext.dowhile_begin("chk_l2s")
            b.load_gm(ctrl, v_spin_flag, 1)
            with b.if_block(v_spin_flag, 1, CCU_COND_EQ, label="chk_l2lt"):
                b.assign_imm(v_off, ready_base_word * 8)
                b.add(ctrl, v_off, dst_var=v_tmp)
                b.load_gm(v_tmp, v_cand_ep, 1)
                b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                b.add(ctrl, v_off, dst_var=v_tmp)
                b.load_gm(v_tmp, blk_c[0], 2)
                b.assign_var(v_wake_c, blk_c[0])
                b.assign_var(v_hint_c, blk_c[1])
                b.assign_imm(v_reject_c, 0)
                b.assign_imm(v_cand_neg, 0)
                with b.if_block(v_cand_ep, 0, CCU_COND_EQ, label="chk_l2cz"):
                    with b.if_block(helper.v_is_explicit, 1, CCU_COND_EQ, label="chk_l2cex"):
                        b.assign_imm(v_reject_c, 1)
                    with b.if_block(helper.v_poll_floor_neg, 0, CCU_COND_NE, label="chk_l2cfl"):
                        b.assign_imm(v_reject_c, 1)
                    with b.if_block(v_wake_c, 0, CCU_COND_NE, label="chk_l2cwz"):
                        b.assign_imm(v_reject_c, 1)
                    with b.if_block(v_hint_c, 0, CCU_COND_NE, label="chk_l2chz"):
                        b.assign_imm(v_reject_c, 1)
                    with b.if_block(v_reject_c, 0, CCU_COND_EQ, label="chk_l2cuz"):
                        b.assign_imm(v_off, chk_unver_byte_off)
                        b.add(ctrl, v_off, dst_var=v_dptr)
                        b.load_gm(v_dptr, v_tmp, 1)
                        with b.if_block(v_tmp, 0, CCU_COND_NE, label="chk_l2uz"):
                            b.add(v_tmp, v_neg_one, dst_var=v_tmp)
                            b.store_gm(v_dptr, v_tmp, 1)
                            b.store_gm(ctrl, v_zero, 1)
                            b.assign_imm(v_reject_c, 2)
                with b.if_block(v_cand_ep, 0, CCU_COND_NE, label="chk_l2cn"):
                    with b.if_block(helper.v_last_rej_neg, 0, CCU_COND_NE, label="chk_l2rc"):
                        b.add(v_cand_ep, helper.v_last_rej_neg, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label="chk_l2rch"):
                            b.assign_var(v_cand_neg, helper.v_last_rej_neg)
                            b.assign_imm(v_reject_c, 3)
                    with b.if_block(v_reject_c, 0, CCU_COND_EQ, label="chk_l2nc"):
                        helper.negate_u64(v_cand_ep, v_hint_c, v_cand_neg, "loc")
                        b.add(v_wake_c, v_one, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label="chk_l2wki"):
                            b.assign_imm(v_reject_c, 1)
                        b.add(v_wake_c, v_cand_neg, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_NE, label="chk_l2wkm"):
                            b.assign_imm(v_reject_c, 1)
                        with b.if_block(v_reject_c, 0, CCU_COND_EQ, label="chk_l2fc"):
                            with b.if_block(helper.v_poll_floor_neg, 0, CCU_COND_NE, label="chk_l2ex"):
                                b.add(v_cand_ep, helper.v_poll_floor_neg, dst_var=v_tmp)
                                with b.if_block(v_tmp, 0, CCU_COND_EQ, label="chk_l2eq"):
                                    b.assign_imm(v_reject_c, 1)
                                with b.if_block(v_tmp, 0, CCU_COND_NE, label="chk_l2ne"):
                                    helper.test_msb_u64(v_tmp, v_reject_c, "chk_l2cm", "", fast_small=True)
                                with b.if_block(v_reject_c, 1, CCU_COND_EQ, label="chk_l2sv"):
                                    b.assign_var(helper.v_last_rej_neg, v_cand_neg)

                with b.if_block(v_reject_c, 0, CCU_COND_NE, label="chk_l2rj"):
                    if n_peers > 0:
                        with b.if_block(v_reject_c, 3, CCU_COND_NE, label="chk_l2rjf"):
                            b.assign_imm(v_off, (_DESC_BASE_WORD + 2) * 8)
                            b.add(ctrl, v_off, dst_var=v_dptr)
                            b.assign_imm(v_off, (ready_base_word + 8) * 8)
                            b.add(ctrl, v_off, dst_var=v_it_gen)
                            b.assign_imm(v_it_cnt, n_peers)
                            b._ext.dowhile_begin("chk_l2rjd")
                            b.load_gm(v_it_gen, v_dgen_c, 1)
                            b.assign_var(v_tmp, v_dgen_c)
                            with b.if_block(v_dgen_c, 0, CCU_COND_NE, label="chk_l2rjg"):
                                b.add(v_dgen_c, v_cand_neg, dst_var=v_tmp)
                            with b.if_block(v_tmp, 0, CCU_COND_EQ, label="chk_l2rjz"):
                                with b.if_block(v_reject_c, 2, CCU_COND_EQ, label="chk_l2rjzw"):
                                    b.store_gm(v_dptr, zeros2[0], 2)
                                    b.store_gm(v_it_gen, v_zero, 1)
                            b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                            b.add(v_dptr, v_off, dst_var=v_dptr)
                            b.assign_imm(v_off, 8)
                            b.add(v_it_gen, v_off, dst_var=v_it_gen)
                            b.add(v_it_cnt, v_neg_one, dst_var=v_it_cnt)
                            b._ext.dowhile_end(v_it_cnt, 0, CCU_COND_NE, "chk_l2rjd")
                    b.assign_imm(v_spin_flag, 0)

                with b.if_block(v_reject_c, 0, CCU_COND_EQ, label="chk_l2okc"):
                    b.assign_imm(v_sn_torn, 0)
                    with b.if_block(v_cand_ep, 0, CCU_COND_EQ, label="chk_czn"):
                        b.assign_imm(v_cand_neg, 0)
                    b.assign_imm(v_off, _STATUS_EPOCH_WORD * 8)
                    b.add(ctrl, v_off, dst_var=v_tmp)
                    b.load_gm(v_tmp, blk_c[0], 3)
                    b.assign_var(v_sn_st_gen, blk_c[0])
                    b.assign_var(v_sn_st, blk_c[2])
                    if n_peers > 0:
                        b.assign_imm(v_off, _DESC_BASE_WORD * 8)
                        b.add(ctrl, v_off, dst_var=v_it_ctrl)
                        b.assign_imm(v_off, (ready_base_word + 8) * 8)
                        b.add(ctrl, v_off, dst_var=v_it_gen)
                        b.assign_imm(v_off, shadow_desc_base_off)
                        b.add(helper.my_err_base, v_off, dst_var=v_it_shd)
                        b.assign_imm(v_it_cnt, n_peers)
                        b._ext.dowhile_begin("chk_dgl")
                        b.load_gm(v_it_ctrl, blk_c[0], 4)
                        b.load_gm(v_it_gen, v_dgen_c, 1)
                        b.assign_imm(helper.v_neg_done, 0)
                        with b.if_block(blk_c[2], 0, CCU_COND_NE, label="chk_dgs1"):
                            b.assign_imm(helper.v_neg_done, 1)
                        with b.if_block(blk_c[3], 0, CCU_COND_NE, label="chk_dgt1"):
                            b.assign_imm(helper.v_neg_done, 1)
                        with b.if_block(helper.v_neg_done, 1, CCU_COND_EQ, label="chk_dghb"):
                            with b.if_block(blk_c[0], 0, CCU_COND_NE, label="chk_dgsnz"):
                                helper.test_msb_u64(blk_c[0], v_sn_torn, "chk_spcm", "_sp", fast_small=False)
                                with b.if_block(v_sn_torn, 1, CCU_COND_EQ, label="chk_dgspt"):
                                    b.assign_imm(helper.v_neg_done, 0)
                            b.add(v_dgen_c, v_cand_neg, dst_var=v_tmp)
                            with b.if_block(v_tmp, 0, CCU_COND_NE, label="chk_dgm"):
                                b.assign_imm(helper.v_neg_done, 0)
                        with b.if_block(helper.v_neg_done, 1, CCU_COND_EQ, label="chk_dgst"):
                            b.add(src_base, blk_c[0], dst_var=blk_c[0])
                            b.store_gm(v_it_shd, blk_c[0], 4)
                        with b.if_block(helper.v_neg_done, 0, CCU_COND_EQ, label="chk_dgsk"):
                            b.assign_imm(v_off, 16)
                            b.add(v_it_shd, v_off, dst_var=v_tmp)
                            b.store_gm(v_tmp, zeros2[0], 2)
                        b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                        b.add(v_it_ctrl, v_off, dst_var=v_it_ctrl)
                        b.add(v_it_shd, v_off, dst_var=v_it_shd)
                        b.assign_imm(v_off, 8)
                        b.add(v_it_gen, v_off, dst_var=v_it_gen)
                        b.add(v_it_cnt, v_neg_one, dst_var=v_it_cnt)
                        b._ext.dowhile_end(v_it_cnt, 0, CCU_COND_NE, "chk_dgl")
                    b.assign_imm(v_off, ready_base_word * 8)
                    b.add(ctrl, v_off, dst_var=v_tmp)
                    b.load_gm(v_tmp, helper.v_neg_done, 1)
                    b.add(helper.v_neg_done, v_cand_neg, dst_var=helper.v_neg_done)
                    with b.if_block(v_sn_torn, 1, CCU_COND_EQ, label="chk_snt"):
                        b.assign_imm(helper.v_neg_done, 1)
                    b.assign_imm(v_off, _WAKE_EPOCH_WORD * 8)
                    b.add(ctrl, v_off, dst_var=v_tmp)
                    b.load_gm(v_tmp, v_dgen_c, 1)
                    b.add(v_dgen_c, v_cand_neg, dst_var=v_dgen_c)
                    with b.if_block(v_dgen_c, 0, CCU_COND_NE, label="chk_wkt"):
                        b.assign_imm(helper.v_neg_done, 1)
                    with b.if_block(helper.v_neg_done, 0, CCU_COND_NE, label="chk_torn"):
                        b.assign_imm(v_spin_flag, 0)
                    with b.if_block(helper.v_neg_done, 0, CCU_COND_EQ, label="chk_snap"):
                        # Latch verified commit epoch even if producer status is invalid.
                        b.assign_var(helper.v_ver_pos, v_cand_ep)
                        b.assign_var(helper.v_ver_neg, v_cand_neg)
                        b.store_gm(ctrl, helper.zeros4[0], 3)
                        b.assign_imm(v_off, ready_base_word * 8)
                        b.add(ctrl, v_off, dst_var=v_tmp)
                        b.store_gm(v_tmp, v_zero, 1)
                        b.assign_imm(v_off, chk_unver_byte_off)
                        b.add(ctrl, v_off, dst_var=v_tmp)
                        b.store_gm(v_tmp, v_zero, 1)
                        helper.fill_strided_gm(
                            ctrl,
                            (_DESC_BASE_WORD + 2) * 8,
                            _DESC_STRIDE_WORDS * 8,
                            n_peers,
                            zeros2[0],
                            2,
                            "chk_clrsd",
                        )
                        helper.fill_strided_gm(
                            ctrl,
                            (ready_base_word + 8) * 8,
                            8,
                            n_peers,
                            v_zero,
                            1,
                            "chk_clrsg",
                        )
                        with b.if_block(v_sn_st, 0, CCU_COND_NE, label="chk_prod_st"):
                            b.assign_imm(v_off, _STATUS_WORD * 8)
                            b.add(ctrl, v_off, dst_var=v_tmp)
                            b.store_gm(v_tmp, v_zero, 1)
                            b.assign_imm(v_off, _STATUS_EPOCH_WORD * 8)
                            b.add(ctrl, v_off, dst_var=v_dptr)
                            b.store_gm(v_dptr, v_zero, 1)
                            with b.if_block(v_sn_st_gen, 0, CCU_COND_NE, label="chk_psg"):
                                b.add(v_sn_st_gen, v_cand_neg, dst_var=v_tmp)
                                with b.if_block(v_tmp, 0, CCU_COND_NE, label="chk_psm"):
                                    b.assign_imm(v_sn_st, 0)
                            with b.if_block(v_sn_st_gen, 0, CCU_COND_EQ, label="chk_psz"):
                                with b.if_block(helper.v_old_exp_neg, 0, CCU_COND_NE, label="chk_pse"):
                                    with b.if_block(v_cand_ep, 0, CCU_COND_NE, label="chk_psc"):
                                        b.assign_imm(v_sn_st, 0)
                            with b.if_block(v_sn_st, 0, CCU_COND_NE, label="chk_psf"):
                                b.assign_imm(helper.v_sub_ok, 0)
                                b.assign_var(helper.v_local_err, v_sn_st)

            b.add(v_spin_cnt, v_neg_one, dst_var=v_spin_cnt)
            with b.if_block(v_spin_flag, 0, CCU_COND_EQ, label="chk_l2c"):
                with b.if_block(v_spin_cnt, 0, CCU_COND_EQ, label="chk_l2t"):
                    b.assign_imm(v_spin_flag, STATUS_TIMEOUT)
            b._ext.dowhile_end(v_spin_flag, 0, CCU_COND_EQ, "chk_l2s")

            with b.if_block(v_spin_flag, STATUS_TIMEOUT, CCU_COND_EQ, label="chk_tmo_st"):
                b.assign_imm(helper.v_sub_ok, 0)
                b.assign_imm(helper.v_local_err, STATUS_TIMEOUT)
                b.store_gm(ctrl, helper.zeros4[0], 4)
                b.assign_imm(v_off, _STATUS_WORD * 8)
                b.add(ctrl, v_off, dst_var=v_tmp)
                b.store_gm(v_tmp, v_zero, 1)
                b.assign_imm(v_off, ready_base_word * 8)
                b.add(ctrl, v_off, dst_var=v_tmp)
                b.store_gm(v_tmp, v_zero, 1)
                b.assign_imm(v_off, chk_unver_byte_off)
                b.add(ctrl, v_off, dst_var=v_tmp)
                b.load_gm(v_tmp, v_dptr, 1)
                b.add(v_dptr, v_one, dst_var=v_dptr)
                b.store_gm(v_tmp, v_dptr, 1)

            def _scrub_chk() -> None:
                if n_peers <= 0:
                    return
                b.assign_imm(v_off, _DESC_BASE_WORD * 8)
                b.add(ctrl, v_off, dst_var=v_it_ctrl)
                b.assign_imm(v_off, (ready_base_word + 8) * 8)
                b.add(ctrl, v_off, dst_var=v_it_gen)
                b.assign_imm(v_it_cnt, n_peers)
                b._ext.dowhile_begin("chk_clrd")
                b.load_gm(v_it_ctrl, blk_c[0], 4)
                b.load_gm(v_it_gen, v_dgen_c, 1)
                b.assign_imm(helper.v_neg_done, 0)
                with b.if_block(v_dgen_c, 0, CCU_COND_EQ, label="chk_clrz"):
                    b.assign_imm(helper.v_neg_done, 1)
                with b.if_block(v_dgen_c, 0, CCU_COND_NE, label="chk_clrn"):
                    b.add(v_dgen_c, v_two, dst_var=v_tmp)
                    with b.if_block(v_tmp, 0, CCU_COND_EQ, label="chk_clrp"):
                        b.assign_imm(helper.v_neg_done, 1)
                    b.add(v_dgen_c, helper.v_exp_neg, dst_var=v_tmp)
                    with b.if_block(v_tmp, 0, CCU_COND_EQ, label="chk_clre"):
                        b.assign_imm(helper.v_neg_done, 1)
                    with b.if_block(helper.v_ver_neg, 0, CCU_COND_NE, label="chk_clrv"):
                        b.add(v_dgen_c, helper.v_ver_neg, dst_var=v_tmp)
                        with b.if_block(v_tmp, 0, CCU_COND_EQ, label="chk_clrvq"):
                            b.assign_imm(helper.v_neg_done, 1)
                    b.add(v_dgen_c, helper.v_loc_cand_neg, dst_var=v_tmp)
                    with b.if_block(v_tmp, 0, CCU_COND_EQ, label="chk_clrc"):
                        b.assign_imm(helper.v_neg_done, 1)
                with b.if_block(helper.v_neg_done, 0, CCU_COND_EQ, label="chk_clrs"):
                    with b.if_block(blk_c[0], 0, CCU_COND_NE, label="chk_clrsn"):
                        helper.test_msb_u64(blk_c[0], helper.v_neg_done, "chk_scpcm", "_scp", fast_small=False)
                with b.if_block(helper.v_neg_done, 1, CCU_COND_EQ, label="chk_clrw"):
                    b.store_gm(v_it_ctrl, helper.zeros4[0], 4)
                    b.store_gm(v_it_gen, v_zero, 1)
                b.assign_imm(v_off, _DESC_STRIDE_WORDS * 8)
                b.add(v_it_ctrl, v_off, dst_var=v_it_ctrl)
                b.assign_imm(v_off, 8)
                b.add(v_it_gen, v_off, dst_var=v_it_gen)
                b.add(v_it_cnt, v_neg_one, dst_var=v_it_cnt)
                b._ext.dowhile_end(v_it_cnt, 0, CCU_COND_NE, "chk_clrd")

            helper.emit_substage_post_poll_and_agree(
                ctrl,
                sub_off_var=None,
                sync_on_start=sync_on_start,
                stage_exp_off=chk_exp_byte_off,
                stage_prev_off=chk_prev_ep_byte_off,
                scrub_fn=_scrub_chk,
                tag="c0",
            )

            with b.if_block(helper.v_sub_ok, 0, CCU_COND_EQ, label="chk_err_out"):
                helper.fill_strided_gm(
                    ready,
                    0,
                    _READY_STRIDE_WORDS * 8,
                    num_chunks,
                    helper.v_wire_sent,
                    1,
                    "chk_err_all",
                )

        def _build_monolithic(b: CcuProgramBuilder) -> None:
            extra_args = 6 if track_peer_status else 0
            args = b.args(base_len + extra_args)
            if track_peer_status and use_gm:
                ctrl, src_base, src_token, ready, v_meta_base = args[:5]
                v_pdst_base: tuple[int, ...] = ()
                v_pdst_tok: tuple[int, ...] = ()
                meta_blk = b.block_vars(2)
            else:
                ctrl, src_base, src_token, ready = args[:4]
                v_pdst_base = args[4:base_len:2]
                v_pdst_tok = args[5:base_len:2]
                v_meta_base = 0
                meta_blk = ()

            if not track_peer_status:
                u_compact = n_peers > 32 or num_channels > 1
                u_evs_n, u_cap = (1, 16) if u_compact else ctx._wave_params(max(1, n_peers))
                evs_u = b.events(u_evs_n)
                la_u = b.local_addr(src_token)
                ra_u = b.remote_addr()
                blk_u = b.block_vars(4)
                v_sent_u = [b.var(0) for _ in range(min(n_peers, u_cap))]
                zeros = b.block_vars(2)
                for zv in zeros:
                    b.assign_imm(zv, 0)
                offset, ptr, epoch = b.var(0), b.var(0), b.var(0)
                v_dptr_u = b.var(0)
                v_len_u = b.var(0)
                v_rem_u = b.var(0)
                v_rdy_u = b.var(0)
                v_two = b.var(STATUS_TIMEOUT)
                v_neg_one = b.var(_READY_ERR_U64)
                v_local_ok = b.var(1)
                v_local_err = b.var(0)

                v_spin_flag = b.spin_wait_l2_flag(ctrl, timeout_iters=int(spin_timeout_iters))
                # Load producer ready epoch from dynamic ready_base_word (>= 80 for >= 18 ranks).
                b.assign_imm(offset, ready_base_word * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.load_gm(ptr, epoch, 1)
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
                if sync_on_start:
                    b.barrier_all(chs0, slot=CCU_NOTIFY_P2P_READY, mask=1)

                with b.if_block(v_local_ok, 1, CCU_COND_EQ, label="chk_ld_0"):
                    b.assign_imm(v_rem_u, num_chunks)
                    b.assign_var(v_rdy_u, ready)
                    b._ext.dowhile_begin("chk_uloop")
                    for w_start in range(0, n_peers, u_cap):
                        w_end = min(n_peers, w_start + u_cap)
                        for i in range(w_start, w_end):
                            wi = i - w_start
                            ev = evs_u[wi // 16]
                            bit = wi % 16
                            b.assign_imm(v_sent_u[wi], 0)
                            b.assign_imm(offset, (_DESC_BASE_WORD + i * _DESC_STRIDE_WORDS) * 8)
                            b.add(ctrl, offset, dst_var=v_dptr_u)
                            b.load_gm(v_dptr_u, blk_u[0], 4)
                            b.assign_var(v_len_u, blk_u[2])
                            with b.if_block(v_rem_u, 1, CCU_COND_EQ, label=f"chk_utl_{i}"):
                                b.assign_var(v_len_u, blk_u[3])
                            with b.if_block(v_len_u, 0, CCU_COND_NE, label=f"chunk_put_{i}"):
                                b.assign_imm(v_sent_u[wi], 1)
                                b.add(src_base, blk_u[0], dst_var=ptr)
                                b.set_addr(la_u, ptr)
                                b.add(v_pdst_base[i], blk_u[1], dst_var=ptr)
                                b.set_addr(ra_u, ptr, v_pdst_tok[i])
                                b.write_mem(chs0[i], ra_u, la_u, v_len_u, ev, bit)
                                b.add(blk_u[0], blk_u[2], dst_var=blk_u[0])
                                b.add(blk_u[1], blk_u[2], dst_var=blk_u[1])
                                b.store_gm(v_dptr_u, blk_u[0], 2)
                        for i in range(w_start, w_end):
                            wi = i - w_start
                            ev = evs_u[wi // 16]
                            bit = wi % 16
                            with b.if_block(v_sent_u[wi], 1, CCU_COND_EQ, label=f"chunk_ack_{i}"):
                                b.wait_event(ev, 1 << bit)
                    if num_chunks <= 1:
                        b.barrier_all(chs0, slot=CCU_NOTIFY_DONE, mask=1)
                    else:
                        for ci_u in range(num_chunks):
                            with b.if_block(v_rem_u, num_chunks - ci_u, CCU_COND_EQ, label=f"chk_ubr_{ci_u}"):
                                b.barrier_all(chs0, slot=CCU_NOTIFY_DONE, mask=1 << ci_u)
                    b.store_gm(v_rdy_u, epoch, 1)
                    b.assign_imm(offset, _READY_STRIDE_WORDS * 8)
                    b.add(v_rdy_u, offset, dst_var=v_rdy_u)
                    b.add(v_rem_u, v_neg_one, dst_var=v_rem_u)
                    b._ext.dowhile_end(v_rem_u, 0, CCU_COND_NE, "chk_uloop")

                if n_peers > 0:
                    b.assign_imm(offset, (_DESC_BASE_WORD + 2) * 8)
                    b.add(ctrl, offset, dst_var=v_dptr_u)
                    b.assign_imm(offset, _DESC_STRIDE_WORDS * 8)
                    b.assign_imm(ptr, n_peers)
                    b._ext.dowhile_begin("chk_clrd")
                    b.store_gm(v_dptr_u, zeros[0], 2)
                    b.add(v_dptr_u, offset, dst_var=v_dptr_u)
                    b.add(ptr, v_neg_one, dst_var=ptr)
                    b._ext.dowhile_end(ptr, 0, CCU_COND_NE, "chk_clrd")

                if sync_on_complete:
                    b.barrier_all(chs0, slot=CCU_NOTIFY_DONE, mask=1 << num_chunks)
                return

            my_err_base, my_err_tok, err_meta_ptr, cur_err_off, clr_err_off, status_out_ptr = args[base_len:]
            helper = _TrackedEpochHelper(
                b,
                ctx,
                my_err_base=my_err_base,
                my_err_tok=my_err_tok,
                err_meta_ptr=err_meta_ptr,
                cur_err_off=cur_err_off,
                clr_err_off=clr_err_off,
                chs0=chs0,
                stages_per_launch=1,
                exch_base_off=exch_base_off,
                is_chunked=True,
            )
            blk_c = b.block_vars(4)
            la_pay = b.local_addr(src_token)
            ra_pay = b.remote_addr()

            helper.emit_launch_entry()
            _emit_chk_poll_and_agree(b, helper, ctrl, src_base, ready, blk_c)

            double_buf = (n_peers <= 8) and (num_chunks >= 2) and (not use_gm)
            compact_chk = (use_gm or n_peers > 32 or num_channels > 1) and not double_buf
            pay_num_evs, pay_wave_cap = (1, 16) if compact_chk else ctx._wave_params(max(1, n_peers))
            events_pair = (b.events(pay_num_evs), b.events(pay_num_evs) if double_buf else ())
            cap_peers = min(n_peers, pay_wave_cap)
            v_sent_c = (
                [b.var(0) for _ in range(cap_peers)],
                [b.var(0) for _ in range(cap_peers)] if double_buf else [],
            )
            v_it_shd = b.var(0)

            def _emit_one_chunk_lane(ln_idx: int, chunk_idx: int) -> None:
                lane_chs = lanes[ln_idx]
                evs0 = events_pair[0]
                v_sent0 = v_sent_c[0]
                is_tail = chunk_idx == num_chunks - 1
                for w_start in range(0, n_peers, pay_wave_cap):
                    w_end = min(n_peers, w_start + pay_wave_cap)
                    for i in range(w_start, w_end):
                        wi = i - w_start
                        ev = evs0[wi // 16]
                        bit = wi % 16
                        b.assign_imm(v_sent0[wi], 0)
                        b.assign_imm(helper.v_off, shadow_desc_base_off + i * _DESC_STRIDE_WORDS * 8)
                        b.add(my_err_base, helper.v_off, dst_var=v_it_shd)
                        b.load_gm(v_it_shd, blk_c[0], 4)
                        length = blk_c[3] if is_tail else blk_c[2]
                        with b.if_block(length, 0, CCU_COND_NE, f"chunk_put_u{chunk_idx}_{i}"):
                            b.assign_imm(v_sent0[wi], 1)
                            b.set_addr(la_pay, blk_c[0])
                            if not use_gm:
                                d_base, d_tok = v_pdst_base[i], v_pdst_tok[i]
                            else:
                                b.assign_imm(helper.v_off, i * 32)
                                b.add(v_meta_base, helper.v_off, dst_var=helper.v_tmp)
                                b.load_gm(helper.v_tmp, meta_blk[0], 2)
                                d_base, d_tok = meta_blk[0], meta_blk[1]
                            b.add(d_base, blk_c[1], dst_var=helper.v_tmp)
                            b.set_addr(ra_pay, helper.v_tmp, d_tok)
                            b.write_mem(lane_chs[i], ra_pay, la_pay, length, ev, bit)
                            if not is_tail:
                                b.add(blk_c[0], blk_c[2], dst_var=blk_c[0])
                                b.add(blk_c[1], blk_c[2], dst_var=blk_c[1])
                                b.store_gm(v_it_shd, blk_c[0], 2)
                    for i in range(w_start, w_end):
                        wi = i - w_start
                        ev = evs0[wi // 16]
                        bit = wi % 16
                        with b.if_block(v_sent0[wi], 1, CCU_COND_EQ, f"chunk_ack_u{chunk_idx}_{i}"):
                            b.wait_event(ev, 1 << bit)
                b.barrier_all(lane_chs, slot=CCU_NOTIFY_DONE, mask=1 << chunk_idx)
                b.assign_imm(helper.v_off, chunk_idx * _READY_STRIDE_WORDS * 8)
                b.add(ready, helper.v_off, dst_var=helper.v_tmp)
                b.store_gm(helper.v_tmp, helper.v_wire_sent, 1)

            with b.if_block(helper.v_sub_ok, 1, CCU_COND_EQ, label="chk_dma_ok"):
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
                                b.assign_imm(helper.v_off, shadow_desc_base_off + i * _DESC_STRIDE_WORDS * 8)
                                b.add(my_err_base, helper.v_off, dst_var=v_it_shd)
                                b.load_gm(v_it_shd, blk_c[0], 4)
                                length = blk_c[3] if tick == num_chunks - 1 else blk_c[2]
                                with b.if_block(length, 0, CCU_COND_NE, f"chunk_put_{tick}_{i}"):
                                    b.assign_imm(v_sent_cur[i], 1)
                                    b.set_addr(la_pay, blk_c[0])
                                    d_base, d_tok = v_pdst_base[i], v_pdst_tok[i]
                                    b.add(d_base, blk_c[1], dst_var=helper.v_tmp)
                                    b.set_addr(ra_pay, helper.v_tmp, d_tok)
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
                            b.barrier_all(chunk_chs, slot=CCU_NOTIFY_DONE, mask=1 << chunk)
                            b.assign_imm(helper.v_off, chunk * _READY_STRIDE_WORDS * 8)
                            b.add(ready, helper.v_off, dst_var=helper.v_tmp)
                            b.store_gm(helper.v_tmp, helper.v_wire_sent, 1)
                else:
                    for chunk_idx in range(num_chunks):
                        _emit_one_chunk_lane(chunk_idx % num_channels, chunk_idx)

            helper.emit_launch_cursor_writeback()

            if sync_on_complete:
                b.barrier_all(chs0, slot=CCU_NOTIFY_DONE, mask=1 << num_chunks)

            b.store_gm(status_out_ptr, helper.v_agreed_err, 1)

        if not force_split and _estimate_program_xns91(_build_monolithic) < _CANN91_MAX_XNS:
            return _register_checked_program(ctx, "chunked_mailbox", _build_monolithic)

        if not track_peer_status:
            return _register_checked_program(ctx, "chunked_mailbox", _build_monolithic)

        tile_step = max(1, min(16, int(split_tile_peers)))
        total_chk_args = base_len + 6
        handles_c: list[int] = []

        def _build_chk_prep(b: CcuProgramBuilder) -> None:
            amap = b.bind_arg_subset(total_chk_args, [0, 1, 3, *(base_len + k for k in range(5))])
            ctrl, src_base, ready = amap[0], amap[1], amap[3]
            my_err_base, my_err_tok, err_meta_ptr, cur_err_off, clr_err_off = (amap[base_len + k] for k in range(5))
            blk_c = b.block_vars(4)
            helper = _TrackedEpochHelper(
                b,
                ctx,
                my_err_base=my_err_base,
                my_err_tok=my_err_tok,
                err_meta_ptr=err_meta_ptr,
                cur_err_off=cur_err_off,
                clr_err_off=clr_err_off,
                chs0=chs0,
                stages_per_launch=1,
                exch_base_off=exch_base_off,
                is_chunked=True,
            )
            helper.emit_launch_entry()
            _emit_chk_poll_and_agree(b, helper, ctrl, src_base, ready, blk_c)
            helper.emit_launch_cursor_writeback()

            b.assign_imm(helper.v_off, _ERR_SPLIT_STATE_BYTE_OFF)
            b.add(my_err_base, helper.v_off, dst_var=helper.v_dptr)
            b.assign_var(blk_c[0], helper.v_sub_ok)
            b.assign_var(blk_c[1], helper.v_agreed_err)
            b.assign_var(blk_c[2], helper.v_wire_sent)
            b.assign_imm(blk_c[3], 0)
            b.store_gm(helper.v_dptr, blk_c[0], 4)

        handles_c.append(_register_checked_program(ctx, "chunked_mailbox_prep", _build_chk_prep))

        if n_peers > 0:
            for chunk_idx in range(num_chunks):
                ln_idx = chunk_idx % num_channels
                for p0 in range(0, n_peers, tile_step):
                    p1 = min(n_peers, p0 + tile_step)
                    is_last_tile = (p1 == n_peers)

                    def _make_chk_tile(ci: int, ln: int, ps: int, pe: int, last_t: bool):

                        def _build_chk_tile(b: CcuProgramBuilder) -> None:
                            used_ct = [2, base_len + 0]
                            if last_t:
                                used_ct.append(3)
                            if use_gm:
                                used_ct.append(4)
                            else:
                                for pi in range(ps, pe):
                                    used_ct.extend((4 + 2 * pi, 5 + 2 * pi))
                            amap = b.bind_arg_subset(total_chk_args, used_ct)
                            src_token = amap[2]
                            ready = amap[3] if last_t else 0
                            v_meta_base = amap[4] if use_gm else 0
                            my_err_base = amap[base_len + 0]
                            if not use_gm:
                                v_pdst_base = tuple(amap[4 + 2 * pi] for pi in range(ps, pe))
                                v_pdst_tok = tuple(amap[5 + 2 * pi] for pi in range(ps, pe))
                            else:
                                v_pdst_base = v_pdst_tok = ()
                            meta_blk = b.block_vars(2) if use_gm else ()
                            blk_c = b.block_vars(4)
                            st_blk = b.block_vars(4)
                            la_pay = b.local_addr(src_token)
                            ra_pay = b.remote_addr()
                            evs_t = b.events(1)
                            tile_n = pe - ps
                            v_sent_t = [b.var(0) for _ in range(tile_n)]
                            v_off = b.var(0)
                            v_shd = b.var(0)
                            v_tmp = b.var(0)
                            lane_chs = lanes[ln]

                            b.assign_imm(v_off, _ERR_SPLIT_STATE_BYTE_OFF)
                            b.add(my_err_base, v_off, dst_var=v_tmp)
                            b.load_gm(v_tmp, st_blk[0], 4)
                            with b.if_block(st_blk[0], 1, CCU_COND_EQ, label=f"chk_tok_c{ci}_{ps}"):
                                for rel_i in range(tile_n):
                                    pi = ps + rel_i
                                    b.assign_imm(v_sent_t[rel_i], 0)
                                    b.assign_imm(v_off, shadow_desc_base_off + pi * _DESC_STRIDE_WORDS * 8)
                                    b.add(my_err_base, v_off, dst_var=v_shd)
                                    b.load_gm(v_shd, blk_c[0], 4)
                                    length = blk_c[3] if ci == num_chunks - 1 else blk_c[2]
                                    with b.if_block(length, 0, CCU_COND_NE, f"chunk_put_c{ci}_{pi}"):
                                        b.assign_imm(v_sent_t[rel_i], 1)
                                        b.set_addr(la_pay, blk_c[0])
                                        if not use_gm:
                                            d_base, d_tok = v_pdst_base[rel_i], v_pdst_tok[rel_i]
                                        else:
                                            b.assign_imm(v_off, pi * 32)
                                            b.add(v_meta_base, v_off, dst_var=v_tmp)
                                            b.load_gm(v_tmp, meta_blk[0], 2)
                                            d_base, d_tok = meta_blk[0], meta_blk[1]
                                        b.add(d_base, blk_c[1], dst_var=v_tmp)
                                        b.set_addr(ra_pay, v_tmp, d_tok)
                                        b.write_mem(lane_chs[pi], ra_pay, la_pay, length, evs_t[0], rel_i)
                                        if ci + 1 < num_chunks:
                                            b.add(blk_c[0], blk_c[2], dst_var=blk_c[0])
                                            b.add(blk_c[1], blk_c[2], dst_var=blk_c[1])
                                            b.store_gm(v_shd, blk_c[0], 2)
                                for rel_i in range(tile_n):
                                    pi = ps + rel_i
                                    with b.if_block(v_sent_t[rel_i], 1, CCU_COND_EQ, f"chunk_ack_c{ci}_{pi}"):
                                        b.wait_event(evs_t[0], 1 << rel_i)
                                if last_t:
                                    b.barrier_all(lane_chs, slot=CCU_NOTIFY_DONE, mask=1 << ci)
                                    b.assign_imm(v_off, ci * _READY_STRIDE_WORDS * 8)
                                    b.add(ready, v_off, dst_var=v_tmp)
                                    b.store_gm(v_tmp, st_blk[2], 1)

                        return _build_chk_tile

                    handles_c.append(
                        _register_checked_program(
                            ctx,
                            f"chunked_mailbox_tile_c{chunk_idx}_{p0}",
                            _make_chk_tile(chunk_idx, ln_idx, p0, p1, is_last_tile),
                        ))

        def _build_chk_fini(b: CcuProgramBuilder) -> None:
            amap = b.bind_arg_subset(total_chk_args, [base_len + 0, base_len + 5])
            my_err_base, status_out_ptr = amap[base_len + 0], amap[base_len + 5]
            v_off = b.var(_ERR_SPLIT_STATE_BYTE_OFF + 8)
            v_tmp = b.var(0)
            v_err = b.var(0)
            b.add(my_err_base, v_off, dst_var=v_tmp)
            b.load_gm(v_tmp, v_err, 1)
            if sync_on_complete:
                b.barrier_all(chs0, slot=CCU_NOTIFY_DONE, mask=1 << num_chunks)
            b.store_gm(status_out_ptr, v_err, 1)

        handles_c.append(_register_checked_program(ctx, "chunked_mailbox_fini", _build_chk_fini))
        return tuple(handles_c)
