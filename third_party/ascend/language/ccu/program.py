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
"""Pythonic DSL wrapper around Ascend A5 IO-Die CCU program registration APIs."""

from __future__ import annotations

from contextlib import contextmanager

from ._ext import load_ccu_ext

# HCCL / HCOMM CCU Data Types
CCU_DTYPE_INT8 = 0
CCU_DTYPE_INT16 = 1
CCU_DTYPE_INT32 = 2
CCU_DTYPE_FP16 = 3
CCU_DTYPE_FP32 = 4
CCU_DTYPE_INT64 = 5
CCU_DTYPE_UINT64 = 6
CCU_DTYPE_UINT8 = 7
CCU_DTYPE_UINT16 = 8
CCU_DTYPE_UINT32 = 9
CCU_DTYPE_FP64 = 10
CCU_DTYPE_BF16 = 11

# HCCL / HCOMM CCU Reduction Ops
CCU_REDUCE_SUM = 0
CCU_REDUCE_PROD = 1
CCU_REDUCE_MAX = 2
CCU_REDUCE_MIN = 3

# CCU Branch Conditions
CCU_COND_EQ = 0
CCU_COND_NE = 1

# CANN 9.2 exposes four channel notification indices (0..3) per channel.
CCU_NOTIFY_REDUCE_READY = 1
CCU_NOTIFY_P2P_READY = 2
CCU_NOTIFY_DONE = 3


def __getattr__(name: str):
    if name == "TORCH_TO_CCU_DTYPE":
        import torch

        mapping = {
            torch.int8: CCU_DTYPE_INT8,
            torch.uint8: CCU_DTYPE_UINT8,
            torch.int16: CCU_DTYPE_INT16,
            torch.int32: CCU_DTYPE_INT32,
            torch.int64: CCU_DTYPE_INT64,
            torch.float16: CCU_DTYPE_FP16,
            torch.float32: CCU_DTYPE_FP32,
            torch.bfloat16: CCU_DTYPE_BF16,
        }
        globals()["TORCH_TO_CCU_DTYPE"] = mapping
        return mapping
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class CcuProgramBuilder:
    """Ergonomic instruction builder for ``HcommCcuKernelRegister`` callbacks.

    Hardware invariants enforced/encouraged by this builder on Ascend A5:
      1. ``CcuWriteMemToMemReduce`` takes ``nbytes`` in **BYTES** (not element count).
      2. Each ``CcuEvent`` handle allocated via ``event()`` / ``events(k)`` carries a
         16-bit completion mask (``bit_index`` ``0..15``). For ``> 16`` concurrent
         peers or slices, allocate multiple ``CcuEvent`` handles (up to ``32`` per
         kernel = ``512`` event bits) and/or drain in pipelined waves rather than
         serializing ``wait_event`` per slice.
      3. Coherent-L2 flag addresses polled via ``spin_wait_l2_flag`` should be 64-byte
         cacheline aligned.
    """

    def __init__(self, ext=None):
        self._ext = load_ccu_ext() if ext is None else ext
        self._lbl_seq = 0

    def _next_label(self, prefix: str = "lbl") -> str:
        self._lbl_seq += 1
        return f"{prefix}_{self._lbl_seq}"

    def var(self, imm: int | None = None) -> int:
        v = self._ext.var_alloc()
        if imm is not None:
            self._ext.var_assign_imm(v, int(imm))
        return v

    def block_vars(self, count: int) -> tuple[int, ...]:
        return self._ext.block_var_alloc(int(count))

    def arg(self, index: int) -> int:
        v = self._ext.var_alloc()
        self._ext.load_arg(v, int(index))
        return v

    def args(self, count: int) -> tuple[int, ...]:
        return tuple(self.arg(i) for i in range(count))

    def bind_arg_subset(self, total_args: int, used_indices: list[int] | tuple[int, ...]) -> dict[int, int]:
        """Load ``0 .. total_args - 1`` in ascending order, sharing one sink XN across unused indices."""
        used_map: dict[int, int] = {int(idx): self._ext.var_alloc() for idx in dict.fromkeys(used_indices)}
        sink_var: int | None = self._ext.var_alloc() if len(used_map) < int(total_args) else None
        for idx in range(int(total_args)):
            dst = used_map.get(idx)
            if dst is None:
                assert sink_var is not None
                dst = sink_var
            self._ext.load_arg(dst, idx)
        return used_map

    def event(self) -> int:
        return self._ext.event_alloc()

    def events(self, count: int) -> tuple[int, ...]:
        """Allocate ``count`` 16-bit ``CcuEvent`` (``CKE``) handles (``16 * count`` event bits)."""
        return tuple(self.event() for _ in range(int(count)))

    def local_addr(self, token_var: int | None = None) -> tuple[int, int, int]:
        addr = self._ext.local_addr_alloc()
        if token_var is not None:
            self._ext.var_assign_var(addr[2], token_var)
        return addr

    def remote_addr(self, token_var: int | None = None) -> tuple[int, int, int]:
        addr = self._ext.remote_addr_alloc()
        if token_var is not None:
            self._ext.var_assign_var(addr[2], token_var)
        return addr

    def assign_imm(self, dst_var: int, imm: int) -> None:
        self._ext.var_assign_imm(dst_var, int(imm))

    def assign_var(self, dst_var: int, src_var: int) -> None:
        self._ext.var_assign_var(dst_var, src_var)

    def add(self, lhs_var: int, rhs_var: int, dst_var: int | None = None) -> int:
        out = self.var() if dst_var is None else dst_var
        self._ext.var_add(out, lhs_var, rhs_var)
        return out

    def set_addr(self, addr_tuple: tuple[int, int, int], ptr_var: int, token_var: int | None = None) -> None:
        self._ext.addr_assign_var(addr_tuple[1], ptr_var)
        if token_var is not None:
            self._ext.var_assign_var(addr_tuple[2], token_var)

    def load_gm(self, addr_var: int, dst_var: int, count: int = 1) -> None:
        self._ext.load_gm(addr_var, dst_var, int(count))

    def store_gm(self, addr_var: int, src_var: int, count: int = 1) -> None:
        self._ext.store_gm(addr_var, src_var, int(count))

    def write_mem(
        self,
        channel: int,
        remote_addr: tuple[int, int, int],
        local_addr: tuple[int, int, int],
        nbytes_var: int,
        event: int,
        bit_index: int,
    ) -> int:
        if not (0 <= bit_index < 16):
            raise ValueError(f"CCU event bit_index must be in [0, 15], got {bit_index}")
        mask = 1 << bit_index
        self._ext.write_mem(channel, remote_addr[0], local_addr[0], nbytes_var, event, mask)
        return mask

    def write_reduce(
        self,
        channel: int,
        remote_addr: tuple[int, int, int],
        local_addr: tuple[int, int, int],
        nbytes_var: int,
        dtype_code: int,
        reduce_op: int,
        event: int,
        bit_index: int,
    ) -> int:
        if not (0 <= bit_index < 16):
            raise ValueError(f"CCU event bit_index must be in [0, 15], got {bit_index}")
        mask = 1 << bit_index
        self._ext.write_reduce(channel, remote_addr[0], local_addr[0], nbytes_var, int(dtype_code), int(reduce_op),
                               event, mask)
        return mask

    def wait_event(self, event: int, bitmask: int) -> None:
        if bitmask != 0:
            self._ext.event_wait(event, int(bitmask))

    def notify_record(self, channel: int, slot: int = CCU_NOTIFY_DONE, val: int = 1) -> None:
        self._ext.notify_record(channel, int(slot), int(val))

    def notify_wait(self, channel: int, slot: int = CCU_NOTIFY_DONE, val: int = 1) -> None:
        self._ext.notify_wait(channel, int(slot), int(val))

    def barrier_all(self, channels: tuple[int, ...] | list[int], slot: int = CCU_NOTIFY_DONE, mask: int = 1) -> None:
        mask_i = int(mask)
        if not (1 <= mask_i <= 0xFFFF):
            raise ValueError(f"CCU notify mask must be in [1, 0xFFFF], got {mask}")
        for ch in channels:
            self._ext.notify_record(ch, int(slot), mask_i)
        for ch in channels:
            self._ext.notify_wait(ch, int(slot), mask_i)

    @contextmanager
    def if_block(self, var: int, imm: int, cond: int = CCU_COND_EQ, label: str | None = None):
        lbl = label or self._next_label("if")
        self._ext.if_begin(var, int(imm), int(cond), lbl)
        try:
            yield
        finally:
            self._ext.if_end(lbl)

    def spin_wait_l2_flag(
        self,
        flag_ptr_var: int,
        timeout_iters: int = 50_000_000,
        reset_to_zero: bool = True,
    ) -> int:
        """Spin in IO-Die CCU hardware until ``*flag_ptr_var != 0`` via coherent L2.

        Returns ``v_flag`` (``1`` on normal producer wakeup, ``2`` if ``timeout_iters``
        expired). When ``reset_to_zero`` is True, normal wakeup resets ``*flag_ptr_var``
        to ``0`` while a timeout writes ``2`` back to ``*flag_ptr_var`` so host error
        checks can distinguish timeout from normal completion.
        """
        v_flag = self.var(0)
        v_cnt = self.var(0)
        v_one = self.var(1)
        spin_lbl = self._next_label("l2spin")
        tmo_lbl = self._next_label("l2tmo")

        self._ext.dowhile_begin(spin_lbl)
        self.load_gm(flag_ptr_var, v_flag, 1)
        self.add(v_cnt, v_one, dst_var=v_cnt)
        with self.if_block(v_flag, 0, CCU_COND_EQ, label=self._next_label("l2chk")):
            with self.if_block(v_cnt, int(timeout_iters), CCU_COND_EQ, label=tmo_lbl):
                self.assign_imm(v_flag, 2)
        self._ext.dowhile_end(v_flag, 0, CCU_COND_EQ, spin_lbl)

        if reset_to_zero:
            v_zero = self.var(0)
            v_two = self.var(2)
            with self.if_block(v_flag, 1, CCU_COND_EQ, label=self._next_label("l2ok")):
                self.store_gm(flag_ptr_var, v_zero, 1)
            with self.if_block(v_flag, 2, CCU_COND_EQ, label=self._next_label("l2err")):
                self.store_gm(flag_ptr_var, v_two, 1)
        return v_flag


def register_ccu_program(ins_handle: int, name: str, build_fn, die_id: int = 1, ext=None) -> int:
    """Compile and register a CCU program built with ``CcuProgramBuilder``."""
    active_ext = load_ccu_ext() if ext is None else ext

    def _cb():
        builder = CcuProgramBuilder(ext=active_ext)
        build_fn(builder)
        return 0

    return active_ext.register_program(int(ins_handle), int(die_id), str(name), _cb)
