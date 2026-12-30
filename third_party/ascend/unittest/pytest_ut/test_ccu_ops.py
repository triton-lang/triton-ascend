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
"""Unit and multi-rank hardware tests for native Ascend A5 IO-Die CCU operators."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import pytest
import torch
import torch.distributed as dist
import triton
import triton.language as tl

try:
    import triton.language.extra.ccu as ccu
    from triton.language.extra.cann import ccu as cann_ccu
except ImportError:
    _ASCEND_LANG_ROOT = Path(__file__).resolve().parents[2] / "language"
    if str(_ASCEND_LANG_ROOT) not in sys.path:
        sys.path.insert(0, str(_ASCEND_LANG_ROOT))
    import ccu  # type: ignore[no-redef]
    cann_ccu = ccu


class _RecordingMockExt:
    """In-memory mock CCU C-extension verifying DSL bytecode emission without NPU hardware."""

    def __init__(self, has_rec: bool = True):
        self._next_id = 100
        self._has_rec = has_rec
        self.ops: list[tuple] = []
        self.programs: list[list[tuple]] = []
        self.launches: list[tuple] = []

    def has_record_event(self) -> bool:
        return self._has_rec

    def _alloc(self, kind: str) -> int:
        self._next_id += 1
        self.ops.append((kind, self._next_id))
        return self._next_id

    def var_alloc(self) -> int:
        return self._alloc("var")

    def block_var_alloc(self, count: int) -> tuple[int, ...]:
        return tuple(self._alloc("bvar") for _ in range(count))

    def event_alloc(self) -> int:
        return self._alloc("event")

    def local_addr_alloc(self) -> tuple[int, int, int]:
        return (self._alloc("la_h"), self._alloc("la_ptr"), self._alloc("la_tok"))

    def remote_addr_alloc(self) -> tuple[int, int, int]:
        return (self._alloc("ra_h"), self._alloc("ra_ptr"), self._alloc("ra_tok"))

    def var_assign_imm(self, v: int, imm: int) -> None:
        self.ops.append(("assign_imm", v, imm))

    def var_assign_var(self, dst: int, src: int) -> None:
        self.ops.append(("assign_var", dst, src))

    def var_add(self, dst: int, a: int, b: int) -> None:
        self.ops.append(("add", dst, a, b))

    def load_arg(self, v: int, idx: int) -> None:
        self.ops.append(("load_arg", v, idx))

    def load_gm(self, addr: int, dst: int, count: int = 1) -> None:
        self.ops.append(("load_gm", addr, dst, count))

    def store_gm(self, addr: int, src: int, count: int = 1) -> None:
        self.ops.append(("store_gm", addr, src, count))

    def addr_assign_var(self, slot: int, v: int) -> None:
        self.ops.append(("addr_assign", slot, v))

    def event_wait(self, ev: int, mask: int) -> None:
        self.ops.append(("event_wait", ev, mask))

    def notify_record(self, ch: int, slot: int = 3, val: int = 1) -> None:
        self.ops.append(("notify_record", ch, slot, val))

    def notify_wait(self, ch: int, slot: int = 3, val: int = 1) -> None:
        self.ops.append(("notify_wait", ch, slot, val))

    def write_mem(self, ch: int, ra: int, la: int, nbytes_var: int, ev: int, mask: int) -> None:
        self.ops.append(("write_mem", ch, ra, la, nbytes_var, ev, mask))

    def write_reduce(self, ch: int, ra: int, la: int, nbytes_var: int, dt: int, op: int, ev: int, mask: int) -> None:
        self.ops.append(("write_reduce", ch, ra, la, nbytes_var, dt, op, ev, mask))

    def if_begin(self, v: int, imm: int, cond: int, lbl: str) -> None:
        self.ops.append(("if_begin", v, imm, cond, lbl))

    def if_end(self, lbl: str) -> None:
        self.ops.append(("if_end", lbl))

    def dowhile_begin(self, lbl: str) -> None:
        self.ops.append(("dowhile_begin", lbl))

    def dowhile_end(self, v: int, imm: int, cond: int, lbl: str) -> None:
        self.ops.append(("dowhile_end", v, imm, cond, lbl))

    def register_program(self, ins_handle: int, die_id: int, name: str, cb) -> int:
        start_idx = len(self.ops)
        rc = cb()
        assert rc == 0
        self.programs.append(list(self.ops[start_idx:]))
        self.ops.append(("registered", ins_handle, die_id, name))
        return 777 + len(self.programs) - 1

    def launch(self, th: int, kh: int, args, ev_ptr: int = 0, stream_ptr: int = 0) -> bool:
        self.launches.append((th, kh, tuple(args), ev_ptr, stream_ptr))
        return bool(ev_ptr and stream_ptr and self._has_rec)


class _MockMailboxCtx:
    """Lightweight mock CcuContext for testing mailbox program generation at large rank counts."""

    def __init__(self, world_size: int, max_events_per_wave: int = 4, has_rec: bool = True):
        self.world_size = world_size
        self.rank = 0
        self.n_peers = world_size - 1
        self.ordered_peers = list(range(1, world_size))
        self._max_events_per_wave = max_events_per_wave
        self._max_inline_peers = 31
        self.ext = _RecordingMockExt(has_rec=has_rec)
        self.ins_handle = 11
        self.thread_handle = 22
        self.device_index = 0
        self.ccu_stream = object()
        self._ccu_stream_ptr = 999
        self._flush_host_task_queue = None
        self._has_c_record_event = has_rec
        self._events_since_flush = 0
        self._pending_event_recycle = []
        self._prog_seq = 0

    def _wave_params(self, total_items: int) -> tuple[int, int]:
        num_evs = min(self._max_events_per_wave, max(1, (total_items + 15) // 16))
        return num_evs, num_evs * 16

    def get_channel_lanes(self, num_lanes: int = 1) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(1000 * ln + i for i in range(self.n_peers)) for ln in range(num_lanes))

    def register_program(self, base_name: str, build_fn) -> int:
        self._prog_seq += 1
        return ccu.register_ccu_program(self.ins_handle, f"{base_name}_{self._prog_seq}", build_fn, ext=self.ext)


def test_ccu_exports_and_jit_extension():
    """Verify native package exports, lazy framework isolation, ABI layout metadata, and C++17 JIT build."""
    import subprocess

    lazy_check = """
import importlib.abc
import sys

class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('torch', 'torch_npu', 'acl', 'mindspore'):
            raise AssertionError('eagerly imported ' + name)

sys.meta_path.insert(0, NoFramework())
import ccu as local_ccu
assert hasattr(local_ccu, '__all__')
from ccu import CcuProgramBuilder, CCU_DTYPE_FP16, compute_ready_base_word, put
assert CCU_DTYPE_FP16 == 3 and compute_ready_base_word(16) == 72 and compute_ready_base_word(17) == 80
try:
    import triton
    from triton.language.extra.cann import ccu as installed_ccu
    assert hasattr(installed_ccu, '__all__')
except ImportError:
    pass
assert not ({'torch', 'torch_npu', 'acl', 'mindspore'} & sys.modules.keys())
"""
    lang_dir = str(Path(__file__).resolve().parents[2] / "language")
    existing_pypath = os.environ.get("PYTHONPATH", "")
    merged_pypath = f"{lang_dir}:{existing_pypath}" if existing_pypath else lang_dir
    env = dict(os.environ, PYTHONPATH=merged_pypath)
    subprocess.run([sys.executable, "-c", lazy_check], check=True, env=env, timeout=30)

    assert cann_ccu is ccu
    for sym in (
            "all_gather",
            "reduce_scatter",
            "all_reduce",
            "all_to_all",
            "all_to_all_v_gm",
            "all_to_all_reduce",
            "allgather_matmul",
            "matmul_reduce_scatter",
            "moe_shared_expert_overlap",
            "CcuContext",
            "CcuPipelinedMailbox",
            "CcuProgramBuilder",
            "READY_ERROR_SENTINEL",
            "READY_STRIDE",
            "MAX_CCU_WRITE_BYTES",
            "plan_chunk_bytes",
            "plan_chunk_rows",
            "put",
            "putmem_nbi",
            "commit",
            "is_ccu_available",
    ):
        assert hasattr(ccu, sym), f"Missing public symbol ccu.{sym}"

    assert ccu.CCU_NOTIFY_REDUCE_READY in range(4)
    assert ccu.CCU_NOTIFY_P2P_READY in range(4)
    assert ccu.CCU_NOTIFY_DONE in range(4)

    ext = ccu.load_ccu_ext()
    assert isinstance(ext.has_hcomm_symbols(), bool)
    assert isinstance(ext.has_record_event(), bool)
    abi = ext.abi_layout_info()
    assert abi["raw_link_bytes"] == 464
    assert abi["raw_link_local_p2p_offset"] == 16
    assert abi["raw_link_remote_p2p_offset"] == 176
    assert abi["p2p_link_info_bytes"] == 160
    assert abi["raw_link_protocol_offset"] == 336
    assert abi["channel_desc_bytes"] == 496
    assert abi["channel_desc_notify_num_offset"] == 344
    assert abi["ubc_ctp_protocol"] == 4


def test_ccu_program_builder_and_mailbox_layout():
    """Verify mailbox chunk bounds, >16-peer chunked & multi-wave programs, timeout guards, and fallback event record."""
    assert ccu.compute_ready_base_word(1) == 72
    assert ccu.compute_ready_base_word(16) == 72
    assert ccu.compute_ready_base_word(17) == 80
    assert ccu.compute_ready_base_word(18) == 80
    for slices in (17, 31, 36, 48, 127):
        rbw = ccu.compute_ready_base_word(slices)
        assert rbw >= 8 + slices * 4
        assert (rbw * 8) % 64 == 0

    # Tail chunk size validation (#10) + small dynamic transfer planning:
    mib = 1024 * 1024
    assert ccu.plan_chunk_bytes(512 * mib, 2, 256 * mib) == (256 * mib, 256 * mib)
    assert ccu.plan_chunk_bytes(16, 7) == (2, 4)
    assert ccu.plan_chunk_bytes(5, 8) == (0, 5)
    assert ccu.plan_chunk_bytes(0, 4, 128) == (0, 0)
    with pytest.raises(ValueError):
        ccu.plan_chunk_bytes(512 * mib, 2, 128 * mib)
    with pytest.raises(ValueError):
        ccu.plan_chunk_bytes(600 * mib, 2)

    assert ccu.plan_chunk_rows(32768, 6144, 64, 4) == (8192, 4)
    step_big, n_big = ccu.plan_chunk_rows(131072, 6144, 64, 4)
    assert n_big == 4 and step_big * 6144 <= ccu.MAX_CCU_WRITE_BYTES

    # Chunked mailbox event-bit scaling & dynamic ready_base_word across 17, 18, 65, 66 ranks
    for ws in (17, 18, 65, 66):
        mctx = _MockMailboxCtx(world_size=ws, max_events_per_wave=4)
        kh = ccu.CcuPipelinedMailbox._register_chunked_kernel(mctx, 2, True, False, 1, 128)
        assert kh == 777
        if_labels = [op[4] for op in mctx.ext.ops if op[0] == "if_begin"]
        assert "chk_tmo_st" in if_labels and "chk_ld_0" in if_labels
        one_word_loads = [idx for idx, op in enumerate(mctx.ext.ops) if op[0] == "load_gm" and op[3] == 1]
        epoch_load_idx = one_word_loads[1]
        off_op, add_op, ld_op = mctx.ext.ops[epoch_load_idx - 2:epoch_load_idx + 1]
        assert (off_op[0], add_op[0]) == ("assign_imm", "add")
        assert (off_op[1], add_op[1]) == (add_op[3], ld_op[1])
        assert off_op[2] // 8 == ccu.compute_ready_base_word(ws - 1)

    # Final allowed poll (spin_timeout_iters=1) must not overwrite a valid wakeup
    def _replay_first_spin(ops: list[tuple], flag_val: int) -> int:
        regs: dict[int, int] = {}
        labels = {op[-1]: i for i, op in enumerate(ops) if op[0] in ("if_end", "dowhile_begin")}
        pc = 0
        for _ in range(1000):
            code, *a = ops[pc]
            if code == "assign_imm":
                regs[a[0]] = a[1]
            elif code == "add":
                regs[a[0]] = regs[a[1]] + regs[a[2]]
            elif code == "load_gm":
                regs[a[1]] = flag_val
            elif code in ("if_begin", "dowhile_end"):
                eq = regs[a[0]] == a[1]
                cond = eq if a[2] == ccu.CCU_COND_EQ else (not eq)
                if code == "dowhile_end" and not cond:
                    return regs[a[0]]
                if cond == (code == "dowhile_end"):
                    pc = labels[a[3]]
            pc += 1
        raise AssertionError("spin loop did not terminate")

    for chunks_probe in (1, 2):
        pctx = _MockMailboxCtx(world_size=2)
        if chunks_probe == 1:
            ccu.CcuPipelinedMailbox._register_sidecar_kernel(pctx, 1, 72, 136, False, True, 1, True, 1, False, False, 1)
        else:
            ccu.CcuPipelinedMailbox._register_chunked_kernel(pctx, 2, True, True, 1, 1)
        assert _replay_first_spin(pctx.ext.ops, 0) == 2
        assert _replay_first_spin(pctx.ext.ops, 1) == 1

    # Multi-wave event recycling (#20): max_events_per_wave=1 with 17 slices AND default 4 events with 65 slices
    for max_evs, slots in ((1, 17), (4, 65)):
        mctx_w = _MockMailboxCtx(world_size=2, max_events_per_wave=max_evs)
        rbw = ccu.compute_ready_base_word(slots)
        csw = rbw + max(8, slots) * 8
        kh_w = ccu.CcuPipelinedMailbox._register_sidecar_kernel(mctx_w, slots, rbw, csw, False, True, 1, True, 1, False,
                                                                False, 128)
        assert kh_w == 777
        if_labels_w = [op[4] for op in mctx_w.ext.ops if op[0] == "if_begin"]
        assert any(lbl.startswith("mb_ok_") for lbl in if_labels_w)

    # Fallback when C++ aclrtRecordEvent is absent (#9): must launch ONCE and record event in Python
    class _FakeEvent:

        def __init__(self, ptr: int = 555):
            self.npu_event = ptr
            self.recorded_on: list = []

        def record(self, stream) -> None:
            self.recorded_on.append(stream)

        def query(self) -> bool:
            return True

    fake_ctx = ccu.CcuContext.__new__(ccu.CcuContext)
    fake_ctx.ext = _RecordingMockExt(has_rec=False)
    fake_ctx.thread_handle = 33
    fake_ctx.device_index = 0
    fake_ctx.ccu_stream = "mock_ccu_stream"
    fake_ctx._ccu_stream_ptr = 888
    fake_ctx._flush_host_task_queue = None
    fake_ctx._has_c_record_event = False
    fake_ctx._events_since_flush = 0
    fake_ev = _FakeEvent(ptr=555)
    fake_ctx._free_events = [(fake_ev, 555)]
    fake_ctx._pending_event_recycle = []

    work = fake_ctx.launch_and_record(777, (1, 2, 3))
    assert len(fake_ctx.ext.launches) == 1
    assert fake_ev.recorded_on == ["mock_ccu_stream"]
    del work

    # Multi-stage prelaunch start-index bounds check (#14)
    fake_mb = ccu.CcuPipelinedMailbox.__new__(ccu.CcuPipelinedMailbox)
    fake_mb.ctx = fake_ctx
    fake_mb.num_stages = 4
    fake_mb.stages_per_launch = 2
    fake_mb._stage_args = [(0, ), (1, ), (2, ), (3, )]
    fake_mb._kernel_handle = 777
    fake_ctx._free_events = [(_FakeEvent(556), 556)]
    assert fake_mb.prelaunch(2) is not None
    with pytest.raises(ValueError):
        fake_mb.prelaunch(3)
    with pytest.raises(ValueError):
        fake_mb.prelaunch(7)
    with pytest.raises(ValueError):
        fake_mb.prelaunch(-1)

    # Retained CcuWork status isolation across stage-ring wraparound (host mock)
    class _MockHeader:

        def __init__(self):
            self.words = [0] * 8

        def cpu(self):
            return self

        def __getitem__(self, key):
            if isinstance(key[0], slice):
                return self
            from types import SimpleNamespace

            return SimpleNamespace(item=lambda: self.words[key[1]])

        def __setitem__(self, key, val):
            self.words[key[1]] = val

    class _SyncFakeEvent(_FakeEvent):

        def synchronize(self) -> None:
            return None

    fake_ctx._free_events = [(_SyncFakeEvent(601), 601), (_SyncFakeEvent(602), 602)]
    wrap_mb = ccu.CcuPipelinedMailbox.__new__(ccu.CcuPipelinedMailbox)
    wrap_mb.ctx = fake_ctx
    wrap_mb.num_stages = 2
    wrap_mb.stages_per_launch = 1
    wrap_mb.spin_timeout_iters = 10
    wrap_mb._stage_args = [(0, ), (1, )]
    wrap_mb._kernel_handle = 777
    wrap_mb.ctrl_tensor = _MockHeader()
    first_w = wrap_mb.prelaunch(0)
    second_w = wrap_mb.prelaunch(2)
    wrap_mb.ctrl_tensor.words[5] = 2  # STATUS_TIMEOUT on second launch
    assert first_w is not None and second_w is not None
    first_w.synchronize()  # must NOT consume or clear second_w's timeout
    with pytest.raises(TimeoutError):
        second_w.synchronize()
    with pytest.raises(TimeoutError):
        second_w.synchronize()  # idempotent on repeated synchronize()

    # Mocked collective buffer re-registration & per-context cache isolation
    from unittest.mock import patch

    class _MockBuf:

        def data_ptr(self) -> int:
            return id(self)

        def numel(self) -> int:
            return 8

        def element_size(self) -> int:
            return 2

    def _mock_ctx(r: int, ws: int):
        c = ccu.CcuContext.__new__(ccu.CcuContext)
        c._ctx_uid = 10_000 + ws * 100 + r
        c.rank = r
        c.world_size = ws
        c.parent_group = (r, ws)
        c._cache_generation = 0
        c._named_buffers = {}
        c.tensor_ptr_and_token = lambda t: (t.data_ptr(), 321)
        return c

    callers: list[int] = []
    world_ctxs = [_mock_ctx(i, 4) for i in range(4)]
    sub_ctxs = [_mock_ctx(i, 2) for i in range(2)]
    bufs = [_MockBuf() for _ in range(4)]

    def _fake_gather(out, handle, group=None):
        callers.append(group[0])
        out[:] = [(b.data_ptr(), 321) for b in bufs[:len(out)]]

    with patch.object(dist, "all_gather_object", side_effect=_fake_gather):
        for c, b in zip(world_ctxs, bufs):
            c.register_buffer("dst", b)
        assert callers == [0, 1, 2, 3]
        callers.clear()
        bufs[1] = _MockBuf()  # replace buffer on rank 1 only, then re-register collectively
        for c, b in zip(world_ctxs, bufs):
            c.register_buffer("dst", b)
        assert callers == [0, 1, 2, 3], "all ranks must exchange handles during re-registration"
        # Registering the same tensors in a subgroup must NOT corrupt WORLD registered handles or break collective agreement
        for c, b in zip(sub_ctxs, bufs[:2]):
            c.register_buffer("subdst", b)
        for c in world_ctxs:
            assert c.get_registered_handles("dst") == [(b.data_ptr(), 321) for b in bufs]
        callers.clear()
        for c, b in zip(world_ctxs, bufs):
            c.exchange_tensor_handles(b)
        assert callers in ([], [0, 1, 2, 3]), "WORLD must agree on collective handle exchange"
        # Conversely, a buffer registered ONLY on subgroup must NOT cause partial cache hits on WORLD
        sub_only_bufs = [_MockBuf() for _ in range(4)]
        for c, b in zip(sub_ctxs, sub_only_bufs[:2]):
            c.register_buffer("sub_only", b)
        callers.clear()
        for c, b in zip(world_ctxs, sub_only_bufs):
            c.exchange_tensor_handles(b)
        assert callers == [0, 1, 2, 3], "subgroup-only registration must not partially cache in WORLD"

    # Ambiguous named registrations sharing a buffer on rank 0 must not misroute to wrong peer buffer
    amb_ctxs = [_mock_ctx(r, 2) for r in range(2)]
    set_a = [_MockBuf(), _MockBuf()]
    set_b = [set_a[0], _MockBuf()]
    for reg_name, grp in (("A", set_a), ("B", set_b)):

        def _amb_gather(out, handle, group=None, _grp=grp):
            out[:] = [(x.data_ptr(), 321) for x in _grp]

        with patch.object(dist, "all_gather_object", side_effect=_amb_gather):
            for c, loc in zip(amb_ctxs, grp):
                c.register_buffer(reg_name, loc)
    with patch.object(
            dist, "all_gather_object",
            side_effect=lambda out, handle, group=None: out.__setitem__(slice(None), [(x.data_ptr(), 321)
                                                                                      for x in set_a])):
        agreed_a = [c.exchange_tensor_handles(loc) for c, loc in zip(amb_ctxs, set_a)]
    assert agreed_a[0][1][0] == set_a[1].data_ptr()

    # Collective cache invariants (R4):
    #   1) Asymmetric rank-local `get_workspace` on rank 0 + unregistered tensor on rank 1 must never deadlock
    #   2) `clear_caches()` must strip registration eligibility across cache generations
    #   3) Equal handles with distinct Python view objects (`B=A` vs `B=A.view_as(A)`) must hit slice cache in lockstep
    #   4) Resizing storage `(4, 64) -> (8, 32) -> (4, 32)` on the same pointer must not return stale `(2, 64)` views
    from importlib import import_module
    from types import SimpleNamespace
    _cached_row_slice = import_module(".ops", ccu.__name__)._cached_row_slice

    class _ShapedBuf:

        def __init__(self, ptr: int, rows: int = 4, cols: int = 64):
            self._ptr = ptr
            self.shape = (rows, cols)

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            return self.shape[0] * self.shape[1]

        def element_size(self) -> int:
            return 2

        def __getitem__(self, sel):
            return _ShapedBuf(self._ptr + sel.start * self.shape[1] * 2, sel.stop - sel.start, self.shape[1])

        def record_stream(self, s) -> None:
            return None

    def _exch_pair(ctxs_pair, bufs_pair, reg_name=None):
        who: list[int] = []

        def _g(out, h, group=None):
            who.append(group[0])
            out[:] = [(v.data_ptr(), 321) for v in bufs_pair]

        with patch.object(dist, "all_gather_object", side_effect=_g):
            for c_i, t_i in zip(ctxs_pair, bufs_pair):
                if reg_name is not None:
                    c_i.register_buffer(reg_name, t_i)
                else:
                    c_i.exchange_tensor_handles(t_i)
        return who

    ws_pair = [_mock_ctx(0, 2), _mock_ctx(1, 2)]
    for idx_r, c_ws in enumerate(ws_pair):
        c_ws.device_index = idx_r
        c_ws.device = f"npu:{idx_r}"
        c_ws._workspaces = {}
        c_ws.ext = SimpleNamespace(clear_token_cache=lambda: None)
    with patch.object(torch, "empty", side_effect=lambda *a, **k: _ShapedBuf(1024)), patch.object(
            torch.npu, "current_stream",
            return_value=SimpleNamespace(npu_stream=17)), patch.object(torch.npu, "Event", side_effect=object):
        asym_ws_dsts = [ws_pair[0].get_workspace("ag_mm_buf", (4, 64), torch.bfloat16), _ShapedBuf(2048)]
        assert _exch_pair(ws_pair, asym_ws_dsts) == [0, 1]
        assert _exch_pair(ws_pair, asym_ws_dsts) == [0, 1]

    clr_a = [_ShapedBuf(1024), _ShapedBuf(2048)]
    assert _exch_pair(ws_pair, clr_a, "A") == [0, 1]
    for c_ws in ws_pair:
        c_ws.clear_caches()
    clr_dsts = [clr_a[0], _ShapedBuf(4096)]
    assert _exch_pair(ws_pair, clr_dsts) == [0, 1]
    assert _exch_pair(ws_pair, clr_dsts) == [0, 1]

    vw_a = [_ShapedBuf(1024), _ShapedBuf(2048)]
    vw_b = [vw_a[0], _ShapedBuf(2048)]
    assert _exch_pair(ws_pair, vw_a, "A") == [0, 1]
    assert _exch_pair(ws_pair, vw_b, "B") == [0, 1]
    v_slices_a = [_cached_row_slice(t, r * 2, (r + 1) * 2) for r, t in enumerate(vw_a)]
    v_slices_b = [_cached_row_slice(t, r * 2, (r + 1) * 2) for r, t in enumerate(vw_b)]
    assert _exch_pair(ws_pair, v_slices_a) == [0, 1]
    assert _exch_pair(ws_pair, v_slices_b) in ([], [0, 1])

    rsz_a = [_ShapedBuf(1024), _ShapedBuf(2048)]
    for rows_s, cols_s in ((4, 64), (8, 32), (4, 32)):
        for t_s in rsz_a:
            t_s.shape = (rows_s, cols_s)
        _exch_pair(ws_pair, rsz_a, "A")
        assert _cached_row_slice(rsz_a[0], 0, rows_s // 2).shape == (rows_s // 2, cols_s)

    # R5 cache agreement:
    #   5) Registering top/bottom sub-slices separately must never misroute or deadlock anonymous parent slices
    #   6) Singleton-dimension stride variations ((4, 1) with stride (1, 1) vs (1, 4)) must agree symmetrically
    ws_pair[0].clear_caches()
    ws_pair[1].clear_caches()
    halves_g = [_ShapedBuf(1024, 4, 64), _ShapedBuf(2048, 4, 64)]
    assert _exch_pair(ws_pair, [t[0:2] for t in halves_g], "top") == [0, 1]
    one_half_inboxes = [_cached_row_slice(t, 2 * r, 2 * r + 2) for r, t in enumerate(halves_g)]
    assert _exch_pair(ws_pair, one_half_inboxes) == [0, 1]
    assert _exch_pair(ws_pair, [t[2:4] for t in halves_g], "bottom") == [0, 1]
    both_half_inboxes = [_cached_row_slice(t, 2 * r, 2 * r + 2) for r, t in enumerate(halves_g)]
    exp_inboxes = [(t.data_ptr(), 321) for t in both_half_inboxes]
    with patch.object(dist, "all_gather_object",
                      side_effect=lambda out, h, group=None: out.__setitem__(slice(None), exp_inboxes)):
        got_half_h = [c_i.exchange_tensor_handles(t_i) for c_i, t_i in zip(ws_pair, both_half_inboxes)]
    assert [got_half_h[0][1][0], got_half_h[1][0][0]] == [exp_inboxes[1][0], exp_inboxes[0][0]]

    ws_pair[0].clear_caches()
    ws_pair[1].clear_caches()
    sing_a = [_ShapedBuf(1024, 4, 1), _ShapedBuf(2048, 4, 1)]
    for t_sg in sing_a:
        t_sg.stride = lambda: (1, 1)  # type: ignore[attr-defined]
    sing_b = [sing_a[0], _ShapedBuf(2048, 4, 1)]
    sing_b[1].stride = lambda: (1, 4)  # type: ignore[attr-defined]
    assert _exch_pair(ws_pair, sing_a, "A") == [0, 1]
    assert _exch_pair(ws_pair, sing_b, "B") == [0, 1]
    assert _exch_pair(ws_pair, [_cached_row_slice(t, 2 * r, 2 * r + 2) for r, t in enumerate(sing_a)]) == [0, 1]
    assert _exch_pair(ws_pair, [_cached_row_slice(t, 2 * r, 2 * r + 2) for r, t in enumerate(sing_b)]) in ([], [0, 1])

    # Subgroup communicator reuse must reach collective agreement across ranks when query_ccu_ins fails on one rank
    sg_ctx_mod = import_module(".context", ccu.__name__)

    class _SgChoice(Exception):
        pass

    class _FakeAgree:

        def __init__(self, shared_box):
            self._box = shared_box
            self._val = 0

        def fill_(self, v: int):
            self._val = int(v)
            return self

        def item(self) -> int:
            return self._box[0]

    sg_choices: list[str] = []
    for fail_rank1 in (True, False):
        sg_choices.clear()
        shared_sum = [1 if fail_rank1 else 2]
        for r_sg in (0, 1):

            def _q_ins(_comm, _r=r_sg, _fail=fail_rank1):
                if _fail and _r == 1:
                    raise RuntimeError("CCU unavailable on rank 1")
                return 456

            def _fake_new_group(ranks=None, backend=None, pg_options=None, use_local_synchronization=False):
                raise _SgChoice("new")

            def _fake_stream(**_kw):
                raise _SgChoice("reuse")

            fake_pg = SimpleNamespace(_get_backend=lambda _d: SimpleNamespace(get_hccl_comm=lambda _rk: 123))
            with patch.object(dist, "is_initialized",
                              return_value=True), patch.object(dist, "get_rank", return_value=r_sg), patch.object(
                                  dist, "get_world_size",
                                  return_value=2), patch.object(dist, "get_process_group_ranks", return_value=[
                                      0, 1
                                  ]), patch.object(dist, "all_reduce", side_effect=lambda *a, **k: None), patch.object(
                                      dist, "new_group", new=_fake_new_group), patch.object(
                                          torch.npu, "current_device", return_value=0), patch.object(
                                              torch.npu,
                                              "synchronize", return_value=None), patch.object(
                                                  torch.npu, "Stream", new=_fake_stream), patch.object(
                                                      torch, "zeros",
                                                      side_effect=lambda *a, **k: _FakeAgree(shared_sum)), patch.object(
                                                          sg_ctx_mod, "load_ccu_ext",
                                                          return_value=SimpleNamespace(query_ccu_ins=_q_ins)):
                with pytest.raises(_SgChoice) as exc_info:
                    ccu.CcuContext(fake_pg)
                sg_choices.append(str(exc_info.value))
        assert sg_choices == (["new", "new"] if fail_rank1 else ["reuse", "reuse"])

    # Eventless prelaunch(record_event=False) status slots + no caller-stream zero_() race + bytecode failure replay
    class _PendingRow:

        def __init__(self, pending=None):
            self.val = 0
            self.pending = pending

        def zero_(self):
            if self.pending is not None:
                self.pending.append(lambda: setattr(self, "val", 0))
            else:
                self.val = 0

        def cpu(self):
            if self.pending is not None:
                while self.pending:
                    self.pending.pop(0)()
            return [SimpleNamespace(item=lambda: self.val)]

    pend_q: list = []
    ev_ctx = _mock_ctx(0, 2)
    ev_ctx.ext = _RecordingMockExt()
    ev_ctx.thread_handle = 10
    ev_ctx._ccu_stream_ptr = 11
    ev_ctx.ccu_stream = object()
    ev_ctx._events_since_flush = 0
    ev_ctx._flush_host_task_queue = None
    ev_ctx._pending_event_recycle = []
    ev_ctx._free_events = [(_SyncFakeEvent(701), 701)]
    ev_box = ccu.CcuPipelinedMailbox.__new__(ccu.CcuPipelinedMailbox)
    ev_box.ctx = ev_ctx
    ev_box.num_stages = 2
    ev_box.stages_per_launch = 1
    ev_box.spin_timeout_iters = 2
    ev_box._stage_args = [(100000, ), (200000, )]
    ev_box._kernel_handle = 777
    ev_box._launch_seq = 0
    ev_box._err_ring_slots = 64
    ev_box._err_meta_ptr = 600000
    ev_box._peer_err_base_ptr = 500000
    ev_box._peer_err_tok = 14
    ev_box._launch_status_base_ptr = 700000
    ev_box._launch_status_pool = [_PendingRow(pend_q) for _ in range(8)]
    ev_box._free_status_slots = list(range(7, -1, -1))

    w_race = ev_box.prelaunch(0)
    slot_ptr0 = ev_ctx.ext.launches[-1][2][-1]
    ev_box._launch_status_pool[(slot_ptr0 - 700000) // 8].val = 2
    assert w_race is not None
    with pytest.raises(TimeoutError):
        w_race.synchronize()
    del w_race

    ev_box.prelaunch(0, record_event=False)
    p0 = ev_ctx.ext.launches[-1][2][-1]
    ev_box._launch_status_pool[(p0 - 700000) // 8].val = 2
    ev_box.prelaunch(1, record_event=False)
    p1 = ev_ctx.ext.launches[-1][2][-1]
    ev_box._launch_status_pool[(p1 - 700000) // 8].val = 0
    assert p0 != p1
    ev_box.check_stage_status(1)
    with pytest.raises(TimeoutError):
        ev_box.check_stage_status(0)

    # sync_on_complete=False with track_peer_status=True must still synchronize before reading peer error
    ns_ctx = _MockMailboxCtx(world_size=2)
    ccu.CcuPipelinedMailbox._register_sidecar_kernel(ns_ctx, 1, 72, 136, False, False, 1, True, 1, False, False, 2,
                                                     track_peer_status=True)
    assert any(op[0] == "notify_wait" for op in ns_ctx.ext.ops)

    # Derived _cached_row_slice views must invalidate symmetrically on collective re-registration (R3)
    class _SliceableBuf(_MockBuf):

        def __getitem__(self, item):
            return _MockBuf()

    r3_ctxs = [_mock_ctx(0, 2), _mock_ctx(1, 2)]
    r3_bases = [_SliceableBuf(), _SliceableBuf()]
    r3_callers: list[int] = []
    r3_active: list = []

    def _r3_gather(out, handle, group=None):
        r3_callers.append(group[0])
        out[:] = [(t.data_ptr(), 321) for t in r3_active]

    with patch.object(dist, "all_gather_object", side_effect=_r3_gather):
        for step in (1, 2):
            if step == 2:
                r3_bases[1] = _SliceableBuf()
            r3_callers.clear()
            r3_active = r3_bases
            for c, b in zip(r3_ctxs, r3_bases):
                c.register_buffer("gemm_buf", b)
            assert r3_callers == [0, 1]
            r3_callers.clear()
            r3_active = [_cached_row_slice(b, r, r + 1) for r, b in enumerate(r3_bases)]
            r3_handles = [c.exchange_tensor_handles(v) for c, v in zip(r3_ctxs, r3_active)]
            assert r3_callers == [0, 1]
            for h_res in r3_handles:
                assert h_res == [(t.data_ptr(), 321) for t in r3_active]

    # Status pool overflow (> 256 held CcuWork handles) must use torch.empty + record_stream without zeroing race (R3)
    ov_pend: list = []
    ov_extra = _PendingRow(ov_pend)
    ov_rec_streams: list = []
    ov_extra.record_stream = lambda s: ov_rec_streams.append(s)  # type: ignore[attr-defined]
    ev_box._stage_status_owners = {}
    ev_box._free_status_slots = []
    ev_ctx.device = "npu:0"
    ev_ctx.tensor_ptr_and_token = lambda t: (id(t), 1)
    ev_ctx._free_events = [(_SyncFakeEvent(799), 799)]
    with patch.object(torch, "empty", side_effect=lambda *a, **k: ov_extra), patch.object(
            torch, "zeros", side_effect=lambda *a, **k: (ov_extra.zero_(), ov_extra)[1]):
        w_ov = ev_box.prelaunch(0)
        ov_extra.val = 2
        assert w_ov is not None
        with pytest.raises(TimeoutError):
            w_ov.synchronize()
    assert ov_rec_streams == [ev_ctx.ccu_stream]

    # Bytecode replay for R4 mailbox invariants: epoch >= 512 exact sentinels, separate CCU-owned error signal buffer,
    # publish_ready=False late-commit filtering, 5+ stage timeouts (both multi-stage and same-stage), & fused recovery
    mb_mod = import_module(".mailbox", ccu.__name__)
    mask64 = (1 << 64) - 1

    def _per_prog_op_counts(ops_list):
        segments: list[dict[str, int]] = []
        cur: dict[str, int] = {}
        for op_i in ops_list:
            if op_i[0] == "registered":
                segments.append(cur)
                cur = {}
            else:
                cur[op_i[0]] = cur.get(op_i[0], 0) + 1
        if cur or not segments:
            segments.append(cur)
        return segments

    def _run_ccu_ops(ops_list, k_args, mem_dict, late_overwrite_ctrl=None):
        raw_len = len(ops_list)
        seg_bounds: list[tuple[int, int]] = []
        s0 = 0
        for idx_r in range(raw_len):
            op_raw = list.__getitem__(ops_list, idx_r) if isinstance(ops_list, list) else ops_list[idx_r]
            if op_raw[0] == "registered":
                seg_bounds.append((s0, idx_r))
                s0 = idx_r + 1
        if s0 < raw_len or not seg_bounds:
            seg_bounds.append((s0, raw_len))

        _decl_ops = {"var", "bvar", "event", "la_h", "la_ptr", "la_tok", "ra_h", "ra_ptr", "ra_tok"}
        dma_w: list[tuple[int, int, int]] = []
        steps_rem = 1_000_000
        for seg_s, seg_e in seg_bounds:
            reg_f: dict[int, int] = {}
            lbls = {}
            for idx_l in range(seg_s, seg_e):
                op_l = list.__getitem__(ops_list, idx_l) if isinstance(ops_list, list) else ops_list[idx_l]
                if op_l[0] in ("if_end", "dowhile_begin"):
                    lbls[op_l[-1]] = idx_l
            pc_i = seg_s
            while pc_i < seg_e:
                raw_op = list.__getitem__(ops_list, pc_i) if isinstance(ops_list, list) else ops_list[pc_i]
                if raw_op[0] in _decl_ops:
                    pc_i += 1
                    continue
                steps_rem -= 1
                if steps_rem < 0:
                    raise RuntimeError("replay budget exceeded")
                op_code, *op_a = ops_list[pc_i]
                if op_code == "assign_imm":
                    reg_f[op_a[0]] = op_a[1] & mask64
                elif op_code == "load_arg":
                    reg_f[op_a[0]] = k_args[op_a[1]] & mask64
                elif op_code in ("assign_var", "addr_assign"):
                    reg_f[op_a[0]] = reg_f[op_a[1]]
                elif op_code == "add":
                    reg_f[op_a[0]] = (reg_f[op_a[1]] + reg_f[op_a[2]]) & mask64
                elif op_code == "load_gm":
                    for off_i in range(op_a[2]):
                        reg_f[op_a[1] + off_i] = mem_dict.get(reg_f[op_a[0]] + off_i * 8, 0) & mask64
                elif op_code == "store_gm":
                    for off_i in range(op_a[2]):
                        mem_dict[reg_f[op_a[0]] + off_i * 8] = reg_f[op_a[1] + off_i] & mask64
                elif op_code == "write_mem":
                    s_a, t_a, sz_a = reg_f[op_a[2] + 1], reg_f[op_a[1] + 1], reg_f[op_a[3]]
                    if late_overwrite_ctrl is not None and t_a == 400_000:
                        # Concurrent delayed producer writes +1 into ctrl right before CCU copies error signal
                        mem_dict[late_overwrite_ctrl + 10 * 8] = 16
                        mem_dict[late_overwrite_ctrl + 72 * 8] = 1
                        mem_dict[late_overwrite_ctrl] = 1
                    dma_w.append((s_a, t_a, sz_a))
                    for off_b in range(0, sz_a, 8):
                        mem_dict[t_a + off_b] = mem_dict.get(s_a + off_b, 0)
                elif op_code in ("if_begin", "dowhile_end"):
                    c_ok = (reg_f[op_a[0]] == (op_a[1] & mask64)) == (op_a[2] == ccu.CCU_COND_EQ)
                    if c_ok == (op_code == "dowhile_end"):
                        pc_i = lbls[op_a[3]]
                pc_i += 1
        return dma_w

    def _run_ccu_pair_ops(ops_a, args_a, mem_a, ops_b, args_b, mem_b):
        """Step two mock CCU ranks lockstep across barriers, delivering _peer_err_ring DMAs (800_000 -> peer 500_000)."""

        def _mk_stepper(ops_x, args_x, mem_x, peer_mem_x):
            segs: list[tuple[int, int]] = []
            s0 = 0
            for idx_x, op_x in enumerate(ops_x):
                if op_x[0] == "registered":
                    segs.append((s0, idx_x))
                    s0 = idx_x + 1
            if s0 < len(ops_x) or not segs:
                segs.append((s0, len(ops_x)))
            dma_x: list[tuple[int, int, int]] = []
            st = {"si": 0, "pc": segs[0][0], "reg": {}, "lbl": {}, "inited": False, "done": False}

            def _advance_to_barrier():
                for _ in range(500_000):
                    if st["done"]:
                        return None
                    seg_s, seg_e = segs[st["si"]]
                    if not st["inited"]:
                        loaded_ids = [ops_x[i][2] for i in range(seg_s, seg_e) if ops_x[i][0] == "load_arg"]
                        if loaded_ids != list(range(len(args_x))):
                            raise RuntimeError(f"subprogram load_arg mismatch {loaded_ids!r} != 0..{len(args_x) - 1}")
                        st["reg"] = {}
                        st["lbl"] = {
                            ops_x[i][-1]: i
                            for i in range(seg_s, seg_e)
                            if ops_x[i][0] in ("if_end", "dowhile_begin")
                        }
                        st["pc"] = seg_s
                        st["inited"] = True
                    if st["pc"] >= seg_e:
                        st["si"] += 1
                        st["inited"] = False
                        if st["si"] >= len(segs):
                            st["done"] = True
                            return None
                        continue
                    op_code, *op_a = ops_x[st["pc"]]
                    st["pc"] += 1
                    reg_f = st["reg"]
                    if op_code == "assign_imm":
                        reg_f[op_a[0]] = op_a[1] & mask64
                    elif op_code == "load_arg":
                        reg_f[op_a[0]] = args_x[op_a[1]] & mask64
                    elif op_code in ("assign_var", "addr_assign"):
                        reg_f[op_a[0]] = reg_f[op_a[1]]
                    elif op_code == "add":
                        reg_f[op_a[0]] = (reg_f[op_a[1]] + reg_f[op_a[2]]) & mask64
                    elif op_code == "load_gm":
                        if reg_f[op_a[0]] < 65_536:
                            raise RuntimeError(f"unmapped low GM load address {reg_f[op_a[0]]:#x}")
                        for off_i in range(op_a[2]):
                            reg_f[op_a[1] + off_i] = mem_x.get(reg_f[op_a[0]] + off_i * 8, 0) & mask64
                    elif op_code == "store_gm":
                        if reg_f[op_a[0]] < 65_536:
                            raise RuntimeError(f"unmapped low GM store address {reg_f[op_a[0]]:#x}")
                        for off_i in range(op_a[2]):
                            mem_x[reg_f[op_a[0]] + off_i * 8] = reg_f[op_a[1] + off_i] & mask64
                    elif op_code == "write_mem":
                        s_a, t_a, sz_a = reg_f[op_a[2] + 1], reg_f[op_a[1] + 1], reg_f[op_a[3]]
                        dma_x.append((s_a, t_a, sz_a))
                        for off_b in range(0, sz_a, 8):
                            val_b = mem_x.get(s_a + off_b, 0)
                            mem_x[t_a + off_b] = val_b
                            if 800_000 <= t_a < 900_000:
                                peer_mem_x[500_000 + (t_a - 800_000) + off_b] = val_b
                    elif op_code == "notify_wait":
                        return ("barrier", *op_a)
                    elif op_code in ("if_begin", "dowhile_end"):
                        c_ok = (reg_f[op_a[0]] == (op_a[1] & mask64)) == (op_a[2] == ccu.CCU_COND_EQ)
                        if c_ok == (op_code == "dowhile_end"):
                            st["pc"] = st["lbl"][op_a[3]] + 1
                raise RuntimeError("pair replay budget exceeded")

            return _advance_to_barrier, dma_x

        step_a, dma_a = _mk_stepper(ops_a, args_a, mem_a, mem_b)
        step_b, dma_b = _mk_stepper(ops_b, args_b, mem_b, mem_a)
        for _ in range(1024):
            ev_a = step_a()
            ev_b = step_b()
            if ev_a is None and ev_b is None:
                return dma_a, dma_b
            assert ev_a == ev_b, f"Barrier mismatch between paired ranks: {ev_a} vs {ev_b}"
        raise RuntimeError("pair barrier count exceeded")

    for chk_n in (1, 2):
        rp_ctx = _MockMailboxCtx(world_size=2)
        if chk_n == 1:
            ccu.CcuPipelinedMailbox._register_sidecar_kernel(rp_ctx, 1, 72, 136, False, True, 1, True, 1, False, False,
                                                             2, track_peer_status=True)
        else:
            ccu.CcuPipelinedMailbox._register_chunked_kernel(rp_ctx, 2, True, True, 1, 2, track_peer_status=True)
        for ep_test in (511, 512, 100_000):
            m_ep = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64, 600_000: 800_000, 600_008: 7}
            m_ep[100_000 + 1 * 8] = ep_test
            m_ep[100_000 + 2 * 8] = (-ep_test) & mask64  # commit() -epoch hint
            m_ep[100_000 + 5 * 8] = 4
            m_ep[100_000 + 72 * 8] = ep_test
            m_ep[100_000] = 1
            k_a = ([100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4]
                   if chk_n == 1 else [100_000, 200_000, 1, 400_000, 300_000, 3])
            k_a += [500_000, 5, 600_000, 0, 32 * 64, 700_000]
            _run_ccu_ops(rp_ctx.ext.ops, k_a, m_ep)
            assert m_ep[700_000] == 4
            assert mb_mod._u64_to_i64(m_ep[400_000]) == -ep_test

        # 6 timeouts on distinct stages AND 6 consecutive timeouts on stage 0 must still reject late epoch 1
        m_st = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64, 600_000: 800_000, 600_008: 7}
        for st_i in [0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 0]:
            c_p = 100_000 + st_i * 136 * 8
            r_p = 400_000 + st_i * 128
            k_a = ([c_p, 200_000, 1, 2, 300_000, 3, r_p, 4] if chk_n == 1 else [c_p, 200_000, 1, r_p, 300_000, 3])
            k_a += [500_000, 5, 600_000, 0, 32 * 64, 700_000]
            _run_ccu_ops(rp_ctx.ext.ops, k_a, m_st)
            assert m_st[700_000] == 2
        m_st[100_000 + 10 * 8] = 16
        m_st[100_000 + 11 * 8] = 16 if chk_n > 1 else 1
        m_st[100_000 + 72 * 8] = 1
        m_st[100_000 + 1 * 8] = 1
        m_st[100_000] = 1
        k_a0 = ([100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4]
                if chk_n == 1 else [100_000, 200_000, 1, 400_000, 300_000, 3])
        k_a0 += [500_000, 5, 600_000, 64, 33 * 64, 700_000]
        w_late = _run_ccu_ops(rp_ctx.ext.ops, k_a0, m_st)
        assert m_st[700_000] == 2 and not any(300_000 <= d < 301_000 for _, d, _ in w_late)

    # Late producer overwriting ctrl[72] right before error DMA must not corrupt remote ready sentinel (-1)
    rp_ord = _MockMailboxCtx(world_size=2)
    ccu.CcuPipelinedMailbox._register_sidecar_kernel(rp_ord, 1, 72, 136, False, True, 1, True, 1, False, False, 2,
                                                     track_peer_status=True)
    m_race = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64, 600_000: 800_000, 600_008: 7}
    k_race = [100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4, 500_000, 5, 600_000, 0, 32 * 64, 700_000]
    w_race_dma = _run_ccu_ops(rp_ord.ext.ops, k_race, m_race, late_overwrite_ctrl=100_000)
    assert m_race[700_000] == 2 and mb_mod._u64_to_i64(m_race[400_000]) == -1
    assert not any(300_000 <= d < 301_000 for _, d, _ in w_race_dma)

    # R5 mailbox invariants:
    #   - Large-epoch low-level producer without -epoch hint (epoch=16386) publishes exact -16386 (no -2^62 cap)
    #   - Large-gap late commit (timeout 1 -> success 16386 -> timeout 16387 -> late 1) is rejected without cap
    #   - Explicit expected_epoch preserves stage expiration history and stays stage-local (does not clobber stage 1)
    #   - Delayed slot-0 commit (epoch=1) followed by valid slot-1 commit (epoch=2) before poll skips slot 0 via desc_epoch
    #   - Stale ctrl[5] invalid-peer status written right before timeout is scrubbed on timeout
    for chk_r5 in (1, 2):
        r5_mctx = _MockMailboxCtx(world_size=2)
        if chk_r5 == 1:
            ccu.CcuPipelinedMailbox._register_sidecar_kernel(r5_mctx, 1, 72, 136, False, True, 1, True, 1, False, False,
                                                             2, track_peer_status=True)
        else:
            ccu.CcuPipelinedMailbox._register_chunked_kernel(r5_mctx, 2, True, True, 1, 2, track_peer_status=True)
        m_nh = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64, 600_000: 800_000, 600_008: 7}
        m_nh[100_000 + 1 * 8] = 16386
        m_nh[100_000 + 5 * 8] = 3
        m_nh[100_000 + 72 * 8] = 16386
        m_nh[100_000] = 1  # hint=0 (README low-level wakeup without ctrl[2] hint)
        ka_nh = ([100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4]
                 if chk_r5 == 1 else [100_000, 200_000, 1, 400_000, 300_000, 3])
        ka_nh += [500_000, 5, 600_000, 0, 32 * 64, 700_000]
        _run_ccu_ops(r5_mctx.ext.ops, ka_nh, m_nh)
        assert m_nh[700_000] == 3 and mb_mod._u64_to_i64(m_nh[400_000]) == -16386

        m_gap = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64, 600_000: 800_000, 600_008: 7}
        _run_ccu_ops(r5_mctx.ext.ops, ka_nh[:-3] + [0, 32 * 64, 700_000], m_gap)
        assert mb_mod._u64_to_i64(m_gap[400_000]) == -1
        m_gap[100_000 + 10 * 8] = 16
        m_gap[100_000 + 11 * 8] = 16 if chk_r5 > 1 else 16386
        if chk_r5 > 1:
            m_gap[100_000 + 80 * 8] = 16386
        m_gap[100_000 + 72 * 8] = 16386
        m_gap[100_000 + 1 * 8] = 16386
        m_gap[100_000 + 2 * 8] = (-16386) & mask64
        m_gap[100_000] = 1
        _run_ccu_ops(r5_mctx.ext.ops, ka_nh[:-3] + [64, 33 * 64, 700_000], m_gap)
        assert mb_mod._u64_to_i64(m_gap[400_000]) == 16386
        _run_ccu_ops(r5_mctx.ext.ops, ka_nh[:-3] + [128, 34 * 64, 700_000], m_gap)
        assert mb_mod._u64_to_i64(m_gap[400_000]) == -16387
        m_gap[100_000 + 10 * 8] = 16
        m_gap[100_000 + 11 * 8] = 16 if chk_r5 > 1 else 1
        if chk_r5 > 1:
            m_gap[100_000 + 80 * 8] = 1
        m_gap[100_000 + 72 * 8] = 1
        m_gap[100_000 + 1 * 8] = 1
        m_gap[100_000 + 2 * 8] = (-1) & mask64
        m_gap[100_000] = 1
        w_gap = _run_ccu_ops(r5_mctx.ext.ops, ka_nh[:-3] + [192, 35 * 64, 700_000], m_gap)
        assert m_gap[700_000] == 2 and mb_mod._u64_to_i64(m_gap[400_000]) == -16388
        assert not any(300_000 <= d < 301_000 for _, d, _ in w_gap)

    # Generation-stamped multi-slot descriptors: delayed slot-0 (epoch=1) + valid slot-1 (epoch=2) before poll
    ms2_ctx = _MockMailboxCtx(world_size=2)
    ccu.CcuPipelinedMailbox._register_sidecar_kernel(ms2_ctx, 2, 72, 136, True, True, 1, True, 1, False, False, 2,
                                                     track_peer_status=True)
    m_ms2 = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64, 600_000: 800_000, 600_008: 7}
    ka_ms2 = [100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4, 500_000, 5, 600_000, 0, 32 * 64, 700_000]
    _run_ccu_ops(ms2_ctx.ext.ops, ka_ms2, m_ms2)
    assert m_ms2[700_000] == 2
    for ep_s, sl_s, sz_s in ((1, 0, 16), (2, 1, 24)):
        d_off = 100_000 + (8 + 4 * sl_s) * 8
        m_ms2[d_off] = m_ms2[d_off + 8] = sl_s * 64
        m_ms2[d_off + 16] = sz_s
        m_ms2[d_off + 24] = ep_s  # generation-stamped by commit(ctrl, epoch) / put(..., epoch=epoch)
        m_ms2[100_000 + 72 * 8] = m_ms2[100_000 + 80 * 8] = ep_s
        m_ms2[100_000 + 1 * 8] = ep_s
        m_ms2[100_000 + 2 * 8] = (-ep_s) & mask64
        m_ms2[100_000] = 1
    w_ms2 = _run_ccu_ops(ms2_ctx.ext.ops, ka_ms2[:-3] + [64, 33 * 64, 700_000], m_ms2)
    got_pay_ms2 = [(d - 300_000, n) for _, d, n in w_ms2 if 300_000 <= d < 301_000]
    assert (m_ms2[700_000], m_ms2[400_000], got_pay_ms2) == (0, 2, [(64, 24)])

    # Stale ctrl[5] status written before timeout must be cleared by timeout handler
    m_st5 = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64, 600_000: 800_000, 600_008: 7, 100_000 + 5 * 8: 4}
    _run_ccu_ops(rp_ord.ext.ops, k_race, m_st5)
    assert m_st5[700_000] == 2 and m_st5[100_000 + 5 * 8] == 0

    # R6 cache agreement & mailbox concurrency/recovery invariants:
    #   1. Rank 0 using registered A vs Rank 1 using persistent/inline A.view_as(A) agrees on derived-slice cache hits
    #   2. Staged epoch-2 put survives expired epoch-1 wakeup rejection on first poll
    #   3. Atomic pre-barrier snapshot prevents late producer at sync_on_start from overwriting active DMA descriptors
    #   4. Large matching epoch (2**40) after timeout completes in O(1) without unbounded comparison spin
    #   5. Stale invalid-peer ctrl[5] from expired launch does not poison valid recovery commit
    #   6. Overflow (>256) status storage is allocated on ccu_stream so pending caller-stream writes never clobber status
    r6_ctxs = [_mock_ctx(0, 2), _mock_ctx(1, 2)]
    r6_parents = [_ShapedBuf(1024), _ShapedBuf(2048)]
    r6_calls: list[int] = []
    r6_cur: list = r6_parents

    def _r6_gather(out, handle, group):
        r6_calls.append(group[0])
        out[:] = [(t.data_ptr(), 321) for t in r6_cur]

    with patch.object(dist, "all_gather_object", side_effect=_r6_gather):
        for c_i, b_i in zip(r6_ctxs, r6_parents):
            c_i.register_buffer("A", b_i)
        assert r6_calls == [0, 1]
        r6_views_parent = [r6_parents[0], r6_parents[1][0:4]]
        for it_r6 in (1, 2):
            r6_cur = r6_views_parent
            r6_calls.clear()
            for c_i, v_i in zip(r6_ctxs, r6_views_parent):
                assert c_i.exchange_tensor_handles(v_i) == [(1024, 321), (2048, 321)]
            assert r6_calls in ([], [0, 1]), f"R6 parent exchange iteration {it_r6}: {r6_calls}"
            r6_cur = [_cached_row_slice(t, 2 * r_i, 2 * r_i + 2) for r_i, t in enumerate(r6_views_parent)]
            r6_calls.clear()
            for c_i, inb_i in zip(r6_ctxs, r6_cur):
                c_i.exchange_tensor_handles(inb_i)
            assert r6_calls in ([], [0, 1]), f"R6 slice exchange iteration {it_r6}: {r6_calls}"

    class _HookedOps(list):

        def __init__(self, seq):
            super().__init__(seq)
            self.poll_hook = None
            self.barrier_hook = None
            self.cmp_iters = 0

        def __getitem__(self, idx):
            op = super().__getitem__(idx)
            if op[0] == "notify_wait" and self.barrier_hook is not None:
                fn, self.barrier_hook = self.barrier_hook, None
                fn()
            if op[0] == "dowhile_end":
                if op[-1] in ("l2cm_s_0", "chk_l2cm"):
                    self.cmp_iters += 1
                if self.poll_hook is not None and op[-1] in ("l2s_s_0", "chk_l2s"):
                    fn, self.poll_hook = self.poll_hook, None
                    fn()
            return op

    for chk_r6 in (1, 2):
        r6_mctx = _MockMailboxCtx(world_size=2)
        if chk_r6 == 1:
            ccu.CcuPipelinedMailbox._register_sidecar_kernel(r6_mctx, 1, 72, 136, True, True, 1, True, 1, False, False,
                                                             2, track_peer_status=True)
        else:
            ccu.CcuPipelinedMailbox._register_chunked_kernel(r6_mctx, 2, True, True, 1, 2, track_peer_status=True)
        r6_ops = _HookedOps(r6_mctx.ext.ops)

        def _r6_put(mem_d: dict[int, int], ep_v: int, off_v: int = 0) -> None:
            mem_d[100_000 + 8 * 8] = mem_d[100_000 + 9 * 8] = off_v
            mem_d[100_000 + 10 * 8] = 16
            if chk_r6 == 1:
                mem_d[100_000 + 11 * 8] = ep_v
            else:
                mem_d[100_000 + 11 * 8] = 16
                mem_d[100_000 + 80 * 8] = ep_v

        def _r6_commit(mem_d: dict[int, int], ep_v: int) -> None:
            mem_d[100_000 + 72 * 8] = ep_v
            mem_d[100_000 + 1 * 8] = ep_v
            mem_d[100_000 + 2 * 8] = (-ep_v) & mask64
            mem_d[100_000] = 1

        def _r6_launch(mem_d: dict[int, int], exp_v: int, seq_v: int):
            mem_d[100_000 + 135 * 8] = (-exp_v) & mask64
            ka = ([100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4]
                  if chk_r6 == 1 else [100_000, 200_000, 1, 400_000, 300_000, 3])
            ka += [500_000, 5, 600_000, seq_v * 64, (seq_v + 32) * 64, 700_000]
            r6_ops.cmp_iters = 0
            ws_out = _run_ccu_ops(r6_ops, ka, mem_d)
            dests = [d - 300_000 for _, d, _ in ws_out if 300_000 <= d < 300_512]
            pay_b = sum(sz for _, d, sz in ws_out if 300_000 <= d < 300_512)
            return (mem_d[700_000], mb_mod._u64_to_i64(mem_d[400_000]), pay_b), dests

        # (a) Next put staged before expired wakeup rejection must survive and transfer 16 * chk_r6 bytes
        m_surv = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64, 600_000: 800_000, 600_008: 7}
        assert _r6_launch(m_surv, 1, 0)[0] == (2, -1, 0)
        _r6_put(m_surv, 1, 128)
        _r6_commit(m_surv, 1)
        _r6_put(m_surv, 2, 0)
        r6_ops.poll_hook = lambda m=m_surv: _r6_commit(m, 2)
        assert _r6_launch(m_surv, 2, 1)[0] == (0, 2, 16 * chk_r6)

        # (b) Late invalid-peer error from timed-out epoch 1 must not poison valid epoch 2 recovery
        m_inv = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64, 600_000: 800_000, 600_008: 7}
        assert _r6_launch(m_inv, 1, 0)[0] == (2, -1, 0)
        m_inv[100_000 + 5 * 8] = 4
        _r6_commit(m_inv, 1)
        _r6_put(m_inv, 2, 0)
        _r6_commit(m_inv, 2)
        assert _r6_launch(m_inv, 2, 1)[0] == (0, 2, 16 * chk_r6)

        # (c) Late producer writing epoch 1 at sync_on_start barrier must never corrupt snapshotted epoch 2 DMA
        m_bar = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64, 600_000: 800_000, 600_008: 7}
        assert _r6_launch(m_bar, 1, 0)[0] == (2, -1, 0)
        _r6_put(m_bar, 2, 0)
        _r6_commit(m_bar, 2)
        r6_ops.barrier_hook = lambda m=m_bar: (_r6_put(m, 1, 128), _r6_commit(m, 1))
        res_bar, dests_bar = _r6_launch(m_bar, 2, 1)
        assert 128 not in dests_bar and res_bar == (0, 2, 16 * chk_r6)

        # (d) Large matching epoch (1 << 40) AND large expired commit (1 << 39 vs 1 << 40) finish in <= 64 iterations (R6/R7)
        m_big = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64, 600_000: 800_000, 600_008: 7}
        assert _r6_launch(m_big, 1 << 39, 0)[0] == (2, -(1 << 39), 0)
        ep_big = 1 << 40
        assert _r6_launch(m_big, ep_big, 1)[0] == (2, -ep_big, 0)
        _r6_put(m_big, 1 << 39, 128)
        _r6_commit(m_big, 1 << 39)
        assert _r6_launch(m_big, ep_big + 1, 2)[0] == (2, -(ep_big + 1), 0)
        assert r6_ops.cmp_iters <= 64
        _r6_put(m_big, ep_big + 2, 0)
        _r6_commit(m_big, ep_big + 2)
        assert _r6_launch(m_big, ep_big + 2, 3)[0] == (0, ep_big + 2, 16 * chk_r6)
        assert r6_ops.cmp_iters <= 64

        # (e) Late producer firing immediately at poll exit (dowhile_end) must not corrupt in-flight snapshot (R7)
        m_pexit = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64, 600_000: 800_000, 600_008: 7}
        assert _r6_launch(m_pexit, 1, 0)[0] == (2, -1, 0)
        _r6_put(m_pexit, 2, 0)
        _r6_commit(m_pexit, 2)
        r6_ops.poll_hook = lambda m=m_pexit: (_r6_put(m, 1, 128), _r6_commit(m, 1))
        res_pe, dst_pe = _r6_launch(m_pexit, 2, 1)
        assert 128 not in dst_pe and res_pe == (0, 2, 16 * chk_r6)

        # (f) Inline commit(2) while rejecting expired commit(1) inside l2rjd / chk_l2rjd preserves ready=2 (R7)
        class _RejOps(list):

            def __init__(self, seq):
                super().__init__(seq)
                self.on_rej = None

            def __getitem__(self, idx):
                op = super().__getitem__(idx)
                if self.on_rej is not None and op[0] == "dowhile_begin" and op[-1] in ("l2rjd_s_0", "chk_l2rjd"):
                    fn, self.on_rej = self.on_rej, None
                    fn()
                return op

        rej_ops = _RejOps(r6_mctx.ext.ops)
        m_inl = {500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64, 600_000: 800_000, 600_008: 7}
        m_inl[100_000 + 135 * 8] = (-1) & mask64
        ka_inl0 = ([100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4] if chk_r6 == 1 else
                   [100_000, 200_000, 1, 400_000, 300_000, 3]) + [500_000, 5, 600_000, 0, 2048, 700_000]
        _run_ccu_ops(rej_ops, ka_inl0, m_inl)
        assert m_inl[700_000] == 2
        _r6_put(m_inl, 1, 128)
        _r6_commit(m_inl, 1)
        _r6_put(m_inl, 2, 0)
        rej_ops.on_rej = lambda m=m_inl: _r6_commit(m, 2)
        m_inl[100_000 + 135 * 8] = (-2) & mask64
        ka_inl1 = ka_inl0[:-3] + [64, 2112, 700_000]
        ws_inl = _run_ccu_ops(rej_ops, ka_inl1, m_inl)
        pay_inl = sum(sz for _, d, sz in ws_inl if 300_000 <= d < 300_512)
        assert rej_ops.on_rej is None and (m_inl[700_000], mb_mod._u64_to_i64(
            m_inl[400_000]), pay_inl) == (0, 2, 16 * chk_r6)

    # (g) Ordinary sub-slices passed to ccu_reduce_scatter_tensor after registering 1 or 2 halves must agree & route (R7)
    class _RsShapedBuf(_ShapedBuf):
        dtype = torch.float16

        def is_contiguous(self) -> bool:
            return True

        def copy_(self, _src) -> "_RsShapedBuf":
            return self

        def view(self, *dims):
            if len(dims) == 1:
                return self
            rows_per = self.shape[0] // dims[0]
            return [self[r_k * rows_per:(r_k + 1) * rows_per] for r_k in range(dims[0])]

        def __getitem__(self, sel):
            return _RsShapedBuf(self._ptr + sel.start * self.shape[1] * 2, sel.stop - sel.start, self.shape[1])

    r7_ctxs = [_mock_ctx(0, 2), _mock_ctx(1, 2)]
    r7_bufs = [_RsShapedBuf(1024, 4, 64), _RsShapedBuf(2048, 4, 64)]
    for n_reg_halves in (1, 2):
        for c_i in r7_ctxs:
            c_i._named_buffers.clear()
        for h_i in range(n_reg_halves):
            h_slices = [b_s[2 * h_i:2 * h_i + 2] for b_s in r7_bufs]
            _exch_pair(r7_ctxs, h_slices, ("top", "bottom")[h_i])
        ord_slices = [b_s[2 * r_k:2 * r_k + 2] for r_k, b_s in enumerate(r7_bufs)]
        r7_who: list[int] = []
        r7_dsts: list[int] = []

        def _r7_g(out, _h, group=None, _cur=ord_slices):
            r7_who.append(group[0])
            out[:] = [(t.data_ptr(), 321) for t in _cur]

        with patch.object(dist, "all_gather_object",
                          side_effect=_r7_g), patch.object(torch.npu, "current_stream",
                                                           return_value=SimpleNamespace(npu_stream=1)):
            for c_i, b_s, out_s in zip(r7_ctxs, r7_bufs, ord_slices):
                c_i.write_reduce_kernel_for_dtype = lambda _dt: ("k", 0)
                c_i.ccu_stream = SimpleNamespace(npu_stream=1)
                c_i.sync_entry_stream = lambda _s: None
                c_i.ordered_peers = [1 - c_i.rank]
                c_i.launch_write_reduce = lambda _k, _tk, _sz, tr, **_kw: r7_dsts.append(tr[1])
                c_i.record_completion = lambda *_a: None
                with patch.object(ccu.CcuContext, "get", return_value=c_i):
                    ccu.ccu_reduce_scatter_tensor(out_s, b_s)
        assert r7_who in ([], [0, 1]) and r7_dsts == [ord_slices[1].data_ptr(), ord_slices[0].data_ptr()]

    # (h) Round-8 mailbox handshake, non-destructive expired rejection, direct chunked pending desc & cyclic epochs
    from importlib import import_module

    coll_mod = import_module(".collectives", ccu.__name__)
    sing_view = torch.arange(4, dtype=torch.float16)[::4]
    assert sing_view.is_contiguous() and sing_view.stride() == (4, )
    sing_u8 = coll_mod._flat_u8_view(sing_view)
    assert sing_u8.dtype == torch.uint8 and sing_u8.shape == (2, ) and sing_u8.data_ptr() == sing_view.data_ptr()

    # CPU-only (Gloo) parent subgroup must skip NPU all_reduce probe and fall through to HCCL new_group fallback
    class _FallbackBranch(Exception):
        pass

    gloo_ar_called = False

    def _forbid_ar(*_a, **_kw):
        nonlocal gloo_ar_called
        gloo_ar_called = True

    def _expect_hccl_ng(ranks=None, backend=None, pg_options=None, use_local_synchronization=False):
        assert backend == "hccl" and use_local_synchronization is True
        raise _FallbackBranch("hccl_fallback_reached")

    class _CpuOnlyPg:

        def _get_backend(self, dev):
            raise RuntimeError(f"No backend type associated with device type {dev}")

    with patch.object(dist, "is_initialized", return_value=True), patch.object(
            dist, "get_rank", return_value=0), patch.object(dist, "get_world_size", return_value=2), patch.object(
                dist, "get_process_group_ranks",
                return_value=[0, 1]), patch.object(dist, "all_reduce", side_effect=_forbid_ar), patch.object(
                    dist, "new_group", side_effect=_expect_hccl_ng), patch.object(torch.npu, "current_device",
                                                                                  return_value=0):
        with pytest.raises(_FallbackBranch, match="hccl_fallback_reached"):
            ccu.CcuContext(_CpuOnlyPg())
    assert not gloo_ar_called

    class _R8Sched(list):

        def __init__(self, seq):
            super().__init__(seq)
            self.trigger = None
            self.action = None

        def __getitem__(self, pc):
            op = super().__getitem__(pc)
            if self.action is not None and (op[0], op[-1]) == self.trigger:
                fn, self.action = self.action, None
                fn()
            return op

    for chk_r8 in (1, 2):
        r8_ctx = _MockMailboxCtx(world_size=2)
        if chk_r8 == 1:
            ccu.CcuPipelinedMailbox._register_sidecar_kernel(r8_ctx, 1, 72, 136, True, True, 1, True, 1, False, False,
                                                             2, track_peer_status=True)
            r8_pfx = [100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4]
        else:
            ccu.CcuPipelinedMailbox._register_chunked_kernel(r8_ctx, 2, True, True, 1, 2, track_peer_status=True)
            r8_pfx = [100_000, 200_000, 1, 400_000, 300_000, 3]
        r8_ops = _R8Sched(r8_ctx.ext.ops)
        r8_sz = 16 * chk_r8

        def _r8_new_mem() -> dict[int, int]:
            return {
                500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64,
                600_000: 800_000,
                600_008: 7,
                100_000 + 4 * 8: (1 << 32) | 72,
                100_000 + 6 * 8: chk_r8 if chk_r8 > 1 else 0,
            }

        def _r8_pub_direct(m: dict[int, int], off_b: int, sz_b: int) -> None:
            if chk_r8 == 1:
                m[100_000 + 8 * 8] = off_b
                m[100_000 + 9 * 8] = off_b
                m[100_000 + 10 * 8] = sz_b
                m[100_000 + 11 * 8] = (-2) & mask64
            else:
                m[100_000 + 8 * 8] = (-1 - off_b) & mask64
                m[100_000 + 9 * 8] = off_b
                m[100_000 + 10 * 8] = sz_b // 2
                m[100_000 + 11 * 8] = sz_b - sz_b // 2

        def _r8_wake(m: dict[int, int], ep_v: int) -> None:
            m[100_000 + 72 * 8] = ep_v
            if chk_r8 == 1:
                if mb_mod._u64_to_i64(m.get(100_000 + 11 * 8, 0)) == -2:
                    m[100_000 + 11 * 8] = ep_v
            else:
                p_src = mb_mod._u64_to_i64(m.get(100_000 + 8 * 8, 0))
                if p_src < 0:
                    m[100_000 + 8 * 8] = (-1 - p_src) & mask64
                    m[100_000 + 80 * 8] = ep_v
            m[100_000] = 1
            m[100_000 + 1 * 8] = ep_v
            m[100_000 + 2 * 8] = (-ep_v) & mask64

        def _r8_run(m: dict[int, int], seq_i: int, exp_i: int | None = None) -> tuple[int, int, int]:
            if exp_i is not None:
                m[100_000 + 135 * 8] = (-exp_i) & mask64
            ka = r8_pfx + [500_000, 5, 600_000, seq_i * 64, (seq_i + 32) * 64, 700_000]
            ws_r8 = _run_ccu_ops(r8_ops, ka, m)
            assert r8_ops.action is None
            pay_r8 = sum(n for _, d, n in ws_r8 if 300_000 <= d < 300_512)
            return m[700_000], mb_mod._u64_to_i64(m.get(400_000, 0)), pay_r8

        # Concurrent producer committing during expired wakeup/descriptor rejection must not lose wakeup or payload
        for trig_lbl in (("l2rj_s_0", "l2rjz_s_0") if chk_r8 == 1 else ("chk_l2rj", "chk_l2rjz")):
            m_c = _r8_new_mem()
            assert _r8_run(m_c, 0, 1) == (2, -1, 0)
            _r8_pub_direct(m_c, 128, r8_sz)
            _r8_wake(m_c, 1)
            r8_ops.trigger = ("if_begin", trig_lbl)
            r8_ops.action = lambda m=m_c, sz=r8_sz: (_r8_pub_direct(m, 0, sz), _r8_wake(m, 2))
            assert _r8_run(m_c, 1, 2) == (0, 2, r8_sz)

        # README ready-before-descriptor ordering while old wakeup flag remains set
        m_rm = _r8_new_mem()
        assert _r8_run(m_rm, 0, 1) == (2, -1, 0)
        _r8_pub_direct(m_rm, 128, r8_sz)
        _r8_wake(m_rm, 1)
        m_rm[100_000 + 72 * 8] = 2
        r8_ops.trigger = ("dowhile_end", "l2s_s_0" if chk_r8 == 1 else "chk_l2s")
        r8_ops.action = lambda m=m_rm, sz=r8_sz: (_r8_pub_direct(m, 0, sz), _r8_wake(m, 2))
        assert _r8_run(m_rm, 1, 2) == (0, 2, r8_sz)

        # Direct chunked/ordinary pending descriptor after late commit + explicit expected_epoch + cyclic global epochs
        m_dc = _r8_new_mem()
        assert _r8_run(m_dc, 0, 1) == (2, -1, 0)
        _r8_pub_direct(m_dc, 128, r8_sz)
        _r8_wake(m_dc, 1)
        _r8_pub_direct(m_dc, 0, r8_sz)
        _r8_wake(m_dc, 2)
        assert _r8_run(m_dc, 1, 2) == (0, 2, r8_sz)
        _r8_pub_direct(m_dc, 0, r8_sz)
        _r8_wake(m_dc, 3)
        assert _r8_run(m_dc, 2, 5) == (2, -5, 0)

        m_cy = _r8_new_mem()
        _r8_pub_direct(m_cy, 0, r8_sz)
        _r8_wake(m_cy, 1)
        assert _r8_run(m_cy, 0) == (0, 1, r8_sz)
        assert _r8_run(m_cy, 2) == (2, -3, 0)
        _r8_pub_direct(m_cy, 128, r8_sz)
        _r8_wake(m_cy, 3)
        assert _r8_run(m_cy, 4, 5) == (2, -5, 0)

        # Round-9 replay: delayed uncommitted put before snapshot, first-visit stage 1, 64-stage wrap, per-stage,
        # pre-DMA peer-timeout cancellation, and zero inner `l2ct`/`chk_l2ct` loops on small stale-epoch deltas
        def _r9_put_stg(m: dict[int, int], stg_i: int, ep_opt: int | None, off_b: int) -> None:
            cb = 100_000 + stg_i * 136 * 8
            pend = ep_opt is None
            src_w = (-1 - off_b) if (chk_r8 == 2 and pend) else off_b
            gen_w = mb_mod._DESC_PENDING_GEN if pend else int(ep_opt)
            m[cb + 64] = src_w & mask64
            m[cb + 72] = off_b
            m[cb + 80] = 16
            m[cb + 88] = 16 if chk_r8 == 2 else (gen_w & mask64)
            if chk_r8 == 2 and not pend:
                m[cb + 80 * 8] = int(ep_opt)

        def _r9_run_stg(
            m: dict[int, int],
            stg_i: int,
            seq_i: int,
            prod_ep: int | None = None,
            exp_ep: int | None = None,
            ops_seq=r8_ops,
        ) -> tuple[int, int, list[tuple[int, int, int]]]:
            cb = 100_000 + stg_i * 136 * 8
            rb = 400_000 + stg_i * 128
            if prod_ep is not None:
                _r9_put_stg(m, stg_i, prod_ep, 0)
                m[cb] = 1
                m[cb + 8] = prod_ep
                m[cb + 16] = (-prod_ep) & mask64
                m[cb + 72 * 8] = prod_ep
            if exp_ep is not None:
                m[cb + 135 * 8] = (-exp_ep) & mask64
            pfx9 = [cb, 200_000, 1, 2, 300_000, 3, rb, 4] if chk_r8 == 1 else [cb, 200_000, 1, rb, 300_000, 3]
            ka9 = pfx9 + [500_000, 5, 600_000, (seq_i % 64) * 64, ((seq_i + 32) % 64) * 64, 700_000]
            ws9 = _run_ccu_ops(ops_seq, ka9, m)
            pay9 = [(s - 200_000, d - 300_000, n) for s, d, n in ws9 if 300_000 <= d < 400_000]
            return m[700_000], mb_mod._u64_to_i64(m.get(rb, 0)), pay9

        m_torn = _r8_new_mem()
        assert _r9_run_stg(m_torn, 0, 0, exp_ep=1)[:2] == (2, -1)
        r8_ops.trigger = ("if_begin", "l2okc_s_0" if chk_r8 == 1 else "chk_l2okc")
        r8_ops.action = lambda m=m_torn: _r9_put_stg(m, 0, None, 128)
        assert _r9_run_stg(m_torn, 0, 1, prod_ep=2, exp_ep=2) == (2, -2, [])
        assert r8_ops.action is None

        m_s1 = _r8_new_mem()
        assert _r9_run_stg(m_s1, 0, 0, prod_ep=1)[:2] == (0, 1)
        assert _r9_run_stg(m_s1, 0, 1, prod_ep=2)[:2] == (0, 2)
        assert _r9_run_stg(m_s1, 1, 2) == (2, -3, [])
        assert _r9_run_stg(m_s1, 1, 3, prod_ep=3) == (2, -4, [])

        m_64 = _r8_new_mem()
        for seq64 in range(64):
            assert _r9_run_stg(m_64, seq64, seq64, prod_ep=seq64 + 1)[:2] == (0, seq64 + 1)
        assert _r9_run_stg(m_64, 0, 64) == (2, -65, [])

        m_ps = _r8_new_mem()
        assert _r9_run_stg(m_ps, 0, 0, prod_ep=1)[:2] == (0, 1)
        assert _r9_run_stg(m_ps, 1, 1, prod_ep=1)[:2] == (0, 1)
        assert _r9_run_stg(m_ps, 0, 2) == (2, -2, [])
        assert _r9_run_stg(m_ps, 1, 3, prod_ep=2)[:2] == (0, 2)
        res_ps = _r9_run_stg(m_ps, 0, 4, prod_ep=3)
        assert res_ps[:2] == (0, 3) and sum(n for _, _, n in res_ps[2]) == r8_sz

        m_pe = _r8_new_mem()
        m_pe[500_000] = mb_mod.STATUS_TIMEOUT
        assert _r9_run_stg(m_pe, 0, 0, prod_ep=1) == (2, -1, [])

        loop_hist: dict[str, int] = {}

        class _CountLoopOps(list):

            def __getitem__(self, idx_op):
                op_item = super().__getitem__(idx_op)
                if op_item[0] == "dowhile_end":
                    loop_hist[op_item[-1]] = loop_hist.get(op_item[-1], 0) + 1
                loop_hist["total"] = loop_hist.get("total", 0) + 1
                return op_item

        m_lc = _r8_new_mem()
        assert _r9_run_stg(m_lc, 0, 0, prod_ep=1, exp_ep=3, ops_seq=_CountLoopOps(r8_ops)) == (2, -3, [])
        assert loop_hist.get("l2ct_s_0", 0) == 0 and loop_hist.get("chk_l2ct", 0) == 0
        assert loop_hist["total"] < 600

    # Round-9 chunked 65/66-rank XN budget (< 400 A5 blockXnReq), non-prefix subgroup [0, 2] device_index lookup,
    # and collective world_size validation across asymmetric callers
    for ws_chk in (17, 18, 65, 66):
        c_chk_scale = _MockMailboxCtx(ws_chk)
        mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_chk_scale, 2, True, True, spin_timeout_iters=2,
                                                            track_peer_status=True)
        progs_chk = _per_prog_op_counts(c_chk_scale.ext.ops)
        assert progs_chk
        for cnt_chk in progs_chk:
            xn_vars_chk = cnt_chk.get("var", 0) + cnt_chk.get("bvar", 0)
            xn_tot_chk = (xn_vars_chk + cnt_chk.get("la_tok", 0) + 2 * cnt_chk.get("la_ptr", 0) +
                          cnt_chk.get("ra_tok", 0) + 2 * cnt_chk.get("ra_ptr", 0) + 1)
            assert xn_tot_chk < 250, f"chunked world_size={ws_chk} exceeded A5 XN budget: {xn_tot_chk}"
            xn91_chk = (xn_vars_chk + cnt_chk.get("la_h", 0) + cnt_chk.get("ra_h", 0) + cnt_chk.get("if_begin", 0) +
                        cnt_chk.get("dowhile_begin", 0))
            assert xn91_chk < 400, f"chunked world_size={ws_chk} exceeded CANN 9.1 400-XN budget: {xn91_chk}"
            if ws_chk >= 65:
                assert xn_vars_chk < 100, f"expected GM-staged chunked XN vars < 100 at ws={ws_chk}, got {xn_vars_chk}"

    for ws_o, slots_o, spl_o, pub_o in ((4, 22, 1, True), (2, 65, 1, True), (4, 1, 2, False), (4, 1, 2, True)):
        c_ord_scale = _MockMailboxCtx(ws_o)
        r_ord = mb_mod.compute_ready_base_word(slots_o * c_ord_scale.n_peers)
        mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(
            c_ord_scale,
            slots_o,
            r_ord,
            r_ord + 64,
            False,
            True,
            publish_ready=pub_o,
            stages_per_launch=spl_o,
            use_gm_peers=False,
            multi_src=False,
            track_peer_status=True,
        )
        for cnt_o in _per_prog_op_counts(c_ord_scale.ext.ops):
            xn91_o = (cnt_o.get("var", 0) + cnt_o.get("bvar", 0) + cnt_o.get("la_h", 0) + cnt_o.get("ra_h", 0) +
                      cnt_o.get("if_begin", 0) + cnt_o.get("dowhile_begin", 0))
            assert xn91_o < 400, f"ordinary (ws={ws_o}, slots={slots_o}, spl={spl_o}) exceeded CANN 9.1 XN budget: {xn91_o}"

    import unittest.mock as _umock

    ctx_mod = import_module(".context", ccu.__name__)
    ops_mod = import_module(".ops", ccu.__name__)

    class _StopSubgroupStream(Exception):
        pass

    comm_lookup_args: list[int] = []
    fake_be = type("_FakeBe", (),
                   {"get_hccl_comm": staticmethod(lambda dev_arg: comm_lookup_args.append(dev_arg) or 321)})()
    fake_pg = type("_FakePg", (), {"_get_backend": staticmethod(lambda _dev: fake_be)})()
    with _umock.patch.object(ctx_mod, "load_ccu_ext",
                             return_value=type("_E", (), {"query_ccu_ins": staticmethod(lambda _c: 99)})()), \
         _umock.patch.object(ctx_mod.dist, "is_initialized", return_value=True), \
         _umock.patch.object(ctx_mod.dist, "get_rank", return_value=1), \
         _umock.patch.object(ctx_mod.dist, "get_world_size", return_value=2), \
         _umock.patch.object(ctx_mod.dist, "get_process_group_ranks", return_value=[0, 2]), \
         _umock.patch.object(ctx_mod.dist, "new_group", return_value=fake_pg), \
         _umock.patch.object(ctx_mod.dist, "all_reduce", side_effect=lambda *_a, **_k: None), \
         _umock.patch.object(ctx_mod.torch, "zeros",
                             side_effect=lambda *_a, **_k: type("_Z", (), {"fill_": lambda self, _v: None, "item": lambda self: 2})()), \
         _umock.patch.object(ctx_mod.torch, "npu",
                             type("_Npu", (), {"current_device": staticmethod(lambda: 2), "synchronize": staticmethod(lambda: None), "Stream": staticmethod(lambda **_k: (_ for _ in ()).throw(_StopSubgroupStream()))})(),
                             create=True):
        for parent_cand in (fake_pg, object()):
            comm_lookup_args.clear()
            with pytest.raises(_StopSubgroupStream):
                ctx_mod.CcuContext(parent_cand)
            assert comm_lookup_args == [
                2
            ], f"expected get_hccl_comm([2]) for subgroup [0, 2] on npu:2, got {comm_lookup_args}"

    ws_collective_log: list[tuple[int, str | None]] = []
    for sim_rank, sim_ws in enumerate((3, 2)):
        fake_ctx_ws = type(
            "_FakeWsCtx",
            (),
            {
                "rank":
                sim_rank,
                "world_size":
                2,
                "validate_collective_args":
                staticmethod(lambda err, r=sim_rank: (
                    ws_collective_log.append((r, err)),
                    (_ for _ in ()).throw(ValueError(err or "Peer rank 0 failed collective validation")),
                )),
            },
        )()
        with pytest.raises(ValueError):
            ops_mod._validate_custom_op_world_size(sim_ws, fake_ctx_ws)
    assert [r for r, _ in ws_collective_log] == [0, 1]

    # Round-10 unit checks:
    #   1. Delayed uncommitted put(epoch=1, size=32) or put(epoch=None, size=0) after valid commit(2) sets ctrl[1]=-1
    #      and rejects the invalidated wakeup (`(2, -2, 0)` instead of false `(0, 2, 0)`).
    #   2. Mixed explicit + automatic global epochs (`explicit 1` -> `-2`; `auto 1` + `explicit 2..64` -> `-65`).
    #   3. Multi-source (`multi_src=True`, `num_slots=2`) at 65/80/128 ranks enables `_use_gm_peers=True` (< 100 XNs).
    #   4. Member-only Gloo subgroup fallback preserves `_world.group_count`, and `create_subgroup(...,
    #      use_local_synchronization=True)` agrees on group names after an asymmetric `[0, 2]` subgroup.
    #   5. Asymmetric `allgather_matmul` dispatch (rank 0 default custom-op vs rank 1 `out=` / `overlap_threshold=0`)
    #      executes identical collective gather ordering across ranks.
    for chk_r10 in (1, 2):
        c_r10 = _MockMailboxCtx(2)
        if chk_r10 == 1:
            mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_r10, 1, 72, 136, False, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        else:
            mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_r10, 2, True, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        ops_r10 = c_r10.ext.ops

        def _r10_new_mem(mode_v: int = mb_mod._EPOCH_MODE_AUTO) -> dict[int, int]:
            return {
                500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64,
                500_000 + mb_mod._ERR_EPOCH_MODE_BYTE_OFF: mode_v,
                500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-1) & mask64,
                600_000: 800_000,
                600_008: 7,
            }

        def _r10_run(m: dict[int, int], seq_i: int, exp_i: int | None = None) -> tuple[int, int, int]:
            if exp_i is not None:
                m[100_000 + 135 * 8] = (-exp_i) & mask64
            pfx10 = [100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4
                     ] if chk_r10 == 1 else [100_000, 200_000, 1, 400_000, 300_000, 3]
            ka10 = pfx10 + [500_000, 5, 600_000, (seq_i % 64) * 64, ((seq_i + 32) % 64) * 64, 700_000]
            ws10 = _run_ccu_ops(ops_r10, ka10, m)
            pay10 = sum(n for _, d, n in ws10 if 300_000 <= d < 400_000)
            return m[700_000], mb_mod._u64_to_i64(m.get(400_000, 0)), pay10

        for late_ep, late_sz in ((1, 32), (None, 0), (None, 32)):
            m_lp = _r10_new_mem()
            assert _r10_run(m_lp, 0, 1) == (2, -1, 0)
            # Commit valid epoch 2, then overwrite descriptor + invalidate ctrl[1] = -1 via delayed uncommitted put
            m_lp[100_000] = 1
            m_lp[100_000 + 8] = (-1) & mask64
            m_lp[100_000 + 16] = (-2) & mask64
            m_lp[100_000 + 72 * 8] = 2
            m_lp[100_000 + 64] = ((-1 - 128) & mask64) if (chk_r10 == 2 and late_ep is None) else 128
            m_lp[100_000 + 72] = 128
            m_lp[100_000 + 80] = (late_sz // 2) if chk_r10 == 2 else late_sz
            m_lp[100_000 + 88] = ((late_sz - late_sz // 2) if chk_r10 == 2 else
                                  ((mb_mod._DESC_PENDING_GEN if late_ep is None else late_ep) & mask64))
            if chk_r10 == 2:
                m_lp[100_000 + 80 * 8] = 0 if (late_ep is not None and late_sz == 0) else (late_ep or 2)
            assert _r10_run(m_lp, 1, 2) == (2, -2, 0)

        for gl_sched in ("explicit_first", "explicit_2_to_64"):
            m_gl = _r10_new_mem(mb_mod._EPOCH_MODE_GLOBAL)
            cnt_gl = 1 if gl_sched == "explicit_first" else 64
            for ep_i in range(1, cnt_gl + 1):
                is_exp = gl_sched == "explicit_first" or ep_i > 1
                m_gl[100_000] = 1
                m_gl[100_000 + 8] = ep_i
                m_gl[100_000 + 16] = (-ep_i) & mask64
                m_gl[100_000 + 72 * 8] = ep_i
                m_gl[100_000 + 64] = 0
                m_gl[100_000 + 72] = 0
                m_gl[100_000 + 80] = 16 if chk_r10 == 2 else 32
                m_gl[100_000 + 88] = 16 if chk_r10 == 2 else ep_i
                if chk_r10 == 2:
                    m_gl[100_000 + 80 * 8] = ep_i
                assert _r10_run(m_gl, ep_i - 1, ep_i if is_exp else None) == (0, ep_i, 32)
            assert _r10_run(m_gl, cnt_gl) == (2, -(cnt_gl + 1), 0)

    for ws_ms in (65, 80, 128):
        c_ms = _MockMailboxCtx(ws_ms)
        rb_ms = mb_mod.compute_ready_base_word(2 * c_ms.n_peers)
        mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_ms, 2, rb_ms, rb_ms + 64, False, True, use_gm_peers=True,
                                                            multi_src=True, spin_timeout_iters=2,
                                                            track_peer_status=True)
        for cnt_ms in _per_prog_op_counts(c_ms.ext.ops):
            xn_ms = (cnt_ms.get("var", 0) + cnt_ms.get("bvar", 0) + cnt_ms.get("la_tok", 0) + cnt_ms.get("ra_tok", 0) +
                     2 * (cnt_ms.get("la_ptr", 0) + cnt_ms.get("ra_ptr", 0)) + 1)
            assert xn_ms < 150, f"multi_src GM-staged sidecar at ws={ws_ms} used {xn_ms} XNs"
            xn91_ms = (cnt_ms.get("var", 0) + cnt_ms.get("bvar", 0) + cnt_ms.get("la_h", 0) + cnt_ms.get("ra_h", 0) +
                       cnt_ms.get("if_begin", 0) + cnt_ms.get("dowhile_begin", 0))
            assert xn91_ms < 400, f"multi_src GM-staged sidecar at ws={ws_ms} exceeded CANN 9.1 400-XN budget: {xn91_ms}"

    for ws_91, sl_91, ch_91, st_91, mu_91 in (
        (4, 1, 1, 1, False),
        (16, 4, 1, 1, False),
        (4, 1, 1, 4, False),
        (32, 2, 1, 1, True),
        (128, 1, 1, 1, False),
        (128, 2, 1, 1, True),
        (128, 1, 2, 1, False),
    ):
        c_91 = _MockMailboxCtx(ws_91)
        gm_91 = (ws_91 - 1) > ccu.CcuContext._MAX_INLINE_PEERS
        if ch_91 == 1:
            rb_91 = mb_mod.compute_ready_base_word(sl_91 * (ws_91 - 1))
            cw_91 = rb_91 + 8 * max(8, sl_91 + 1)
            mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(
                c_91,
                sl_91,
                rb_91,
                cw_91,
                False,
                True,
                stages_per_launch=st_91,
                use_gm_peers=gm_91,
                multi_src=mu_91,
                track_peer_status=True,
            )
        else:
            mb_mod.CcuPipelinedMailbox._register_chunked_kernel(
                c_91,
                ch_91,
                True,
                True,
                use_gm_peers=gm_91,
                track_peer_status=True,
            )
        for cnt_91 in _per_prog_op_counts(c_91.ext.ops):
            xn91_tot = (cnt_91.get("var", 0) + cnt_91.get("bvar", 0) + cnt_91.get("la_h", 0) + cnt_91.get("ra_h", 0) +
                        cnt_91.get("if_begin", 0) + cnt_91.get("dowhile_begin", 0))
            assert xn91_tot < 400, (f"CANN 9.1 XN budget exceeded for (ws={ws_91}, slots={sl_91}, chunks={ch_91}, "
                                    f"stages={st_91}, multi={mu_91}): {xn91_tot}")

    import threading
    from concurrent.futures import ThreadPoolExecutor

    for disp_var in ("default", "out", "threshold"):
        disp_sends: list[list[object]] = [[], []]
        disp_bar = threading.Barrier(2, timeout=3)
        # Run both ranks concurrently against a shared gather barrier
        orig_is_init = ops_mod.dist.is_initialized
        orig_get_ws = ops_mod.dist.get_world_size
        orig_ago = ops_mod.dist.all_gather_object
        orig_ctx_get = ctx_mod.CcuContext.get
        orig_npu = getattr(torch, "npu", None)
        tls_rk = threading.local()

        def _shared_ago(out_l, val_o, group=None):
            rk = tls_rk.rk
            idx_s = len(disp_sends[rk])
            disp_sends[rk].append(val_o)
            disp_bar.wait()
            out_l[:] = [lg[idx_s] for lg in disp_sends]

        def _make_fctx(rk: int):
            fc = object.__new__(ctx_mod.CcuContext)
            fc.rank, fc.world_size, fc.parent_group = rk, 2, None
            fc._cache_generation = 0
            fc.ordered_peers = [1 - rk]
            fc.ccu_stream = type("_S", (), {"npu_stream": 2})()
            fc.get_workspace = lambda _n, sh, dt: torch.zeros(sh, dtype=dt)
            fc.mark_workspace_used = lambda *_a: None
            fc.tensor_ptr_and_token = lambda _t: (rk + 1, rk + 11)
            fc.sync_entry_stream = lambda *_a: None
            fc.launch_p2p_multi = lambda *_a, **_k: None
            fc.record_completion = lambda *_a: type("_W", (), {"wait": lambda self, *_x: None})()
            return fc

        ctxs_pair = [_make_fctx(0), _make_fctx(1)]
        try:
            ops_mod.dist.is_initialized = lambda: True
            ops_mod.dist.get_world_size = lambda *_a, **_k: 2
            ops_mod.dist.all_gather_object = _shared_ago
            ctx_mod.CcuContext.get = classmethod(lambda _cls, _g=None: ctxs_pair[tls_rk.rk])
            torch.npu = type("_NpuS", (),
                             {"current_stream": staticmethod(lambda: type("_CS", (), {"npu_stream": 1})())})()

            def _worker_d(rk: int, dv: str = disp_var) -> None:
                tls_rk.rk = rk
                kw_d: dict[str, object] = {}
                if rk == 1 and dv == "out":
                    kw_d["out"] = torch.empty((4, 3), dtype=torch.float32)
                if rk == 1 and dv == "threshold":
                    kw_d["overlap_threshold"] = 0
                out_d = ops_mod.allgather_matmul(torch.ones((2, 3), dtype=torch.float32),
                                                 torch.eye(3, dtype=torch.float32), **kw_d)
                assert out_d.shape == (4, 3)

            with ThreadPoolExecutor(max_workers=2) as ex_d:
                list(ex_d.map(_worker_d, (0, 1)))
        finally:
            ops_mod.dist.is_initialized = orig_is_init
            ops_mod.dist.get_world_size = orig_get_ws
            ops_mod.dist.all_gather_object = orig_ago
            ctx_mod.CcuContext.get = orig_ctx_get
            if orig_npu is not None:
                torch.npu = orig_npu
        assert disp_sends == [
            [(1, 11, ("all_gather", 24, "torch.float32", True, ("allgather_matmul", 2, 3)))],
            [(2, 12, ("all_gather", 24, "torch.float32", True, ("allgather_matmul", 2, 3)))],
        ]

    # Round-11 unit checks:
    #   1. Store order in ccu_publish_slice_desc invalidates _WAKE_EPOCH_CONFIG (-1) before chunked generation store.
    #   2. Non-unit initial_epoch=10 explicit launch (10) advances automatic recovery counter to -11 (while preserving
    #      untouched stage seed -100 when overriding stage 0 to 1 < 100).
    #   3. Unversioned wakeups (ready=0) are rejected whenever an explicit/floor epoch is active, and pending
    #      descriptors (-2 / negative chunked src) are always rejected independently of candidate epoch.
    #   4. Mixing functional and destination-passing collectives, uniform vs explicit [1, 1] all_to_all splits,
    #      matmul_reduce_scatter num_chunks=1 vs 2 panel agreement, and reordered [2, 0] Gloo subgroup fallback.
    mb_body_pub = (Path(
        mb_mod.__file__).read_text().split("def ccu_publish_slice_desc(")[1].split("def ccu_publish_ready_value(")[0])
    assert mb_body_pub.index("tl.store(stage_ctrl_ptr + _WAKE_EPOCH_CONFIG") < mb_body_pub.index(
        "tl.store(stage_ctrl_ptr + rbw + 8 + slice_idx")

    for chk_r11 in (1, 2):
        c_r11 = _MockMailboxCtx(2)
        if chk_r11 == 1:
            mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_r11, 1, 72, 136, False, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        else:
            mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_r11, 2, True, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        ops_r11 = c_r11.ext.ops

        def _r11_run(mem_d: dict[int, int], seq_n: int, exp_e: int | None = None) -> tuple[int, int, int]:
            if exp_e is not None:
                mem_d[100_000 + 135 * 8] = (-exp_e) & mask64
            ka = ([100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4]
                  if chk_r11 == 1 else [100_000, 200_000, 1, 400_000, 300_000, 3])
            ka.extend([500_000, 5, 600_000, (seq_n % 64) * 64, ((seq_n + 32) % 64) * 64, 700_000])
            w_d = _run_ccu_ops(ops_r11, ka, mem_d)
            pay_b = sum(nb for _, dst_a, nb in w_d if 300_000 <= dst_a < 400_000)
            return mem_d[700_000], mb_mod._u64_to_i64(mem_d.get(400_000, 0)), pay_b

        m_seed10 = {
            100_000 + 4 * 8: (1 << 32) | 72,
            100_000 + 6 * 8: 2 if chk_r11 == 2 else 0,
            500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-10) & mask64,
            500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-10) & mask64,
            500_000 + mb_mod._ERR_EPOCH_MODE_BYTE_OFF: mb_mod._EPOCH_MODE_AUTO,
            600_000: 800_000,
            600_008: 7,
        }
        m_seed10.update({
            100_000: 1,
            100_000 + 8: 10,
            100_000 + 16: (-10) & mask64,
            100_000 + 72 * 8: 10,
            100_000 + 8 * 8: 0,
            100_000 + 9 * 8: 0,
            100_000 + 10 * 8: 16 if chk_r11 == 2 else 32,
            100_000 + 11 * 8: 16 if chk_r11 == 2 else 10,
        })
        if chk_r11 == 2:
            m_seed10[100_000 + 80 * 8] = 10
        assert _r11_run(m_seed10, 0, exp_e=10) == (0, 10, 32)
        assert _r11_run(m_seed10, 1, exp_e=None) == (2, -11, 0)

        if chk_r11 == 2:
            m_dgen = {
                100_000 + 4 * 8: (1 << 32) | 72,
                100_000 + 6 * 8: 2,
                500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64,
                500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-1) & mask64,
                500_000 + mb_mod._ERR_EPOCH_MODE_BYTE_OFF: mb_mod._EPOCH_MODE_AUTO,
                600_000: 800_000,
                600_008: 7,
            }
            assert _r11_run(m_dgen, 0, exp_e=1) == (2, -1, 0)
            m_dgen.update({
                100_000: 1,
                100_000 + 8: (-1) & mask64,
                100_000 + 16: (-2) & mask64,
                100_000 + 72 * 8: 2,
                100_000 + 8 * 8: 0,
                100_000 + 9 * 8: 0,
                100_000 + 10 * 8: 16,
                100_000 + 11 * 8: 16,
                100_000 + 80 * 8: 1,
            })
            assert _r11_run(m_dgen, 1, exp_e=2) == (2, -2, 0)

        for exp_unv in (5, 1, None):
            m_unv = {
                100_000 + 4 * 8: (1 << 32) | 72,
                100_000 + 6 * 8: 2 if chk_r11 == 2 else 0,
                500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64,
                500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-1) & mask64,
                500_000 + mb_mod._ERR_EPOCH_MODE_BYTE_OFF: mb_mod._EPOCH_MODE_AUTO,
                600_000: 800_000,
                600_008: 7,
                100_000: 1,
                100_000 + 8: 0,
                100_000 + 16: 0,
                100_000 + 72 * 8: 0,
                100_000 + 9 * 8: 0,
            }
            if chk_r11 == 2:
                m_unv.update({100_000 + 8 * 8: (-1) & mask64, 100_000 + 10 * 8: 16, 100_000 + 11 * 8: 16})
            else:
                m_unv.update(
                    {100_000 + 8 * 8: 0, 100_000 + 10 * 8: 32, 100_000 + 11 * 8: mb_mod._DESC_PENDING_GEN & mask64})
            exp_neg_unv = -(exp_unv if exp_unv is not None else 1)
            assert _r11_run(m_unv, 0, exp_e=exp_unv) == (2, exp_neg_unv, 0)

    def _run_r11_pair(fn_r0, fn_r1):
        r11_sends: list[list[object]] = [[], []]
        r11_rs_bytes: list[list[int]] = [[], []]
        r11_bar = threading.Barrier(2, timeout=3)
        orig_is_i = ops_mod.dist.is_initialized
        orig_gws = ops_mod.dist.get_world_size
        orig_ago_op = ops_mod.dist.all_gather_object
        orig_cget = ctx_mod.CcuContext.get
        orig_npu_m = getattr(torch, "npu", None)
        tls_p = threading.local()

        def _ago_p(out_l, val_o, group=None):
            rk_p = tls_p.rk
            idx_p = len(r11_sends[rk_p])
            r11_sends[rk_p].append(val_o)
            r11_bar.wait()
            out_l[:] = [lg[idx_p] for lg in r11_sends]

        def _mk_pctx(rk_p: int):
            fc = object.__new__(ctx_mod.CcuContext)
            fc.rank, fc.world_size, fc.parent_group = rk_p, 2, None
            fc._cache_generation = 0
            fc.ordered_peers = [1 - rk_p]
            fc.ccu_stream = type("_S", (), {"npu_stream": 2})()
            fc.get_workspace = lambda _n, sh, dt: torch.zeros(sh, dtype=dt)
            fc.mark_workspace_used = lambda *_a: None
            fc.tensor_ptr_and_token = lambda _t: (rk_p + 10, rk_p + 20)
            fc.sync_entry_stream = lambda *_a: None
            fc.write_reduce_kernel_for_dtype = lambda _dt: (1, 0)
            fc.launch_p2p_multi = lambda *_a, **_k: None
            fc.launch_write_reduce = lambda _k, _tk, nb, _tr, **_kw: r11_rs_bytes[rk_p].append(nb)
            fc.record_completion = lambda *_a: type("_W", (), {"wait": lambda self, *_x: None})()
            return fc

        p_ctxs = [_mk_pctx(0), _mk_pctx(1)]
        try:
            ops_mod.dist.is_initialized = lambda: True
            ops_mod.dist.get_world_size = lambda *_a, **_k: 2
            ops_mod.dist.all_gather_object = _ago_p
            ctx_mod.CcuContext.get = classmethod(lambda _cls, _g=None: p_ctxs[tls_p.rk])
            torch.npu = type("_NpuS", (),
                             {"current_stream": staticmethod(lambda: type("_CS", (), {"npu_stream": 1})())})()

            def _wrk(rk_p: int):
                tls_p.rk = rk_p
                return fn_r0() if rk_p == 0 else fn_r1()

            with ThreadPoolExecutor(max_workers=2) as ex_p:
                res_p = list(ex_p.map(_wrk, (0, 1)))
        finally:
            ops_mod.dist.is_initialized = orig_is_i
            ops_mod.dist.get_world_size = orig_gws
            ops_mod.dist.all_gather_object = orig_ago_op
            ctx_mod.CcuContext.get = orig_cget
            if orig_npu_m is not None:
                torch.npu = orig_npu_m
        return r11_sends, r11_rs_bytes, res_p

    s_mix_ag, _, _ = _run_r11_pair(
        lambda: ops_mod.all_gather(torch.ones((2, 4), dtype=torch.float16)),
        lambda: coll_mod.ccu_all_gather_into_tensor(torch.empty(
            (4, 4), dtype=torch.float16), torch.ones((2, 4), dtype=torch.float16)),
    )
    assert s_mix_ag == [
        [(10, 20, ("all_gather", 16, "torch.float16", True))],
        [(11, 21, ("all_gather", 16, "torch.float16", True))],
    ]

    _run_r11_pair(
        lambda: ops_mod.all_to_all(torch.ones((2, 4), dtype=torch.float16)),
        lambda: ops_mod.all_to_all(torch.ones((2, 4), dtype=torch.float16), [1, 1], [1, 1]),
    )
    _, rs_b_mm, _ = _run_r11_pair(
        lambda: ops_mod.matmul_reduce_scatter(torch.ones(
            (4, 32), dtype=torch.float16), torch.ones((32, 256), dtype=torch.float16), num_chunks=1),
        lambda: ops_mod.matmul_reduce_scatter(torch.ones(
            (4, 32), dtype=torch.float16), torch.ones((32, 256), dtype=torch.float16), num_chunks=2),
    )
    assert rs_b_mm == [[1024], [1024]]

    # Round-12 unit checks:
    #   1. Asymmetric dtype TypeError in ccu_all_gather_into_tensor / ccu_reduce_scatter_tensor participates in
    #      exactly one exchange per rank ([1, 1]) without exception-based retry deadlock.
    #   2. Empty [0, 4] sender in ccu_all_to_all_single computes exact trailing row_bytes (8 B) matching non-empty peers.
    #   3. Explicit floor expected_epoch=10 with actual commit(11) advances next auto timeout to -12 and rejects delayed 12.
    #   4. Asymmetric first stage-1 timeout under epoch_mode="auto" publishes (-1, -1) and recovers at stage-1 epoch 2.
    #   5. _reclaim_completed_events drains pending host-queued stream waits before recycling event handles for C++ record.
    for coll_fn, sh_bad, sh_ok in (
        (coll_mod.ccu_all_gather_into_tensor, ((4, 4), (2, 4)), ((4, 4), (2, 4))),
        (coll_mod.ccu_reduce_scatter_tensor, ((2, 4), (4, 4)), ((2, 4), (4, 4))),
    ):

        def _ty_r0(fn=coll_fn, sb=sh_bad):
            try:
                fn(torch.empty(sb[0], dtype=torch.float32), torch.ones(sb[1], dtype=torch.float16))
            except Exception as exc_0:
                return type(exc_0).__name__
            return "ok"

        def _ty_r1(fn=coll_fn, so=sh_ok):
            try:
                fn(torch.empty(so[0], dtype=torch.float16), torch.ones(so[1], dtype=torch.float16))
            except Exception as exc_1:
                return type(exc_1).__name__
            return "ok"

        s_ty2, _, out_ty2 = _run_r11_pair(_ty_r0, _ty_r1)
        assert out_ty2 == ["TypeError", "TypeError"] and [len(x) for x in s_ty2] == [1, 1]

    s_emp, _, _ = _run_r11_pair(
        lambda: coll_mod.ccu_all_to_all_single(torch.empty(
            (1, 4), dtype=torch.float16), torch.empty((0, 4), dtype=torch.float16), [0, 1], [0, 0]),
        lambda: coll_mod.ccu_all_to_all_single(torch.empty(
            (1, 4), dtype=torch.float16), torch.ones((2, 4), dtype=torch.float16), [0, 1], [1, 1]),
    )
    assert [len(x) for x in s_emp] == [2, 2]

    for chk_r12 in (1, 2):
        c_r12 = _MockMailboxCtx(2)
        if chk_r12 == 1:
            mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_r12, 1, 72, 136, False, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        else:
            mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_r12, 2, True, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        ops_r12 = c_r12.ext.ops

        def _mk_r12_runner(mode_code: int, seed_v: int = 1, _chk: int = chk_r12, _ops=ops_r12):
            mem_r12: dict[int, int] = {
                500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-seed_v) & mask64,
                500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-seed_v) & mask64,
                500_000 + mb_mod._ERR_EPOCH_MODE_BYTE_OFF: mode_code,
                600_000: 800_000,
                600_008: 7,
            }
            seq_box = [0]

            def _launch(stg_i: int, cmt: int | None = None, exp_v: int | None = None, peer_tmo: bool = False):
                ctrl_a = 100_000 + stg_i * 136 * 8
                rdy_a = 400_000 + stg_i * 128
                off_r = (seq_box[0] % 64) * 64
                clr_r = ((seq_box[0] + 32) % 64) * 64
                seq_box[0] += 1
                if peer_tmo:
                    mem_r12[500_000 + off_r] = mb_mod.STATUS_TIMEOUT
                mem_r12[ctrl_a + 32] = (1 << 32) | 72
                mem_r12[ctrl_a + 48] = 2 if _chk == 2 else 0
                if exp_v is not None:
                    mem_r12[ctrl_a + 135 * 8] = (-exp_v) & mask64
                if cmt is not None:
                    mem_r12.update({
                        ctrl_a: 1,
                        ctrl_a + 8: cmt,
                        ctrl_a + 16: (-cmt) & mask64,
                        ctrl_a + 72 * 8: cmt,
                        ctrl_a + 64: 0,
                        ctrl_a + 72: 0,
                        ctrl_a + 80: 16,
                        ctrl_a + 88: cmt if _chk == 1 else 16,
                    })
                    if _chk == 2:
                        mem_r12[ctrl_a + 80 * 8] = cmt
                ka_l = ([ctrl_a, 200_000, 1, 2, 300_000, 3, rdy_a, 4]
                        if _chk == 1 else [ctrl_a, 200_000, 1, rdy_a, 300_000, 3])
                ka_l.extend([500_000, 5, 600_000, off_r, clr_r, 700_000])
                dma_l = _run_ccu_ops(_ops, ka_l, mem_r12)
                pay_l = sum(nb for _, dst_l, nb in dma_l if 300_000 <= dst_l < 400_000)
                return mem_r12[700_000], mb_mod._u64_to_i64(mem_r12[rdy_a]), pay_l

            return _launch

        for mc_r12 in (mb_mod._EPOCH_MODE_GLOBAL, mb_mod._EPOCH_MODE_AUTO, mb_mod._EPOCH_MODE_PER_STAGE):
            rn_11 = _mk_r12_runner(mc_r12, 10)
            assert rn_11(0, 11, 10) == (0, 11, 16 * chk_r12)
            assert rn_11(0) == (2, -12, 0)
            assert rn_11(0, 12) == (2, -13, 0)

        mc_ps = mb_mod._EPOCH_MODE_PER_STAGE
        ra_12, rb_12 = _mk_r12_runner(mc_ps, 1), _mk_r12_runner(mc_ps, 1)
        assert ra_12(0, 1) == rb_12(0, 1) == (0, 1, 16 * chk_r12)
        assert (ra_12(1)[1], rb_12(1, 1, peer_tmo=True)[1]) == (-1, -1)
        assert ra_12(0, 2) == rb_12(0, 2) == (0, 2, 16 * chk_r12)
        assert ra_12(1, 2) == rb_12(1, 2) == (0, 2, 16 * chk_r12)

        # Round-13: under both `epoch_mode="global"` and `"auto"`, an asymmetric stage-1 timeout
        # (whether healthy peers commit global `epoch=2` or `epoch=1`) converges across ranks on `(-2, -2)`
        # and rejects delayed `epoch=2` on stage 1.
        for mc_gl in (mb_mod._EPOCH_MODE_GLOBAL, mb_mod._EPOCH_MODE_AUTO):
            for peer_ep in (2, 1):
                ga_13, gb_13 = _mk_r12_runner(mc_gl, 1), _mk_r12_runner(mc_gl, 1)
                assert ga_13(0, 1) == gb_13(0, 1) == (0, 1, 16 * chk_r12)
                assert ga_13(1) == gb_13(1, peer_ep, peer_tmo=True) == (2, -2, 0)
                assert ga_13(0, 3) == gb_13(0, 3) == (0, 3, 16 * chk_r12)
                assert ga_13(1, 2)[2] == 0

        # Round-13: delayed unversioned wakeup (`gen == 0`) excluded from subsequent versioned `epoch=2` commit.
        c_unv = _MockMailboxCtx(2)
        if chk_r12 == 1:
            mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_unv, 2, 72, 136, False, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        else:
            mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_unv, 2, True, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        m_unv: dict[int, int] = {
            500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64,
            500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-1) & mask64,
            600_000: 800_000,
            600_008: 7,
            100_032: ((2 if chk_r12 == 1 else 1) << 32) | 72,
            100_048: 2 if chk_r12 == 2 else 0,
            100_000 + 135 * 8: (-1) & mask64,
        }
        ka_u0 = ([100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4] if chk_r12 == 1 else
                 [100_000, 200_000, 1, 400_000, 300_000, 3]) + [500_000, 5, 600_000, 0, 2048, 700_000]
        _run_ccu_ops(c_unv.ext.ops, ka_u0, m_unv)
        assert (m_unv[700_000], mb_mod._u64_to_i64(m_unv[400_000])) == (2, -1)
        # Simulate delayed unversioned descriptor (`gen == 0`) on slot 0 + valid `epoch=2` on slot 1 (ordinary only)
        m_unv.update({
            100_000: 1,
            100_008: 2,
            100_016: (-2) & mask64,
            100_000 + 72 * 8: 2,
            100_000 + 80 * 8: (0 if chk_r12 == 2 else 2),
            100_064: 0,
            100_072: 0,
            100_080: 16,
            100_088: 0 if chk_r12 == 1 else 16,
            100_000 + 135 * 8: (-2) & mask64,
        })
        if chk_r12 == 1:
            m_unv.update({100_096: 64, 100_104: 64, 100_112: 24, 100_120: 2})
        ka_u1 = ka_u0[:-3] + [64, 2112, 700_000]
        dma_u1 = _run_ccu_ops(c_unv.ext.ops, ka_u1, m_unv)
        pay_u1 = sum(nb for _, dst_u, nb in dma_u1 if 300_000 <= dst_u < 400_000)
        assert (m_unv[700_000], mb_mod._u64_to_i64(m_unv[400_000]), pay_u1) == (0, 2, 24 if chk_r12 == 1 else 0)

    # Round-13: fused `publish_ready=False` (`double_pay`) records peer-error expiration and rejects stale substage replay.
    for pub_f13 in (True, False):
        c_f13 = _MockMailboxCtx(2)
        mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_f13, 1, 72, 136, False, True, publish_ready=pub_f13,
                                                            stages_per_launch=2, spin_timeout_iters=2,
                                                            track_peer_status=True)
        m_f13: dict[int, int] = {
            500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64,
            500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-1) & mask64,
            600_000: 800_000,
            600_008: 7,
            500_008: mb_mod.STATUS_TIMEOUT,
        }
        for sq_f in range(2):
            for st_f in (0, 1):
                ep_f = 1 if st_f == 1 else (sq_f + 1)
                cb_f = 100_000 + st_f * 136 * 8
                m_f13.update({
                    cb_f: 1,
                    cb_f + 8: ep_f,
                    cb_f + 16: (-ep_f) & mask64,
                    cb_f + 32: (1 << 32) | 72,
                    cb_f + 64: 128 * st_f,
                    cb_f + 72: 128 * st_f,
                    cb_f + 80: 16,
                    cb_f + 88: ep_f,
                    cb_f + 72 * 8: ep_f,
                })
            ka_f = [
                100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4, 500_000, 5, 600_000, sq_f * 64, (sq_f + 32) * 64,
                700_000
            ]
            dma_f = _run_ccu_ops(c_f13.ext.ops, ka_f, m_f13)
            if sq_f == 0:
                assert m_f13[700_008] == mb_mod.STATUS_TIMEOUT
        assert m_f13[700_008] != 0 and sum(nb for _, df, nb in dma_f if df == 300_128) == 0

    class _DelayedHostQueue:

        def __init__(self):
            self.waits: list[tuple[int, int]] = []
            self.pending: list[tuple[int, int]] = []
            self.last: dict[int, int] = {}

        def wait_event(self, ev_o):
            self.pending.append((ev_o.npu_event, self.last[ev_o.npu_event]))

        def flush(self, _idx: int):
            self.waits.extend((orig_k, self.last[p_ev]) for p_ev, orig_k in self.pending)
            self.pending.clear()

        def launch(self, _th, kh, _args, ptr, _stp):
            self.last[ptr] = kh
            return True

        def has_record_event(self):
            return True

    ev_r12_ctx = object.__new__(ctx_mod.CcuContext)
    ev_r12_ctx._free_events = [(type("_Ev12", (), {"npu_event": idx_e, "query": lambda self: True})(), idx_e)
                               for idx_e in range(1, 65)]
    ev_r12_ctx.ext = dq_12 = _DelayedHostQueue()
    ev_r12_ctx.ccu_stream = ev_r12_ctx._ccu_stream_ptr = 3
    ev_r12_ctx.thread_handle = 4
    ev_r12_ctx.device_index = 0
    ev_r12_ctx._pending_event_recycle = []
    ev_r12_ctx._events_since_flush = 0
    ev_r12_ctx._flush_host_task_queue = dq_12.flush
    for k_idx in range(1, 66):
        w_ev = ev_r12_ctx.launch_and_record(k_idx, ())
        w_ev.wait(dq_12)
        del w_ev
    dq_12.flush(0)
    assert [(orig_k, obs_k) for orig_k, obs_k in dq_12.waits if orig_k != obs_k] == []

    # Round-13: per-stream host queues (`PER_STREAM_QUEUE=1`) flush `expected_epoch` inside `ccu_stream` scope,
    # drain separate consumer streams before event reuse, and enforce collective `(shard_bytes, pre_sync)` agreement.
    active_q_box: list[object] = []

    class _PerStreamQueue:

        def __init__(self):
            self.tasks: list[object] = []
            self.waits: list[tuple[int, int]] = []

        def wait_event(self, ev_ps):
            orig = rec_ps[ev_ps.npu_event]
            self.tasks.append(lambda p=ev_ps.npu_event, o=orig: self.waits.append((o, rec_ps[p])))

        def drain(self):
            for fn_t in list(self.tasks):
                fn_t()  # type: ignore[operator]
            self.tasks.clear()

    rec_ps: dict[int, int] = {}
    launch_ep_obs: list[int] = []
    active_q_box.append(_PerStreamQueue())

    import contextlib as _ctxlib

    @_ctxlib.contextmanager
    def _ps_stream_cm(q_target):
        prev_q = active_q_box[0]
        active_q_box[0] = q_target
        try:
            yield q_target
        finally:
            active_q_box[0] = prev_q

    class _DeferredEpochStore:
        val = 0

        def __setitem__(self, _k, v):
            active_q_box[0].tasks.append(lambda nv=v: setattr(self, "val", nv))  # type: ignore[attr-defined]

    ep_store = _DeferredEpochStore()
    fake_npu_ps = type(
        "_NpuPs", (), {
            "stream": staticmethod(_ps_stream_cm),
            "Stream": _PerStreamQueue,
            "current_stream": staticmethod(lambda: active_q_box[0]),
        })()
    with _umock.patch.object(torch, "npu", fake_npu_ps):
        for sep_q in (False, True):
            c_ps = object.__new__(ctx_mod.CcuContext)
            c_ps.ccu_stream = _PerStreamQueue()
            c_ps.device_index, c_ps._ccu_stream_ptr, c_ps.thread_handle = 0, 3, 4
            c_ps._free_events = [(type("_EvPs", (), {"npu_event": i, "query": lambda self: True})(), i)
                                 for i in range(1, 65)]
            c_ps._events_since_flush = 0
            c_ps._pending_event_recycle = []
            c_ps._flush_host_task_queue = lambda _d: active_q_box[0].drain()  # type: ignore[attr-defined]
            c_ps.ext = type(
                "_ExtPs", (), {
                    "launch":
                    staticmethod(lambda _t, k, _a, p, _s:
                                 (rec_ps.__setitem__(p, k), launch_ep_obs.append(ep_store.val), True)[-1]),
                    "has_record_event":
                    staticmethod(lambda: True),
                })()
            if not sep_q:
                mb_ps = object.__new__(mb_mod.CcuPipelinedMailbox)
                mb_ps.ctx = c_ps
                mb_ps.num_stages = mb_ps.stages_per_launch = 1
                mb_ps.ctrl_tensor, mb_ps.ctrl_stage_words = ep_store, 136
                mb_ps._kernel_handle, mb_ps._stage_args = 99, [()]
                mb_ps.prelaunch(0, expected_epoch=5)
                assert launch_ep_obs[-1] == -5
            cons_q = _PerStreamQueue() if sep_q else active_q_box[0]
            for k_ps in range(1, 66):
                w_ps_ev = c_ps.launch_and_record(k_ps, ())
                w_ps_ev.wait(cons_q)
                del w_ps_ev
            cons_q.drain()  # type: ignore[attr-defined]
            assert [(a_w, b_w) for a_w, b_w in cons_q.waits if a_w != b_w] == []  # type: ignore[attr-defined]

    for r1_sh, r1_ps in ((4, False), (8, True)):

        def _ag13_r0():
            try:
                ops_mod.all_gather(torch.ones(4, dtype=torch.float16))
            except Exception as exc_a0:
                return type(exc_a0).__name__
            return "ok"

        def _ag13_r1(sh=r1_sh, ps=r1_ps):
            try:
                coll_mod.ccu_all_gather_into_tensor(torch.empty(2 * sh, dtype=torch.float16),
                                                    torch.ones(sh, dtype=torch.float16), pre_sync=ps)
            except Exception as exc_a1:
                return type(exc_a1).__name__
            return "ok"

        s_ag13, _, out_ag13 = _run_r11_pair(_ag13_r0, _ag13_r1)
        assert out_ag13 == ["ValueError", "ValueError"] and [len(x) for x in s_ag13] == [1, 1]

    # Round-14 unit checks:
    #   1. Lower explicit overrides after an established global launch still advance the unwrapped launch counter
    #      (`stage 0 commit 1 -> stage 1 explicit 1 -> stage 1 explicit 2 -> stage 0 timeout == (2, -4, 0)`).
    #   2. Post-barrier `epoch_mode="auto"` recovery converges across ranks after both local producer errors
    #      (`STATUS_INVALID_PEER = 4`) and untouched-stage timeouts following multi-launch stage-0 progression.
    #   3. `CcuPipelinedMailbox.prelaunch` release wrappers forward `wait_streams` across 65+ launches on separate
    #      per-stream host queues (`flush_host_queue=False` and `flush_host_queue=True`).
    #   4. Pre-gather source-token failures (`TypeError`) and mixed `matmul_reduce_scatter` vs `reduce_scatter` plans
    #      (`ValueError`) fail collectively on gather #1 with `[0, 0]` CCU launches.
    for chk_r14 in (1, 2):
        c_r14 = _MockMailboxCtx(2)
        if chk_r14 == 1:
            mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_r14, 1, 72, 136, False, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        else:
            mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_r14, 2, True, True, spin_timeout_iters=2,
                                                                track_peer_status=True)
        ops_r14 = c_r14.ext.ops

        def _mk_r14_rank(mode_c14: int, _chk14: int = chk_r14, _ops14=ops_r14):
            mem14: dict[int, int] = {
                500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-1) & mask64,
                500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-1) & mask64,
                500_000 + mb_mod._ERR_EPOCH_MODE_BYTE_OFF: mode_c14,
                600_000: 800_000,
                600_008: 7,
            }
            seq14 = [0]

            def _step14(
                stg14: int,
                cmt14: int | None = None,
                exp14: int | None = None,
                peer_err14: int = 0,
                prod_st14: int = 0,
            ) -> tuple[int, int, int]:
                cb14 = 100_000 + stg14 * 136 * 8
                rb14 = 400_000 + stg14 * 128
                off14 = (seq14[0] % 64) * 64
                clr14 = ((seq14[0] + 32) % 64) * 64
                seq14[0] += 1
                if peer_err14:
                    mem14[500_000 + off14] = peer_err14
                mem14[cb14 + 32] = (1 << 32) | 72
                mem14[cb14 + 48] = 2 if _chk14 == 2 else 0
                if exp14 is not None:
                    mem14[cb14 + 135 * 8] = (-exp14) & mask64
                if cmt14 is not None:
                    mem14.update({
                        cb14: 1,
                        cb14 + 8: cmt14,
                        cb14 + 16: (-cmt14) & mask64,
                        cb14 + 24: cmt14 if prod_st14 else 0,
                        cb14 + 40: prod_st14,
                        cb14 + 72 * 8: cmt14,
                        cb14 + 64: 0,
                        cb14 + 72: 0,
                        cb14 + 80: 0 if prod_st14 else 16,
                        cb14 + 88: (0 if prod_st14 else (cmt14 if _chk14 == 1 else 16)),
                    })
                    if _chk14 == 2 and not prod_st14:
                        mem14[cb14 + 80 * 8] = cmt14
                ka14 = ([cb14, 200_000, 1, 2, 300_000, 3, rb14, 4]
                        if _chk14 == 1 else [cb14, 200_000, 1, rb14, 300_000, 3])
                ka14.extend([500_000, 5, 600_000, off14, clr14, 700_000])
                dma14 = _run_ccu_ops(_ops14, ka14, mem14)
                pay14 = sum(nb for _, d14, nb in dma14 if 300_000 <= d14 < 400_000)
                return mem14[700_000], mb_mod._u64_to_i64(mem14[rb14]), pay14

            return _step14

        for mc14 in (mb_mod._EPOCH_MODE_GLOBAL, mb_mod._EPOCH_MODE_AUTO):
            r_mix = _mk_r14_rank(mc14)
            assert r_mix(0, 1) == (0, 1, 16 * chk_r14)
            assert r_mix(1, 1, exp14=1) == (0, 1, 16 * chk_r14)
            assert r_mix(1, 2, exp14=2) == (0, 2, 16 * chk_r14)
            assert r_mix(0) == (mb_mod.STATUS_TIMEOUT, -4, 0)
            assert r_mix(0, 4) == (mb_mod.STATUS_TIMEOUT, -5, 0)

        ra_pe, rb_pe = _mk_r14_rank(mb_mod._EPOCH_MODE_AUTO), _mk_r14_rank(mb_mod._EPOCH_MODE_AUTO)
        assert ra_pe(0, 1) == rb_pe(0, 1) == (0, 1, 16 * chk_r14)
        loc_pe = ra_pe(1, 1, prod_st14=mb_mod.STATUS_INVALID_PEER)
        rem_pe = rb_pe(1, 1, peer_err14=mb_mod.STATUS_INVALID_PEER)
        assert loc_pe == rem_pe == (mb_mod.STATUS_INVALID_PEER, -2, 0)
        assert ra_pe(0, 2) == rb_pe(0, 2) == (mb_mod.STATUS_TIMEOUT, -3, 0)

        ra_at, rb_at = _mk_r14_rank(mb_mod._EPOCH_MODE_AUTO), _mk_r14_rank(mb_mod._EPOCH_MODE_AUTO)
        assert ra_at(0, 1) == rb_at(0, 1) == (0, 1, 16 * chk_r14)
        assert ra_at(0, 2) == rb_at(0, 2) == (0, 2, 16 * chk_r14)
        assert ra_at(1) == rb_at(1, 1, peer_err14=mb_mod.STATUS_TIMEOUT) == (mb_mod.STATUS_TIMEOUT, -3, 0)

    with _umock.patch.object(torch, "npu", fake_npu_ps):
        for sep_mb in (False, True):
            for flush_mb in (False, True):
                c_mb_ev = object.__new__(ctx_mod.CcuContext)
                c_mb_ev.ccu_stream = _PerStreamQueue()
                c_mb_ev.device_index, c_mb_ev._ccu_stream_ptr, c_mb_ev.thread_handle = 0, 3, 4
                c_mb_ev._has_c_record_event = True
                seq_box_mb = [0]

                def _mk_ev_mb(idx_m: int):
                    return type(
                        "_EvMb", (), {
                            "npu_event": idx_m,
                            "query": lambda self: True,
                            "record": lambda self, _st, _p=idx_m: rec_ps.__setitem__(_p, seq_box_mb[0]),
                        })()

                c_mb_ev._free_events = [(_mk_ev_mb(i), i) for i in range(1, 65)]
                c_mb_ev._events_since_flush = 0
                c_mb_ev._pending_event_recycle = []
                c_mb_ev._flush_host_task_queue = lambda _d: active_q_box[0].drain()  # type: ignore[attr-defined]
                c_mb_ev.ext = type(
                    "_ExtMb", (), {
                        "launch":
                        staticmethod(lambda _t, _k, _a, p=0, _s=0:
                                     (rec_ps.__setitem__(p, seq_box_mb[0]) if p else None, True)[-1]),
                        "has_record_event":
                        staticmethod(lambda: True),
                    })()
                box_ev = object.__new__(mb_mod.CcuPipelinedMailbox)
                box_ev.ctx = c_mb_ev
                box_ev.num_stages = box_ev.stages_per_launch = 1
                box_ev.ctrl_tensor, box_ev.ctrl_stage_words = ep_store, 136
                box_ev._kernel_handle, box_ev._stage_args = 1, [()]
                box_ev._launch_status_pool = list(range(256))
                box_ev._launch_status_base_ptr = 700_000
                box_ev._free_status_slots = list(range(256))
                cons_mb = _PerStreamQueue() if sep_mb else active_q_box[0]
                base_w_len = len(cons_mb.waits)  # type: ignore[attr-defined]
                for seq_m in range(1, 66):
                    seq_box_mb[0] = seq_m
                    w_mb_ev = box_ev.prelaunch(0, flush_host_queue=flush_mb)
                    assert w_mb_ev is not None
                    w_mb_ev.wait(cons_mb)
                    del w_mb_ev
                cons_mb.drain()  # type: ignore[attr-defined]
                assert [(a_m, b_m)
                        for a_m, b_m in cons_mb.waits[base_w_len:]
                        if a_m != b_m] == []  # type: ignore[attr-defined]

    bad_src_14 = torch.ones(4, 2, dtype=torch.float16)

    def _run_r14_pair(case_14: str):
        tls14 = threading.local()
        bar14 = threading.Barrier(2, timeout=3)
        hist14: list[list[object]] = [[], []]
        lnch14 = [0, 0]

        def _ago14(out14, val14, group=None):
            rk14 = tls14.rk
            ix14 = len(hist14[rk14])
            hist14[rk14].append(val14)
            bar14.wait()
            out14[:] = [hist14[0][ix14], hist14[1][ix14]]

        def _wrk14(rk14: int):
            tls14.rk = rk14
            c14 = _mock_ctx(rk14, 2)
            c14.ordered_peers = [1 - rk14]
            c14.ccu_stream = SimpleNamespace(npu_stream=2)
            c14.sync_entry_stream = lambda *_a: None
            c14.record_completion = lambda *_a: None
            c14.write_reduce_kernel_for_dtype = lambda _dt: (1, 0)
            c14.get_workspace = lambda _nm, sh, dt: torch.empty(sh, dtype=dt)
            c14.mark_workspace_used = lambda *_a: None

            def _tok14(t14):
                if case_14 == "src_tok" and rk14 == 0 and t14 is bad_src_14:
                    raise TypeError("CCU requires NPU tensors")
                return int(t14.data_ptr()), rk14 + 1

            c14.tensor_ptr_and_token = _tok14
            c14.launch_p2p_multi = lambda *_a, **_k: lnch14.__setitem__(rk14, lnch14[rk14] + 1)
            c14.launch_write_reduce = lambda *_a, **_k: lnch14.__setitem__(rk14, lnch14[rk14] + 1)
            tls14.ctx = c14
            try:
                if case_14 == "src_tok":
                    coll_mod.ccu_all_gather_into_tensor(torch.empty(8, 2, dtype=torch.float16), bad_src_14)
                elif rk14 == 0:
                    ops_mod.matmul_reduce_scatter(bad_src_14, torch.ones(2, 2, dtype=torch.float16))
                else:
                    coll_mod.ccu_reduce_scatter_tensor(torch.empty(2, 2, dtype=torch.float16), bad_src_14)
            except Exception as exc14:
                return type(exc14).__name__
            return "ok"

        with _umock.patch.object(dist, "is_initialized", return_value=True), \
             _umock.patch.object(dist, "get_world_size", return_value=2), \
             _umock.patch.object(dist, "all_gather_object", side_effect=_ago14), \
             _umock.patch.object(torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=1)), \
             _umock.patch.object(ctx_mod.CcuContext, "get", side_effect=lambda *_a, **_k: tls14.ctx):
            with ThreadPoolExecutor(max_workers=2) as ex14:
                res14 = list(ex14.map(_wrk14, (0, 1)))
        return res14, [len(h14) for h14 in hist14], lnch14

    assert _run_r14_pair("src_tok") == (["TypeError", "TypeError"], [1, 1], [0, 0])
    assert _run_r14_pair("mm_rs_mismatch") == (["ValueError", "ValueError"], [1, 1], [0, 0])

    # Round-15 unit checks:
    #   1. Shared two-barrier cancelled-epoch agreement (`local_candidate = max(expectation, verified_commit)`):
    #      - Auto epoch 1 -> both commit 7 with one invalid producer -> both report `(4, -7, 0)`, reject delayed 7,
    #        and in a separate run accept fresh 8.
    #      - Explicit floor 2 -> rank A times out while rank B commits 7 -> both report `(2, -7, 0)` and reject late 7.
    #      - Global `initial_epoch=100` -> initial explicit override 1 + commit 1 preserves untouched stage seed 100.
    #      - Split fallback (`force_split=True`) replays all subprograms in order for both success and cancellation.
    #   2. Multi-channel & large-rank CANN 9.1 `< 400` XN enforcement across 16/32/128 ranks, 2 channels, 16 independent
    #      sources, and chunked lane-1 parallel writes with conditional sparse-peer event waits.
    #   3. Pre-agreement overlapping GM snapshot registration, empty `RuntimeError()`, trainable `Parameter`
    #      `matmul_reduce_scatter` (`mm control` vs `mm mixed`), and thread-isolated `CcuContext.get`.
    for chk_r15 in (1, 2):
        for split_r15 in (False, True):
            c_r15 = _MockMailboxCtx(2)
            if chk_r15 == 1:
                kh_r15 = mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_r15, 1, 72, 136, False, True,
                                                                             spin_timeout_iters=2,
                                                                             track_peer_status=True,
                                                                             force_split=split_r15)
            else:
                kh_r15 = mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_r15, 2, True, True, spin_timeout_iters=2,
                                                                             track_peer_status=True,
                                                                             force_split=split_r15)
            assert isinstance(kh_r15, tuple) if split_r15 else isinstance(kh_r15, int)
            ops_r15 = c_r15.ext.ops

            def _mk_r15_state(mode_v15: int = mb_mod._EPOCH_MODE_AUTO, seed_v15: int = 1):
                return {
                    "mem": {
                        500_000 + mb_mod._ERR_GEN_BYTE_OFF: (-seed_v15) & mask64,
                        500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: (-seed_v15) & mask64,
                        500_000 + mb_mod._ERR_EPOCH_MODE_BYTE_OFF: mode_v15,
                        600_000: 800_000,
                        600_008: 7,
                    },
                    "seq": 0,
                }

            def _prep_r15_launch(
                st15: dict,
                stg15: int,
                cmt15: int | None = None,
                exp15: int | None = None,
                prod_st15: int = 0,
                _chk15: int = chk_r15,
            ):
                m15 = st15["mem"]
                cb15 = 100_000 + stg15 * 136 * 8
                rb15 = 400_000 + stg15 * 256
                sq15 = st15["seq"]
                st15["seq"] = sq15 + 1
                off15 = (sq15 % 64) * 64
                clr15 = ((sq15 + 32) % 64) * 64
                m15[cb15 + 32] = (1 << 32) | 72
                m15[cb15 + 48] = 2 if _chk15 == 2 else 0
                if exp15 is not None:
                    m15[cb15 + 135 * 8] = (-exp15) & mask64
                if cmt15 is not None:
                    m15.update({
                        cb15: 1,
                        cb15 + 8: cmt15,
                        cb15 + 16: (-cmt15) & mask64,
                        cb15 + 24: cmt15 if prod_st15 else 0,
                        cb15 + 40: prod_st15,
                        cb15 + 72 * 8: cmt15,
                        cb15 + 64: 0,
                        cb15 + 72: 0,
                        cb15 + 80: 0 if prod_st15 else 16,
                        cb15 + 88: (0 if prod_st15 else (cmt15 if _chk15 == 1 else 16)),
                    })
                    if _chk15 == 2 and not prod_st15:
                        m15[cb15 + 80 * 8] = cmt15
                ka15 = ([cb15, 200_000, 1, 2, 300_000, 3, rb15, 4]
                        if _chk15 == 1 else [cb15, 200_000, 1, rb15, 300_000, 3])
                ka15.extend([500_000, 5, 600_000, off15, clr15, 700_000])
                return ka15, rb15

            def _run_r15_one(st15: dict, stg15: int, cmt15=None, exp15=None, prod_st15=0, _ops15=ops_r15):
                ka15, rb15 = _prep_r15_launch(st15, stg15, cmt15, exp15, prod_st15)
                w15 = _run_ccu_ops(_ops15, ka15, st15["mem"])
                p15 = sum(nb for _, d15, nb in w15 if 300_000 <= d15 < 400_000)
                return st15["mem"][700_000], mb_mod._u64_to_i64(st15["mem"][rb15]), p15

            def _run_r15_pair_step(
                sta: dict,
                stb: dict,
                stg15: int,
                cmta=None,
                cmtb=None,
                expa=None,
                expb=None,
                psta=0,
                pstb=0,
                _ops15=ops_r15,
            ):
                kaa, rba = _prep_r15_launch(sta, stg15, cmta, expa, psta)
                kab, rbb = _prep_r15_launch(stb, stg15, cmtb, expb, pstb)
                wa, wb = _run_ccu_pair_ops(_ops15, kaa, sta["mem"], _ops15, kab, stb["mem"])
                pa = sum(nb for _, d15, nb in wa if 300_000 <= d15 < 400_000)
                pb = sum(nb for _, d15, nb in wb if 300_000 <= d15 < 400_000)
                return (
                    (sta["mem"][700_000], mb_mod._u64_to_i64(sta["mem"][rba]), pa),
                    (stb["mem"][700_000], mb_mod._u64_to_i64(stb["mem"][rbb]), pb),
                )

            # (a) Skipped epoch 7 with invalid peer on rank A -> both report (4, -7, 0), reject delayed 7; fresh 8 succeeds
            for follow_ep in (7, 8):
                sa_sk, sb_sk = _mk_r15_state(), _mk_r15_state()
                assert _run_r15_pair_step(sa_sk, sb_sk, 0, 1, 1) == ((0, 1, 16 * chk_r15), (0, 1, 16 * chk_r15))
                fa_sk, fb_sk = _run_r15_pair_step(sa_sk, sb_sk, 1, 7, 7, psta=mb_mod.STATUS_INVALID_PEER)
                assert fa_sk == fb_sk == (mb_mod.STATUS_INVALID_PEER, -7, 0)
                nx_a, nx_b = _run_r15_pair_step(sa_sk, sb_sk, 1, follow_ep, follow_ep)
                if follow_ep == 7:
                    assert nx_a == nx_b == (mb_mod.STATUS_TIMEOUT, -8, 0)
                else:
                    assert nx_a == nx_b == (0, 8, 16 * chk_r15)

            # (b) Asymmetric explicit floor 2 timeout on rank A vs commit(7) on rank B -> both resolve (2, -7, 0)
            sa_ov, sb_ov = _mk_r15_state(), _mk_r15_state()
            assert _run_r15_pair_step(sa_ov, sb_ov, 0, 1, 1) == ((0, 1, 16 * chk_r15), (0, 1, 16 * chk_r15))
            oa_ov, ob_ov = _run_r15_pair_step(sa_ov, sb_ov, 1, None, 7, expa=2, expb=2)
            assert oa_ov == ob_ov == (mb_mod.STATUS_TIMEOUT, -7, 0)
            assert _run_r15_one(sa_ov, 1, 7) == _run_r15_one(sb_ov, 1, 7) == (mb_mod.STATUS_TIMEOUT, -8, 0)

            # (c) Global initial_epoch=100 with first explicit 1 + commit 1 preserves untouched stage seed 100
            s_seed = _mk_r15_state(mb_mod._EPOCH_MODE_GLOBAL, seed_v15=100)
            assert _run_r15_one(s_seed, 0, 1, exp15=1) == (0, 1, 16 * chk_r15)
            assert _run_r15_one(s_seed, 1, 100) == (0, 100, 16 * chk_r15)
            assert _run_r15_one(s_seed, 0, 2, exp15=2) == (0, 2, 16 * chk_r15)
            assert _run_r15_one(s_seed, 1) == (mb_mod.STATUS_TIMEOUT, -102, 0)

            # (d) INT64_MAX epoch exhaustion clamps cursor at -INT64_MAX without wrapping positive and rejects replay after success
            max_ep15 = (1 << 63) - 1
            for mode_sat in (mb_mod._EPOCH_MODE_AUTO, mb_mod._EPOCH_MODE_PER_STAGE, mb_mod._EPOCH_MODE_GLOBAL):
                sa_sat = _mk_r15_state(mode_sat, seed_v15=max_ep15)
                sb_sat = _mk_r15_state(mode_sat, seed_v15=max_ep15)
                for step_sat in range(4):
                    cmt_sat = max_ep15 if step_sat == 3 else None
                    ra_sat, rb_sat = _run_r15_pair_step(sa_sat, sb_sat, 0, cmt_sat, cmt_sat)
                    assert ra_sat == rb_sat == (mb_mod.STATUS_TIMEOUT, -max_ep15, 0), (
                        chk_r15,
                        split_r15,
                        mode_sat,
                        step_sat,
                        ra_sat,
                    )
                sa_rep = _mk_r15_state(mode_sat, seed_v15=max_ep15)
                sb_rep = _mk_r15_state(mode_sat, seed_v15=max_ep15)
                assert _run_r15_pair_step(sa_rep, sb_rep, 0, max_ep15, max_ep15) == (
                    (0, max_ep15, 16 * chk_r15),
                    (0, max_ep15, 16 * chk_r15),
                )
                assert _run_r15_pair_step(sa_rep, sb_rep, 0, max_ep15, max_ep15) == (
                    (mb_mod.STATUS_TIMEOUT, -max_ep15, 0),
                    (mb_mod.STATUS_TIMEOUT, -max_ep15, 0),
                )
            for auto_seq15 in ([(0, 1), (1, 2), (0, max_ep15), (0, max_ep15)], [(0, 1), (1, 1), (0, max_ep15),
                                                                                (0, max_ep15)]):
                sa_au15 = _mk_r15_state(mb_mod._EPOCH_MODE_AUTO, seed_v15=1)
                sb_au15 = _mk_r15_state(mb_mod._EPOCH_MODE_AUTO, seed_v15=1)
                au_outs15 = [_run_r15_pair_step(sa_au15, sb_au15, st_a, ep_a, ep_a)[0] for st_a, ep_a in auto_seq15]
                assert au_outs15[2] == (0, max_ep15, 16 * chk_r15)
                assert au_outs15[3] == (mb_mod.STATUS_TIMEOUT, -max_ep15, 0), (chk_r15, split_r15, auto_seq15,
                                                                               au_outs15)

    for ws_ch15, sl_ch15, nch_15, mu_15 in ((16, 4, 2, False), (128, 4, 2, False), (32, 16, 1, True)):
        c_ch15 = _MockMailboxCtx(ws_ch15)
        rb_ch15 = mb_mod.compute_ready_base_word((ws_ch15 - 1) * sl_ch15)
        mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(
            c_ch15,
            sl_ch15,
            rb_ch15,
            rb_ch15 + 8 * max(8, sl_ch15 + 1),
            False,
            True,
            num_channels=nch_15,
            use_gm_peers=(ws_ch15 - 1) > c_ch15._max_inline_peers,
            multi_src=mu_15,
            track_peer_status=True,
        )
        for cnt_ch15 in _per_prog_op_counts(c_ch15.ext.ops):
            xn_ch15 = (cnt_ch15.get("var", 0) + cnt_ch15.get("bvar", 0) + cnt_ch15.get("la_h", 0) +
                       cnt_ch15.get("ra_h", 0) + cnt_ch15.get("if_begin", 0) + cnt_ch15.get("dowhile_begin", 0))
            assert xn_ch15 < 400
        if nch_15 == 2:
            lane1_ids = set(c_ch15.get_channel_lanes(2)[1])
            assert sum(op[0] == "write_mem" and op[1] in lane1_ids for op in c_ch15.ext.ops) > 0

    for ws_ck15 in (8, 16, 32):
        c_ck15 = _MockMailboxCtx(ws_ck15)
        mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_ck15, 2, True, True, num_channels=2,
                                                            track_peer_status=True, use_gm_peers=False)
        for cnt_ck15 in _per_prog_op_counts(c_ck15.ext.ops):
            xn_ck15 = (cnt_ck15.get("var", 0) + cnt_ck15.get("bvar", 0) + cnt_ck15.get("la_h", 0) +
                       cnt_ck15.get("ra_h", 0) + cnt_ck15.get("if_begin", 0) + cnt_ck15.get("dowhile_begin", 0))
            assert xn_ck15 < 400
        lane1_ck = set(c_ck15.get_channel_lanes(2)[1])
        assert sum(op[0] == "write_mem" and op[1] in lane1_ck for op in c_ck15.ext.ops) > 0

    # Sparse/empty peer replay on 2-chunk 2-channel 4-rank chunked mailbox: never waits on absent event bits
    c_sp15 = _MockMailboxCtx(4)
    mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_sp15, 2, True, True, num_channels=2, spin_timeout_iters=2,
                                                        track_peer_status=True, use_gm_peers=False)
    rbw_sp15 = mb_mod.compute_ready_base_word(3)
    csw_sp15 = mb_mod.compute_chunked_stage_words(3)
    mem_sp15 = {
        500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64,
        500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: mask64,
        600_000: 800_000,
        600_008: 7,
        600_016: 820_000,
        600_024: 8,
        600_032: 840_000,
        600_040: 9,
        100_000: 1,
        100_008: 1,
        100_016: mask64,
        100_032: (1 << 32) | rbw_sp15,
        100_048: 2,
        100_000 + rbw_sp15 * 8: 1,
        # Only middle peer (peer ordinal 1) has non-zero payload; peers 0 and 2 are zero-byte
        100_000 + (8 + 4) * 8: 0,
        100_000 + (8 + 5) * 8: 0,
        100_000 + (8 + 6) * 8: 16,
        100_000 + (8 + 7) * 8: 16,
        100_000 + (rbw_sp15 + 8 + 1) * 8: 1,
    }
    args_sp15 = [
        100_000, 200_000, 1, 400_000, 300_000, 3, 310_000, 4, 320_000, 5, 500_000, 6, 600_000, 0, 2048, 700_000
    ]
    issued_masks_15: dict[int, int] = {}

    class _EventAuditOps(list):

        def __getitem__(self, idx_e):
            op_e = super().__getitem__(idx_e)
            if op_e[0] == "write_mem":
                issued_masks_15[op_e[5]] = issued_masks_15.get(op_e[5], 0) | int(op_e[6])
            elif op_e[0] == "event_wait":
                ev_id, w_mask = int(op_e[1]), int(op_e[2])
                assert (issued_masks_15.get(ev_id, 0) & w_mask) == w_mask, f"waited on unissued mask {w_mask}"
                issued_masks_15[ev_id] &= ~w_mask
            return op_e

    dma_sp15 = _run_ccu_ops(_EventAuditOps(c_sp15.ext.ops), args_sp15, mem_sp15)
    assert mem_sp15[700_000] == 0 and sum(n for _, d, n in dma_sp15 if 310_000 <= d < 320_000) == 32

    # Runtime `_ERR_SPIN_ITERS_BYTE_OFF` (`spin_timeout_iters=0`) shares one IO-Die CCU program across distinct timeouts
    for chk_rt15 in (1, 2):
        c_rt15 = _MockMailboxCtx(2)
        if chk_rt15 == 1:
            kh_rt_a = mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_rt15, 1, 72, 136, False, True,
                                                                          spin_timeout_iters=0, track_peer_status=True)
            kh_rt_b = mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_rt15, 1, 72, 136, False, True,
                                                                          spin_timeout_iters=0, track_peer_status=True)
            ka_rt15 = [100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4, 500_000, 5, 600_000, 0, 2048, 700_000]
        else:
            kh_rt_a = mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_rt15, 2, True, True, spin_timeout_iters=0,
                                                                          track_peer_status=True)
            kh_rt_b = mb_mod.CcuPipelinedMailbox._register_chunked_kernel(c_rt15, 2, True, True, spin_timeout_iters=0,
                                                                          track_peer_status=True)
            ka_rt15 = [100_000, 200_000, 1, 400_000, 300_000, 3, 500_000, 5, 600_000, 0, 2048, 700_000]
        assert kh_rt_a == kh_rt_b
        for cnt_rt15 in _per_prog_op_counts(c_rt15.ext.ops):
            xn_rt15 = (cnt_rt15.get("var", 0) + cnt_rt15.get("bvar", 0) + cnt_rt15.get("la_h", 0) +
                       cnt_rt15.get("ra_h", 0) + cnt_rt15.get("if_begin", 0) + cnt_rt15.get("dowhile_begin", 0))
            assert xn_rt15 < 400
        mem_rt15 = {
            500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64,
            500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: mask64,
            500_000 + mb_mod._ERR_SPIN_ITERS_BYTE_OFF: 2,
            600_000: 800_000,
            600_008: 7,
        }
        _run_ccu_ops(c_rt15.ext.ops, ka_rt15, mem_rt15)
        assert mem_rt15[700_000] == mb_mod.STATUS_TIMEOUT and mb_mod._u64_to_i64(mem_rt15[400_000]) == -1

    def _run_r15_coll_pair(case_15: str):
        tls15 = threading.local()
        gate15 = threading.Barrier(2, timeout=3)
        hist15: list[list[object]] = [[], []]
        lnch15: list[list[object]] = [[], []]

        def _ago15(out15, val15, group=None):
            rk15 = tls15.ctx.rank
            ix15 = len(hist15[rk15])
            hist15[rk15].append(val15)
            gate15.wait()
            out15[:] = [hist15[0][ix15], hist15[1][ix15]]

        def _wrk15(rk15: int):
            c15 = _mock_ctx(rk15, 2)
            c15.ordered_peers = [1 - rk15]
            c15.ccu_stream = SimpleNamespace(npu_stream=2)
            c15.sync_entry_stream = lambda *_a: None
            c15.record_completion = lambda *_a: None
            c15.write_reduce_kernel_for_dtype = lambda _dt: (1, 0)
            c15.get_workspace = lambda _nm, sh, dt: torch.empty(sh, dtype=dt)
            c15.mark_workspace_used = lambda *_a: None
            c15.launch_write_reduce = lambda *_a, **_k: lnch15[rk15].append("reduce")
            c15.launch_gm_a2av = lambda *_a, **_k: lnch15[rk15].append("gm")
            c15.launch_p2p_multi = lambda *_a, **_k: lnch15[rk15].append("p2p")
            src15 = torch.ones(4, 2)
            desc15 = torch.tensor([[0, 16], [0, 16], [16, 16]], dtype=torch.int64)

            def _tok15(t15):
                if rk15 == 0 and case_15 == "clone_fail" and t15 is not src15 and t15 is not desc15:
                    raise RuntimeError("snapshot registration failed")
                if rk15 == 0 and case_15 == "empty_exc" and t15 is src15:
                    raise RuntimeError()
                return int(t15.data_ptr()), rk15 + 1

            c15.tensor_ptr_and_token = _tok15
            tls15.ctx = c15
            try:
                if case_15.startswith("clone"):
                    out15 = src15 if rk15 == 0 else torch.empty_like(src15)
                    coll_mod.ccu_all_to_all_v_gm(out15, src15, desc15, include_self=False)
                elif case_15 == "empty_exc":
                    coll_mod.ccu_all_to_all_single(torch.empty_like(src15), src15)
                elif case_15.startswith("mm"):
                    w15 = torch.nn.Parameter(torch.ones(2, 4))
                    buf15 = torch.empty(4, 4) if case_15 == "mm_mixed" and rk15 == 0 else None
                    ops_mod.matmul_reduce_scatter(src15, w15, gemm_buffer=buf15)
                elif case_15 == "ws_inference":
                    c15.device = "cpu"
                    c15.device_index = rk15
                    c15._workspaces = {}
                    c15.get_workspace = ctx_mod.CcuContext.get_workspace.__get__(c15, ctx_mod.CcuContext)
                    w_inf = torch.ones(2, 4)
                    with torch.inference_mode():
                        b_inf = torch.empty(4, 4) if rk15 == 1 else None
                        ops_mod.matmul_reduce_scatter(src15, w_inf, gemm_buffer=b_inf)
                    with torch.no_grad():
                        ops_mod.matmul_reduce_scatter(src15, w_inf)
                elif case_15 == "overlap_ag":
                    if rk15 == 0:
                        b_ov = torch.ones(20)
                        coll_mod.ccu_all_gather_into_tensor(b_ov[1:17].view(8, 2), b_ov[:8].view(4, 2))
                    else:
                        ops_mod.all_gather(src15)
                elif case_15 == "expanded_mm":
                    b_exp = torch.empty(4, 1).expand(4, 256) if rk15 == 0 else None
                    ops_mod.matmul_reduce_scatter(src15, torch.ones(2, 256), gemm_buffer=b_exp,
                                                  num_chunks=2 if rk15 == 0 else 1)
                elif case_15.startswith("ar_"):
                    sz_ar = 4 if rk15 == 1 else {"ar_ok": 4, "ar_pad": 3, "ar_empty": 0, "ar_mix": 4}[case_15]
                    if case_15 == "ar_mix" and rk15 == 1:
                        coll_mod.ccu_reduce_scatter_tensor(torch.empty(2), torch.ones(4))
                    else:
                        coll_mod.ccu_all_reduce(torch.empty(sz_ar), torch.ones(sz_ar))
            except (TypeError, ValueError, RuntimeError) as exc15:
                return type(exc15).__name__
            return "ok"

        with _umock.patch.object(dist, "is_initialized", return_value=True), \
             _umock.patch.object(dist, "get_world_size", return_value=2), \
             _umock.patch.object(dist, "all_gather_object", side_effect=_ago15), \
             _umock.patch.object(torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=1)), \
             _umock.patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None)), \
             _umock.patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
             _umock.patch.object(ctx_mod.CcuContext, "get", side_effect=lambda *_a, **_k: tls15.ctx):
            with ThreadPoolExecutor(max_workers=2) as ex15:
                out_r15 = list(ex15.map(_wrk15, (0, 1)))
        return out_r15, [len(h) for h in hist15], lnch15

    assert _run_r15_coll_pair("clone_ok") == (["ok", "ok"], [1, 1], [["gm"], ["gm"]])
    assert _run_r15_coll_pair("clone_fail") == (["RuntimeError", "RuntimeError"], [1, 1], [[], []])
    assert _run_r15_coll_pair("empty_exc") == (["RuntimeError", "RuntimeError"], [1, 1], [[], []])
    assert _run_r15_coll_pair("mm_ok") == (["ok", "ok"], [2, 2], [["reduce"], ["reduce"]])
    assert _run_r15_coll_pair("mm_mixed") == (["RuntimeError", "RuntimeError"], [1, 1], [[], []])
    assert _run_r15_coll_pair("ws_inference") == (["ok", "ok"], [4, 4], [["reduce", "reduce"], ["reduce", "reduce"]])
    assert _run_r15_coll_pair("overlap_ag") == (["RuntimeError", "RuntimeError"], [1, 1], [[], []])
    assert _run_r15_coll_pair("expanded_mm") == (["RuntimeError", "RuntimeError"], [1, 1], [[], []])
    assert _run_r15_coll_pair("ar_ok") == (["ok", "ok"], [3, 3], [["reduce", "p2p"], ["reduce", "p2p"]])
    assert _run_r15_coll_pair("ar_pad") == (["ValueError", "ValueError"], [1, 1], [[], []])
    assert _run_r15_coll_pair("ar_empty") == (["ValueError", "ValueError"], [1, 1], [[], []])
    assert _run_r15_coll_pair("ar_mix") == (["ValueError", "ValueError"], [1, 1], [[], []])

    # Chunked notification `(channel, slot, mask)` agreement across inline, GM-peer, and split execution paths
    def _chk_notify_plan(rk_n: int, gm_n: bool, split_n: bool):
        cx_n = _MockMailboxCtx(2)
        cx_n.rank = rk_n
        cx_n.ordered_peers = [1 - rk_n]
        cx_n._max_inline_peers = 0 if gm_n else 31
        mb_mod.CcuPipelinedMailbox._register_chunked_kernel(cx_n, 2, True, True, 1, 0, track_peer_status=True,
                                                            use_gm_peers=gm_n, force_split=split_n)
        mem_n = {
            500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64,
            500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: mask64,
            500_000 + mb_mod._ERR_SPIN_ITERS_BYTE_OFF: 2,
            600_000: 800_000,
            600_008: 6,
            650_000: 300_000,
            650_008: 5,
            100_000: 1,
            100_008: 1,
            100_016: mask64,
            100_032: (1 << 32) | 72,
            100_048: 2,
            100_000 + 8 * 8: 0,
            100_000 + 9 * 8: 0,
            100_000 + 10 * 8: 8,
            100_000 + 11 * 8: 8,
            100_000 + 72 * 8: 1,
            100_000 + 80 * 8: 1,
        }
        ka_n = [100_000, 200_000, 1, 400_000] + ([650_000] if gm_n else [300_000, 5])
        ka_n += [500_000, 3, 600_000, 0, 2048, 700_000]
        return cx_n.ext.ops, ka_n, mem_n

    for lp_n, rp_n in (((True, False), (False, False)), ((True, False), (True, True))):
        da_n, db_n = _run_ccu_pair_ops(*_chk_notify_plan(0, *lp_n), *_chk_notify_plan(1, *rp_n))
        assert sum(nb for _, dst, nb in da_n if dst == 300_000) == 8
        assert sum(nb for _, dst, nb in db_n if dst == 300_000) == 8

    # Per-stage & auto-detected per-stage polling floor enforcement + 128-rank 8-stage aggregate split cost
    from collections import Counter

    c_sp128 = _MockMailboxCtx(128)
    rb_sp128 = mb_mod.compute_ready_base_word(127 * 4)
    mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_sp128, 4, rb_sp128, rb_sp128 + 64, False, True,
                                                        num_channels=2, spin_timeout_iters=0, stages_per_launch=8,
                                                        track_peer_status=True, use_gm_peers=True)
    cnt_sp128 = Counter(op_c[0] for op_c in c_sp128.ext.ops)
    cost_sp128 = (sum(cnt_sp128[k_c] for k_c in ("add", "assign_imm", "assign_var", "write_mem")) + 3 *
                  (cnt_sp128["load_gm"] + cnt_sp128["store_gm"]))
    assert cnt_sp128["registered"] <= 32 and cost_sp128 <= 65_536

    # Runtime `num_slots=0` sidecar kernel replay across 1-slot and 2-slot instances
    c_rts0 = _MockMailboxCtx(2)
    kh_rts0_a = mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_rts0, 0, 72, 136, False, True,
                                                                    spin_timeout_iters=0, track_peer_status=True)
    kh_rts0_b = mb_mod.CcuPipelinedMailbox._register_sidecar_kernel(c_rts0, 0, 72, 136, False, True,
                                                                    spin_timeout_iters=0, track_peer_status=True)
    assert kh_rts0_a == kh_rts0_b
    for sl_rt in (1, 2):
        mem_rts0 = {
            500_000 + mb_mod._ERR_GEN_BYTE_OFF: mask64,
            500_000 + mb_mod._ERR_INIT_SEED_BYTE_OFF: mask64,
            500_000 + mb_mod._ERR_SPIN_ITERS_BYTE_OFF: 2,
            500_000 + mb_mod._ERR_SPIN_ITERS_BYTE_OFF + 8: sl_rt,
            500_000 + mb_mod._ERR_SPIN_ITERS_BYTE_OFF + 16: sl_rt,
            500_000 + mb_mod._ERR_SPIN_ITERS_BYTE_OFF + 24: sl_rt * 64,
            600_000: 800_000,
            600_008: 7,
            100_000: 1,
            100_008: 1,
            100_016: mask64,
            100_032: (sl_rt << 32) | 72,
        }
        for s_ix in range(sl_rt):
            mem_rts0[100_000 + (8 + s_ix * 4 + 0) * 8] = s_ix * 64
            mem_rts0[100_000 + (8 + s_ix * 4 + 1) * 8] = s_ix * 64
            mem_rts0[100_000 + (8 + s_ix * 4 + 2) * 8] = 16
            mem_rts0[100_000 + (8 + s_ix * 4 + 3) * 8] = 1
            mem_rts0[100_000 + (72 + s_ix * 8) * 8] = 1
        ka_rts0 = [100_000, 200_000, 1, 2, 300_000, 3, 400_000, 4, 500_000, 5, 600_000, 0, 2048, 700_000]
        dma_rts0 = _run_ccu_ops(c_rts0.ext.ops, ka_rts0, mem_rts0)
        assert mem_rts0[700_000] == 0
        assert sum(nb for _, dst, nb in dma_rts0 if 300_000 <= dst < 301_000) == 16 * sl_rt
        for s_ix in range(sl_rt):
            assert mem_rts0[400_000 + s_ix * 64] == 1
    _check_per_stream_queue_launch_flush()
    _check_round16_regressions()
    _check_round17_regressions()
    _check_round18_regressions()
    _check_round19_regressions()
    _check_round20_regressions()
    _check_round21_regressions()
    _check_round22_regressions()
    _check_round23_regressions()
    _check_round24_regressions()
    _check_round25_regressions()
    _check_round26_regressions()
    _check_round27_regressions()
    _check_round28_regressions()
    _check_round29_regressions(_run_ccu_pair_ops)
    init_get_15 = vars(ctx_mod.CcuContext)["get"]
    alloc_bar_15 = threading.Barrier(2, timeout=3)
    first_alloc_15 = threading.Event()
    orig_empty_15 = torch.empty
    orig_mctx_15 = _mock_ctx

    def _coord_mctx_15(rk_i: int, ws_i: int):
        if rk_i == 1:
            assert first_alloc_15.wait(timeout=3)
        return orig_mctx_15(rk_i, ws_i)

    def _coord_empty_15(*a_e, **k_e):
        if a_e == (8, 2):
            first_alloc_15.set()
            alloc_bar_15.wait()
        return orig_empty_15(*a_e, **k_e)

    _mock_ctx = _coord_mctx_15
    try:
        with _umock.patch.object(torch, "empty", _coord_empty_15):
            assert _run_r14_pair("src_tok") == (["TypeError", "TypeError"], [1, 1], [0, 0])
        assert vars(ctx_mod.CcuContext)["get"] is init_get_15
    finally:
        _mock_ctx = orig_mctx_15
        ctx_mod.CcuContext.get = init_get_15


def test_ccu_torch_custom_ops_meta_shapes():
    """Verify torch.ops.triton_ccu custom op meta/FakeTensor shape & world_size validation."""
    if not ccu.register_torch_ops():
        pytest.skip("torch.library.custom_op requires PyTorch >= 2.4")

    x_loc = torch.empty((128, 512), dtype=torch.float16, device="meta")
    w_mat = torch.empty((512, 1024), dtype=torch.float16, device="meta")
    x_full = torch.empty((512, 512), dtype=torch.float16, device="meta")

    y_ag = torch.ops.triton_ccu.all_gather(x_loc, 4)
    assert y_ag.shape == (512, 512) and y_ag.dtype == torch.float16 and y_ag.is_meta

    y_rs = torch.ops.triton_ccu.reduce_scatter(x_full, 4)
    assert y_rs.shape == (128, 512) and y_rs.dtype == torch.float16 and y_rs.is_meta

    y_ar = torch.ops.triton_ccu.all_reduce(x_loc)
    assert y_ar.shape == (128, 512) and y_ar.dtype == torch.float16 and y_ar.is_meta

    y_a2a = torch.ops.triton_ccu.all_to_all(x_full, 4)
    assert y_a2a.shape == (512, 512) and y_a2a.dtype == torch.float16 and y_a2a.is_meta

    y_ag_mm = torch.ops.triton_ccu.allgather_matmul(x_loc, w_mat, 4)
    assert y_ag_mm.shape == (512, 1024) and y_ag_mm.dtype == torch.float16 and y_ag_mm.is_meta

    y_mm_rs = torch.ops.triton_ccu.matmul_reduce_scatter(x_full, w_mat, 4, 2)
    assert y_mm_rs.shape == (128, 1024) and y_mm_rs.dtype == torch.float16 and y_mm_rs.is_meta

    with pytest.raises(ValueError):
        torch.ops.triton_ccu.reduce_scatter(torch.empty((1021, 64), dtype=torch.float16, device="meta"), 4)
    with pytest.raises(ValueError):
        torch.ops.triton_ccu.all_gather(x_loc, 1)
    for scalar_op in (
            torch.ops.triton_ccu.all_gather,
            torch.ops.triton_ccu.reduce_scatter,
            torch.ops.triton_ccu.all_to_all,
    ):
        with pytest.raises(ValueError):
            scalar_op(torch.empty((), dtype=torch.float16, device="meta"), 4)


@triton.jit
def _ut_mailbox_producer_kernel(
    base_ptr,
    stage_src_ptr,
    rank,
    epoch,
    ROW_ELEMS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
):
    slot = tl.program_id(0)
    if slot >= NUM_SLOTS:
        return
    offs = tl.arange(0, ROW_ELEMS)
    val = tl.load(base_ptr + slot * ROW_ELEMS + offs).to(tl.float32)
    delta = (slot + rank * 10 + epoch).to(tl.float32)
    out = (val + delta).to(tl.bfloat16)
    tl.store(stage_src_ptr + slot * ROW_ELEMS + offs, out)


@triton.jit(do_not_specialize=["epoch", "stage_src_bytes", "stage_dst_bytes"])
def _ut_mailbox_public_api_trigger_kernel(
    stage_ctrl_ptr,
    epoch,
    stage_src_bytes,
    stage_dst_bytes,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
    ZERO_SLICE_IDX: tl.constexpr = -1,
):
    """Stage puts via public putmem_nbi + zero-arg commit(ctrl, epoch) across >=17 / >=65 slices (#12, #20)."""
    n_peers: tl.constexpr = WORLD_SIZE - 1
    for slot in tl.static_range(0, NUM_SLOTS):
        for step in tl.static_range(1, WORLD_SIZE):
            pe = (RANK + step) % WORLD_SIZE
            slice_idx = slot * n_peers + (step - 1)
            src_off = stage_src_bytes + slot * SLOT_BYTES
            dst_off = stage_dst_bytes + (RANK * NUM_SLOTS + slot) * SLOT_BYTES
            nbytes = 0 if slice_idx == ZERO_SLICE_IDX else SLOT_BYTES
            ccu.putmem_nbi(stage_ctrl_ptr, dst_off, src_off, nbytes, pe, RANK=RANK, WORLD_SIZE=WORLD_SIZE, SLOT=slot)
    # Deliberately omit READY_BASE_WORD & SLOTS to verify ctrl[4] auto-binding!
    ccu.commit(stage_ctrl_ptr, epoch)


@triton.jit(do_not_specialize=["row_x", "row_y", "epoch"])
def _ut_multisrc_pointer_put_kernel(
    ctrl_ptr,
    dst_base_ptr,
    x_ptr,
    y_ptr,
    row_x,
    row_y,
    epoch,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ROW_ELEMS: tl.constexpr,
):
    """Send dynamic rows from two independent source tensors x and y via pointer-based ccu.put (#1, #13)."""
    for step in tl.static_range(1, WORLD_SIZE):
        pe = (RANK + step) % WORLD_SIZE
        ccu.put(
            ctrl_ptr,
            dst_base_ptr + (RANK * 2 + 0) * ROW_ELEMS,
            dst_base_ptr,
            x_ptr + row_x * ROW_ELEMS,
            x_ptr,
            ROW_ELEMS,
            pe,
            RANK=RANK,
            WORLD_SIZE=WORLD_SIZE,
            SLOT=0,
        )
        ccu.put(
            ctrl_ptr,
            dst_base_ptr + (RANK * 2 + 1) * ROW_ELEMS,
            dst_base_ptr,
            y_ptr + row_y * ROW_ELEMS,
            y_ptr,
            ROW_ELEMS,
            pe,
            RANK=RANK,
            WORLD_SIZE=WORLD_SIZE,
            SLOT=1,
        )
    ccu.commit(ctrl_ptr, epoch)


@triton.jit
def _ut_invalid_self_put_kernel(ctrl_ptr, RANK: tl.constexpr, WORLD_SIZE: tl.constexpr):
    """Attempt putmem_nbi to self (pe == RANK) and verify ctrl[4..7] is untouched (#11)."""
    ccu.putmem_nbi(ctrl_ptr, 0, 0, 64, RANK, RANK=RANK, WORLD_SIZE=WORLD_SIZE, SLOT=0)
    ccu.commit(ctrl_ptr, 1)


@triton.jit(do_not_specialize=["epoch"])
def _ut_invalid_self_put_epoch_kernel(ctrl_ptr, epoch, RANK: tl.constexpr, WORLD_SIZE: tl.constexpr):
    """Attempt putmem_nbi to self (pe == RANK) and commit arbitrary ``epoch`` for cancelled-epoch tests."""
    ccu.putmem_nbi(ctrl_ptr, 0, 0, 64, RANK, RANK=RANK, WORLD_SIZE=WORLD_SIZE, SLOT=0)
    ccu.commit(ctrl_ptr, epoch)


@triton.jit(do_not_specialize=["mode", "epoch"])
def _ut_partial_cancel_put_kernel(
    ctrl_ptr,
    mode,
    epoch,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
):
    """mode==0: valid slot 0 + invalid self-put slot 1; mode==1: ONLY valid slot 1; mode==2: ONLY valid slot 0."""
    peer = (RANK + 1) % WORLD_SIZE
    if mode == 0:
        ccu.putmem_nbi(ctrl_ptr, (RANK * 2 + 0) * SLOT_BYTES, 0, SLOT_BYTES, peer, RANK=RANK, WORLD_SIZE=WORLD_SIZE,
                       SLOT=0)
        ccu.putmem_nbi(ctrl_ptr, (RANK * 2 + 1) * SLOT_BYTES, SLOT_BYTES, SLOT_BYTES, RANK, RANK=RANK,
                       WORLD_SIZE=WORLD_SIZE, SLOT=1)
    elif mode == 2:
        ccu.putmem_nbi(ctrl_ptr, (RANK * 2 + 0) * SLOT_BYTES, 0, SLOT_BYTES, peer, RANK=RANK, WORLD_SIZE=WORLD_SIZE,
                       SLOT=0)
    else:
        ccu.putmem_nbi(ctrl_ptr, (RANK * 2 + 1) * SLOT_BYTES, SLOT_BYTES, SLOT_BYTES, peer, RANK=RANK,
                       WORLD_SIZE=WORLD_SIZE, SLOT=1)
    ccu.commit(ctrl_ptr, epoch)


@triton.jit(do_not_specialize=["epoch"])
def _ut_bool_put_kernel(
    ctrl_ptr,
    dst_ptr,
    src_ptr,
    epoch,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    N_ELEMS: tl.constexpr,
):
    """Transfer byte-addressed torch.bool slices across peers via typed ccu.put."""
    for step in tl.static_range(1, WORLD_SIZE):
        pe = (RANK + step) % WORLD_SIZE
        ccu.put(
            ctrl_ptr,
            dst_ptr + RANK * N_ELEMS,
            dst_ptr,
            src_ptr,
            src_ptr,
            N_ELEMS,
            pe,
            RANK=RANK,
            WORLD_SIZE=WORLD_SIZE,
            SLOT=0,
        )
    ccu.commit(ctrl_ptr, epoch)


@triton.jit(do_not_specialize=["epoch"])
def _ut_wait_ready_probe_kernel(
    ready_ptr,
    out_rdy_ptr,
    epoch,
    NUM_LINES: tl.constexpr,
    SKIP_LINE: tl.constexpr = -1,
    AS_UINT32: tl.constexpr = False,
):
    """Poll ccu_wait_slot_ready across lines (optionally via unsigned tl.uint32 epoch) and record ready values."""
    ep_arg = (epoch + tl.zeros((), dtype=tl.int64)).to(tl.uint32) if AS_UINT32 else epoch
    for line in tl.static_range(0, NUM_LINES):
        if line != SKIP_LINE:
            rdy = ccu.ccu_wait_slot_ready(ready_ptr, line, 0, ep_arg, 1)
            tl.store(out_rdy_ptr + line, rdy)


@triton.jit(do_not_specialize=["epoch", "src_byte_off", "dst_byte_off", "nbytes"])
def _ut_readme_direct_producer_kernel(
    ctrl_ptr,
    epoch,
    src_byte_off,
    dst_byte_off,
    nbytes,
    N_PEERS: tl.constexpr,
):
    """Publish ready BEFORE direct ccu_publish_slice_desc and wake via ccu_wakeup_stage (README pattern)."""
    ccu.ccu_publish_ready_value(ctrl_ptr, 0, epoch)
    for pi in tl.static_range(0, N_PEERS):
        ccu.ccu_publish_slice_desc(ctrl_ptr, pi, src_byte_off, dst_byte_off, nbytes)
    ccu.ccu_wakeup_stage(ctrl_ptr)


@triton.jit(do_not_specialize=["epoch"])
def _ut_chunked_put_producer_kernel(
    ctrl_ptr,
    dst_ptr,
    src_ptr,
    epoch,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    N_ELEMS: tl.constexpr,
    SLOT: tl.constexpr = 0,
):
    for step in tl.static_range(1, WORLD_SIZE):
        pe = (RANK + step) % WORLD_SIZE
        ccu.put(
            ctrl_ptr,
            dst_ptr + RANK * N_ELEMS,
            dst_ptr,
            src_ptr,
            src_ptr,
            N_ELEMS,
            pe,
            RANK=RANK,
            WORLD_SIZE=WORLD_SIZE,
            SLOT=SLOT,
        )
    ccu.commit(ctrl_ptr, epoch)


@triton.jit(do_not_specialize=["epoch"])
def _ut_multistage_direct_kernel(
    src_ptr,
    ctrl_ptr,
    epoch,
    CTRL_STRIDE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNK_ELEMS: tl.constexpr,
):
    offs = tl.arange(0, CHUNK_ELEMS)
    chunk_bytes = CHUNK_ELEMS * 2
    for c in tl.static_range(0, CHUNKS):
        val = (offs + RANK * 100 + c * 10 + epoch).to(tl.bfloat16)
        for step in tl.static_range(1, WORLD_SIZE):
            p_idx = step - 1
            tl.store(src_ptr + (p_idx * CHUNKS + c) * CHUNK_ELEMS + offs, val)
        stage_ctrl = ctrl_ptr + c * CTRL_STRIDE
        for step in tl.static_range(1, WORLD_SIZE):
            peer = (RANK + step) % WORLD_SIZE
            p_idx = step - 1
            src_off = (p_idx * CHUNKS + c) * chunk_bytes
            dst_off = (RANK * CHUNKS + c) * chunk_bytes
            ccu.putmem_nbi(stage_ctrl, dst_off, src_off, chunk_bytes, peer, RANK, WORLD_SIZE, SLOT=0)
        ccu.commit(stage_ctrl, epoch, PUBLISH_READY=False)


def run_distributed_ccu_verification() -> None:
    """Full multi-rank Ascend A5 IO-Die CCU hardware verification (invoked via torchrun)."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    if not ccu.is_ccu_available(local_rank):
        if local_rank == 0:
            print("[SKIP] Ascend 950 IO-Die CCU unavailable on this device.", flush=True)
        return

    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    try:
        # Pre-create 2-rank CCU subgroups (prefix [0, 1] and non-prefix [0, 2]) at unified initialization (#3, R9)
        sub_pg = ccu.CcuContext.create_subgroup([0, 1]) if world_size >= 2 else None
        sub_pg_02 = ccu.CcuContext.create_subgroup([0, 2]) if world_size >= 3 else None

        # 1. Native functional collectives + custom_op world_size check (#17, R9) + asymmetric dst swap (#5) + split check (#2)
        shard = torch.full((64, 256), float(rank + 1), dtype=torch.float16, device=device)
        ag_out = ccu.all_gather(shard)
        ag_ref = torch.empty((world_size * 64, 256), dtype=torch.float16, device=device)
        dist.all_gather_into_tensor(ag_ref, shard)
        torch.npu.synchronize()
        assert torch.equal(ag_out, ag_ref), "ccu.all_gather mismatch"

        if ccu.register_torch_ops():
            with pytest.raises(ValueError):
                torch.ops.triton_ccu.all_gather(shard, world_size + 1)
            with pytest.raises(ValueError):
                torch.ops.triton_ccu.reduce_scatter(ag_ref, world_size + 1)
            # Asymmetric world_size mismatch (rank 0 passes world_size + 1, peers pass world_size) must raise on ALL ranks!
            asym_ws_arg = (world_size + 1) if rank == 0 else world_size
            with pytest.raises(ValueError):
                torch.ops.triton_ccu.all_gather(shard, asym_ws_arg)
            dist.barrier()

        # Asymmetric dst replacement (#5): rank 0 reuses dst0, rank > 0 swaps in a brand-new dst tensor
        dst_a = torch.zeros_like(ag_ref)
        ccu.ccu_all_gather_into_tensor(dst_a, shard)
        dst_b = dst_a if rank == 0 else torch.zeros_like(ag_ref)
        shard2 = shard * 2
        ccu.ccu_all_gather_into_tensor(dst_b, shard2)
        torch.npu.synchronize()
        assert torch.equal(dst_b, ag_ref * 2), "asymmetric dst replacement failed"

        # Explicit collective registration fast path + single-rank replacement re-registration (#5 / P1-1)
        ctx = ccu.CcuContext.get()
        reg_dst = torch.zeros_like(ag_ref)
        ctx.register_buffer("ut_reg_dst", reg_dst)
        ccu.ccu_all_gather_into_tensor(reg_dst, shard)
        torch.npu.synchronize()
        assert torch.equal(reg_dst, ag_ref), "registered persistent dst buffer mismatch"
        if rank == 1:
            reg_dst = torch.zeros_like(ag_ref)
        ctx.register_buffer("ut_reg_dst", reg_dst)
        ccu.ccu_all_gather_into_tensor(reg_dst, shard2)
        torch.npu.synchronize()
        assert torch.equal(reg_dst, ag_ref * 2), "re-registered single-rank replaced dst buffer mismatch"

        # Ambiguous named registrations sharing rank 0's buffer must route to the active peer buffer
        amb_a = reg_dst if rank == 0 else torch.zeros_like(ag_ref)
        amb_b = reg_dst if rank == 0 else torch.zeros_like(ag_ref)
        ctx.register_buffer("ut_amb_a", amb_a)
        ctx.register_buffer("ut_amb_b", amb_b)
        if rank != 0:
            amb_a.zero_()
            amb_b.fill_(-5.0)
        ccu.ccu_all_gather_into_tensor(amb_a, shard)
        torch.npu.synchronize()
        assert torch.equal(amb_a, ag_ref), "ambiguous shared-buffer registration wrote to wrong peer buffer"
        if rank != 0:
            assert float((amb_b.float() + 5.0).abs().max().item()) == 0.0, "amb_b was corrupted during amb_a collective"

        # Registering sub-slices ("top" / "bottom") of an unregistered parent gemm_buffer must neither deadlock
        # (when only one half is registered) nor misroute matmul_reduce_scatter inboxes across halves (R5 P1-1)
        half_m = world_size * 16
        half_g = torch.zeros((half_m, 64), dtype=torch.float16, device=device)
        x_half = (torch.arange(half_m * 64, device=device, dtype=torch.float32) * 0.01 + rank).to(
            torch.float16).reshape(half_m, 64)
        w_half = (torch.arange(64 * 64, device=device, dtype=torch.float32) * 0.01).to(torch.float16).reshape(64, 64)
        ctx.register_buffer("ut_half_top", half_g[:half_m // 2])
        mm_rs_one_half = ccu.matmul_reduce_scatter(x_half, w_half, gemm_buffer=half_g, num_chunks=1)
        mm_full_ref = torch.matmul(x_half, w_half)
        ord_rs_one = torch.zeros_like(half_g)
        ccu.ccu_reduce_scatter_tensor(ord_rs_one[rank * 16:(rank + 1) * 16], mm_full_ref)
        ctx.register_buffer("ut_half_bot", half_g[half_m // 2:])
        mm_rs_two_halves = ccu.matmul_reduce_scatter(x_half, w_half, gemm_buffer=half_g, num_chunks=1)
        ord_rs_two = torch.zeros_like(half_g)
        ctx.register_buffer("ut_ord_top", ord_rs_two[:half_m // 2])
        ctx.register_buffer("ut_ord_bot", ord_rs_two[half_m // 2:])
        ccu.ccu_reduce_scatter_tensor(ord_rs_two[rank * 16:(rank + 1) * 16], mm_full_ref)
        rs_half_ref = torch.empty((16, 64), dtype=torch.float16, device=device)
        dist.reduce_scatter_tensor(rs_half_ref, mm_full_ref)
        torch.npu.synchronize()
        assert torch.allclose(mm_rs_one_half.float(), rs_half_ref.float(), atol=1e-1, rtol=1e-2)
        assert torch.allclose(mm_rs_two_halves.float(), rs_half_ref.float(), atol=1e-1, rtol=1e-2)
        assert torch.allclose(ord_rs_one[rank * 16:(rank + 1) * 16].float(), rs_half_ref.float(), atol=1e-1, rtol=1e-2)
        assert torch.allclose(ord_rs_two[rank * 16:(rank + 1) * 16].float(), rs_half_ref.float(), atol=1e-1, rtol=1e-2)

        # Pairwise split mismatch must raise ValueError consistently on EVERY rank (#2)
        bad_in = [4] * world_size
        bad_out = [4] * world_size
        if rank == 0:
            bad_in[1] = 2  # rank 0 sends 2 rows to rank 1, while rank 1 expects 4 rows from rank 0
        a2a_src = torch.ones((4 * world_size, 16), dtype=torch.float16, device=device)
        with pytest.raises(ValueError):
            ccu.all_to_all(a2a_src, output_split_sizes=bad_out, input_split_sizes=bad_in)
        dist.barrier()

        for dt in (torch.float16, torch.bfloat16, torch.float32):
            rs_in = torch.full((world_size * 64, 256), float(rank + 1), dtype=dt, device=device)
            rs_out = ccu.reduce_scatter(rs_in)
            expected = float(world_size * (world_size + 1) // 2)
            torch.npu.synchronize()
            assert float((rs_out.float() - expected).abs().max().item()) == 0.0, f"ccu.reduce_scatter {dt} mismatch"

            for n_elems in (4096, 1021):
                ar_in = torch.full((n_elems, ), float(rank + 1), dtype=dt, device=device)
                ar_out = ccu.all_reduce(ar_in)
                torch.npu.synchronize()
                assert float((ar_out.float() -
                              expected).abs().max().item()) == 0.0, (f"ccu.all_reduce {dt} (n={n_elems}) mismatch")

        a2a_in = (torch.arange(world_size * 32 * 128, device=device, dtype=torch.float32) + rank * 100).to(
            torch.float16).reshape(world_size * 32, 128)
        a2a_out = ccu.all_to_all(a2a_in)
        a2a_ref = torch.empty_like(a2a_in)
        dist.all_to_all_single(a2a_ref, a2a_in)
        torch.npu.synchronize()
        assert torch.equal(a2a_out, a2a_ref), "ccu.all_to_all uniform mismatch"

        # 2. Functional all_to_all_v_gm with non-zero local self-shard & zero caller pre-copy (#18)
        row_elems = 128
        row_bytes = row_elems * 2
        counts = [[((s * 2 + d + 1) * 4) for d in range(world_size)] for s in range(world_size)]
        my_in = counts[rank]
        my_out = [counts[s][rank] for s in range(world_size)]
        assert my_in[rank] > 0, "local self-shard must be non-zero"
        send_buf = (torch.arange(sum(my_in) * row_elems, device=device, dtype=torch.float32) + rank * 50).to(
            torch.bfloat16).reshape(sum(my_in), row_elems)
        src_offs, acc = [], 0
        for c in my_in:
            src_offs.append(acc * row_bytes)
            acc += c
        dst_offs = [sum(counts[s][d] for s in range(rank)) * row_bytes for d in range(world_size)]
        nbytes_row = [my_in[d] * row_bytes for d in range(world_size)]
        gm_desc = torch.tensor([src_offs, dst_offs, nbytes_row], dtype=torch.int64, device=device)

        func_v = ccu.all_to_all_v_gm(send_buf, sum(my_out), gm_desc)
        ref_v = torch.empty_like(func_v)
        dist.all_to_all_single(ref_v, send_buf, output_split_sizes=my_out, input_split_sizes=my_in)
        torch.npu.synchronize()
        assert torch.equal(func_v, ref_v), "functional ccu.all_to_all_v_gm (with non-zero self-shard) mismatch"

        # Overlapping / in-place all_to_all_v_gm & OOB self-descriptor bounds guard (P2-4)
        cap_rows = max(sum(my_in), sum(my_out)) + 8
        alias_buf = torch.zeros((cap_rows, row_elems), dtype=torch.bfloat16, device=device)
        alias_buf[:sum(my_in)].copy_(send_buf)
        ccu.ccu_all_to_all_v_gm(alias_buf[:sum(my_out)], alias_buf[:sum(my_in)], gm_desc)
        torch.npu.synchronize()
        assert torch.equal(alias_buf[:sum(my_out)], ref_v), "in-place overlapping ccu_all_to_all_v_gm mismatch"

        oob_desc = torch.zeros((3, world_size), dtype=torch.int64, device=device)
        oob_desc[0, rank] = 0
        oob_desc[1, rank] = 0
        oob_desc[2, rank] = (cap_rows + 64) * row_bytes  # exceeds output capacity -> self-copy must skip safely
        canary = torch.full((cap_rows + 4, row_elems), -9.0, dtype=torch.bfloat16, device=device)
        ccu.ccu_all_to_all_v_gm(canary[:cap_rows], send_buf, oob_desc)
        torch.npu.synchronize()
        assert float((canary.float() + 9.0).abs().max().item()) == 0.0, "OOB local descriptor overwrote output"

        # Strided singleton contiguous view (`shape=(1,), stride=(4,)`) in ccu_all_to_all_v_gm self-copy (R8 P2-6)
        sing_src_base = torch.full((4, ), float(rank + 17), dtype=torch.float16, device=device)
        sing_dst_base = torch.zeros((4, ), dtype=torch.float16, device=device)
        sing_src_v = sing_src_base[::4]
        sing_dst_v = sing_dst_base[::4]
        assert sing_src_v.is_contiguous() and sing_src_v.stride() == (4, )
        sing_desc = torch.zeros((3, world_size), dtype=torch.int64, device=device)
        sing_desc[2, rank] = 2
        ccu.ccu_all_to_all_v_gm(sing_dst_v, sing_src_v, sing_desc)
        torch.npu.synchronize()
        assert float(sing_dst_v[0].item()) == float(rank + 17), "strided singleton self-copy mismatch"

        torch.manual_seed(77 + rank)
        peer_contribs = torch.randn((world_size, 32, 256), dtype=torch.float16, device=device) * 0.25
        comb_out = ccu.all_to_all_reduce(peer_contribs)
        recv_all = torch.empty_like(peer_contribs)
        dist.all_to_all_single(recv_all, peer_contribs)
        comb_ref = recv_all.float().sum(dim=0).to(torch.float16)
        torch.npu.synchronize()
        assert torch.allclose(comb_out, comb_ref, rtol=1e-2, atol=1e-2), "ccu.all_to_all_reduce mismatch"

        # 3. Overlapped GEMM + CCU ops including true async overlap branch (#19) & concurrent streams (#6)
        for dt, m_shard, tol in ((torch.bfloat16, 128, 2e-2), (torch.float16, 1021, 1e-2)):
            torch.manual_seed(42 + rank)
            x_loc = torch.randn((m_shard, 512), dtype=dt, device=device) * 0.1
            torch.manual_seed(99)
            w_mat = torch.randn((512, 512), dtype=dt, device=device) * 0.1

            out_sync = ccu.allgather_matmul(x_loc, w_mat)
            # Force true async local-GEMM + CCU AllGather + remote-GEMM overlap branch (#19)
            out_async_ov = ccu.allgather_matmul(x_loc, w_mat, overlap_threshold=0)
            x_full = torch.empty((world_size * m_shard, 512), dtype=dt, device=device)
            dist.all_gather_into_tensor(x_full, x_loc)
            ref_ag_mm = torch.matmul(x_full, w_mat)
            torch.npu.synchronize()
            assert torch.allclose(out_sync, ref_ag_mm, rtol=tol, atol=tol), f"ccu.allgather_matmul sync {dt} mismatch"
            assert torch.allclose(out_async_ov, ref_ag_mm, rtol=tol,
                                  atol=tol), (f"ccu.allgather_matmul async overlap {dt} mismatch")

            x_rs = torch.randn((world_size * m_shard, 512), dtype=dt, device=device) * 0.1
            mm_full = torch.matmul(x_rs, w_mat)
            ref_mm_rs = torch.empty((m_shard, 512), dtype=dt, device=device)
            dist.reduce_scatter_tensor(ref_mm_rs, mm_full)
            for n_chunks in (None, 2):
                out_mm_rs = ccu.matmul_reduce_scatter(x_rs, w_mat, num_chunks=n_chunks)
                torch.npu.synchronize()
                assert torch.allclose(out_mm_rs, ref_mm_rs, rtol=tol,
                                      atol=tol), (f"ccu.matmul_reduce_scatter {dt} (chunks={n_chunks}) mismatch")

        # Registered gemm_buffer re-registration after single-rank replacement with num_chunks=1 (R3)
        reg_gemm = torch.empty((world_size * 64, 512), dtype=torch.float16, device=device)
        x_r3 = torch.full((world_size * 64, 512), float(rank + 1), dtype=torch.float16, device=device)
        w_r3 = torch.eye(512, dtype=torch.float16, device=device)
        ctx.register_buffer("ut_mm_rs_gemm", reg_gemm)
        out_r3_1 = ccu.matmul_reduce_scatter(x_r3, w_r3, gemm_buffer=reg_gemm, num_chunks=1)
        if rank == 1:
            reg_gemm = torch.empty((world_size * 64, 512), dtype=torch.float16, device=device)
        ctx.register_buffer("ut_mm_rs_gemm", reg_gemm)
        out_r3_2 = ccu.matmul_reduce_scatter(x_r3 * 2, w_r3, gemm_buffer=reg_gemm, num_chunks=1)
        torch.npu.synchronize()
        exp_r3 = float(world_size * (world_size + 1) // 2)
        assert float((out_r3_1.float() - exp_r3).abs().max().item()) == 0.0
        assert float((out_r3_2.float() - exp_r3 * 2).abs().max().item()) == 0.0
        # Asymmetric view wrapper agreement: rank 0 passes `reg_gemm`, ranks > 0 pass `reg_gemm.view_as(reg_gemm)` (R6)
        gemm_view_r6 = reg_gemm if rank == 0 else reg_gemm.view_as(reg_gemm)
        out_r6_1 = ccu.matmul_reduce_scatter(x_r3, w_r3, gemm_buffer=gemm_view_r6, num_chunks=1)
        out_r6_2 = ccu.matmul_reduce_scatter(x_r3 * 3, w_r3, gemm_buffer=gemm_view_r6, num_chunks=1)
        torch.npu.synchronize()
        assert float((out_r6_1.float() - exp_r3).abs().max().item()) == 0.0
        assert float((out_r6_2.float() - exp_r3 * 3).abs().max().item()) == 0.0

        # Concurrent multi-stream workspace reuse (#6)
        s_a = torch.npu.Stream(device=device)
        s_b = torch.npu.Stream(device=device)
        x_a = torch.full((128, 512), float(rank + 1), dtype=torch.float16, device=device)
        x_b = torch.full((128, 512), float(rank + 10), dtype=torch.float16, device=device)
        w_eye = torch.eye(512, dtype=torch.float16, device=device)
        torch.npu.synchronize()
        with torch.npu.stream(s_a):
            res_a = ccu.allgather_matmul(x_a, w_eye, overlap_threshold=0)
        with torch.npu.stream(s_b):
            res_b = ccu.allgather_matmul(x_b, w_eye, overlap_threshold=0)
        torch.npu.synchronize()
        for r_i in range(world_size):
            assert float((res_a[r_i * 128:(r_i + 1) * 128].float() - (r_i + 1)).abs().max().item()) == 0.0
            assert float((res_b[r_i * 128:(r_i + 1) * 128].float() - (r_i + 10)).abs().max().item()) == 0.0

        # 4. Sub-ProcessGroup execution where only subset ranks {0, 1} enter CCU (#3) + shared buffer cache isolation
        if world_size >= 3 and sub_pg is not None:
            if rank in (0, 1):
                sub_ctx = ccu.CcuContext.get(sub_pg)
                sub_ctx.register_buffer("shared_with_world", reg_dst[:128])
                sub_in = torch.full((32, 64), float(rank + 5), dtype=torch.float16, device=device)
                sub_ag = ccu.all_gather(sub_in, group=sub_pg)
                sub_ar = ccu.all_reduce(sub_in, group=sub_pg)
                torch.npu.synchronize()
                assert sub_ag.shape == (64, 64)
                assert float((sub_ag[:32].float() - 5.0).abs().max().item()) == 0.0
                assert float((sub_ag[32:].float() - 6.0).abs().max().item()) == 0.0
                assert float((sub_ar.float() - 11.0).abs().max().item()) == 0.0
            else:
                # Non-member ranks perform pure local compute without entering CcuContext.get(sub_pg)
                local_tmp = torch.matmul(torch.ones((64, 64), dtype=torch.float16, device=device),
                                         torch.ones((64, 64), dtype=torch.float16, device=device))
                torch.npu.synchronize()
                assert float(local_tmp[0, 0].item()) == 64.0
            dist.barrier()
            # Reusing reg_dst on WORLD right after subgroup registration must agree across all 4 ranks
            ccu.ccu_all_gather_into_tensor(reg_dst, shard)
            torch.npu.synchronize()
            assert torch.equal(reg_dst, ag_ref)

        # Non-prefix subgroup [0, 2]: global rank 2 runs on npu:2 (device_index=2) with subgroup rank 1 (R9 P1-3)
        if world_size >= 3 and sub_pg_02 is not None:
            if rank in (0, 2):
                sub02_ctx = ccu.CcuContext.get(sub_pg_02)
                assert sub02_ctx.device_index == local_rank
                sub02_in = torch.full((32, 64), float(rank + 10), dtype=torch.float16, device=device)
                sub02_ag = ccu.all_gather(sub02_in, group=sub_pg_02)
                sub02_ar = ccu.all_reduce(sub02_in, group=sub_pg_02)
                torch.npu.synchronize()
                assert sub02_ag.shape == (64, 64)
                assert float((sub02_ag[:32].float() - 10.0).abs().max().item()) == 0.0
                assert float((sub02_ag[32:].float() - 12.0).abs().max().item()) == 0.0
                assert float((sub02_ar.float() - 22.0).abs().max().item()) == 0.0
            dist.barrier()

        # 5. Delayed CcuWork lifetime across >64 launches (#4) & 16-slot GM peer-arg ring burst (#7)
        held_work = ctx.launch_barrier()
        held_ev_id = id(held_work.event)
        for _ in range(70):
            w_tmp = ctx.launch_barrier()
            w_tmp.wait()
            del w_tmp
        # held_work.event must NOT have been recycled during the 70 subsequent launches
        fresh_work = ctx.launch_barrier()
        assert id(fresh_work.event) != held_ev_id
        held_work.wait()
        fresh_work.synchronize()
        del held_work, fresh_work

        gm_ctx = ccu.CcuContext(group=None, max_inline_peers=0)
        assert gm_ctx._use_gm_peer_args
        gm_srcs = [
            torch.full((16, 64), float(rank * 100 + k + 1), dtype=torch.float16, device=device) for k in range(20)
        ]
        gm_dsts = [torch.zeros((world_size * 16, 64), dtype=torch.float16, device=device) for _ in range(20)]
        gm_handles = [gm_ctx.exchange_tensor_handles(d, cache=False) for d in gm_dsts]
        torch.npu.synchronize()
        dist.barrier()
        sb = 16 * 64 * 2
        for k in range(20):
            sp, st = gm_ctx.tensor_ptr_and_token(gm_srcs[k])
            gm_dsts[k].view(world_size, -1)[rank].copy_(gm_srcs[k].view(-1))
            gm_ctx.sync_entry_stream(torch.npu.current_stream())
            quads: list[int] = []
            for p_r in gm_ctx.ordered_peers:
                dp, dt = gm_handles[k][p_r]
                quads.extend((sp, dp + rank * sb, dt, sb))
            gm_ctx.launch_p2p_multi(True, st, quads)
            gm_ctx.record_completion(torch.npu.current_stream(), async_op=False)
        torch.npu.synchronize()
        for k in range(20):
            for r_i in range(world_size):
                got_slice = gm_dsts[k].view(world_size, 16, 64)[r_i].float()
                assert float((got_slice - float(r_i * 100 + k + 1)).abs().max().item()) == 0.0

        # 6a. Mailbox boundary tests: 16/17/18 slices (#12) AND >64 multi-wave slices with boundary 0-byte put (#20)
        slot_cases = [6, 22] if ctx.n_peers >= 3 else [16, 17, 18, 65]
        for num_slots in slot_cases:
            num_slices = num_slots * ctx.n_peers
            zero_slice = 63 if num_slices > 64 else (num_slices - 1)
            num_stages = 2
            slot_elems = 256
            slot_bytes = slot_elems * 2
            src_st = torch.zeros((num_stages, num_slots, slot_elems), dtype=torch.bfloat16, device=device)
            dst_st = torch.zeros((num_stages, world_size * num_slots, slot_elems), dtype=torch.bfloat16, device=device)
            base_in = torch.ones((num_slots, slot_elems), dtype=torch.bfloat16, device=device)
            mailbox = ccu.CcuPipelinedMailbox(ctx, src_st, dst_st, num_local_slots=num_slots, num_stages=num_stages)

            _ut_mailbox_producer_kernel[(num_slots, )](base_in, src_st[0], rank, 0, ROW_ELEMS=slot_elems,
                                                       NUM_SLOTS=num_slots)
            dummy_ctrl = mailbox.stage_ctrl(0).clone()
            _ut_mailbox_public_api_trigger_kernel[(1, )](
                dummy_ctrl,
                1,
                0,
                0,
                RANK=rank,
                WORLD_SIZE=world_size,
                NUM_SLOTS=num_slots,
                SLOT_BYTES=slot_bytes,
                ZERO_SLICE_IDX=zero_slice,
            )
            torch.npu.synchronize()
            dist.barrier()

            for it in range(3):
                stage = it % num_stages
                epoch = it + 1
                dst_st[stage].zero_()
                torch.npu.synchronize()
                dist.barrier()
                work = mailbox.prelaunch(stage)
                _ut_mailbox_producer_kernel[(num_slots, )](base_in, src_st[stage], rank, epoch, ROW_ELEMS=slot_elems,
                                                           NUM_SLOTS=num_slots)
                _ut_mailbox_public_api_trigger_kernel[(1, )](
                    mailbox.stage_ctrl(stage),
                    epoch,
                    stage * num_slots * slot_bytes,
                    stage * world_size * num_slots * slot_bytes,
                    RANK=rank,
                    WORLD_SIZE=world_size,
                    NUM_SLOTS=num_slots,
                    SLOT_BYTES=slot_bytes,
                    ZERO_SLICE_IDX=zero_slice,
                )
                assert work is not None
                work.synchronize()
                rdy = mailbox.stage_ready(stage).cpu()
                got = dst_st[stage].float().cpu()
                for peer in ctx.ordered_peers:
                    step_from_peer = (rank - peer + world_size) % world_size
                    for slot in range(num_slots):
                        assert int(rdy[peer, slot, 0].item()) == epoch
                        s_idx_on_peer = slot * ctx.n_peers + (step_from_peer - 1)
                        exp_v = 0.0 if s_idx_on_peer == zero_slice else float(1 + peer * 10 + slot + epoch)
                        assert float((got[peer * num_slots + slot] - exp_v).abs().max().item()) == 0.0

        # 6b. Per-slot independent source tensors [x, y] + typed pointer-based ccu.put (#1, #13)
        row_elems = 128
        src_x = (torch.arange(4 * row_elems, device=device, dtype=torch.float32) + rank * 1000).to(
            torch.bfloat16).reshape(4, row_elems)
        src_y = (torch.arange(4 * row_elems, device=device, dtype=torch.float32) + rank * 1000 + 500).to(
            torch.bfloat16).reshape(4, row_elems)
        dst_xy = torch.zeros((world_size * 2, row_elems), dtype=torch.bfloat16, device=device)
        mb_xy = ccu.CcuPipelinedMailbox(ctx, [src_x, src_y], dst_xy, num_local_slots=2, num_stages=2)
        dummy_xy = mb_xy.stage_ctrl(0).clone()
        _ut_multisrc_pointer_put_kernel[(1, )](dummy_xy, dst_xy, src_x, src_y, 1, 3, 1, RANK=rank,
                                               WORLD_SIZE=world_size, ROW_ELEMS=row_elems)
        dst_xy.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_xy = mb_xy.prelaunch(0)
        _ut_multisrc_pointer_put_kernel[(1, )](mb_xy.stage_ctrl(0), dst_xy, src_x, src_y, 1, 3, 1, RANK=rank,
                                               WORLD_SIZE=world_size, ROW_ELEMS=row_elems)
        assert w_xy is not None
        w_xy.synchronize()
        for peer in ctx.ordered_peers:
            exp_x = (torch.arange(row_elems, device=device, dtype=torch.float32) + row_elems + peer * 1000).to(
                torch.bfloat16)
            exp_y = (torch.arange(row_elems, device=device, dtype=torch.float32) + 3 * row_elems + peer * 1000 +
                     500).to(torch.bfloat16)
            assert torch.equal(dst_xy[peer * 2 + 0], exp_x), "multi-source pointer put slot 0 (x) mismatch"
            assert torch.equal(dst_xy[peer * 2 + 1], exp_y), "multi-source pointer put slot 1 (y) mismatch"

        # 6c. Invalid self-target pe == RANK guard (#11) & consistent L2 wakeup timeout (#15)
        err_src = torch.ones((64, ), dtype=torch.bfloat16, device=device)
        err_dst = torch.zeros((world_size * 64, ), dtype=torch.bfloat16, device=device)
        mb_err = ccu.CcuPipelinedMailbox(ctx, err_src, err_dst, num_local_slots=1, num_stages=2,
                                         spin_timeout_iters=200_000)
        dummy_err = mb_err.stage_ctrl(0).clone()
        _ut_invalid_self_put_kernel[(1, )](dummy_err, RANK=rank, WORLD_SIZE=world_size)
        torch.npu.synchronize()
        dist.barrier()

        saved_meta = int(mb_err.stage_ctrl(0)[4].item())
        w_self_err = mb_err.prelaunch(0)
        _ut_invalid_self_put_kernel[(1, )](mb_err.stage_ctrl(0), RANK=rank, WORLD_SIZE=world_size)
        assert w_self_err is not None
        with pytest.raises(RuntimeError, match="stage 0"):
            w_self_err.synchronize()
        assert int(mb_err.stage_ctrl(0)[4].item()) == saved_meta, "ctrl[4..7] header corrupted by pe == RANK"
        dist.barrier()

        # Intentional producer omission -> CCU times out on stage 1, skips DMA, completes barrier, reports stage 1 (#15)
        err_dst.fill_(7.0)
        torch.npu.synchronize()
        dist.barrier()
        w_tmo = mb_err.prelaunch(1)
        assert w_tmo is not None
        with pytest.raises(TimeoutError, match="stage 1"):
            w_tmo.synchronize()
        assert float((err_dst.float() - 7.0).abs().max().item()) == 0.0, "timed-out stage must not issue WriteMem"
        dist.barrier()

        # 6c-2. Byte-addressed torch.bool transfer via typed ccu.put (P2-1)
        bool_n = 64
        bool_src = (torch.arange(bool_n, device=device) % (rank + 2)) == 0
        bool_dst = torch.zeros((world_size * bool_n, ), dtype=torch.bool, device=device)
        mb_bool = ccu.CcuPipelinedMailbox(ctx, bool_src, bool_dst, num_local_slots=1, num_stages=2)
        _ut_bool_put_kernel[(1, )](mb_bool.stage_ctrl(0).clone(), bool_dst, bool_src, 1, RANK=rank,
                                   WORLD_SIZE=world_size, N_ELEMS=bool_n)
        bool_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_bool = mb_bool.prelaunch(0)
        _ut_bool_put_kernel[(1, )](mb_bool.stage_ctrl(0), bool_dst, bool_src, 1, RANK=rank, WORLD_SIZE=world_size,
                                   N_ELEMS=bool_n)
        assert w_bool is not None
        w_bool.synchronize()
        for peer in ctx.ordered_peers:
            exp_bool = (torch.arange(bool_n, device=device) % (peer + 2)) == 0
            assert torch.equal(bool_dst[peer * bool_n:(peer + 1) * bool_n], exp_bool), "torch.bool ccu.put mismatch"

        # 6c-3. Asymmetric single-rank timeout on ordinary AND chunked mailboxes with live device consumers (P1-3)
        asym_n = 128
        asym_src = torch.full((asym_n, ), float(rank + 1), dtype=torch.bfloat16, device=device)
        asym_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
        mb_asym = ccu.CcuPipelinedMailbox(ctx, asym_src, asym_dst, num_local_slots=1, num_stages=2,
                                          spin_timeout_iters=200_000)
        rdy_obs = torch.zeros((world_size, ), dtype=torch.int64, device=device)
        # Pre-warm consumer probe kernel with already-satisfied ready lines so JIT never runs during CCU spin
        warm_rdy = torch.ones((world_size, 1, 8), dtype=torch.int64, device=device)
        _ut_wait_ready_probe_kernel[(1, )](warm_rdy, rdy_obs, 1, NUM_LINES=world_size, SKIP_LINE=rank)
        _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(0).clone(), asym_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        rdy_obs.zero_()
        torch.npu.synchronize()
        dist.barrier()

        # Only rank 0 omits its producer; ranks > 0 run producer + live device consumer waiting on rank 0
        cons_stream = torch.npu.Stream(device=device)
        w_asym = mb_asym.prelaunch(0)
        if rank != 0:
            _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(0), asym_dst, asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            with torch.npu.stream(cons_stream):
                _ut_wait_ready_probe_kernel[(1, )](mb_asym.stage_ready(0), rdy_obs, 1, NUM_LINES=world_size,
                                                   SKIP_LINE=rank)
        assert w_asym is not None
        with pytest.raises(TimeoutError, match="stage 0"):
            w_asym.synchronize()
        cons_stream.synchronize()
        assert float(asym_dst.float().abs().max().item()) == 0.0, "peer timeout must cancel ordinary payload DMA"
        if rank != 0:
            assert int(
                rdy_obs[0].item()) == ccu.READY_ERROR_SENTINEL, "consumer did not receive terminal error sentinel"
        dist.barrier()

        # Chunked mailbox asymmetric timeout: rank 0 omits producer; ranks > 0 must NOT see positive chunk ready epoch
        chk_mb = ccu.CcuPipelinedMailbox(ctx, asym_src, asym_dst, num_local_slots=1, num_stages=2, num_chunks=2,
                                         spin_timeout_iters=200_000)
        chk_obs = torch.zeros((2, ), dtype=torch.int64, device=device)
        warm_chk_rdy = torch.ones((2, 1, 8), dtype=torch.int64, device=device)
        _ut_wait_ready_probe_kernel[(1, )](warm_chk_rdy, chk_obs, 1, NUM_LINES=2, SKIP_LINE=-1)
        _ut_chunked_put_producer_kernel[(1, )](chk_mb.stage_ctrl(0).clone(), asym_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        chk_obs.zero_()
        asym_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()

        w_chk_asym = chk_mb.prelaunch(0)
        if rank != 0:
            _ut_chunked_put_producer_kernel[(1, )](chk_mb.stage_ctrl(0), asym_dst, asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            with torch.npu.stream(cons_stream):
                _ut_wait_ready_probe_kernel[(1, )](chk_mb.stage_ready(0), chk_obs, 1, NUM_LINES=2, SKIP_LINE=-1)
        assert w_chk_asym is not None
        with pytest.raises(TimeoutError, match="stage 0"):
            w_chk_asym.synchronize()
        cons_stream.synchronize()
        assert float(asym_dst.float().abs().max().item()) == 0.0, "peer timeout must cancel chunked payload DMA"
        if rank != 0:
            assert int(chk_obs[0].item()) == ccu.READY_ERROR_SENTINEL
            assert int(chk_obs[1].item()) == ccu.READY_ERROR_SENTINEL
        dist.barrier()

        # 6c-4. Retained CcuWork across stage-ring wraparound on real hardware + post-timeout stage recovery (P1-4)
        w_wrap0 = mb_asym.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(0), asym_dst, asym_src, 2, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        w_wrap1 = mb_asym.prelaunch(1)
        _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(1), asym_dst, asym_src, 3, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        torch.npu.synchronize()
        dist.barrier()
        # Reuse stage 0 (stage=2 -> 0) and intentionally fail via producer omission while w_wrap0 is still retained!
        w_wrap2_fail = mb_asym.prelaunch(2)
        torch.npu.synchronize()
        assert w_wrap0 is not None and w_wrap1 is not None and w_wrap2_fail is not None
        w_wrap0.synchronize()  # must succeed despite later stage-0 failure!
        w_wrap1.synchronize()
        with pytest.raises(TimeoutError, match="stage 0"):
            w_wrap2_fail.synchronize()
        # Verify stage 0 holds global launch-4 generation -4 sentinel on its 4th launch (after launches 1, 2, 3),
        # then recovers cleanly on its 5th launch at epoch=5 (including unsigned tl.uint32 ccu_wait_slot_ready!)
        if rank != 0:
            assert int(mb_asym.stage_ready(0)[0, 0, 0].item()) == -4
        _ut_wait_ready_probe_kernel[(1, )](warm_rdy, rdy_obs, 1, NUM_LINES=world_size, SKIP_LINE=rank, AS_UINT32=True)
        asym_dst.zero_()
        rdy_obs.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_recover = mb_asym.prelaunch(0)
        with torch.npu.stream(cons_stream):
            _ut_wait_ready_probe_kernel[(1, )](mb_asym.stage_ready(0), rdy_obs, 5, NUM_LINES=world_size, SKIP_LINE=rank,
                                               AS_UINT32=True)
        _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(0), asym_dst, asym_src, 5, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_recover is not None
        w_recover.synchronize()
        cons_stream.synchronize()
        for peer in ctx.ordered_peers:
            assert int(rdy_obs[peer].item()) == 5, "uint32 consumer failed to wait or cross prior negative sentinel"
            assert float((asym_dst[peer * asym_n:(peer + 1) * asym_n].float() - (peer + 1)).abs().max().item()) == 0.0
        dist.barrier()

        # 6c-5. Cancelled put descriptor scrubbing (no stale DMA replay) + sync_on_complete=False peer timeout
        slot_elems_c = 64
        slot_bytes_c = slot_elems_c * 2
        can_src = torch.zeros((2, slot_elems_c), dtype=torch.bfloat16, device=device)
        can_src[0].fill_(float(rank + 11))
        can_src[1].fill_(float(rank + 51))
        can_dst = torch.zeros((world_size * 2, slot_elems_c), dtype=torch.bfloat16, device=device)
        mb_can = ccu.CcuPipelinedMailbox(ctx, can_src, can_dst, num_local_slots=2, num_stages=1, sync_on_complete=False,
                                         sync_on_start=False, spin_timeout_iters=200_000)
        _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0).clone(), 0, 1, RANK=rank, WORLD_SIZE=world_size,
                                             SLOT_BYTES=slot_bytes_c)
        can_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        # Launch 1: slot 0 valid + slot 1 invalid peer -> fails, scrubs slot 0, transfers nothing
        w_can1 = mb_can.prelaunch(0)
        _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0), 0, 1, RANK=rank, WORLD_SIZE=world_size,
                                             SLOT_BYTES=slot_bytes_c)
        assert w_can1 is not None
        with pytest.raises(RuntimeError, match="stage 0"):
            w_can1.synchronize()
        assert float(can_dst.float().abs().max().item()) == 0.0
        dist.barrier()
        # Launch 2 on SAME stage 0: publish ONLY slot 1 -> cancelled slot 0 must NOT replay!
        w_can2 = mb_can.prelaunch(0)
        _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0), 1, 2, RANK=rank, WORLD_SIZE=world_size,
                                             SLOT_BYTES=slot_bytes_c)
        assert w_can2 is not None
        w_can2.synchronize()
        prev_peer = (rank - 1 + world_size) % world_size
        assert float(can_dst[prev_peer * 2 + 0].float().abs().max().item()) == 0.0, "cancelled slot-0 put replayed!"
        assert float((can_dst[prev_peer * 2 + 1].float() - float(prev_peer + 51)).abs().max().item()) == 0.0
        dist.barrier()
        # Launch 3 with sync_on_complete=False: rank 0 omits producer -> all ranks must still observe TimeoutError
        w_can3 = mb_can.prelaunch(0)
        if rank != 0:
            _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0), 1, 3, RANK=rank, WORLD_SIZE=world_size,
                                                 SLOT_BYTES=slot_bytes_c)
        assert w_can3 is not None
        with pytest.raises(TimeoutError, match="stage 0"):
            w_can3.synchronize()
        dist.barrier()

        # Launch 4 (R3): delayed producer from timed-out Launch 3 (epoch=3) arrives BEFORE Launch 4's own producer ->
        # CCU must discard the stale epoch=3 commit without replaying its payload and time out cleanly on Launch 4!
        can_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        if rank == 0:
            # Simulate rank 0's late Launch-3 producer committing epoch=3 after Launch 3 already timed out
            _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0), 1, 3, RANK=rank, WORLD_SIZE=world_size,
                                                 SLOT_BYTES=slot_bytes_c)
        torch.npu.synchronize()
        dist.barrier()
        w_can4 = mb_can.prelaunch(0)  # no new producer on rank 0 -> stale epoch=3 must be rejected!
        if rank != 0:
            _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0), 1, 4, RANK=rank, WORLD_SIZE=world_size,
                                                 SLOT_BYTES=slot_bytes_c)
        assert w_can4 is not None
        with pytest.raises(TimeoutError, match="stage 0"):
            w_can4.synchronize()
        if rank == 1 % world_size:
            assert float(can_dst[0 * 2 + 1].float().abs().max().item()) == 0.0, "late post-timeout commit replayed DMA!"
        dist.barrier()

        # Launch 4b (R5 P1-5): delayed slot-0 commit (epoch=4) followed IMMEDIATELY by valid slot-1 commit (epoch=5)
        # BEFORE CCU starts polling -> generation-stamped descriptors must skip stale slot 0 and transfer ONLY slot 1!
        can_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        if rank == 0:
            _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0), 2, 4, RANK=rank, WORLD_SIZE=world_size,
                                                 SLOT_BYTES=slot_bytes_c)
            _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0), 1, 5, RANK=rank, WORLD_SIZE=world_size,
                                                 SLOT_BYTES=slot_bytes_c)
        else:
            _ut_partial_cancel_put_kernel[(1, )](mb_can.stage_ctrl(0), 1, 5, RANK=rank, WORLD_SIZE=world_size,
                                                 SLOT_BYTES=slot_bytes_c)
        torch.npu.synchronize()
        dist.barrier()
        w_can5 = mb_can.prelaunch(0)
        assert w_can5 is not None
        w_can5.synchronize()
        if rank == 1 % world_size:
            assert float(can_dst[0 * 2 + 0].float().abs().max().item()) == 0.0, "stale slot-0 descriptor replayed!"
            assert float((can_dst[0 * 2 + 1].float() - 51.0).abs().max().item()) == 0.0, "valid slot-1 transfer missed!"
        dist.barrier()

        # Launch 5 (R3/R4): epoch >= 512 (epoch=512) asymmetric timeout publishes exact -512 sentinel (not -2^62),
        # so subsequent epoch=513 consumer waits cleanly for +513 instead of returning stale failure!
        rdy_obs512 = torch.zeros((world_size, ), dtype=torch.int64, device=device)
        torch.npu.synchronize()
        dist.barrier()
        w_ep512 = mb_asym.prelaunch(0, expected_epoch=512)
        if rank != 0:
            _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(0), asym_dst, asym_src, 512, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            with torch.npu.stream(cons_stream):
                _ut_wait_ready_probe_kernel[(1, )](mb_asym.stage_ready(0), rdy_obs512, 512, NUM_LINES=world_size,
                                                   SKIP_LINE=rank)
        assert w_ep512 is not None
        with pytest.raises(TimeoutError, match="stage 0"):
            w_ep512.synchronize()
        cons_stream.synchronize()
        if rank != 0:
            assert int(rdy_obs512[0].item()) == -512, f"expected exact -512 sentinel, got {int(rdy_obs512[0].item())}"
        asym_dst.zero_()
        rdy_obs512.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_ep513 = mb_asym.prelaunch(0)
        with torch.npu.stream(cons_stream):
            _ut_wait_ready_probe_kernel[(1, )](mb_asym.stage_ready(0), rdy_obs512, 513, NUM_LINES=world_size,
                                               SKIP_LINE=rank)
        _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(0), asym_dst, asym_src, 513, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_ep513 is not None
        w_ep513.synchronize()
        cons_stream.synchronize()
        for peer in ctx.ordered_peers:
            assert int(rdy_obs512[peer].item()) == 513, "epoch 513 consumer returned stale epoch 512 error sentinel"
        dist.barrier()

        # 6d. Fused multi-substage double-buffered CCU DMA (stages_per_launch=2, publish_ready=False)
        chunks = 2
        chunk_elems = 256
        ms_src = torch.zeros((ctx.n_peers * chunks, chunk_elems), dtype=torch.bfloat16, device=device)
        ms_dst = torch.zeros((world_size * chunks, chunk_elems), dtype=torch.bfloat16, device=device)
        ms_mb = ccu.CcuPipelinedMailbox(
            ctx,
            ms_src,
            ms_dst,
            num_local_slots=1,
            num_stages=2 * chunks,
            stages_per_launch=chunks,
            sync_on_start=False,
            sync_on_complete=True,
            publish_ready=False,
        )
        ctrl_stride = ms_mb.ctrl_tensor.stride(0)
        dummy_ms_ctrl = ms_mb.ctrl_tensor[:chunks].clone()
        _ut_multistage_direct_kernel[(1, )](
            ms_src,
            dummy_ms_ctrl,
            1,
            CTRL_STRIDE=ctrl_stride,
            RANK=rank,
            WORLD_SIZE=world_size,
            CHUNKS=chunks,
            CHUNK_ELEMS=chunk_elems,
        )
        torch.npu.synchronize()
        dist.barrier()

        for it in range(4):
            parity = it & 1
            epoch = (it // 2) + 1
            base_stage = parity * chunks
            ms_dst.zero_()
            torch.npu.synchronize()
            dist.barrier()
            work = ms_mb.prelaunch(base_stage, flush_host_queue=False)
            _ut_multistage_direct_kernel[(1, )](
                ms_src,
                ms_mb.stage_ctrl(base_stage),
                epoch,
                CTRL_STRIDE=ctrl_stride,
                RANK=rank,
                WORLD_SIZE=world_size,
                CHUNKS=chunks,
                CHUNK_ELEMS=chunk_elems,
            )
            assert work is not None
            work.synchronize()
            got_ms = ms_dst.float().cpu()
            offs_ref = torch.arange(chunk_elems, dtype=torch.float32)
            for peer in ctx.ordered_peers:
                for c in range(chunks):
                    exp_row = (offs_ref + peer * 100 + c * 10 + epoch).to(torch.bfloat16).float()
                    assert torch.equal(got_ms[peer * chunks + c], exp_row), "multi-substage direct CCU DMA mismatch"

        # Multi-substage second-substage-only timeout must attribute error to stage 1 (not stage 0)
        ms_tmo_mb = ccu.CcuPipelinedMailbox(
            ctx,
            ms_src,
            ms_dst,
            num_local_slots=1,
            num_stages=2,
            stages_per_launch=2,
            sync_on_start=False,
            sync_on_complete=True,
            publish_ready=True,
            spin_timeout_iters=200_000,
        )
        _ut_chunked_put_producer_kernel[(1, )](ms_tmo_mb.stage_ctrl(0).clone(), ms_dst, ms_src.view(-1)[:chunk_elems],
                                               1, RANK=rank, WORLD_SIZE=world_size, N_ELEMS=chunk_elems)
        ms_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_ms_tmo = ms_tmo_mb.prelaunch(0)
        # Wake ONLY substage 0 (omit substage 1 on rank 0 -> all ranks must report TimeoutError on stage 1!)
        _ut_chunked_put_producer_kernel[(1, )](ms_tmo_mb.stage_ctrl(0), ms_dst, ms_src.view(-1)[:chunk_elems], 1,
                                               RANK=rank, WORLD_SIZE=world_size, N_ELEMS=chunk_elems)
        if rank != 0:
            _ut_chunked_put_producer_kernel[(1, )](ms_tmo_mb.stage_ctrl(1), ms_dst, ms_src.view(-1)[:chunk_elems], 1,
                                                   RANK=rank, WORLD_SIZE=world_size, N_ELEMS=chunk_elems)
        assert w_ms_tmo is not None
        with pytest.raises(TimeoutError, match="stage 1"):
            w_ms_tmo.synchronize()
        dist.barrier()
        # Fused multi-substage recovery at epoch=2 across both substages (R4: per-stage expiry must not reject epoch=2)
        ms_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_ms_rec = ms_tmo_mb.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](ms_tmo_mb.stage_ctrl(0), ms_dst, ms_src.view(-1)[:chunk_elems], 2,
                                               RANK=rank, WORLD_SIZE=world_size, N_ELEMS=chunk_elems)
        _ut_chunked_put_producer_kernel[(1, )](ms_tmo_mb.stage_ctrl(1), ms_dst, ms_src.view(-1)[:chunk_elems], 2,
                                               RANK=rank, WORLD_SIZE=world_size, N_ELEMS=chunk_elems)
        assert w_ms_rec is not None
        w_ms_rec.synchronize()
        dist.barrier()

        # Large-epoch (1 << 40, i64 specialization: pre-warm once before prelaunch!) hardware recovery after timeouts (R6)
        big_ep = 1 << 40
        _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(0).clone(), asym_dst, asym_src, big_ep, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        _ut_chunked_put_producer_kernel[(1, )](chk_mb.stage_ctrl(0).clone(), asym_dst, asym_src, big_ep, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        asym_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_big_ord = mb_asym.prelaunch(0, expected_epoch=big_ep)
        _ut_chunked_put_producer_kernel[(1, )](mb_asym.stage_ctrl(0), asym_dst, asym_src, big_ep, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_big_ord is not None
        w_big_ord.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_asym.stage_ready(0)[peer, 0, 0].item()) == big_ep

        asym_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_big_chk = chk_mb.prelaunch(0, expected_epoch=big_ep)
        _ut_chunked_put_producer_kernel[(1, )](chk_mb.stage_ctrl(0), asym_dst, asym_src, big_ep, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_big_chk is not None
        w_big_chk.synchronize()
        assert int(chk_mb.stage_ready(0)[0, 0, 0].item()) == big_ep
        assert int(chk_mb.stage_ready(0)[1, 0, 0].item()) == big_ep
        dist.barrier()

        # Chunked default put (epoch=None) after late commit + large expired commit (1 << 39 vs 1 << 40) on silicon (R7)
        t_ep1 = (1 << 39) + 10
        t_ep2 = (1 << 40) + 10
        w_chk_t1 = chk_mb.prelaunch(1, expected_epoch=t_ep1)
        assert w_chk_t1 is not None
        with pytest.raises(TimeoutError):
            w_chk_t1.synchronize()
        w_chk_t2 = chk_mb.prelaunch(1, expected_epoch=t_ep2)
        assert w_chk_t2 is not None
        with pytest.raises(TimeoutError):
            w_chk_t2.synchronize()
        dist.barrier()
        # Late t_ep1 producer commits before launch t_ep2 + 1 -> O(64) MSB check rejects t_ep1 cleanly without hang!
        if rank == 0:
            _ut_chunked_put_producer_kernel[(1, )](chk_mb.stage_ctrl(1), asym_dst, asym_src, t_ep1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
        torch.npu.synchronize()
        dist.barrier()
        w_chk_rej = chk_mb.prelaunch(1, expected_epoch=t_ep2 + 1)
        if rank != 0:
            _ut_chunked_put_producer_kernel[(1, )](chk_mb.stage_ctrl(1), asym_dst, asym_src, t_ep2 + 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_chk_rej is not None
        with pytest.raises(TimeoutError):
            w_chk_rej.synchronize()
        dist.barrier()
        # Now late t_ep2 + 1 default put followed serially by valid t_ep2 + 2 default put transfers full payload!
        asym_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        if rank == 0:
            _ut_chunked_put_producer_kernel[(1, )](chk_mb.stage_ctrl(1), asym_dst, asym_src, t_ep2 + 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
        _ut_chunked_put_producer_kernel[(1, )](chk_mb.stage_ctrl(1), asym_dst, asym_src, t_ep2 + 2, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        torch.npu.synchronize()
        dist.barrier()
        w_chk_ok = chk_mb.prelaunch(1, expected_epoch=t_ep2 + 2)
        assert w_chk_ok is not None
        w_chk_ok.synchronize()
        for peer in ctx.ordered_peers:
            assert float((asym_dst[peer * asym_n:(peer + 1) * asym_n].float() - (peer + 1)).abs().max().item()) == 0.0
        dist.barrier()

        # R8 silicon checks:
        #   1. Direct README chunked producer (`ccu_publish_ready_value` -> `ccu_publish_slice_desc` -> `ccu_wakeup_stage`)
        #      after a late direct commit on the same peer refreshes chunked generation and transfers full payload.
        #   2. Explicit `prelaunch(..., expected_epoch=E)` rejects a smaller stale commit (`E - 2`) and publishes `-E`.
        #   3. CPU-only Gloo subgroup passed to `CcuContext(gloo_pg)` falls back cleanly to a working HCCL subgroup.
        rm_slot_b = asym_n * 2
        rm_src = torch.full((asym_n * 2, ), float(rank + 31), dtype=torch.bfloat16, device=device)
        rm_dst = torch.zeros((world_size * 2 * asym_n, ), dtype=torch.bfloat16, device=device)
        rm_chk_mb = ccu.CcuPipelinedMailbox(ctx, rm_src, rm_dst, num_local_slots=1, num_stages=2, num_chunks=2,
                                            spin_timeout_iters=200_000)
        _ut_readme_direct_producer_kernel[(1, )](rm_chk_mb.stage_ctrl(0).clone(), 1, 0, 0, rm_slot_b,
                                                 N_PEERS=ctx.n_peers)
        torch.npu.synchronize()
        dist.barrier()
        w_rm_tmo = rm_chk_mb.prelaunch(0, expected_epoch=1)
        assert w_rm_tmo is not None
        with pytest.raises(TimeoutError):
            w_rm_tmo.synchronize()
        dist.barrier()
        # Late epoch-1 direct chunked commit at second slot followed by valid epoch-2 direct commit at first slot
        _ut_readme_direct_producer_kernel[(1, )](rm_chk_mb.stage_ctrl(0), 1, rm_slot_b, (world_size + rank) * rm_slot_b,
                                                 rm_slot_b, N_PEERS=ctx.n_peers)
        _ut_readme_direct_producer_kernel[(1, )](rm_chk_mb.stage_ctrl(0), 2, 0, rank * rm_slot_b, rm_slot_b,
                                                 N_PEERS=ctx.n_peers)
        torch.npu.synchronize()
        dist.barrier()
        w_rm_ok = rm_chk_mb.prelaunch(0, expected_epoch=2)
        assert w_rm_ok is not None
        w_rm_ok.synchronize()
        assert int(rm_chk_mb.stage_ready(0)[0, 0, 0].item()) == 2
        assert int(rm_chk_mb.stage_ready(0)[1, 0, 0].item()) == 2
        for peer in ctx.ordered_peers:
            got_rm = rm_dst[peer * asym_n:(peer + 1) * asym_n].float()
            assert float((got_rm - float(peer + 31)).abs().max().item()) == 0.0
        assert float(rm_dst[world_size * asym_n:].float().abs().max().item()) == 0.0
        # Explicit expected_epoch=5 must reject stale epoch=3 commit and report -5
        _ut_readme_direct_producer_kernel[(1, )](rm_chk_mb.stage_ctrl(0), 3, 0, rank * rm_slot_b, rm_slot_b,
                                                 N_PEERS=ctx.n_peers)
        torch.npu.synchronize()
        dist.barrier()
        w_rm_exp5 = rm_chk_mb.prelaunch(0, expected_epoch=5)
        assert w_rm_exp5 is not None
        with pytest.raises(TimeoutError):
            w_rm_exp5.synchronize()
        assert int(rm_chk_mb.stage_ready(0)[0, 0, 0].item()) == -5
        dist.barrier()

        if getattr(dist, "is_gloo_available", lambda: False)():
            gloo_pg = dist.new_group(ranks=[0, 1], backend="gloo")
            if rank in (0, 1):
                gloo_ccu_ctx = ccu.CcuContext.get(gloo_pg)
                g_in = torch.full((16, ), float(rank + 3), dtype=torch.float32, device=device)
                g_out = torch.empty_like(g_in)
                ccu.ccu_all_reduce(g_out, g_in, group=gloo_pg)
                torch.npu.synchronize()
                assert float((g_out - 7.0).abs().max().item()) == 0.0
                assert gloo_ccu_ctx.world_size == 2
            dist.barrier()
            # World-wide new_group right after member-only Gloo subgroup fallback must agree on `_world.group_count`!
            post_fallback_pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
            post_t = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(post_t, group=post_fallback_pg)
            assert int(post_t.item()) == world_size * (world_size + 1) // 2

        # R10 silicon checks:
        #   1. `create_subgroup([0, 1], use_local_synchronization=True)` called ONLY on member ranks after asymmetric
        #      `sub_pg_02` (`[0, 2]`) agrees on hashed group name across ranks 0 and 1 without hanging!
        #   2. Asymmetric `allgather_matmul` dispatch (rank 0 default custom-op vs peers passing `out=` /
        #      `overlap_threshold=0`) executes identical collective ordering and matches numerical reference.
        #   3. Multi-source (`[src_x, src_y]`) mailbox with `max_inline_peers=0` (`_use_gm_peers=True` + `_multi_src=True`).
        #   4. Mixed explicit (`expected_epoch=1`) + automatic timeout (`-2`) in `epoch_mode="global"`.
        if rank in (0, 1):
            local_sub01 = ccu.CcuContext.create_subgroup([0, 1], use_local_synchronization=True)
            ls_in = torch.full((16, 32), float(rank + 21), dtype=torch.float16, device=device)
            ls_ar = ccu.all_reduce(ls_in, group=local_sub01)
            torch.npu.synchronize()
            assert float((ls_ar.float() - 43.0).abs().max().item()) == 0.0
        dist.barrier()

        x_agm = torch.full((32, 64), float(rank + 1), dtype=torch.float16, device=device)
        w_agm = torch.eye(64, dtype=torch.float16, device=device)
        if rank == 0:
            y_agm_out = ccu.allgather_matmul(x_agm, w_agm)
            y_agm_thr = ccu.allgather_matmul(x_agm, w_agm)
        else:
            pre_out = torch.empty((world_size * 32, 64), dtype=torch.float16, device=device)
            y_agm_out = ccu.allgather_matmul(x_agm, w_agm, out=pre_out)
            y_agm_thr = ccu.allgather_matmul(x_agm, w_agm, overlap_threshold=0)
        torch.npu.synchronize()
        for r_i in range(world_size):
            assert float((y_agm_out[r_i * 32:(r_i + 1) * 32].float() - (r_i + 1)).abs().max().item()) == 0.0
            assert float((y_agm_thr[r_i * 32:(r_i + 1) * 32].float() - (r_i + 1)).abs().max().item()) == 0.0

        dst_xy_gm = torch.zeros((world_size * 2, row_elems), dtype=torch.bfloat16, device=device)
        mb_xy_gm = ccu.CcuPipelinedMailbox(gm_ctx, [src_x, src_y], dst_xy_gm, num_local_slots=2, num_stages=2)
        assert mb_xy_gm._use_gm_peers and mb_xy_gm._multi_src
        torch.npu.synchronize()
        dist.barrier()
        w_xy_gm = mb_xy_gm.prelaunch(0)
        _ut_multisrc_pointer_put_kernel[(1, )](mb_xy_gm.stage_ctrl(0), dst_xy_gm, src_x, src_y, 1, 3, 1, RANK=rank,
                                               WORLD_SIZE=world_size, ROW_ELEMS=row_elems)
        assert w_xy_gm is not None
        w_xy_gm.synchronize()
        for peer in gm_ctx.ordered_peers:
            exp_x_gm = (torch.arange(row_elems, device=device, dtype=torch.float32) + row_elems + peer * 1000).to(
                torch.bfloat16)
            exp_y_gm = (torch.arange(row_elems, device=device, dtype=torch.float32) + 3 * row_elems + peer * 1000 +
                        500).to(torch.bfloat16)
            assert torch.equal(dst_xy_gm[peer * 2 + 0], exp_x_gm)
            assert torch.equal(dst_xy_gm[peer * 2 + 1], exp_y_gm)
        dist.barrier()

        mb_r10_gl = ccu.CcuPipelinedMailbox(ctx, asym_src,
                                            dst_xy_gm.view(-1)[:world_size * asym_n], num_local_slots=1, num_stages=2,
                                            spin_timeout_iters=200_000, epoch_mode="global")
        w_r10_e1 = mb_r10_gl.prelaunch(0, expected_epoch=1)
        _ut_chunked_put_producer_kernel[(1, )](mb_r10_gl.stage_ctrl(0), dst_xy_gm.view(-1)[:world_size * asym_n],
                                               asym_src, 1, RANK=rank, WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_r10_e1 is not None
        w_r10_e1.synchronize()
        w_r10_t2 = mb_r10_gl.prelaunch(0)
        assert w_r10_t2 is not None
        with pytest.raises(TimeoutError):
            w_r10_t2.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r10_gl.stage_ready(0)[peer, 0, 0].item()) == -2
        dist.barrier()

        # R9 silicon checks:
        #   1. Stage 0 succeeds twice (1, 2), then first visit to Stage 1 times out -> publishes exact -3 (not -2).
        #   2. Alternating stages with per-stage epochs (`Stage 0 -> 1`, `Stage 1 -> 1`, `Stage 0` timeout -> `-2`,
        #      then `Stage 1 -> 2` and `Stage 0 -> 3` recovery).
        r9_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
        mb_r9_gl = ccu.CcuPipelinedMailbox(ctx, asym_src, r9_dst, num_local_slots=1, num_stages=2,
                                           spin_timeout_iters=200_000)
        for ep_gl in (1, 2):
            w_gl = mb_r9_gl.prelaunch(0)
            _ut_chunked_put_producer_kernel[(1, )](mb_r9_gl.stage_ctrl(0), r9_dst, asym_src, ep_gl, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_gl is not None
            w_gl.synchronize()
        w_gl_s1 = mb_r9_gl.prelaunch(1)
        assert w_gl_s1 is not None
        with pytest.raises(TimeoutError, match="stage 1"):
            w_gl_s1.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r9_gl.stage_ready(1)[peer, 0, 0].item()) == -3
        dist.barrier()

        mb_r9_ps = ccu.CcuPipelinedMailbox(ctx, asym_src, r9_dst, num_local_slots=1, num_stages=2,
                                           spin_timeout_iters=200_000, epoch_mode="per_stage")
        for stg_ps in (0, 1):
            w_ps = mb_r9_ps.prelaunch(stg_ps)
            _ut_chunked_put_producer_kernel[(1, )](mb_r9_ps.stage_ctrl(stg_ps), r9_dst, asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_ps is not None
            w_ps.synchronize()
        w_ps_tmo = mb_r9_ps.prelaunch(0)
        assert w_ps_tmo is not None
        with pytest.raises(TimeoutError, match="stage 0"):
            w_ps_tmo.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r9_ps.stage_ready(0)[peer, 0, 0].item()) == -2
        r9_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_ps_rec = mb_r9_ps.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r9_ps.stage_ctrl(0), r9_dst, asym_src, 3, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_ps_rec is not None
        w_ps_rec.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r9_ps.stage_ready(0)[peer, 0, 0].item()) == 3
        dist.barrier()

        # Round-11 silicon checks:
        #   1. Non-unit `initial_epoch=10` explicit launch (`expected_epoch=10`) followed by automatic timeout -> `-11`.
        #   2. Mixed functional (`ccu.all_gather`) vs destination-passing (`ccu.ccu_all_gather_into_tensor`),
        #      uniform `ccu.all_to_all` vs explicit `[1, ...]` splits, and `matmul_reduce_scatter` `num_chunks=1` vs `2`.
        r11_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
        mb_r11 = ccu.CcuPipelinedMailbox(ctx, asym_src, r11_dst, num_local_slots=1, num_stages=2, initial_epoch=10,
                                         spin_timeout_iters=200_000)
        w_r11_ok = mb_r11.prelaunch(0, expected_epoch=10)
        _ut_chunked_put_producer_kernel[(1, )](mb_r11.stage_ctrl(0), r11_dst, asym_src, 10, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_r11_ok is not None
        w_r11_ok.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r11.stage_ready(0)[peer, 0, 0].item()) == 10
        w_r11_tmo = mb_r11.prelaunch(0)
        assert w_r11_tmo is not None
        with pytest.raises(TimeoutError):
            w_r11_tmo.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r11.stage_ready(0)[peer, 0, 0].item()) == -11
        dist.barrier()

        r11_ag_in = torch.full((4, 16), float(rank + 1), dtype=torch.float16, device=device)
        if rank == 0:
            r11_ag_out = ccu.all_gather(r11_ag_in)
        else:
            r11_ag_out = torch.empty((4 * world_size, 16), dtype=torch.float16, device=device)
            ccu.ccu_all_gather_into_tensor(r11_ag_out, r11_ag_in)
        for r_k in range(world_size):
            assert float((r11_ag_out[r_k * 4:(r_k + 1) * 4].float() - (r_k + 1)).abs().max().item()) == 0.0

        r11_a2a_in = (torch.arange(world_size * 2, device=device, dtype=torch.float16).unsqueeze(1).expand(-1, 8) +
                      rank * 100).contiguous()
        if rank == 0:
            r11_a2a_out = ccu.all_to_all(r11_a2a_in)
        else:
            r11_a2a_out = ccu.all_to_all(r11_a2a_in, [2] * world_size, [2] * world_size)
        r11_a2a_ref = torch.empty_like(r11_a2a_in)
        dist.all_to_all_single(r11_a2a_ref, r11_a2a_in)
        assert torch.equal(r11_a2a_out, r11_a2a_ref)

        r11_mm_x = torch.full((world_size * 8, 32), float(rank + 1), dtype=torch.float16, device=device)
        r11_mm_w = torch.ones((32, 256), dtype=torch.float16, device=device) * 0.25
        r11_mm_out = ccu.matmul_reduce_scatter(r11_mm_x, r11_mm_w, num_chunks=(1 if rank == 0 else 2))
        r11_mm_ref = torch.empty((8, 256), dtype=torch.float16, device=device)
        dist.reduce_scatter_tensor(r11_mm_ref, torch.matmul(r11_mm_x, r11_mm_w))
        torch.npu.synchronize()
        assert float((r11_mm_out.float() - r11_mm_ref.float()).abs().max().item()) == 0.0
        dist.barrier()

        # Round-12 silicon checks:
        #   1. Explicit floor `expected_epoch=10` with actual `commit(11)` advances next automatic timeout to `-12`.
        #   2. True asymmetric first stage-1 timeout under `epoch_mode="auto"` (rank 0 omits stage-1 producer while
        #      peers commit `epoch=1`) publishes `-1` across all ranks and recovers cleanly at `(stage=1, epoch=2)`.
        #   3. Zero-token empty `[0, 8]` sender on rank 0 in `ccu.all_to_all` agrees on `row_bytes` and matches HCCL.
        r12_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
        mb_r12_fl = ccu.CcuPipelinedMailbox(ctx, asym_src, r12_dst, num_local_slots=1, num_stages=2, initial_epoch=10,
                                            spin_timeout_iters=200_000)
        w_r12_c11 = mb_r12_fl.prelaunch(0, expected_epoch=10)
        _ut_chunked_put_producer_kernel[(1, )](mb_r12_fl.stage_ctrl(0), r12_dst, asym_src, 11, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_r12_c11 is not None
        w_r12_c11.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r12_fl.stage_ready(0)[peer, 0, 0].item()) == 11
        w_r12_t12 = mb_r12_fl.prelaunch(0)
        assert w_r12_t12 is not None
        with pytest.raises(TimeoutError):
            w_r12_t12.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r12_fl.stage_ready(0)[peer, 0, 0].item()) == -12
        dist.barrier()

        r12_dst.zero_()
        torch.npu.synchronize()
        mb_r12_ps = ccu.CcuPipelinedMailbox(ctx, asym_src, r12_dst, num_local_slots=1, num_stages=2,
                                            spin_timeout_iters=200_000, epoch_mode="per_stage")
        w_ps_s0_1 = mb_r12_ps.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r12_ps.stage_ctrl(0), r12_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_ps_s0_1 is not None
        w_ps_s0_1.synchronize()
        w_ps_s1_1 = mb_r12_ps.prelaunch(1)
        if rank != 0:
            _ut_chunked_put_producer_kernel[(1, )](mb_r12_ps.stage_ctrl(1), r12_dst, asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_ps_s1_1 is not None
        with pytest.raises(TimeoutError):
            w_ps_s1_1.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r12_ps.stage_ready(1)[peer, 0, 0].item()) == -1
        dist.barrier()
        for stg_ps2 in (0, 1):
            w_ps_2 = mb_r12_ps.prelaunch(stg_ps2)
            _ut_chunked_put_producer_kernel[(1, )](mb_r12_ps.stage_ctrl(stg_ps2), r12_dst, asym_src, 2, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_ps_2 is not None
            w_ps_2.synchronize()
            for peer in ctx.ordered_peers:
                assert int(mb_r12_ps.stage_ready(stg_ps2)[peer, 0, 0].item()) == 2
        dist.barrier()

        # Round-13 silicon checks:
        #   1. Default `epoch_mode="auto"` asymmetric stage-1 timeout (peers committing `epoch=2`) converges on `-2`
        #      across all ranks, advances stage 0 to `epoch=3`, and recovers stage 1 at `epoch=4`.
        #   2. Out-of-range `SLOT=1` on a 1-slot mailbox raises `RuntimeError` (`status=4`) with zero payload written.
        #   3. Asymmetric `pre_sync=False` or unequal shard sizes in `all_gather` fail collectively with `ValueError`.
        r12_dst.zero_()
        torch.npu.synchronize()
        mb_r13_au = ccu.CcuPipelinedMailbox(ctx, asym_src, r12_dst, num_local_slots=1, num_stages=2,
                                            spin_timeout_iters=200_000)
        w_13_s0 = mb_r13_au.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r13_au.stage_ctrl(0), r12_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_13_s0 is not None
        w_13_s0.synchronize()
        w_13_s1 = mb_r13_au.prelaunch(1)
        if rank != 0:
            _ut_chunked_put_producer_kernel[(1, )](mb_r13_au.stage_ctrl(1), r12_dst, asym_src, 2, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_13_s1 is not None
        with pytest.raises(TimeoutError):
            w_13_s1.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r13_au.stage_ready(1)[peer, 0, 0].item()) == -2
        dist.barrier()
        for stg_13, ep_13 in ((0, 3), (1, 4)):
            w_13_ok = mb_r13_au.prelaunch(stg_13)
            _ut_chunked_put_producer_kernel[(1, )](mb_r13_au.stage_ctrl(stg_13), r12_dst, asym_src, ep_13, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_13_ok is not None
            w_13_ok.synchronize()
            for peer in ctx.ordered_peers:
                assert int(mb_r13_au.stage_ready(stg_13)[peer, 0, 0].item()) == ep_13
        dist.barrier()

        r12_dst.zero_()
        mb_r13_sl = ccu.CcuPipelinedMailbox(ctx, asym_src, r12_dst, num_local_slots=1, num_stages=1,
                                            spin_timeout_iters=200_000)
        _ut_chunked_put_producer_kernel[(1, )](mb_r13_sl.stage_ctrl(0).clone(), r12_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n, SLOT=1)
        r12_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_13_sl = mb_r13_sl.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r13_sl.stage_ctrl(0), r12_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n, SLOT=1)
        assert w_13_sl is not None
        with pytest.raises(RuntimeError, match="stage 0"):
            w_13_sl.synchronize()
        assert float(r12_dst.float().abs().max().item()) == 0.0
        dist.barrier()

        with pytest.raises(ValueError):
            if rank == 0:
                ccu.all_gather(torch.ones((4, 16), dtype=torch.float16, device=device))
            else:
                ccu.ccu_all_gather_into_tensor(torch.empty((world_size * 4, 16), dtype=torch.float16, device=device),
                                               torch.ones((4, 16), dtype=torch.float16, device=device), pre_sync=False)
        with pytest.raises(ValueError):
            bad_rows = 4 if rank == 0 else 8
            ccu.ccu_all_gather_into_tensor(
                torch.empty((world_size * bad_rows, 16), dtype=torch.float16, device=device),
                torch.ones((bad_rows, 16), dtype=torch.float16, device=device),
            )
        dist.barrier()

        r12_emp_in = (torch.empty((0, 8), dtype=torch.float16, device=device) if rank == 0 else torch.full(
            (world_size, 8), float(rank + 10), dtype=torch.float16, device=device))
        r12_in_sp = [0] * world_size if rank == 0 else [1] * world_size
        r12_out_sp = [0] + [1] * (world_size - 1)
        r12_emp_out = ccu.all_to_all(r12_emp_in, r12_out_sp, r12_in_sp)
        r12_emp_ref = torch.empty((world_size - 1, 8), dtype=torch.float16, device=device)
        dist.all_to_all_single(r12_emp_ref, r12_emp_in, output_split_sizes=r12_out_sp, input_split_sizes=r12_in_sp)
        torch.npu.synchronize()
        assert torch.equal(r12_emp_out, r12_emp_ref)
        dist.barrier()

        # Round-14 hardware verification:
        #   1. Lower explicit overrides after an established global launch (`stage 0 commit 1 -> stage 1 explicit 1 ->
        #      stage 1 explicit 2 -> stage 0 automatic timeout`) publish `-4` and recover at `epoch=5`.
        #   2. Asymmetric producer error (`pe == RANK` on rank 0 at stage 1 epoch 1 while peers commit valid epoch 1)
        #      converges on `-2` across all ranks, rejects stale `epoch=2`, and recovers at `epoch=4`.
        #   3. 4-substage fused launch (`stages_per_launch=4`) registers within CANN 9.1 `< 400` XNs and transfers all 4 stages.
        #   4. Mixed `matmul_reduce_scatter` vs `ccu_reduce_scatter_tensor` fails collectively with `ValueError`.
        r12_dst.zero_()
        torch.npu.synchronize()
        mb_r14_mix = ccu.CcuPipelinedMailbox(ctx, asym_src, r12_dst, num_local_slots=1, num_stages=2,
                                             spin_timeout_iters=200_000)
        w_14_m0 = mb_r14_mix.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r14_mix.stage_ctrl(0), r12_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_14_m0 is not None
        w_14_m0.synchronize()
        for ep_m14 in (1, 2):
            w_14_me = mb_r14_mix.prelaunch(1, expected_epoch=ep_m14)
            _ut_chunked_put_producer_kernel[(1, )](mb_r14_mix.stage_ctrl(1), r12_dst, asym_src, ep_m14, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_14_me is not None
            w_14_me.synchronize()
        w_14_mt = mb_r14_mix.prelaunch(0)
        assert w_14_mt is not None
        with pytest.raises(TimeoutError):
            w_14_mt.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r14_mix.stage_ready(0)[peer, 0, 0].item()) == -4
        w_14_mr = mb_r14_mix.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r14_mix.stage_ctrl(0), r12_dst, asym_src, 5, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_14_mr is not None
        w_14_mr.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r14_mix.stage_ready(0)[peer, 0, 0].item()) == 5
        dist.barrier()

        r12_dst.zero_()
        torch.npu.synchronize()
        mb_r14_pe = ccu.CcuPipelinedMailbox(ctx, asym_src, r12_dst, num_local_slots=1, num_stages=2,
                                            spin_timeout_iters=200_000)
        w_14_p0 = mb_r14_pe.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r14_pe.stage_ctrl(0), r12_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_14_p0 is not None
        w_14_p0.synchronize()
        r12_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_14_p1 = mb_r14_pe.prelaunch(1)
        if rank == 0:
            _ut_invalid_self_put_kernel[(1, )](mb_r14_pe.stage_ctrl(1), RANK=rank, WORLD_SIZE=world_size)
        else:
            _ut_chunked_put_producer_kernel[(1, )](mb_r14_pe.stage_ctrl(1), r12_dst, asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_14_p1 is not None
        with pytest.raises(RuntimeError):
            w_14_p1.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r14_pe.stage_ready(1)[peer, 0, 0].item()) == -2
        assert float(r12_dst.float().abs().max().item()) == 0.0
        dist.barrier()
        w_14_p2 = mb_r14_pe.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r14_pe.stage_ctrl(0), r12_dst, asym_src, 3, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_14_p2 is not None
        w_14_p2.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r14_pe.stage_ready(0)[peer, 0, 0].item()) == 3
        dist.barrier()

        spl4_dst = torch.zeros((4, world_size * asym_n), dtype=torch.bfloat16, device=device)
        mb_r14_spl4 = ccu.CcuPipelinedMailbox(ctx, asym_src, spl4_dst, num_local_slots=1, num_stages=4,
                                              stages_per_launch=4, spin_timeout_iters=200_000)
        w_14_spl4 = mb_r14_spl4.prelaunch(0)
        for st_4 in range(4):
            _ut_chunked_put_producer_kernel[(1, )](mb_r14_spl4.stage_ctrl(st_4), spl4_dst[st_4], asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_14_spl4 is not None
        w_14_spl4.synchronize()
        for st_4 in range(4):
            for peer in ctx.ordered_peers:
                assert int(mb_r14_spl4.stage_ready(st_4)[peer, 0, 0].item()) == 1
        dist.barrier()

        with pytest.raises(ValueError):
            mm_in14 = torch.ones((world_size * 4, 16), dtype=torch.float16, device=device)
            if rank == 0:
                ccu.matmul_reduce_scatter(mm_in14, torch.ones((16, 16), dtype=torch.float16, device=device))
            else:
                ccu.ccu_reduce_scatter_tensor(torch.empty((4, 16), dtype=torch.float16, device=device), mm_in14)
        dist.barrier()

        # Round-15 hardware checks on real Ascend 950 CANN silicon:
        #   1. Skipped-epoch producer error (`auto` epoch 1 -> commit 7 with rank 0 self-target invalid peer)
        #      agrees on ready `-7` across all ranks, rejects delayed 7, and accepts fresh 8.
        #   2. Asymmetric explicit override (`expected_epoch=2` timeout on rank 0 vs `commit(7)` on peers)
        #      publishes `-7` on every rank via two-barrier sender-indexed epoch exchange.
        #   3. Global `initial_epoch=100` with first lower explicit override `1` (`commit(1)`) preserves
        #      untouched stage `1` automatic epoch `100`.
        #   4. 2-chunk 2-channel & 4-slot 2-channel parallel wave execution, trainable `Parameter`
        #      `matmul_reduce_scatter` default custom-op control vs asymmetric direct `gemm_buffer` rejection,
        #      and real CANN 9.1 registration/execution + latency measurement of the split subprogram fallback.
        _ut_invalid_self_put_epoch_kernel[(1, )](torch.zeros((136, ), dtype=torch.int64, device=device), 7, RANK=rank,
                                                 WORLD_SIZE=world_size)
        torch.npu.synchronize()
        dist.barrier()

        for follow_15 in (7, 8):
            r15_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
            mb_r15_sk = ccu.CcuPipelinedMailbox(ctx, asym_src, r15_dst, num_local_slots=1, num_stages=2,
                                                spin_timeout_iters=500_000)
            w_15_s0 = mb_r15_sk.prelaunch(0)
            _ut_chunked_put_producer_kernel[(1, )](mb_r15_sk.stage_ctrl(0), r15_dst, asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_15_s0 is not None
            w_15_s0.synchronize()
            dist.barrier()

            r15_dst.zero_()
            torch.npu.synchronize()
            dist.barrier()
            w_15_s1 = mb_r15_sk.prelaunch(1)
            if rank == 0:
                _ut_invalid_self_put_epoch_kernel[(1, )](mb_r15_sk.stage_ctrl(1), 7, RANK=rank, WORLD_SIZE=world_size)
            else:
                _ut_chunked_put_producer_kernel[(1, )](mb_r15_sk.stage_ctrl(1), r15_dst, asym_src, 7, RANK=rank,
                                                       WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_15_s1 is not None
            with pytest.raises(RuntimeError, match="invalid target rank"):
                w_15_s1.synchronize()
            assert int(r15_dst.abs().sum().item()) == 0
            for peer in ctx.ordered_peers:
                assert int(mb_r15_sk.stage_ready(1)[peer, 0, 0].item()) == -7
            dist.barrier()

            w_15_nx = mb_r15_sk.prelaunch(1)
            _ut_chunked_put_producer_kernel[(1, )](mb_r15_sk.stage_ctrl(1), r15_dst, asym_src, follow_15, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_15_nx is not None
            if follow_15 == 7:
                with pytest.raises(TimeoutError):
                    w_15_nx.synchronize()
                for peer in ctx.ordered_peers:
                    assert int(mb_r15_sk.stage_ready(1)[peer, 0, 0].item()) == -8
            else:
                w_15_nx.synchronize()
                for peer in ctx.ordered_peers:
                    assert int(mb_r15_sk.stage_ready(1)[peer, 0, 0].item()) == 8
            dist.barrier()

        r15_ov_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
        mb_r15_ov = ccu.CcuPipelinedMailbox(ctx, asym_src, r15_ov_dst, num_local_slots=1, num_stages=2,
                                            spin_timeout_iters=500_000)
        w_15_o0 = mb_r15_ov.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_r15_ov.stage_ctrl(0), r15_ov_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_15_o0 is not None
        w_15_o0.synchronize()
        dist.barrier()

        r15_ov_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_15_o1 = mb_r15_ov.prelaunch(1, expected_epoch=2)
        if rank != 0:
            _ut_chunked_put_producer_kernel[(1, )](mb_r15_ov.stage_ctrl(1), r15_ov_dst, asym_src, 7, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_15_o1 is not None
        with pytest.raises(TimeoutError):
            w_15_o1.synchronize()
        assert int(r15_ov_dst.abs().sum().item()) == 0
        for peer in ctx.ordered_peers:
            assert int(mb_r15_ov.stage_ready(1)[peer, 0, 0].item()) == -7
        dist.barrier()

        r15_sd_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
        mb_r15_sd = ccu.CcuPipelinedMailbox(ctx, asym_src, r15_sd_dst, num_local_slots=1, num_stages=2,
                                            initial_epoch=100, epoch_mode="global", spin_timeout_iters=150_000)
        w_15_sd0 = mb_r15_sd.prelaunch(0, expected_epoch=1)
        _ut_chunked_put_producer_kernel[(1, )](mb_r15_sd.stage_ctrl(0), r15_sd_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_15_sd0 is not None
        w_15_sd0.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r15_sd.stage_ready(0)[peer, 0, 0].item()) == 1
        w_15_sd1 = mb_r15_sd.prelaunch(1)
        _ut_chunked_put_producer_kernel[(1, )](mb_r15_sd.stage_ctrl(1), r15_sd_dst, asym_src, 100, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_15_sd1 is not None
        w_15_sd1.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_r15_sd.stage_ready(1)[peer, 0, 0].item()) == 100
        dist.barrier()

        # Trainable Parameter matmul_reduce_scatter default custom-op control vs asymmetric direct gemm_buffer
        mm_x15 = torch.ones((world_size * 4, 16), dtype=torch.float16, device=device)
        mm_w15 = torch.nn.Parameter(torch.ones((16, 16), dtype=torch.float16, device=device))
        mm_ctrl15 = ccu.matmul_reduce_scatter(mm_x15, mm_w15)
        assert mm_ctrl15.shape == (4, 16)
        with pytest.raises(RuntimeError):
            buf15_mix = torch.empty((world_size * 4, 16), dtype=torch.float16, device=device) if rank == 0 else None
            ccu.matmul_reduce_scatter(mm_x15, mm_w15, gemm_buffer=buf15_mix)
        dist.barrier()

        # Inference-mode workspace reuse -> no_grad, destination overlap/expand guards & all_reduce contract agreement
        mm_w_plain15 = torch.ones((16, 16), dtype=torch.float16, device=device)
        with torch.inference_mode():
            inf_buf15 = torch.empty((world_size * 4, 16), dtype=torch.float16, device=device) if rank > 0 else None
            y_inf15 = ccu.matmul_reduce_scatter(mm_x15, mm_w_plain15, gemm_buffer=inf_buf15)
            assert y_inf15.shape == (4, 16)
        with torch.no_grad():
            y_ng15 = ccu.matmul_reduce_scatter(mm_x15, mm_w_plain15)
            assert y_ng15.shape == (4, 16)
        with pytest.raises(RuntimeError):
            if rank == 0:
                ov_ag15 = torch.ones((world_size * 8 + 4, ), dtype=torch.float16, device=device)
                ccu.ccu_all_gather_into_tensor(ov_ag15[1:1 + world_size * 8].view(world_size * 4, 2),
                                               ov_ag15[:8].view(4, 2))
            else:
                ccu.all_gather(torch.ones((4, 2), dtype=torch.float16, device=device))
        with pytest.raises(RuntimeError):
            exp_buf15 = (torch.empty(
                (world_size * 4, 1), dtype=torch.float16, device=device).expand(world_size *
                                                                                4, 16) if rank == 0 else None)
            ccu.matmul_reduce_scatter(mm_x15, mm_w_plain15, gemm_buffer=exp_buf15)
        with pytest.raises(ValueError):
            ar_sz15 = 3 if rank == 0 else 4
            ccu.ccu_all_reduce(torch.empty((ar_sz15, ), dtype=torch.float32, device=device),
                               torch.ones((ar_sz15, ), dtype=torch.float32, device=device))
        with pytest.raises(ValueError):
            ar_ez15 = 0 if rank == 0 else 4
            ccu.ccu_all_reduce(torch.empty((ar_ez15, ), dtype=torch.float32, device=device),
                               torch.ones((ar_ez15, ), dtype=torch.float32, device=device))
        ar_zero15 = torch.empty((0, ), dtype=torch.float32, device=device)
        assert ccu.ccu_all_reduce(ar_zero15, ar_zero15) is None
        dist.barrier()

        # Per-stage `initial_epoch=100` floor & auto-detected per-stage repeated-epoch rejection on silicon
        ps_f_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
        mb_ps_f = ccu.CcuPipelinedMailbox(ctx, asym_src, ps_f_dst, num_local_slots=1, num_stages=2, initial_epoch=100,
                                          epoch_mode="per_stage", spin_timeout_iters=150_000)
        w_psf0 = mb_ps_f.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_ps_f.stage_ctrl(0), ps_f_dst, asym_src, 1, RANK=rank,
                                               WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_psf0 is not None
        with pytest.raises(TimeoutError):
            w_psf0.synchronize()
        assert int(ps_f_dst.abs().sum().item()) == 0
        for peer in ctx.ordered_peers:
            assert int(mb_ps_f.stage_ready(0)[peer, 0, 0].item()) == -100
        dist.barrier()

        mb_ps_rep = ccu.CcuPipelinedMailbox(ctx, asym_src, ps_f_dst, num_local_slots=1, num_stages=2,
                                            spin_timeout_iters=150_000)
        for st_rep in (0, 1):
            w_rp = mb_ps_rep.prelaunch(st_rep)
            _ut_chunked_put_producer_kernel[(1, )](mb_ps_rep.stage_ctrl(st_rep), ps_f_dst, asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_rp is not None
            w_rp.synchronize()
        ps_f_dst.zero_()
        torch.npu.synchronize()
        dist.barrier()
        w_rp2 = mb_ps_rep.prelaunch(0)
        _ut_chunked_put_producer_kernel[(1, )](mb_ps_rep.stage_ctrl(0), ps_f_dst, asym_src, 1 if rank == 0 else 2,
                                               RANK=rank, WORLD_SIZE=world_size, N_ELEMS=asym_n)
        assert w_rp2 is not None
        with pytest.raises(TimeoutError):
            w_rp2.synchronize()
        assert int(ps_f_dst.abs().sum().item()) == 0
        for peer in ctx.ordered_peers:
            assert int(mb_ps_rep.stage_ready(0)[peer, 0, 0].item()) == -2
        dist.barrier()

        # 2-chunk 2-channel & split-fallback hardware registration, correctness, and latency benchmark on CANN 9.1
        import time

        for chk_hw15 in (1, 2):
            sp_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
            mb_mono = ccu.CcuPipelinedMailbox(
                ctx,
                asym_src,
                sp_dst,
                num_local_slots=1,
                num_stages=2,
                num_chunks=chk_hw15,
                num_channels=2,
                spin_timeout_iters=200_000,
                _force_split=False,
            )
            mb_splt = ccu.CcuPipelinedMailbox(
                ctx,
                asym_src,
                sp_dst,
                num_local_slots=1,
                num_stages=2,
                num_chunks=chk_hw15,
                num_channels=2,
                spin_timeout_iters=200_000,
                _force_split=True,
                _split_tile_peers=1,
            )
            assert isinstance(mb_mono._kernel_handle, int)
            assert isinstance(mb_splt._kernel_handle, tuple) and len(mb_splt._kernel_handle) >= 3

            # Verify split timeout cancellation + recovery before benchmarking
            w_sp_tmo = mb_splt.prelaunch(0, expected_epoch=1)
            assert w_sp_tmo is not None
            with pytest.raises(TimeoutError):
                w_sp_tmo.synchronize()
            if chk_hw15 == 1:
                for peer in ctx.ordered_peers:
                    assert int(mb_splt.stage_ready(0)[peer, 0, 0].item()) == -1
            else:
                for ci_s in range(chk_hw15):
                    assert int(mb_splt.stage_ready(0)[ci_s, 0, 0].item()) == -1
            dist.barrier()

            timings_us: dict[str, float] = {}
            for lbl_b, box_b, ep_base in (("mono", mb_mono, 10), ("split", mb_splt, 10)):
                for wi_b in range(4):
                    stg_b = wi_b % 2
                    w_b = box_b.prelaunch(stg_b)
                    _ut_chunked_put_producer_kernel[(1, )](box_b.stage_ctrl(stg_b), sp_dst, asym_src, ep_base + wi_b,
                                                           RANK=rank, WORLD_SIZE=world_size, N_ELEMS=asym_n)
                    assert w_b is not None
                    w_b.synchronize()
                torch.npu.synchronize()
                dist.barrier()
                iters_b = 20
                t0_b = time.perf_counter()
                for it_b in range(iters_b):
                    stg_b = it_b % 2
                    w_b = box_b.prelaunch(stg_b)
                    _ut_chunked_put_producer_kernel[(1, )](box_b.stage_ctrl(stg_b), sp_dst, asym_src,
                                                           ep_base + 4 + it_b, RANK=rank, WORLD_SIZE=world_size,
                                                           N_ELEMS=asym_n)
                    assert w_b is not None
                    w_b.synchronize()
                torch.npu.synchronize()
                dist.barrier()
                timings_us[lbl_b] = (time.perf_counter() - t0_b) * 1e6 / iters_b

            if rank == 0:
                n_sub_p = len(mb_splt._kernel_handle)
                delta_us = timings_us["split"] - timings_us["mono"]
                print(
                    f"CCU_SPLIT_FALLBACK_BENCHMARK world_size={world_size} num_chunks={chk_hw15} "
                    f"subprograms={n_sub_p} mono_us={timings_us['mono']:.2f} split_us={timings_us['split']:.2f} "
                    f"overhead_us={delta_us:+.2f}",
                    flush=True,
                )
        dist.barrier()

        # Round-16 silicon verification:
        #   1. In-place `ccu_all_to_all_single(x, x)` with trainable `Parameter` under `enable_grad()` succeeds.
        #   2. Non-in-place `Parameter` destination under `enable_grad()` rejects collectively across all ranks.
        #   3. Asymmetric 0-D scalar `reduce_scatter` / `all_to_all` rejects collectively with `ValueError`.
        #   4. `matmul_reduce_scatter` with `rs_output` aliasing GEMM input `x` rejects collectively with `RuntimeError`.
        #   5. `ccu_all_to_all_v_gm` with `output` aliasing `gm_descriptor` snapshots `gm_descriptor` before DMA.
        #   6. `CcuPipelinedMailbox` constructed under `torch.inference_mode()` works under `torch.no_grad()` with `expected_epoch`.
        a2a_ip_base = (torch.arange(world_size * 4, dtype=torch.float32, device=device) + rank * 100.0).view(
            world_size, 4)
        a2a_ip_ref = torch.empty_like(a2a_ip_base)
        dist.all_to_all_single(a2a_ip_ref, a2a_ip_base)
        a2a_ip_arg: torch.Tensor = (torch.nn.Parameter(a2a_ip_base.clone()) if rank == 0 else a2a_ip_base.clone())
        with torch.enable_grad():
            ccu.ccu_all_to_all_single(a2a_ip_arg, a2a_ip_arg)
        torch.npu.synchronize()
        assert torch.equal(a2a_ip_arg.detach(), a2a_ip_ref), "in-place Parameter ccu_all_to_all_single mismatch"
        dist.barrier()

        ag_p_in = torch.ones((4, ), dtype=torch.float32, device=device)
        ag_p_out: torch.Tensor = (torch.nn.Parameter(torch.empty(
            (4 * world_size, ), dtype=torch.float32, device=device)) if rank == 0 else torch.empty(
                (4 * world_size, ), dtype=torch.float32, device=device))
        with torch.enable_grad(), pytest.raises(RuntimeError):
            ccu.ccu_all_gather_into_tensor(ag_p_out, ag_p_in)
        dist.barrier()

        sc_1d = torch.ones((world_size, ), dtype=torch.float32, device=device)
        sc_0d = torch.ones((), dtype=torch.float32, device=device)
        with pytest.raises(ValueError):
            ccu.reduce_scatter(sc_0d if rank == 0 else sc_1d)
        with pytest.raises(ValueError):
            ccu.all_to_all(sc_0d if rank == 0 else sc_1d)
        dist.barrier()

        mm_al_x = torch.ones((2 * world_size, 256), dtype=torch.float16, device=device)
        mm_al_w = torch.ones((256, 256), dtype=torch.float16, device=device)
        mm_al_out = mm_al_x[:2] if rank == 0 else torch.empty((2, 256), dtype=torch.float16, device=device)
        with pytest.raises(RuntimeError):
            ccu.matmul_reduce_scatter(mm_al_x, mm_al_w, rs_output=mm_al_out, num_chunks=2)
        dist.barrier()

        gm_al_buf = torch.zeros((3 * world_size, ), dtype=torch.int64, device=device)
        gm_al_view = gm_al_buf.view(3, world_size)
        for dst_r in range(world_size):
            gm_al_view[0, dst_r] = dst_r * 8
            gm_al_view[1, dst_r] = rank * 8
            gm_al_view[2, dst_r] = 8
        gm_al_in = torch.tensor([rank * 100 + dst_r + 1 for dst_r in range(world_size)], dtype=torch.int64,
                                device=device)
        ccu.ccu_all_to_all_v_gm(gm_al_buf, gm_al_in, gm_al_view)
        torch.npu.synchronize()
        for src_r in range(world_size):
            assert int(gm_al_buf[src_r].item()) == src_r * 100 + rank + 1, "aliased gm_descriptor AllToAllv mismatch"
        dist.barrier()

        inf_mb_dst = torch.zeros((world_size * asym_n, ), dtype=torch.bfloat16, device=device)
        with torch.inference_mode():
            mb_inf_hw = ccu.CcuPipelinedMailbox(ctx, asym_src, inf_mb_dst, num_local_slots=1, num_stages=2)
        with torch.no_grad():
            w_inf_hw = mb_inf_hw.prelaunch(0, expected_epoch=2)
            _ut_chunked_put_producer_kernel[(1, )](mb_inf_hw.stage_ctrl(0), inf_mb_dst, asym_src, 2, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_inf_hw is not None
            w_inf_hw.synchronize()
        for peer in ctx.ordered_peers:
            assert int(mb_inf_hw.stage_ready(0)[peer, 0, 0].item()) == 2
        dist.barrier()

        # Round-17 silicon verification:
        #   1. Collective mailbox setup rejection on incompatible `num_local_slots` (when `publish_ready=True`)
        #      and malformed per-slot `src_tensor` sequence length across physical HCCL ranks.
        #   2. 3-stage (`num_stages=3`, `num_local_slots=2`) middle-stage (`stage=1`) launch verifying receiver
        #      `ready_tensor[1]` slots while preserving adjacent stages `0` and `2` untouched.
        #   3. `ccu_all_gather_into_tensor` executing directly on `ctx.ccu_stream` with own-shard input and
        #      `include_self=False`, plus multi-output `chunk(2)[0]` autograd view collective rejection.
        #   4. Shifted `torch.from_dlpack` storage alias overlap snapshotting in `ccu_all_to_all_v_gm`.
        with pytest.raises(ValueError):
            ccu.CcuPipelinedMailbox(
                ctx,
                [src_x] if rank == 0 else [src_x, src_y],
                dst_xy,
                num_local_slots=1 if rank == 0 else 2,
                num_stages=2,
            )
        dist.barrier()

        with pytest.raises(ValueError):
            ccu.CcuPipelinedMailbox(
                ctx,
                [src_x] if rank == 0 else [src_x, src_y],
                dst_xy,
                num_local_slots=2,
                num_stages=2,
            )
        dist.barrier()

        dst_xy_3s = torch.zeros((world_size * 2, row_elems), dtype=torch.bfloat16, device=device)
        mb_xy_3s = ccu.CcuPipelinedMailbox(ctx, [src_x, src_y], dst_xy_3s, num_local_slots=2, num_stages=3)
        mb_xy_3s.ready_tensor[0].fill_(777)
        mb_xy_3s.ready_tensor[2].fill_(888)
        torch.npu.synchronize()
        dist.barrier()
        w_xy_s1 = mb_xy_3s.prelaunch(1, expected_epoch=9)
        _ut_multisrc_pointer_put_kernel[(1, )](mb_xy_3s.stage_ctrl(1), dst_xy_3s, src_x, src_y, 1, 3, 9, RANK=rank,
                                               WORLD_SIZE=world_size, ROW_ELEMS=row_elems)
        assert w_xy_s1 is not None
        w_xy_s1.synchronize()
        assert bool((mb_xy_3s.ready_tensor[0] == 777).all().item()), "stage 1 ready write corrupted adjacent stage 0"
        assert bool((mb_xy_3s.ready_tensor[2] == 888).all().item()), "stage 1 ready write corrupted adjacent stage 2"
        for peer in ctx.ordered_peers:
            assert int(mb_xy_3s.stage_ready(1)[peer, 0, 0].item()) == 9
            assert int(mb_xy_3s.stage_ready(1)[peer, 1, 0].item()) == 9
        dist.barrier()

        ccu_s_out = torch.zeros((world_size * 8, ), dtype=torch.float32, device=device)
        ccu_s_own = ccu_s_out[rank * 8:(rank + 1) * 8]
        ccu_s_own.fill_(float(rank + 11))
        ccu_s_sep = torch.full((8, ), float(rank + 11), dtype=torch.float32, device=device)
        torch.npu.synchronize()
        with torch.npu.stream(ctx.ccu_stream):
            ccu.ccu_all_gather_into_tensor(ccu_s_out, ccu_s_own if rank == 0 else ccu_s_sep)
        torch.npu.synchronize()
        for src_r in range(world_size):
            assert bool((ccu_s_out[src_r * 8:(src_r + 1) * 8] == float(src_r + 11)).all().item())

        ccu_skip_out = torch.full((world_size * 8, ), -1.0, dtype=torch.float32, device=device)
        torch.npu.synchronize()
        with torch.npu.stream(ctx.ccu_stream):
            ccu.ccu_all_gather_into_tensor(ccu_skip_out, ccu_s_sep, include_self=False)
        torch.npu.synchronize()
        assert bool((ccu_skip_out[rank * 8:(rank + 1) * 8] == -1.0).all().item())
        for peer in ctx.ordered_peers:
            assert bool((ccu_skip_out[peer * 8:(peer + 1) * 8] == float(peer + 11)).all().item())
        dist.barrier()

        ag_chk_in = torch.ones((4, ), dtype=torch.float32, device=device)
        with torch.enable_grad():
            ag_chk_out = ((torch.ones((8 * world_size, ), dtype=torch.float32, device=device, requires_grad=True) *
                           2.0).chunk(2)[0] if rank == 0 else torch.empty(
                               (4 * world_size, ), dtype=torch.float32, device=device))
            with pytest.raises(RuntimeError):
                ccu.ccu_all_gather_into_tensor(ag_chk_out, ag_chk_in)
        dist.barrier()

        dl_backing = torch.tensor(
            [rank * 1000 + idx for idx in range(world_size + 1)],
            dtype=torch.int64,
            device=device,
        )
        dl_dst = torch.from_dlpack(dl_backing[1:])
        dl_inp = dl_backing[:world_size]
        dl_desc = torch.zeros((3, world_size), dtype=torch.int64, device=device)
        for dst_r in range(world_size):
            dl_desc[0, dst_r] = dst_r * 8
            dl_desc[1, dst_r] = rank * 8
            dl_desc[2, dst_r] = 8
        ccu.ccu_all_to_all_v_gm(dl_dst, dl_inp, dl_desc)
        torch.npu.synchronize()
        for src_r in range(world_size):
            assert int(dl_dst[src_r].item()) == src_r * 1000 + rank, "shifted DLPack alias AllToAllv corrupted shard"
        dist.barrier()

        # Round-18 silicon verification:
        #   1. In-place `ccu_all_to_all_reduce(x[rank], x)` increments autograd `_version` so a tensor saved
        #      for backward raises `RuntimeError` instead of silently computing corrupted gradients.
        #   2. Two-stage `CcuPipelinedMailbox` setup agrees on signed 64-bit bounds, tokens, and `num_channels`
        #      before acquiring secondary UBC channels (`HcclChannelAcquire`), preventing setup deadlocks.
        #   3. Overlapping `ccu_all_to_all_single(buf, buf, pre_sync=False)` collectively enables the pre-transfer
        #      CCU barrier so fast peers cannot overwrite `buf` before asynchronous `clone()` completes.
        #   4. Unresolved negative view `torch._neg_view` in `ccu_all_to_all_v_gm` fails collectively pre-launch.
        #   5. `ccu_all_reduce` with `requires_grad=True` followed by `requires_grad=False` keeps reusable
        #      context workspaces detached across both divisible and padded lengths.
        with torch.enable_grad():
            ver_param = torch.nn.Parameter(
                torch.arange(1, world_size * 4 + 1, dtype=torch.float32, device=device).view(world_size, 4))
            ver_before = int(ver_param._version)
            ver_loss = ver_param.square().sum()
            ccu.ccu_all_to_all_reduce(ver_param[rank], ver_param)
            torch.npu.synchronize()
            assert int(ver_param._version) > ver_before, "in-place DMA reduction must bump autograd _version"
            with pytest.raises(RuntimeError):
                ver_loss.backward()
        dist.barrier()

        with pytest.raises(ValueError):
            ccu.CcuPipelinedMailbox(
                ctx,
                [src_x, src_y],
                dst_xy,
                num_local_slots=2,
                num_channels=2,
                spin_timeout_iters=(1 << 63) if rank == 0 else 50_000_000,
            )
        dist.barrier()

        with pytest.raises(ValueError):
            ccu.CcuPipelinedMailbox(
                ctx,
                [src_x, src_y],
                dst_xy,
                num_local_slots=2,
                num_channels=1 if rank == 0 else 2,
            )
        dist.barrier()

        ov_ps_base = torch.tensor(
            [rank + 10 * dst_r for dst_r in range(world_size)],
            dtype=torch.float32,
            device=device,
        )
        ov_ps_ref = torch.empty_like(ov_ps_base)
        dist.all_to_all_single(ov_ps_ref, ov_ps_base)
        ov_ps_buf = ov_ps_base.clone()
        ccu.ccu_all_to_all_single(ov_ps_buf, ov_ps_buf, pre_sync=False)
        torch.npu.synchronize()
        assert torch.equal(ov_ps_buf, ov_ps_ref), "overlapping all_to_all_single(pre_sync=False) corrupted shard"
        dist.barrier()

        neg_src_base = torch.ones((world_size, ), dtype=torch.float32, device=device)
        neg_src_arg = torch._neg_view(neg_src_base) if rank == 0 else neg_src_base
        neg_out_arg = torch.empty_like(neg_src_base)
        neg_desc = torch.zeros((3, world_size), dtype=torch.int64, device=device)
        for dst_r in range(world_size):
            neg_desc[0, dst_r] = dst_r * 4
            neg_desc[1, dst_r] = rank * 4
            neg_desc[2, dst_r] = 4
        with pytest.raises(RuntimeError):
            ccu.ccu_all_to_all_v_gm(neg_out_arg, neg_src_arg, neg_desc)
        dist.barrier()

        with torch.enable_grad():
            for ar_len in (4 * world_size, 4 * world_size + 1):
                ar_x_g = torch.full((ar_len, ), float(rank + 1), dtype=torch.float32, device=device, requires_grad=True)
                ar_out_1 = torch.empty((ar_len, ), dtype=torch.float32, device=device)
                ar_out_2 = torch.empty((ar_len, ), dtype=torch.float32, device=device)
                ccu.ccu_all_reduce(ar_out_1, ar_x_g)
                ccu.ccu_all_reduce(ar_out_2, ar_x_g.detach())
                torch.npu.synchronize()
                exp_sum = float(world_size * (world_size + 1) // 2)
                assert torch.allclose(ar_out_1, torch.full_like(ar_out_1, exp_sum))
                assert torch.allclose(ar_out_2, torch.full_like(ar_out_2, exp_sum))
                for ws_buf in ctx._workspaces.values():
                    assert not ws_buf.requires_grad and ws_buf.grad_fn is None
        dist.barrier()

        # Round-19 silicon checks:
        #   1. DLPack storage alias (`torch.from_dlpack(param.detach()[rank])`) increments `param._version` on CCU DMA.
        #   2. Zero-byte `ccu_all_to_all_single(param, param, [0, ...], [0, ...])` preserves `param._version` and backward.
        #   3. Named tensors in functional custom-op wrappers (`ccu.all_gather`, `ccu.matmul_reduce_scatter`) fail
        #      collectively across ranks without contaminating cached GEMM workspaces.
        #   4. `CcuPipelinedMailbox.prelaunch` increments saved `Parameter` `dst_tensor._version`.
        import warnings as _warnings

        with torch.enable_grad():
            dl_param = torch.nn.Parameter(
                torch.arange(1, world_size + 1, dtype=torch.float32, device=device).unsqueeze(1).repeat(1, 4))
            dl_ver0 = int(dl_param._version)
            dl_loss = dl_param.square().sum()
            dl_dst = torch.from_dlpack(dl_param.detach()[rank])
            ccu.ccu_all_to_all_reduce(dl_dst, dl_param)
            torch.npu.synchronize()
            assert int(dl_param._version) > dl_ver0 and int(dl_dst._version) > 0
            with pytest.raises(RuntimeError):
                dl_loss.backward()

            zb_param = torch.nn.Parameter(torch.arange(1, world_size + 1, dtype=torch.float32, device=device))
            zb_ver0 = int(zb_param._version)
            zb_loss = zb_param.square().sum()
            ccu.ccu_all_to_all_single(zb_param, zb_param, [0] * world_size, [0] * world_size)
            torch.npu.synchronize()
            assert int(zb_param._version) == zb_ver0
            zb_loss.backward()
            assert zb_param.grad is not None and torch.allclose(zb_param.grad, 2.0 * zb_param.detach())
        dist.barrier()

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", UserWarning)
            nm_ag_x = torch.ones((4, 8), dtype=torch.float16, device=device)
            nm_ag_arg = nm_ag_x.refine_names("M", "K") if rank == 0 else nm_ag_x
            with pytest.raises(RuntimeError):
                ccu.all_gather(nm_ag_arg)
            dist.barrier()

            nm_mm_x = torch.ones((4 * world_size, 16), dtype=torch.float16, device=device)
            nm_mm_w = torch.ones((16, 32), dtype=torch.float16, device=device) * 0.25
            _ = ccu.matmul_reduce_scatter(nm_mm_x, nm_mm_w)
            nm_mm_arg = nm_mm_x.refine_names("M", "K") if rank == 0 else nm_mm_x
            with pytest.raises(RuntimeError):
                ccu.matmul_reduce_scatter(nm_mm_arg, nm_mm_w)
            dist.barrier()
            nm_mm_plain = ccu.matmul_reduce_scatter(nm_mm_x, nm_mm_w)
            torch.npu.synchronize()
            assert not nm_mm_plain.has_names()
            for ws_b in ctx._workspaces.values():
                assert not ws_b.has_names()
        dist.barrier()

        with torch.enable_grad():
            mb_ver_dst = torch.nn.Parameter(torch.ones((world_size * asym_n, ), dtype=torch.bfloat16, device=device))
            mb_ver_loss = mb_ver_dst.square().sum()
            mb_ver_box = ccu.CcuPipelinedMailbox(ctx, asym_src, mb_ver_dst, num_local_slots=1, num_stages=1)
            w_mb_ver = mb_ver_box.prelaunch(0)
            _ut_chunked_put_producer_kernel[(1, )](mb_ver_box.stage_ctrl(0), mb_ver_dst, asym_src, 1, RANK=rank,
                                                   WORLD_SIZE=world_size, N_ELEMS=asym_n)
            assert w_mb_ver is not None
            w_mb_ver.synchronize()
            assert int(mb_ver_dst._version) > 0
            with pytest.raises(RuntimeError):
                mb_ver_loss.backward()
        dist.barrier()

        if rank == 0:
            print(f"ALL_TRITON_ASCEND_CCU_OPS_TESTS_PASSED (world_size={world_size})", flush=True)
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _check_per_stream_queue_launch_flush() -> None:
    """Verify `CcuContext.launch` and `_stage_gm_peer_args` flush `ccu_stream` under `PER_STREAM_QUEUE=1`."""
    from contextlib import contextmanager
    from importlib import import_module
    from types import SimpleNamespace
    from unittest.mock import patch

    ctx_m = import_module(".context", ccu.__name__)
    flushed_streams: list[int] = []
    active_s = [SimpleNamespace(npu_stream=10)]

    @contextmanager
    def _mock_stream(s_obj):
        prev_s = active_s[0]
        active_s[0] = s_obj
        try:
            yield s_obj
        finally:
            active_s[0] = prev_s

    c_psq = object.__new__(ctx_m.CcuContext)
    c_psq.device_index = 0
    c_psq.thread_handle = 7
    c_psq.ccu_stream = SimpleNamespace(npu_stream=20)
    c_psq._flush_host_task_queue = lambda _dev: flushed_streams.append(int(active_s[0].npu_stream))
    c_psq.ext = SimpleNamespace(launch=lambda *_a: True)
    with patch.object(torch.npu, "stream", side_effect=_mock_stream):
        c_psq.launch(99, [1, 2], flush_host_queue=True)
    assert 10 in flushed_streams and 20 in flushed_streams


def _check_round16_regressions() -> None:
    """Verify Round 16 mailbox wakeup/cancellation/fused-auto/setup and collective preflight/alias invariants."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)
    mask64 = (1 << 64) - 1

    src_txt = Path(__file__).read_text()
    ns_h: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd in ast.walk(ast.parse(src_txt)):
        if getattr(nd, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
        elif getattr(nd, "name", "") in {"_run_ccu_ops", "_run_ccu_pair_ops"}:
            ns_h["mb_mod"] = mb_m
            ns_h["mask64"] = mask64
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
    _MockCtxCls = ns_h["_MockMailboxCtx"]
    _pair_fn = ns_h["_run_ccu_pair_ops"]
    _single_fn = ns_h["_run_ccu_ops"]

    CTRL, SRC, DST, READY, ERR, META, TABLE, STATUS = (
        100_000,
        200_000,
        300_000,
        400_000,
        500_000,
        600_000,
        650_000,
        700_000,
    )

    def _mk_rk(rk: int, *, gm: bool = False, multi: bool = False, slots: int = 1, chunks: int = 1, fused: bool = False,
               mode: int = 0, split: bool = False, publish_ready: bool | None = None, stage_idx: int = 0):
        c = _MockCtxCls(2)
        c.rank, c.ordered_peers = rk, [1 - rk]
        c._max_inline_peers = 0 if gm else 31
        pub_r = (not fused) if publish_ready is None else bool(publish_ready)
        bx = object.__new__(mb_m.CcuPipelinedMailbox)
        bx.ctx, bx.num_local_slots, bx.num_chunks = c, slots, chunks
        bx.ctrl_base_ptr, bx.ctrl_stage_words, bx.ready_base_ptr = CTRL, 136, READY
        bx._use_gm_peers, bx._multi_src = gm, multi
        bx._use_gm_srcs = mb_m._use_gm_src_table(slots, 1, gm, multi)
        bx.src_ptr, bx.src_tok, bx.ctrl_tok = SRC, 1, 2
        bx.slot_src_handles = tuple((SRC + s * 64, 10 + s) for s in range(slots))
        bx._src_meta_ptr = TABLE + 1024
        bx._peer_meta_ptr = TABLE
        bx.peer_dst_handles, bx.peer_ready_handles = [(DST, 3)] * 2, [(READY, 4)] * 2
        mem = {
            ERR + mb_m._ERR_GEN_BYTE_OFF: mask64,
            ERR + mb_m._ERR_INIT_SEED_BYTE_OFF: mask64,
            ERR + mb_m._ERR_EPOCH_MODE_BYTE_OFF: mode,
            META: 800_000,
            META + 8: 7,
            TABLE: DST,
            TABLE + 8: 3,
            TABLE + 16: READY,
            TABLE + 24: 4,
        }
        for s in range(slots):
            mem[TABLE + 1024 + s * 16] = SRC + s * 64
            mem[TABLE + 1024 + s * 16 + 8] = 10 + s
        for idx_s, val_s in enumerate((2, slots, slots, slots * 64)):
            mem[ERR + mb_m._ERR_SPIN_ITERS_BYTE_OFF + idx_s * 8] = val_s
        for st_i in range(4):
            mem[CTRL + st_i * 136 * 8 + 32] = (slots << 32) | 72
            mem[CTRL + st_i * 136 * 8 + 48] = chunks if chunks > 1 else 0
        if chunks == 1:
            eff_sl = 0 if (not gm and not multi and not fused and not split and pub_r) else slots
            hs = bx._register_sidecar_kernel(c, eff_sl, 72, 136, True, True, 1, pub_r, 2 if fused else 1, gm, multi, 0,
                                             track_peer_status=True, force_split=split)
        else:
            hs = bx._register_chunked_kernel(c, chunks, True, True, 1, 0, track_peer_status=True, use_gm_peers=gm,
                                             force_split=split)
        ops_out = []
        for h_i in (hs if isinstance(hs, tuple) else (hs, )):
            ops_out.extend(c.ext.programs[h_i - 777])
            ops_out.append(("registered", ))
        args = list(bx._launch_args(stage_idx)) + [ERR, 5, META, 0, 2048, STATUS]
        return ops_out, args, mem

    def _pub(st_t, ep_v: int, chunks_v: int = 1, sub_v: int = 0) -> None:
        p = st_t[1][0] + sub_v * 136 * 8
        st_t[2].update({
            p: 1,
            p + 8: ep_v,
            p + 16: (-ep_v) & mask64,
            p + 576: ep_v,
            p + 64: 16 * sub_v,
            p + 72: 16 * sub_v,
            p + 80: 16,
            p + 88: ep_v if chunks_v == 1 else 16,
        })
        if chunks_v > 1:
            st_t[2][p + 640] = ep_v

    def _adv(st_t, seq_v: int, start_v: int = 0) -> None:
        st_t[1][0] = CTRL + start_v * 136 * 8
        st_t[1][-3:-1] = [seq_v * 64, 2048 + seq_v * 64]

    # 1. Mixed GM & mixed single/multi-source cancellation agreement (matching slot stride when publish_ready=True,
    #    and heterogeneous slot counts when publish_ready=False)
    for cfg_l, cfg_r in (
        ((False, False, 1, False), (True, False, 1, False)),
        ((False, False, 2, False), (False, True, 2, False)),
        ((False, False, 2, False), (True, True, 2, True)),
    ):
        ra = _mk_rk(0, gm=cfg_l[0], multi=cfg_l[1], slots=cfg_l[2], split=cfg_l[3])
        rb = _mk_rk(1, gm=cfg_r[0], multi=cfg_r[1], slots=cfg_r[2], split=cfg_r[3])
        ra[2][CTRL + 135 * 8] = rb[2][CTRL + 135 * 8] = (-2) & mask64
        _pub(rb, 7)
        if cfg_r[2] == 2:
            rb[2][CTRL + 80 * 8] = 7
        da_c, db_c = _pair_fn(*ra, *rb)
        assert [(d - READY, n) for _, d, n in da_c if READY <= d < ERR] == [(0, cfg_l[2] * 64)]
        assert [(d - READY, n) for _, d, n in db_c if READY <= d < ERR] == [(cfg_l[2] * 64, cfg_l[2] * 64)]
        assert mb_m._u64_to_i64(ra[2][READY]) == -7
        assert mb_m._u64_to_i64(rb[2][READY + cfg_r[2] * 64]) == -7
        assert mb_m._u64_to_i64(ra[2][CTRL + 134 * 8]) == -7
        assert mb_m._u64_to_i64(rb[2][CTRL + 134 * 8]) == -7

    ra_nr = _mk_rk(0, slots=1, publish_ready=False)
    rb_nr = _mk_rk(1, gm=True, multi=True, slots=2, split=True, publish_ready=False)
    ra_nr[2][CTRL + 135 * 8] = rb_nr[2][CTRL + 135 * 8] = (-2) & mask64
    _pub(rb_nr, 7)
    da_nr, db_nr = _pair_fn(*ra_nr, *rb_nr)
    assert not [1 for _, d, _ in (da_nr + db_nr) if READY <= d < ERR]
    assert mb_m._u64_to_i64(ra_nr[2][CTRL + 134 * 8]) == -7 and mb_m._u64_to_i64(rb_nr[2][CTRL + 134 * 8]) == -7

    # 2. Incomplete versioned producer after delayed unversioned wakeup must never false-complete with 0 bytes
    for chk_16 in (1, 2):
        ra, rb = _mk_rk(0, chunks=chk_16), _mk_rk(1, chunks=chk_16)
        _pub(rb, 1, chk_16)
        _pair_fn(*ra, *rb)
        assert ra[2][STATUS] == rb[2][STATUS] == 2
        _adv(ra, 1)
        _adv(rb, 1)
        _pub(ra, 0, chk_16)
        ra[2][CTRL + 576] = 2
        _pub(rb, 2, chk_16)
        da, db = _pair_fn(*ra, *rb)
        assert [ra[2][STATUS], rb[2][STATUS]] == [2, 2]
        assert not any(DST <= dst < DST + 1024 for _, dst, _ in (da + db))

    # 3. Fused multi-substage rotating auto-mode & per_stage recovery (monolithic + split)
    for sp_16 in (False, True):
        for md_16 in (mb_m._EPOCH_MODE_AUTO, mb_m._EPOCH_MODE_PER_STAGE):
            ra, rb = _mk_rk(0, fused=True, mode=md_16, split=sp_16), _mk_rk(1, fused=True, mode=md_16, split=sp_16)
            hist_16 = []
            da = db = []
            for sq_16 in range(5):
                st_0, ep_0 = 2 * (sq_16 % 2), sq_16 // 2 + 1
                for rk_i, st_obj in enumerate((ra, rb)):
                    _adv(st_obj, sq_16, st_0)
                    _pub(st_obj, ep_0)
                    if rk_i != 0 or sq_16 != 2:
                        _pub(st_obj, ep_0, sub_v=1)
                da, db = _pair_fn(*ra, *rb)
                assert ra[2][STATUS + 8] == rb[2][STATUS + 8]
                hist_16.append(ra[2][STATUS + 8])
            assert hist_16 == [0, 0, 2, 0, 0]
            assert sum(n for _, d, n in da if DST <= d < DST + 1024) == 32
            assert sum(n for _, d, n in db if DST <= d < DST + 1024) == 32

    # 4. Mailbox construction under `torch.inference_mode()` + collective propagation of 2nd-source token failure
    for fail_src2 in (False, True):
        g_mb = threading.Barrier(2, timeout=2.0)
        c_mb: list[list] = [[], []]
        l_mb: list[list] = [[], []]
        tls_mb = threading.local()

        def _g_mb_fn(res, val, group=None):
            r = tls_mb.rk
            idx = len(c_mb[r])
            c_mb[r].append(val)
            g_mb.wait()
            res[:] = [s[idx] for s in c_mb]

        def _w_mb(rk: int):
            tls_mb.rk = rk
            c = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = rk, [1 - rk], "cpu", None
            c.launch = lambda *a, **kw: l_mb[rk].append(a[0])
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            srcs = [torch.ones(8), torch.ones(8)]
            dst_t = torch.empty(16)

            def _tok_mb(t):
                if fail_src2 and rk == 0 and t is srcs[1]:
                    raise RuntimeError("second source registration failure")
                return int(t.data_ptr()), 1

            c.tensor_ptr_and_token = _tok_mb
            try:
                with torch.inference_mode(True):
                    bx = mb_m.CcuPipelinedMailbox(c, srcs, dst_t, num_local_slots=2)
                with torch.no_grad():
                    bx.prelaunch(0, record_event=False, expected_epoch=2)
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "all_gather_object", _g_mb_fn), \
             patch.object(torch.npu, "synchronize", lambda: None), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res_mb = list(pool.map(_w_mb, (0, 1)))
        if fail_src2:
            assert res_mb == ["RuntimeError", "RuntimeError"] and list(map(len, c_mb)) == [1, 1] and l_mb == [[], []]
        else:
            assert res_mb == ["ok", "ok"] and list(map(len, c_mb)) == [4, 4] and list(map(len, l_mb)) == [1, 1]

    # 5. Collective preflight: in-place Parameter all_to_all_single, Parameter destinations, scalar inputs,
    #    lazy @cached_property kernel registration failures, GEMM rs_output aliasing, and gm_descriptor aliasing
    tls_co = threading.local()

    def _run_co_case(case_nm: str):
        gate = threading.Barrier(2, timeout=2.0)
        calls: list[list] = [[], []]
        launches: list[list] = [[], []]

        def _gather(res, val, group=None):
            r = tls_co.ctx.rank
            idx = len(calls[r])
            calls[r].append(val)
            gate.wait()
            res[:] = [s[idx] for s in calls]

        def _worker(rk: int):
            c = tls_co.ctx = object.__new__(ctx_m.CcuContext)
            c.rank, c.world_size, c.ordered_peers = rk, 2, [1 - rk]
            c.parent_group, c._cache_generation, c._use_gm_peer_args = None, 0, False
            c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            c.ccu_stream = SimpleNamespace(npu_stream=2)
            c.sync_entry_stream = c.record_completion = lambda *a: None
            c.launch = lambda k, *a, **kw: launches[rk].append(k)

            def _reg(*a):
                if rk == 0 and case_nm.startswith("reg_"):
                    raise RuntimeError("simulated kernel registration failure")
                return 17

            c._build_write_reduce_kernel = c._build_p2p_multi_kernel = c._build_gm_desc_a2av_kernel = _reg
            x = torch.ones(2)
            try:
                if case_nm == "inplace_param_a2a":
                    xp = torch.nn.Parameter(x) if rk == 0 else x
                    with torch.enable_grad():
                        co_m.ccu_all_to_all_single(xp if rk == 0 else torch.empty(2), xp)
                elif case_nm == "param_dst_ag":
                    out = torch.nn.Parameter(torch.empty(4)) if rk == 0 else torch.empty(4)
                    with torch.enable_grad():
                        co_m.ccu_all_gather_into_tensor(out, x)
                elif case_nm == "param_dst_a2a":
                    out = torch.nn.Parameter(torch.empty(2)) if rk == 0 else torch.empty(2)
                    with torch.enable_grad():
                        co_m.ccu_all_to_all_single(out, x)
                elif case_nm == "scalar_rs":
                    ops_m.reduce_scatter(x if rk else torch.ones(()))
                elif case_nm == "scalar_a2a":
                    ops_m.all_to_all(x if rk else torch.ones(()))
                elif case_nm == "reg_reduce":
                    co_m.ccu_reduce_scatter_tensor(torch.empty(1), x)
                elif case_nm == "reg_p2p":
                    co_m.ccu_all_gather_into_tensor(torch.empty(4), x)
                elif case_nm == "reg_gm_a2av":
                    desc_t = torch.zeros((3, 2), dtype=torch.int64)
                    co_m.ccu_all_to_all_v_gm(torch.empty(2), x, desc_t, include_self=False)
                elif case_nm == "mm_rs_alias":
                    xm, wm = torch.ones(4, 384), torch.ones(384, 384)
                    om = xm[:2] if rk == 0 else torch.empty(2, 384)
                    ops_m._matmul_reduce_scatter_impl(xm, wm, rs_output=om, num_chunks=3)
            except Exception as exc:
                return type(exc).__name__
            return "ok"

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", return_value=2), \
             patch.object(dist, "all_gather_object", _gather), \
             patch.object(torch.Tensor, "record_stream", lambda *a: None), \
             patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
             patch.object(ctx_m.CcuContext, "get", lambda *a, **kw: tls_co.ctx), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res = list(pool.map(_worker, (0, 1)))
        return res, list(map(len, calls)), launches

    assert _run_co_case("inplace_param_a2a") == (["ok", "ok"], [2, 2], [[17], [17]])
    for err_case, exp_cls in (
        ("param_dst_ag", "RuntimeError"),
        ("param_dst_a2a", "RuntimeError"),
        ("scalar_rs", "ValueError"),
        ("scalar_a2a", "ValueError"),
        ("reg_reduce", "RuntimeError"),
        ("reg_p2p", "RuntimeError"),
        ("reg_gm_a2av", "RuntimeError"),
        ("mm_rs_alias", "RuntimeError"),
    ):
        r_out, g_cnt, l_out = _run_co_case(err_case)
        assert r_out == [exp_cls, exp_cls] and g_cnt[0] == g_cnt[1] and l_out == [[], []], (err_case, r_out, g_cnt)

    # End-to-end `ccu_all_to_all_v_gm` when `output` aliases `gm_descriptor` preserves remote descriptor
    captured_gm: dict = {}
    gate_gm = threading.Barrier(2, timeout=2.0)
    calls_gm: list[list] = [[], []]

    def _gather_gm(res, val, group=None):
        r = tls_co.ctx.rank
        idx = len(calls_gm[r])
        calls_gm[r].append(val)
        gate_gm.wait()
        res[:] = [s[idx] for s in calls_gm]

    def _worker_gm(rk: int):
        c = tls_co.ctx = _MockCtxCls(2)
        c.rank, c.ordered_peers, c.channels, c._use_gm_peer_args = rk, [1 - rk], [0], False
        c.parent_group, c._cache_generation = None, 0
        ptrs: dict[int, torch.Tensor] = {}

        def _tok(t):
            p = int(t.data_ptr())
            ptrs[p] = t.detach().clone()
            return p, 1

        c.tensor_ptr_and_token = _tok
        c.ccu_stream = SimpleNamespace(npu_stream=2)
        c.sync_entry_stream = c.record_completion = lambda *a: None
        c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
        ctx_m.CcuContext._build_gm_desc_a2av_kernel(c)
        c.launch_gm_a2av = lambda dp, ip, it, prs: captured_gm.__setitem__(rk, (ptrs[dp], ptrs[ip]))
        desc = torch.tensor([[0, 8], [40, 0], [8, 8]], dtype=torch.int64)
        x = torch.tensor([99, 42], dtype=torch.int64)
        out = desc.view(-1) if rk == 0 else torch.zeros(6, dtype=torch.int64)
        co_m.ccu_all_to_all_v_gm(out, x, desc, include_self=True)
        return out.clone(), c.ext.ops

    def _cpu_self_copy_sub(grid):

        def _exec(out_u8, in_u8, desc_flat, out_cap, in_cap, SAME_BUF, RANK, WORLD_SIZE):
            _ = grid
            src_o = int(desc_flat[RANK].item())
            dst_o = int(desc_flat[WORLD_SIZE + RANK].item())
            nb_o = int(desc_flat[2 * WORLD_SIZE + RANK].item())
            if nb_o > 0 and not (SAME_BUF and src_o == dst_o) and src_o + nb_o <= in_cap and dst_o + nb_o <= out_cap:
                out_u8[dst_o:dst_o + nb_o].copy_(in_u8[src_o:src_o + nb_o])

        return _exec

    class _CpuSelfCopyKernel:

        def __getitem__(self, grid):
            return _cpu_self_copy_sub(grid)

    with patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "all_gather_object", _gather_gm), \
         patch.object(torch.Tensor, "record_stream", lambda *a: None), \
         patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
         patch.object(ctx_m.CcuContext, "get", lambda *a, **kw: tls_co.ctx), \
         patch.object(co_m, "_gm_a2av_self_copy_kernel", _CpuSelfCopyKernel()), \
         ThreadPoolExecutor(max_workers=2) as pool:
        (out_gm0, ops_gm0), _ = list(pool.map(_worker_gm, (0, 1)))
    snap_d0, snap_x0 = captured_gm[0]
    assert int(out_gm0[5].item()) == 99 and int(snap_d0.view(3, 2)[2, 1].item()) == 8
    mem_gm0 = {CTRL + idx * 8: int(v) for idx, v in enumerate(snap_d0.flatten())}
    mem_gm0.update({SRC: int(snap_x0[0]), SRC + 8: int(snap_x0[1])})
    _single_fn(ops_gm0, [CTRL, SRC, 1, DST, 3], mem_gm0)
    assert mem_gm0.get(DST) == 42


def _check_round17_regressions() -> None:
    """Verify Round 17 receiver ready-stage isolation, SyncCKE phase masks, setup agreement, CCU-stream gather, DLPack aliases, and multi-output autograd views."""
    import ast
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)
    mask64 = (1 << 64) - 1

    src_txt = Path(__file__).read_text()
    ns_h: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd in ast.walk(ast.parse(src_txt)):
        if getattr(nd, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
        elif getattr(nd, "name", "") in {"_run_ccu_ops", "_run_ccu_pair_ops"}:
            ns_h["mb_mod"] = mb_m
            ns_h["mask64"] = mask64
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
    _MockCtxCls = ns_h["_MockMailboxCtx"]
    _pair_fn = ns_h["_run_ccu_pair_ops"]
    _single_fn = ns_h["_run_ccu_ops"]

    CTRL, SRC, DST, READY, ERR, META, TABLE, STATUS = (
        100_000,
        200_000,
        300_000,
        400_000,
        500_000,
        600_000,
        650_000,
        700_000,
    )

    def _mk_r17(rk: int, *, slots: int = 1, chunks: int = 1, stages_pl: int = 1, gm: bool = False, multi: bool = False,
                split: bool = False, stage_idx: int = 0, publish_ready: bool = True, mode: int = 0):
        c = _MockCtxCls(2)
        c.rank, c.ordered_peers = rk, [1 - rk]
        c._max_inline_peers = 0 if gm else 31
        bx = object.__new__(mb_m.CcuPipelinedMailbox)
        bx.ctx, bx.num_local_slots, bx.num_chunks = c, slots, chunks
        bx.ctrl_base_ptr, bx.ctrl_stage_words, bx.ready_base_ptr = CTRL, 136, READY
        bx._use_gm_peers, bx._multi_src = gm, multi
        bx._use_gm_srcs = mb_m._use_gm_src_table(slots, 1, gm, multi)
        bx.src_ptr, bx.src_tok, bx.ctrl_tok = SRC, 1, 2
        bx.slot_src_handles = tuple((SRC + s * 64, 10 + s) for s in range(slots))
        bx._src_meta_ptr = TABLE + 1024
        bx._peer_meta_ptr = TABLE
        bx.peer_dst_handles, bx.peer_ready_handles = [(DST, 3)] * 2, [(READY, 4)] * 2
        mem = {
            ERR + mb_m._ERR_GEN_BYTE_OFF: mask64,
            ERR + mb_m._ERR_INIT_SEED_BYTE_OFF: mask64,
            ERR + mb_m._ERR_EPOCH_MODE_BYTE_OFF: mode,
            META: 800_000,
            META + 8: 7,
            TABLE: DST,
            TABLE + 8: 3,
            TABLE + 16: READY,
            TABLE + 24: 4,
        }
        for s in range(slots):
            mem[TABLE + 1024 + s * 16] = SRC + s * 64
            mem[TABLE + 1024 + s * 16 + 8] = 10 + s
        for idx_s, val_s in enumerate((2, slots, slots, slots * 64)):
            mem[ERR + mb_m._ERR_SPIN_ITERS_BYTE_OFF + idx_s * 8] = val_s
        for st_i in range(8):
            mem[CTRL + st_i * 136 * 8 + 32] = (slots << 32) | 72
            mem[CTRL + st_i * 136 * 8 + 48] = chunks if chunks > 1 else 0
        if chunks == 1:
            eff_sl = 0 if (not gm and not multi and stages_pl == 1 and not split and publish_ready) else slots
            hs = bx._register_sidecar_kernel(c, eff_sl, 72, 136, True, True, 1, publish_ready, stages_pl, gm, multi, 0,
                                             track_peer_status=True, force_split=split)
        else:
            hs = bx._register_chunked_kernel(c, chunks, True, True, 1, 0, track_peer_status=True, use_gm_peers=gm,
                                             force_split=split)
        ops_out = []
        for h_i in (hs if isinstance(hs, tuple) else (hs, )):
            ops_out.extend(c.ext.programs[h_i - 777])
            ops_out.append(("registered", ))
        args = list(bx._launch_args(stage_idx)) + [ERR, 5, META, 0, 2048, STATUS]
        return ops_out, args, mem

    def _pub17(st_t, ep_v: int, *, slots: int = 1, chunks: int = 1, sub_v: int = 0) -> None:
        p = st_t[1][0] + sub_v * 136 * 8
        st_t[2].update({
            p: 1,
            p + 8: ep_v,
            p + 16: (-ep_v) & mask64,
            p + 64: 16 * sub_v,
            p + 72: 16 * sub_v,
            p + 80: 16,
            p + 88: ep_v if chunks == 1 else 16,
        })
        for s_i in range(slots):
            st_t[2][p + (72 + s_i * 8) * 8] = ep_v
        if chunks > 1:
            st_t[2][p + 640] = ep_v

    # 1. Receiver-side ready-tensor stage bounds & adjacent-stage preservation (launching middle stage 1 of 3)
    poison = 0x5A5A
    for slots_r, gm_r, split_r in ((1, False, False), (2, False, False), (2, True, True)):
        stage_bytes = 2 * slots_r * 64
        for both_ok in (True, False):
            ra = _mk_r17(0, slots=slots_r, stage_idx=1)
            rb = _mk_r17(1, slots=slots_r, gm=gm_r, multi=(slots_r > 1), split=split_r, stage_idx=1)
            if both_ok:
                _pub17(ra, 7, slots=slots_r)
            _pub17(rb, 7, slots=slots_r)
            da_r, db_r = _pair_fn(*ra, *rb)
            assert ra[2][STATUS] == rb[2][STATUS] == (0 if both_ok else 2)
            recv_a = {
                READY + off: (poison if not (stage_bytes <= off < 2 * stage_bytes) else 0)
                for off in range(0, 3 * stage_bytes, 8)
            }
            recv_b = dict(recv_a)
            for src_m, dst_m, nb_m in db_r:
                if READY <= dst_m < ERR:
                    assert READY + stage_bytes <= dst_m and dst_m + nb_m <= READY + 2 * stage_bytes
                    for o_i in range(0, nb_m, 8):
                        recv_a[dst_m + o_i] = rb[2].get(src_m + o_i, 0)
            for src_m, dst_m, nb_m in da_r:
                if READY <= dst_m < ERR:
                    assert READY + stage_bytes <= dst_m and dst_m + nb_m <= READY + 2 * stage_bytes
                    for o_i in range(0, nb_m, 8):
                        recv_b[dst_m + o_i] = ra[2].get(src_m + o_i, 0)
            exp_val = 7 if both_ok else -7
            for adj_s in (0, 2):
                for off in range(adj_s * stage_bytes, (adj_s + 1) * stage_bytes, 8):
                    assert recv_a[READY + off] == poison and recv_b[READY + off] == poison
            for sl_i in range(slots_r):
                assert mb_m._u64_to_i64(recv_a[READY + stage_bytes + (1 * slots_r + sl_i) * 64]) == exp_val
                assert mb_m._u64_to_i64(recv_b[READY + stage_bytes + (0 * slots_r + sl_i) * 64]) == exp_val

    # 2. Exhaustive HCOMM V1 SyncCKE (|= mask / &= ~mask) asynchronous 2-rank interleaving explorer
    class _NotifyTrace(list):

        def __init__(self, ops):
            super().__init__(ops)
            self.events: list[tuple] = []

        def __getitem__(self, idx):
            op = super().__getitem__(idx)
            if op[0] in ("notify_record", "notify_wait"):
                self.events.append(op)
            return op

    def _bfs_stuck(traces: list[list[tuple]]):
        q = deque([((0, 0), {}, "")])
        seen = set()
        goal = (len(traces[0]), len(traces[1]))
        while q:
            pcs, flags, hist = q.popleft()
            key = (pcs, tuple(sorted(flags.items())))
            if key in seen or pcs == goal:
                continue
            seen.add(key)
            moves = 0
            for r_i in range(2):
                if pcs[r_i] == len(traces[r_i]):
                    continue
                op_nm, ch_i, sl_i, m_i = traces[r_i][pcs[r_i]]
                nxt = flags.copy()
                if op_nm == "notify_record":
                    k_f = (1 - r_i, ch_i, sl_i)
                    nxt[k_f] = flags.get(k_f, 0) | m_i
                else:
                    k_f = (r_i, ch_i, sl_i)
                    if (flags.get(k_f, 0) & m_i) != m_i:
                        continue
                    nxt[k_f] &= ~m_i
                pos = [pcs[0], pcs[1]]
                pos[r_i] += 1
                q.append(((pos[0], pos[1]), nxt, hist + str(r_i)))
                moves += 1
            if moves == 0:
                return hist, pcs
        return None

    for chk_n, st_pl, gm_n, sp_n in (
        (1, 1, False, False),
        (2, 1, False, False),
        (2, 1, True, False),
        (2, 1, True, True),
        (4, 1, False, False),
        (1, 2, False, False),
        (1, 2, False, True),
        (1, 4, False, True),
    ):
        tr_pair: list[list[tuple]] = []
        for rk_n in (0, 1):
            st_n = _mk_r17(rk_n, chunks=chk_n, stages_pl=st_pl, gm=gm_n, split=sp_n, publish_ready=(st_pl == 1))
            for sub_i in range(st_pl):
                _pub17(st_n, 1, chunks=chk_n, sub_v=sub_i)
            tr_ops = _NotifyTrace(st_n[0])
            _single_fn(tr_ops, *st_n[1:])
            for sub_i in range(st_pl):
                assert st_n[2][STATUS + sub_i * 8] == 0
            tr_pair.append(tr_ops.events)
        assert _bfs_stuck(tr_pair) is None, (chk_n, st_pl, gm_n, sp_n, tr_pair[0])

    # Skewed per-stage auto-mode progression [(0,1), (0,2), (2,1), (0,3), (2,2)] across monolithic & split
    for sp_sk in (False, True):
        ra_sk = _mk_r17(0, stages_pl=2, split=sp_sk, publish_ready=False, mode=mb_m._EPOCH_MODE_AUTO)
        rb_sk = _mk_r17(1, stages_pl=2, split=sp_sk, publish_ready=False, mode=mb_m._EPOCH_MODE_AUTO)
        for seq_sk, (st_sk, ep_sk) in enumerate(((0, 1), (0, 2), (2, 1), (0, 3), (2, 2))):
            for st_o in (ra_sk, rb_sk):
                st_o[1][0] = CTRL + st_sk * 136 * 8
                st_o[1][-3:-1] = [seq_sk * 64, 2048 + seq_sk * 64]
                _pub17(st_o, ep_sk, sub_v=0)
                _pub17(st_o, ep_sk, sub_v=1)
            da_sk, db_sk = _pair_fn(*ra_sk, *rb_sk)
            assert [ra_sk[2][STATUS], ra_sk[2][STATUS + 8]] == [0, 0]
            assert sum(n for _, d, n in da_sk if DST <= d < DST + 1024) == 32
            assert sum(n for _, d, n in db_sk if DST <= d < DST + 1024) == 32
        assert ra_sk[2][ERR + mb_m._ERR_EPOCH_MODE_BYTE_OFF] == mb_m._EPOCH_MODE_PER_STAGE

    # 3. 2-rank collective mailbox setup validation + CCU-stream gather + multi-output chunk() autograd view
    def _run_r17_pair(case_nm: str):
        gate = threading.Barrier(2, timeout=2.0)
        tls_p = threading.local()
        calls: list[list] = [[], []]
        launches: list[list] = [[], []]

        def _gather(dst, item, group=None):
            r = tls_p.ctx.rank
            i = len(calls[r])
            calls[r].append(item)
            gate.wait()
            dst[:] = [s[i] for s in calls]

        def _worker(r: int):
            c = tls_p.ctx = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = r, [1 - r], "cpu", None
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            c.ccu_stream = SimpleNamespace(npu_stream=1 if case_nm in ("ag_own_shard", "ag_skip_self") else 2)
            c.sync_entry_stream = c.record_completion = lambda *a: None
            c.launch_p2p_multi = lambda *a, **kw: launches[r].append("ag")
            if case_nm == "setup_reg_fail" and r == 0:

                def _fail_reg(*_a, **_kw):
                    raise RuntimeError("simulated program registration failure")

                c.register_program = _fail_reg
            x = torch.ones(2)
            try:
                if case_nm == "setup_src_len":
                    srcs = [x] if r == 0 else [x, x.clone()]
                    mb_m.CcuPipelinedMailbox(c, srcs, torch.empty(4), num_local_slots=2)
                elif case_nm == "setup_empty_src":
                    srcs = [] if r == 0 else [x]
                    mb_m.CcuPipelinedMailbox(c, srcs, torch.empty(4), num_local_slots=1)
                elif case_nm == "setup_mixed_slots_pub":
                    mb_m.CcuPipelinedMailbox(c, [x] * (r + 1), torch.empty(4), num_local_slots=r + 1)
                elif case_nm == "setup_mixed_slots_nopub":
                    mb_m.CcuPipelinedMailbox(c, [x] * (r + 1), torch.empty(4), num_local_slots=r + 1,
                                             publish_ready=False)
                elif case_nm == "setup_mixed_chunks":
                    mb_m.CcuPipelinedMailbox(c, x, torch.empty(4), num_local_slots=1, num_chunks=r + 1)
                elif case_nm == "setup_reg_fail":
                    mb_m.CcuPipelinedMailbox(c, x, torch.empty(4), num_local_slots=1)
                elif case_nm in ("ag_own_shard", "ag_skip_self", "ag_chunk_view"):
                    out = torch.empty(4)
                    inp = out[:2] if (r == 0 and case_nm == "ag_own_shard") else x
                    if r == 0 and case_nm == "ag_chunk_view":
                        out = (torch.ones(8, requires_grad=True) * 2).chunk(2)[0]
                    with torch.enable_grad():
                        co_m.ccu_all_gather_into_tensor(out, inp, include_self=(case_nm != "ag_skip_self"))
            except Exception as exc:
                return type(exc).__name__
            return "ok"

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "all_gather_object", _gather), \
             patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
             patch.object(torch.npu, "synchronize", lambda: None), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             patch.object(ctx_m.CcuContext, "get", lambda *a, **kw: tls_p.ctx), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res = list(pool.map(_worker, (0, 1)))
        return res, list(map(len, calls)), list(map(len, launches))

    for err_c, exp_e, exp_g in (
        ("setup_src_len", "ValueError", [1, 1]),
        ("setup_empty_src", "ValueError", [1, 1]),
        ("setup_mixed_slots_pub", "ValueError", [1, 1]),
        ("setup_mixed_chunks", "ValueError", [1, 1]),
        ("setup_reg_fail", "RuntimeError", [3, 3]),
        ("ag_chunk_view", "RuntimeError", [1, 1]),
    ):
        assert _run_r17_pair(err_c) == ([exp_e, exp_e], exp_g, [0, 0]), err_c
    assert _run_r17_pair("setup_mixed_slots_nopub") == (["ok", "ok"], [4, 4], [0, 0])
    assert _run_r17_pair("ag_own_shard") == (["ok", "ok"], [1, 1], [1, 1])
    assert _run_r17_pair("ag_skip_self") == (["ok", "ok"], [1, 1], [1, 1])

    # 4. Shifted `torch.from_dlpack` storage aliases take snapshot path in `ccu_all_to_all_v_gm` and are rejected in GEMM overlap checks
    class _DlSelfCopy:

        def __getitem__(self, _grid):

            def _run(out_u8, src_u8, desc_flat, *_a, **_kw):
                off_s, dst_s, nb_s = int(desc_flat[0]), int(desc_flat[2]), int(desc_flat[4])
                out_u8[dst_s:dst_s + nb_s].copy_(src_u8[off_s:off_s + nb_s])

            return _run

    for use_dlp in (False, True):
        c_dl = _MockCtxCls(2)
        c_dl.ccu_stream = SimpleNamespace(npu_stream=2)
        c_dl.sync_entry_stream = c_dl.record_completion = lambda *a: None
        seen_t: dict[int, torch.Tensor] = {}
        sent_v: list[int] = []

        def _tok_dl(t):
            seen_t[int(t.data_ptr())] = t
            return int(t.data_ptr()), 1

        c_dl.tensor_ptr_and_token = _tok_dl
        c_dl.exchange_tensor_handles = lambda out, **kw: [_tok_dl(out), (DST, 3)]
        c_dl.launch_gm_a2av = lambda _d, s_p, *_a: sent_v.append(int(seen_t[s_p][1].item()))
        back = torch.tensor([0, 42, 0], dtype=torch.int64)
        dst_dl = torch.from_dlpack(back[1:]) if use_dlp else back[1:]
        desc_dl = torch.tensor([[0, 8], [0, 0], [8, 8]], dtype=torch.int64)
        with patch.object(ctx_m.CcuContext, "get", return_value=c_dl), \
             patch.object(torch.Tensor, "record_stream", lambda *a: None), \
             patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
             patch.object(co_m, "_gm_a2av_self_copy_kernel", _DlSelfCopy()):
            co_m.ccu_all_to_all_v_gm(dst_dl, back[:2], desc_dl)
        assert sent_v == [42], (use_dlp, sent_v)

    x_mm_dl = torch.ones(4, 64)
    assert co_m._tensors_byte_overlap(x_mm_dl[:2], torch.from_dlpack(x_mm_dl[1:3]))
    assert not co_m._tensors_byte_overlap(x_mm_dl[:1], torch.from_dlpack(x_mm_dl[1:3]))


def _check_round18_regressions() -> None:
    """Verify Round 18 autograd version bumps, 2-stage mailbox setup before HcclChannelAcquire, overlapping pre_sync=False snapshots, u8/neg/conj/named preflight, and detached reusable workspaces."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    import ctypes
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import warnings

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    src_txt = Path(__file__).read_text()
    ns_h: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd in ast.walk(ast.parse(src_txt)):
        if getattr(nd, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
    _MockCtxCls = ns_h["_MockMailboxCtx"]

    # 1. In-place DMA writes bypassing ATen copy_ must increment destination `_version` (catching saved-for-backward mutations)
    s_mock = SimpleNamespace(npu_stream=123)
    c_ver = object.__new__(ctx_m.CcuContext)
    c_ver.__dict__.update(
        world_size=2,
        rank=0,
        parent_group=None,
        ordered_peers=[1],
        device="cpu",
        device_index=0,
        ccu_stream=s_mock,
        _workspaces={},
        _k_reduce_fp32=1,
        _k_p2p_multi=3,
        _k_gm_a2av=4,
        tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 1),
        launch_p2p_multi=lambda *_a, **_kw: None,
        launch_gm_a2av=lambda *_a, **_kw: None,
    )
    with patch.object(torch.npu, "current_stream", return_value=s_mock), \
         patch.object(torch.npu, "Event", lambda: SimpleNamespace(record=lambda *_a: None, wait=lambda *_a: None)), \
         patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
         patch.object(ctx_m.CcuContext, "get", return_value=c_ver), \
         patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "all_gather_object", lambda buf, data, group=None: buf.__setitem__(slice(None), [data, data])):
        x_p = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
        saved_loss = x_p.square().sum()
        c_ver.launch_write_reduce = lambda *_a, **_kw: setattr(
            ctypes.c_float.from_address(int(x_p.data_ptr())),
            "value",
            7.0,
        )
        v_pre = int(x_p._version)
        with torch.enable_grad():
            co_m.ccu_all_to_all_reduce(x_p[0], x_p)
        assert int(x_p._version) == v_pre + 1
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            saved_loss.backward()

        for fn_dma in (
                lambda p: co_m.ccu_reduce_scatter_tensor(p[:1], p),
                lambda p: co_m.ccu_all_gather_into_tensor(p, p[:1]),
                lambda p: co_m.ccu_all_to_all_single(p, p),
        ):
            p_t = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
            loss_t = p_t.square().sum()
            v0_t = int(p_t._version)
            with torch.enable_grad():
                fn_dma(p_t)
            assert int(p_t._version) == v0_t + 1
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss_t.backward()

        # Reusable `ccu_all_reduce` workspaces stay detached across `requires_grad=True` -> `False` (divisible & padded)
        with torch.enable_grad():
            for n_ar in (4, 5):
                for req_g in (True, False):
                    co_m.ccu_all_reduce(torch.empty(n_ar), torch.ones(n_ar, requires_grad=req_g))
                    for ws_t in c_ver._workspaces.values():
                        assert not ws_t.requires_grad and ws_t.grad_fn is None

    # 2. Two-stage mailbox setup: agree on signed 64-bit bounds, tokens, and `eff_req_channels` BEFORE `HcclChannelAcquire`
    def _run_mb_r18(case_mb: str):
        g_coll = threading.Barrier(2, timeout=2.0)
        g_chan = threading.Barrier(2, timeout=1.5)
        tls_m = threading.local()
        calls: list[list] = [[], []]
        chan_acq: list[int] = [0, 0]
        launches: list[int] = [0, 0]

        def _gather(dst, item, group=None):
            r = tls_m.rk
            idx = len(calls[r])
            calls[r].append(item)
            g_coll.wait()
            dst[:] = [s[idx] for s in calls]

        def _worker(r: int):
            tls_m.rk = r
            c = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = r, [1 - r], "cpu", None
            c.hccl_comm, c._notify_slots = 99, [1, 2, 3]
            c._channel_lanes = [(10, )]
            c.get_channel_lanes = ctx_m.CcuContext.get_channel_lanes.__get__(c)
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.launch = lambda *_a, **_kw: launches.__setitem__(r, launches[r] + 1)

            def _acq_ubc(_comm, _rk, _peers, _slots, lane_idx):
                assert lane_idx == 1
                chan_acq[r] += 1
                g_chan.wait()
                return [20]

            c.ext.acquire_ubc_channels = _acq_ubc
            srcs = [torch.ones(4), torch.ones(4)]
            dst_t = torch.empty(8)

            def _tok(t):
                if case_mb == "tok_fail_vs_2ch" and r == 0 and t is srcs[0]:
                    raise RuntimeError("rank 0 source token failure")
                return int(t.data_ptr()), 1

            c.tensor_ptr_and_token = _tok
            if case_mb == "reg_fail_after_2ch" and r == 0:

                def _fail_reg(*_a, **_kw):
                    raise RuntimeError("rank 0 program registration failure")

                c.register_program = _fail_reg

            kw_mb: dict = {"num_local_slots": 2, "num_channels": 2}
            if case_mb == "tmo_overflow" and r == 0:
                kw_mb["spin_timeout_iters"] = 1 << 63
            elif case_mb == "epoch_overflow" and r == 0:
                kw_mb["initial_epoch"] = 1 << 63
            elif case_mb == "chan_mismatch" and r == 0:
                kw_mb["num_channels"] = 1
            try:
                bx = mb_m.CcuPipelinedMailbox(c, srcs, dst_t, **kw_mb)
                bx.prelaunch(0, record_event=False)
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "all_gather_object", _gather), \
             patch.object(torch.npu, "synchronize", lambda: None), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             ThreadPoolExecutor(max_workers=2) as pool:
            out_r = list(pool.map(_worker, (0, 1)))
        return out_r, list(map(len, calls)), chan_acq, launches

    assert _run_mb_r18("tok_fail_vs_2ch") == (["RuntimeError", "RuntimeError"], [1, 1], [0, 0], [0, 0])
    assert _run_mb_r18("tmo_overflow") == (["ValueError", "ValueError"], [1, 1], [0, 0], [0, 0])
    assert _run_mb_r18("epoch_overflow") == (["ValueError", "ValueError"], [1, 1], [0, 0], [0, 0])
    assert _run_mb_r18("chan_mismatch") == (["ValueError", "ValueError"], [1, 1], [0, 0], [0, 0])
    assert _run_mb_r18("reg_fail_after_2ch") == (["RuntimeError", "RuntimeError"], [3, 3], [1, 1], [0, 0])
    assert _run_mb_r18("ok_2ch") == (["ok", "ok"], [4, 4], [1, 1], [1, 1])

    # 3. Overlapping `ccu_all_to_all_single(..., pre_sync=False)` collectively enables `eff_pre_sync=True`
    for pre_s in (True, False):
        g_a2a = threading.Barrier(2, timeout=2.0)
        g_bar = threading.Barrier(2, timeout=2.0)
        tls_a = threading.local()
        calls_a: list[list] = [[], []]
        ptr_map: dict[int, tuple[torch.Tensor, int]] = {}
        map_lk = threading.Lock()
        pending_clones: list = [None, None]
        seen_presync: list[bool] = [False, False]
        orig_clone = torch.Tensor.clone

        def _g_a2a(dst, item, group=None):
            r = tls_a.rk
            idx = len(calls_a[r])
            calls_a[r].append(item)
            g_a2a.wait()
            dst[:] = [s[idx] for s in calls_a]

        def _tls_clone(self_t, *a, **kw):
            hook = getattr(tls_a, "clone_hook", None)
            if hook is not None:
                return hook(self_t, *a, **kw)
            return orig_clone(self_t, *a, **kw)

        def _w_a2a(r: int):
            tls_a.rk = r
            c = object.__new__(ctx_m.CcuContext)
            c.rank, c.world_size, c.ordered_peers, c.parent_group = r, 2, [1 - r], None
            c.ccu_stream = SimpleNamespace(npu_stream=2)
            c._k_p2p_multi = 1
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.record_completion = lambda *_a: None

            def _tok_a(t):
                p = int(t.data_ptr())
                with map_lk:
                    ptr_map[p] = (t, int(t.element_size()))
                return p, 1

            c.tensor_ptr_and_token = _tok_a

            def _sync_entry(_cs):
                fn_cl = pending_clones[r]
                if fn_cl is not None:
                    fn_cl()
                    pending_clones[r] = None

            c.sync_entry_stream = _sync_entry

            def _launch_p2p(ps_flag, _itok, quads, **_kw):
                seen_presync[r] = bool(ps_flag)
                if ps_flag:
                    g_bar.wait()
                for q_i in range(0, len(quads), 4):
                    sp, dp, _dt, nb = quads[q_i:q_i + 4]
                    with map_lk:
                        st = next(t for p, (t, _) in ptr_map.items() if p <= sp < p + t.numel() * t.element_size())
                        dt = next(t for p, (t, _) in ptr_map.items() if p <= dp < p + t.numel() * t.element_size())
                    eb = st.element_size()
                    s_el = (sp - int(st.data_ptr())) // eb
                    d_el = (dp - int(dt.data_ptr())) // eb
                    cnt = nb // eb
                    dt.view(-1)[d_el:d_el + cnt].copy_(st.view(-1)[s_el:s_el + cnt])

            c.launch_p2p_multi = _launch_p2p
            buf = torch.tensor([10 + r, 20 + r], dtype=torch.int64)

            def _deferred_clone(self_t, *a, **kw):
                if self_t.data_ptr() == buf.data_ptr() and r == 0:
                    snap = torch.empty_like(self_t)
                    pending_clones[0] = lambda: snap.copy_(self_t)
                    return snap
                return orig_clone(self_t, *a, **kw)

            tls_a.ctx = c
            tls_a.clone_hook = _deferred_clone
            try:
                co_m.ccu_all_to_all_single(buf if r == 0 else orig_clone(buf), buf, pre_sync=pre_s)
            finally:
                tls_a.clone_hook = None
            g_a2a.wait()
            return buf.tolist()

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "all_gather_object", _g_a2a), \
             patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls_a.ctx), \
             patch.object(torch.Tensor, "clone", _tls_clone), \
             patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
             patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
             ThreadPoolExecutor(max_workers=2) as pool:
            r0_out, _ = list(pool.map(_w_a2a, (0, 1)))
        assert seen_presync == [True, True] and r0_out == [10, 11], (pre_s, seen_presync, r0_out)

    # 4. Unresolved negative / conjugate / named views and `allgather_matmul` shape mismatch fail pre-launch
    def _run_view_r18(kind: str):
        gate = threading.Barrier(2, timeout=2.0)
        tls_v = threading.local()
        calls_v: list[list] = [[], []]
        launches_v: list[int] = [0, 0]

        def _gather(dst, item, group=None):
            r = tls_v.rk
            idx = len(calls_v[r])
            calls_v[r].append(item)
            gate.wait()
            dst[:] = [s[idx] for s in calls_v]

        def _worker(r: int):
            tls_v.rk = r
            c = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = r, [1 - r], "cpu", None
            c.ccu_stream = SimpleNamespace(npu_stream=2)
            c.sync_entry_stream = c.record_completion = lambda *_a: None
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            c.launch_gm_a2av = lambda *_a, **_kw: launches_v.__setitem__(r, launches_v[r] + 1)
            c.launch_p2p_multi = lambda *_a, **_kw: launches_v.__setitem__(r, launches_v[r] + 1)
            tls_v.ctx = c
            try:
                if kind == "ag_mm_shape":
                    m_i, k_i = (2, 2) if r == 0 else (1, 4)
                    x_m = torch.ones((m_i, k_i), dtype=torch.float32)
                    w_m = torch.ones((k_i, 1), dtype=torch.float32)
                    ag_b = torch.empty((2 * m_i, k_i), dtype=torch.float32)
                    ops_m.allgather_matmul(x_m, w_m, ag_buffer=ag_b)
                else:
                    if kind == "conj":
                        src_v = torch.ones(2, dtype=torch.complex64)
                        if r == 0:
                            src_v = src_v.conj()
                    elif kind == "named":
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            src_v = torch.ones(2, names=("X", )) if r == 0 else torch.ones(2)
                    else:
                        src_v = torch._neg_view(torch.ones(2)) if r == 0 else torch.ones(2)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        out_v = torch.empty(2, dtype=src_v.dtype)
                    desc_v = torch.tensor([[0, 4], [r * 4, r * 4], [4, 4]], dtype=torch.int64)
                    co_m.ccu_all_to_all_v_gm(out_v, src_v, desc_v)
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "all_gather_object", _gather), \
             patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls_v.ctx), \
             patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
             patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res_v = list(pool.map(_worker, (0, 1)))
        return res_v, list(map(len, calls_v)), launches_v

    for k_v in ("neg", "conj", "named"):
        assert _run_view_r18(k_v) == (["RuntimeError", "RuntimeError"], [1, 1], [0, 0]), k_v
    assert _run_view_r18("ag_mm_shape") == (["ValueError", "ValueError"], [1, 1], [0, 0])


def _check_round19_regressions() -> None:
    """Verify Round 19 DLPack/mailbox autograd versions, zero-byte no-ops, named ops, post-metadata agreement, and mock isolation."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import warnings

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    src_txt = Path(__file__).read_text()
    ns_h: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd in ast.walk(ast.parse(src_txt)):
        if getattr(nd, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
    _MockCtxCls = ns_h["_MockMailboxCtx"]

    # 1. DLPack storage aliases bump source `_version` on raw DMA & ATen self-copy; zero-byte transfers preserve `_version`
    c_ag = object.__new__(ctx_m.CcuContext)
    c_ag.__dict__.update(
        world_size=2,
        rank=0,
        ordered_peers=[1],
        device="cpu",
        device_index=0,
        ccu_stream=SimpleNamespace(npu_stream=1),
        parent_group=None,
        _workspaces={},
        _k_p2p_multi=1,
        _k_reduce_fp32=1,
        tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
        mark_workspace_used=lambda *_a, **_kw: None,
        launch_p2p_multi=lambda *_a, **_kw: None,
        launch_write_reduce=lambda *_a, **_kw: None,
        record_completion=lambda *_a, **_kw: None,
    )

    def _mirror_ag(out, payload, group=None):
        out[:] = [payload, payload]

    with patch.object(ctx_m.CcuContext, "get", return_value=c_ag), \
         patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "get_world_size", return_value=2), \
         patch.object(dist, "all_gather_object", _mirror_ag), \
         patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
         patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: True)), \
         patch.object(torch.npu, "current_stream", lambda: c_ag.ccu_stream):
        for use_dlpack in (False, True):
            x_p = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
            loss_p = x_p.square().sum()
            dst_p = torch.from_dlpack(x_p.detach()[:1]) if use_dlpack else x_p[:1]
            peer_w = torch.from_dlpack(dst_p.detach())
            c_ag.launch_write_reduce = lambda *_a, **_kw: peer_w.add_(5.0)
            with torch.no_grad():
                co_m.ccu_all_to_all_reduce(dst_p, x_p)
            assert (int(x_p._version), int(dst_p._version)) == (1, 1)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss_p.backward()
        c_ag.launch_write_reduce = lambda *_a, **_kw: None

        for op_kind in ("rs", "ag", "a2a", "ar"):
            x_d = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
            loss_d = x_d.square().sum()
            if op_kind == "rs":
                dst_d = torch.from_dlpack(x_d.detach()[:1])
                co_m.ccu_reduce_scatter_tensor(dst_d, x_d)
            elif op_kind == "ag":
                dst_d = torch.from_dlpack(x_d.detach())
                co_m.ccu_all_gather_into_tensor(dst_d, x_d.detach()[:1])
            elif op_kind == "a2a":
                dst_d = torch.from_dlpack(x_d.detach())
                co_m.ccu_all_to_all_single(dst_d, x_d)
            else:
                dst_d = torch.from_dlpack(x_d.detach())
                co_m.ccu_all_reduce(dst_d, x_d)
            assert int(x_d._version) >= 1 and int(dst_d._version) >= 1, op_kind
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss_d.backward()

        x_zb = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
        saved_zb = x_zb.square().sum()
        co_m.ccu_all_to_all_single(x_zb, x_zb, [0, 0], [0, 0])
        assert int(x_zb._version) == 0
        saved_zb.backward()
        assert x_zb.grad is not None and x_zb.grad.tolist() == [4.0, 6.0]

        with torch.inference_mode():
            inf_t = torch.tensor([2.0, 3.0])
            co_m.ccu_all_to_all_reduce(inf_t[:1], inf_t)
            co_m.ccu_reduce_scatter_tensor(inf_t[:1], inf_t)
            co_m.ccu_all_gather_into_tensor(inf_t, inf_t[:1])
            co_m.ccu_all_to_all_single(inf_t, inf_t)

    # 2. Named tensors enter collective validation across all 6 functional custom-op wrappers & preserve GEMM workspaces
    tls_nm = threading.local()

    def _run_named_pair(case_nm: str):
        gate = threading.Barrier(2, timeout=2.0)
        calls_n: list[list] = [[], []]
        ws_names: list[list] = [[], []]

        def _gather_n(dst, payload, group=None):
            r = tls_nm.rk
            idx = len(calls_n[r])
            calls_n[r].append(payload)
            gate.wait()
            dst[:] = [s[idx] for s in calls_n]

        def _worker_n(r: int):
            tls_nm.rk = r
            c = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = r, [1 - r], "cpu", None
            c.ccu_stream = SimpleNamespace(npu_stream=1)
            c.sync_entry_stream = c.record_completion = lambda *_a: None
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.validate_collective_args = ctx_m.CcuContext.validate_collective_args.__get__(c)
            c._workspaces = {}
            c.get_workspace = ctx_m.CcuContext.get_workspace.__get__(c)
            c.mark_workspace_used = lambda *_a: None
            c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            c.write_reduce_kernel_for_dtype = lambda _dt: (1, 0)
            c.launch_p2p_multi = c.launch_write_reduce = lambda *_a, **_kw: None
            tls_nm.ctx = c
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                x = torch.ones(4, 2)
                w = torch.ones(2, 4)
                xn = x.refine_names("M", "K")
                wn_dup = w.refine_names("K", "M")
                wn = w.refine_names("K", "N")
                try:
                    if case_nm == "all_gather":
                        ops_m.all_gather(xn if r == 0 else x)
                    elif case_nm == "reduce_scatter":
                        ops_m.reduce_scatter(xn if r == 0 else x)
                    elif case_nm == "all_reduce":
                        ops_m.all_reduce(xn if r == 0 else x)
                    elif case_nm == "all_to_all":
                        ops_m.all_to_all(xn if r == 0 else x)
                    elif case_nm == "ag_mm_x":
                        ops_m.allgather_matmul(xn if r == 0 else x, w)
                    elif case_nm == "ag_mm_w":
                        ops_m.allgather_matmul(x, wn if r == 0 else w)
                    elif case_nm == "mm_rs_x":
                        ops_m.matmul_reduce_scatter(xn if r == 0 else x, w)
                    elif case_nm == "mm_rs_dup_grp":
                        grp = object()
                        ops_m.matmul_reduce_scatter(xn if r == 0 else x, wn_dup if r == 0 else w, group=grp)
                    elif case_nm == "mm_rs_ws_clean":
                        grp = object()
                        try:
                            ops_m.matmul_reduce_scatter(xn if r == 0 else x, w, group=grp)
                        except RuntimeError:
                            pass
                        out_plain = ops_m.matmul_reduce_scatter(x, w, group=grp)
                        assert not out_plain.has_names()
                        ws_names[r] = [buf.names for buf in c._workspaces.values()]
                        return "ok"
                    return "ok"
                except Exception as exc:
                    return type(exc).__name__

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", return_value=2), \
             patch.object(dist, "all_gather_object", _gather_n), \
             patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls_nm.ctx), \
             patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
             patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: True)), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
             ThreadPoolExecutor(max_workers=2) as pool:
            out_n = list(pool.map(_worker_n, (0, 1)))
        return out_n, list(map(len, calls_n)), ws_names

    for nm_op in ("all_gather", "reduce_scatter", "all_reduce", "all_to_all", "ag_mm_x", "ag_mm_w", "mm_rs_x",
                  "mm_rs_dup_grp"):
        assert _run_named_pair(nm_op)[:2] == (["RuntimeError", "RuntimeError"], [1, 1]), nm_op
    assert _run_named_pair("mm_rs_ws_clean") == (["ok", "ok"], [3, 3], [[(None, None)], [(None, None)]])

    # 3. Mailbox late metadata allocation failure agreement (`gathers=[4, 4], launches=[0, 0]`) & `prelaunch` autograd version bump
    for mb_mode in ("meta_fail", "peer_write", "dlpack_src_write"):
        tls_m = threading.local()
        ev_m: list[list] = [[], []]
        ln_m = [0, 0]
        bar_m = threading.Barrier(2, timeout=2.0)
        orig_tensor = torch.tensor

        def _ex_m(dst, payload, group=None):
            i = tls_m.rk
            idx = len(ev_m[i])
            ev_m[i].append(payload)
            bar_m.wait()
            dst[:] = [rec[idx] for rec in ev_m]

        def _alloc_m(*a, **kw):
            if mb_mode == "meta_fail" and getattr(tls_m, "rk", -1) == 0 and len(ev_m[0]) == 3:
                raise RuntimeError("injected late metadata allocation failure")
            return orig_tensor(*a, **kw)

        def _wk_m(rk: int):
            tls_m.rk = rk
            c = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = rk, [1 - rk], "cpu", None
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.validate_collective_args = ctx_m.CcuContext.validate_collective_args.__get__(c)
            c._workspaces = {}
            c.get_workspace = ctx_m.CcuContext.get_workspace.__get__(c)
            c.mark_workspace_used = lambda *_a: None
            c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            c.launch = lambda *_a, **_kw: ln_m.__setitem__(rk, ln_m[rk] + 1)
            param_m = torch.nn.Parameter(orig_tensor([2.0, 3.0]))
            saved_m = param_m.square().sum()
            dst_arg = torch.from_dlpack(param_m.detach()) if mb_mode == "dlpack_src_write" else param_m
            src_arg = param_m if mb_mode == "dlpack_src_write" else torch.ones(2)
            peer_alias = torch.from_dlpack(param_m.detach())
            try:
                bx = mb_m.CcuPipelinedMailbox(c, src_arg, dst_arg, num_local_slots=1)
                bx.prelaunch(0, record_event=False)
                if mb_mode in ("peer_write", "dlpack_src_write"):
                    peer_alias[0] = 7.0
                    saved_m.backward()
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "all_gather_object", _ex_m), \
             patch.object(torch, "tensor", _alloc_m), \
             patch.object(torch.npu, "synchronize", lambda: None), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res_m = list(pool.map(_wk_m, (0, 1)))
        if mb_mode == "meta_fail":
            assert res_m == ["RuntimeError", "RuntimeError"] and list(map(len, ev_m)) == [4, 4] and ln_m == [0, 0]
        else:
            assert res_m == ["RuntimeError", "RuntimeError"] and list(map(len, ev_m)) == [4, 4] and ln_m == [1, 1]

    # 4. Verify `_check_round18_regressions` never leaks global `CcuContext.get` or `torch.Tensor.clone` patches
    orig_get_r19, orig_clone_r19 = vars(ctx_m.CcuContext)["get"], torch.Tensor.clone
    _check_round18_regressions()
    assert vars(ctx_m.CcuContext)["get"] is orig_get_r19 and torch.Tensor.clone is orig_clone_r19


def _check_round20_regressions() -> None:
    """Verify Round 20 GEMM alias guards, chunked MM+RS & DLPack write-range versions, FX tracing, sparse/OOM agreement, channel rollback, and epoch bounds."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import warnings

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    src_txt = Path(__file__).read_text()
    ns_h: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd in ast.walk(ast.parse(src_txt)):
        if getattr(nd, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
    _MockCtxCls = ns_h["_MockMailboxCtx"]

    c20 = object.__new__(ctx_m.CcuContext)
    c20.__dict__.update(
        world_size=2,
        rank=0,
        ordered_peers=[1],
        device="cpu",
        device_index=0,
        ccu_stream=SimpleNamespace(npu_stream=1),
        parent_group=None,
        _workspaces={},
        _k_p2p_multi=1,
        _k_reduce_fp32=1,
        get_workspace=ctx_m.CcuContext.get_workspace.__get__(c20),
        exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c20),
        validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c20),
        tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
        write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
        mark_workspace_used=lambda *_a, **_kw: None,
        sync_entry_stream=lambda *_a, **_kw: None,
        launch_p2p_multi=lambda *_a, **_kw: None,
        launch_write_reduce=lambda *_a, **_kw: None,
        record_completion=lambda _s, async_op: SimpleNamespace(wait=lambda *_a: None) if async_op else None,
    )

    def _mirror20(out, payload, group=None):
        out[:] = [payload, payload]

    with patch.object(ctx_m.CcuContext, "get", return_value=c20), \
         patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "get_world_size", return_value=2), \
         patch.object(dist, "all_gather_object", _mirror20), \
         patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
         patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: True)), \
         patch.object(torch.npu, "current_stream", lambda: c20.ccu_stream):
        # 1. Noncontiguous GEMM input aliases (`x.t()`) must be rejected before overwriting `x`
        x_tr_mm = torch.nn.Parameter(torch.arange(1.0, 9.0).view(2, 4).t())
        x_tr_orig = x_tr_mm.detach().clone()
        buf_tr_mm = torch.from_dlpack(x_tr_mm.detach().t())
        with torch.no_grad(), pytest.raises(RuntimeError, match="must not overlap"):
            ops_m.matmul_reduce_scatter(x_tr_mm, torch.eye(2), gemm_buffer=buf_tr_mm.view(4, 2), num_chunks=1)
        assert torch.equal(x_tr_mm, x_tr_orig)

        x_tr_ag = torch.nn.Parameter(torch.arange(1.0, 9.0).view(2, 4).t())
        buf_tr_ag = torch.from_dlpack(x_tr_ag.detach().t())
        with torch.no_grad(), pytest.raises(RuntimeError, match="must not overlap"):
            ops_m.allgather_matmul(x_tr_ag, torch.ones(2, 1), ag_buffer=torch.zeros(8, 2), out=buf_tr_ag.view(8, 1))
        ag_base = torch.nn.Parameter(torch.arange(1.0, 17.0).view(8, 2))
        x_tr_ag2 = ag_base[:4].view(2, 4).t()
        ag_base_orig = ag_base.detach().clone()
        with torch.no_grad(), pytest.raises(RuntimeError, match="overlaps x_local"):
            ops_m.allgather_matmul(x_tr_ag2, torch.ones(2, 1), ag_buffer=torch.from_dlpack(ag_base.detach()))
        assert torch.equal(ag_base, ag_base_orig)
        assert torch.equal(x_tr_ag, x_tr_orig)

        # 2. Chunked `matmul_reduce_scatter` (`num_chunks=1, 2`) bumps `gemm_buffer._version` when `rs_output` is a DLPack shard
        for n_chk in (1, 2):
            gb_p = torch.nn.Parameter(torch.zeros(4, 256))
            saved_gb = gb_p.square().sum()
            dst_gb = torch.from_dlpack(gb_p.detach()[:2])
            with torch.no_grad():
                ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 256), gemm_buffer=gb_p, rs_output=dst_gb,
                                            num_chunks=n_chk)
            assert int(gb_p._version) >= 1, n_chk
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                saved_gb.backward()

        # 3. Disjoint parent-slice DLPack mutation bumps parent `_version`, while untouched independent DLPack sources do not
        for dlp_flag in (False, True):
            x_dis = torch.nn.Parameter(torch.tensor([2.0, 3.0, 9.0, 10.0]))
            saved_dis = x_dis.square().sum()
            dst_dis = torch.from_dlpack(x_dis.detach()[2:]) if dlp_flag else x_dis[2:]
            with torch.no_grad():
                co_m.ccu_all_to_all_single(dst_dis, x_dis[:2])
            assert int(x_dis._version) >= 1, dlp_flag
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                saved_dis.backward()

        for kind_sp, inc_self in (("AG", True), ("AG", False), ("A2A", True)):
            dst_sp = torch.arange(1.0, 5.0)
            if kind_sp == "AG":
                src_sp = torch.nn.Parameter(torch.from_dlpack(dst_sp[:2]))
                rem_sp = torch.from_dlpack(dst_sp[2:])
            else:
                src_sp = torch.nn.Parameter(torch.from_dlpack(dst_sp[2:]))
                rem_sp = torch.from_dlpack(dst_sp[1:2])
            c20.launch_p2p_multi = lambda *_a, _r=rem_sp, **_kw: _r.fill_(11.0)
            orig_sp = src_sp.detach().clone()
            saved_sp = src_sp.square().sum()
            with torch.no_grad():
                if kind_sp == "AG":
                    co_m.ccu_all_gather_into_tensor(dst_sp, src_sp, include_self=inc_self)
                else:
                    co_m.ccu_all_to_all_single(dst_sp, src_sp, input_split_sizes=[1, 1], output_split_sizes=[1, 1])
            assert int(src_sp._version) == 0 and torch.equal(src_sp, orig_sp), (kind_sp, inc_self)
            saved_sp.backward()
            assert src_sp.grad is not None and torch.equal(src_sp.grad, 2.0 * orig_sp)
        c20.launch_p2p_multi = lambda *_a, **_kw: None

        # 4. FX symbolic tracing succeeds across all 6 functional wrappers
        class _FxWrap(torch.nn.Module):

            def __init__(self, op_fn, is_mm: bool):
                super().__init__()
                self.op_fn = op_fn
                self.is_mm = is_mm
                self.register_buffer("w", torch.eye(2))

            def forward(self, x):
                return self.op_fn(x, self.w) if self.is_mm else self.op_fn(x)

        for op_nm in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "matmul_reduce_scatter",
                      "allgather_matmul"):
            gm_fx = torch.fx.symbolic_trace(_FxWrap(getattr(ops_m, op_nm), "matmul" in op_nm))
            targets_fx = [str(n.target) for n in gm_fx.graph.nodes if n.op == "call_function"]
            assert any(f"triton_ccu.{op_nm}" in t for t in targets_fx), (op_nm, targets_fx)

    # 5. Asymmetric sparse and `.contiguous()` OOM failures propagate collectively on the first gather across all 6 ops
    tls_p20 = threading.local()
    orig_contig = torch.Tensor.contiguous
    oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)

    def _run_prep_pair(op_nm: str, fail_kind: str):
        gate_p = threading.Barrier(2, timeout=2.0)
        gathers_p: list[list] = [[], []]

        def _gather_p(dst, payload, group=None):
            rk = tls_p20.rk
            idx = len(gathers_p[rk])
            gathers_p[rk].append(payload)
            gate_p.wait()
            dst[:] = [g[idx] for g in gathers_p]

        def _fail_contig(t, *a, **kw):
            if fail_kind == "oom" and getattr(tls_p20, "rk", -1) == 0 and tuple(
                    t.shape) == (4, 2) and not t.is_contiguous():
                raise oom_cls("injected contiguous allocation failure")
            return orig_contig(t, *a, **kw)

        def _wk_p(rk: int):
            tls_p20.rk = rk
            c = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = rk, [1 - rk], "cpu", None
            c.ccu_stream = SimpleNamespace(npu_stream=1)
            c.sync_entry_stream = c.record_completion = lambda *_a: None
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.validate_collective_args = ctx_m.CcuContext.validate_collective_args.__get__(c)
            c._workspaces = {}
            c.get_workspace = ctx_m.CcuContext.get_workspace.__get__(c)
            c.mark_workspace_used = lambda *_a: None
            c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            c.write_reduce_kernel_for_dtype = lambda _dt: (1, 0)
            c.launch_p2p_multi = c.launch_write_reduce = lambda *_a, **_kw: None
            tls_p20.ctx = c
            w_t = torch.eye(2)
            if rk == 0 and fail_kind == "sparse":
                x_t = torch.ones(4, 2).to_sparse()
            elif rk == 0 and fail_kind == "oom":
                x_t = torch.ones(2, 4).t()
            else:
                x_t = torch.ones(4, 2)
            fn_op = getattr(ops_m, op_nm)
            try:
                if "matmul" in op_nm:
                    fn_op(x_t, w_t)
                else:
                    fn_op(x_t)
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", return_value=2), \
             patch.object(dist, "all_gather_object", _gather_p), \
             patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls_p20.ctx), \
             patch.object(torch.Tensor, "contiguous", _fail_contig), \
             patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
             patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: True)), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
             ThreadPoolExecutor(max_workers=2) as pool:
            out_p = list(pool.map(_wk_p, (0, 1)))
        return out_p, list(map(len, gathers_p))

    for op_nm in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "matmul_reduce_scatter",
                  "allgather_matmul"):
        assert _run_prep_pair(op_nm, "sparse") == (["TypeError", "TypeError"], [1, 1]), op_nm
        assert _run_prep_pair(op_nm, "oom") == ([oom_cls.__name__, oom_cls.__name__], [1, 1]), op_nm

    # 6. Mailbox 2-channel partial acquisition failure rolls back cached lanes/kernels so retries succeed symmetrically
    tls_ch = threading.local()
    ch_counts = [0, 0]
    ch_hist: list[list] = [[], []]
    ch_bar = threading.Barrier(2, timeout=1.5)
    ex_bar = threading.Barrier(2, timeout=2.0)

    def _gather_ch(dst, payload, group=None):
        rk = tls_ch.rk
        idx = len(ch_hist[rk])
        ch_hist[rk].append(payload)
        ex_bar.wait()
        dst[:] = [h[idx] for h in ch_hist]

    def _wk_ch(rk: int):
        tls_ch.rk = rk
        c = _MockCtxCls(2)
        c.rank, c.ordered_peers, c.device, c.parent_group = rk, [1 - rk], "cpu", None
        c.hccl_comm, c._notify_slots = 99, [1, 2, 3]
        c._channel_lanes = [(10, )]
        c.get_channel_lanes = ctx_m.CcuContext.get_channel_lanes.__get__(c)
        c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
        c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)

        def _acq(*_args):
            ch_counts[rk] += 1
            ch_bar.wait()
            if rk == 0 and ch_counts[0] == 1:
                raise RuntimeError("injected rank 0 lane failure")
            return [20]

        c.ext.acquire_ubc_channels = _acq
        srcs_c, dst_c = [torch.ones(4), torch.ones(4)], torch.zeros(8)
        res_c = []
        for _ in (1, 2):
            try:
                mb_m.CcuPipelinedMailbox(c, srcs_c, dst_c, num_local_slots=2, num_channels=2)
                st = "ok"
            except Exception as exc:
                st = type(exc).__name__
            res_c.append((st, len(c._channel_lanes)))
        return res_c

    with patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "all_gather_object", _gather_ch), \
         patch.object(torch.npu, "synchronize", lambda: None), \
         patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
         ThreadPoolExecutor(max_workers=2) as pool:
        out_ch = list(pool.map(_wk_ch, (0, 1)))
    assert out_ch == [[("RuntimeError", 1), ("ok", 2)], [("RuntimeError", 1), ("ok", 2)]]
    assert ch_counts == [2, 2]

    # 7. `CcuPipelinedMailbox.prelaunch(expected_epoch=...)` enforces `[1, INT64_MAX]` non-bool bounds
    c_ep = _MockCtxCls(2)
    c_ep.device, c_ep.parent_group = "cpu", None
    c_ep.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
    c_ep.exchange_tensor_handles = lambda t, **_kw: [c_ep.tensor_ptr_and_token(t)] * 2
    ep_launches: list[int] = []
    c_ep.launch = lambda h, *_a, **_kw: ep_launches.append(h)
    with patch.object(torch.npu, "synchronize", lambda: None), \
         patch.object(torch.npu, "stream", lambda *_: nullcontext()):
        bx_ep = mb_m.CcuPipelinedMailbox(c_ep, torch.ones(2), torch.zeros(2), num_local_slots=1)
        for bad_ep in (-1, 0, True, False, 1 << 63, (1 << 63) + 1):
            with pytest.raises(ValueError, match="expected_epoch"):
                bx_ep.prelaunch(0, expected_epoch=bad_ep, record_event=False)
        assert len(ep_launches) == 0
        for ok_ep in (1, (1 << 63) - 1):
            bx_ep.prelaunch(0, expected_epoch=ok_ep, record_event=False)
            assert int(bx_ep.ctrl_tensor[0, bx_ep.ctrl_stage_words - 1].item()) == -ok_ep
        assert len(ep_launches) == 2


def _check_round21_regressions() -> None:
    """Verify Round 21 workspace OOM agreement, AG+MM DLPack parent versions, partial chunk failures, NestedTensor agreement, and mixed-chunk allocation."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import warnings
    import weakref

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    src_txt = Path(__file__).read_text()
    ns_h: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd in ast.walk(ast.parse(src_txt)):
        if getattr(nd, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
    _MockCtxCls = ns_h["_MockMailboxCtx"]
    oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)

    c21 = object.__new__(ctx_m.CcuContext)
    c21.__dict__.update(
        world_size=2,
        rank=0,
        ordered_peers=[1],
        device="cpu",
        device_index=0,
        ccu_stream=SimpleNamespace(npu_stream=1),
        parent_group=None,
        _workspaces={},
        _k_p2p_multi=1,
        _k_reduce_fp32=1,
        get_workspace=ctx_m.CcuContext.get_workspace.__get__(c21),
        exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c21),
        validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c21),
        tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
        write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
        mark_workspace_used=lambda *_a, **_kw: None,
        sync_entry_stream=lambda *_a, **_kw: None,
        launch_p2p_multi=lambda *_a, **_kw: None,
        launch_write_reduce=lambda *_a, **_kw: None,
        record_completion=lambda _s, async_op: SimpleNamespace(wait=lambda *_a: None) if async_op else None,
    )

    def _mirror21(out, payload, group=None):
        out[:] = [payload, payload]

    with patch.object(ctx_m.CcuContext, "get", return_value=c21), \
         patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "get_world_size", return_value=2), \
         patch.object(dist, "all_gather_object", _mirror21), \
         patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
         patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: True)), \
         patch.object(torch.npu, "current_stream", lambda: c21.ccu_stream):
        # 1. `allgather_matmul` with DLPack `ag_buffer` sharing parent storage with `x_local` (contiguous or transposed) or `weight`
        for thresh in (ops_m._DEFAULT_AG_MM_OVERLAP_WORK_THRESHOLD, 0):
            for ag_case in ("contiguous_x", "weight", "transposed_x"):
                p_ag = torch.nn.Parameter(torch.arange(1.0, 13.0))
                loss_ag = p_ag.square().sum()
                v_ag = p_ag[:4].view(2, 2)
                ag_buf = torch.from_dlpack(p_ag.detach()[4:]).view(4, 2)
                x_in, w_in = {
                    "contiguous_x": (v_ag, torch.eye(2)),
                    "weight": (torch.zeros(2, 2), v_ag),
                    "transposed_x": (v_ag.t(), torch.eye(2)),
                }[ag_case]
                with torch.no_grad():
                    ops_m.allgather_matmul(x_in, w_in, ag_buffer=ag_buf, overlap_threshold=thresh)
                assert int(p_ag._version) >= 1, (ag_case, thresh)
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    loss_ag.backward()

        # 2. Chunked `matmul_reduce_scatter`: preflight 2nd-panel token failure aborts before writing; mid-loop failure still bumps `_version`
        seen_ptrs: set[int] = set()

        def _fail_panel2_tok(t):
            if tuple(t.shape) == (4, 128):
                seen_ptrs.add(int(t.data_ptr()))
                if len(seen_ptrs) == 2:
                    raise RuntimeError("second GEMM panel token failed")
            return int(t.data_ptr()), 42

        gb_pre = torch.nn.Parameter(torch.zeros(4, 256))
        loss_pre = gb_pre.square().sum()
        dst_pre = torch.from_dlpack(gb_pre.detach()[:2])
        with patch.object(c21, "tensor_ptr_and_token", _fail_panel2_tok), torch.no_grad():
            with pytest.raises(RuntimeError, match="second GEMM panel token failed"):
                ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 256), gemm_buffer=gb_pre, rs_output=dst_pre,
                                            num_chunks=2)
        assert float(gb_pre.detach()[0, 0]) == 0.0 and float(gb_pre.detach()[0, -1]) == 0.0
        assert int(gb_pre._version) == 0
        loss_pre.backward()
        assert gb_pre.grad is not None and float(gb_pre.grad[0, 0]) == 0.0

        rs_calls = [0]

        def _fail_panel2_launch(*_a, **_kw):
            rs_calls[0] += 1
            if rs_calls[0] == 2:
                raise RuntimeError("injected mid-loop second panel launch failure")

        gb_mid = torch.nn.Parameter(torch.zeros(4, 256))
        loss_mid = gb_mid.square().sum()
        dst_mid = torch.from_dlpack(gb_mid.detach()[:2])
        with patch.object(c21, "launch_write_reduce", _fail_panel2_launch), torch.no_grad():
            with pytest.raises(RuntimeError, match="injected mid-loop second panel launch failure"):
                ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 256), gemm_buffer=gb_mid, rs_output=dst_mid,
                                            num_chunks=2)
        assert float(gb_mid.detach()[0, 0]) == 2.0 and float(gb_mid.detach()[0, -1]) == 0.0
        assert int(gb_mid._version) >= 1
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_mid.backward()

        # 3. Mixed `num_chunks=2` vs `1` never leaves a duplicate `(2, 256)` output live during `local_inbox.clone()`
        orig_empty21, orig_clone21 = torch.empty, torch.Tensor.clone
        live_at_clone: dict[int, list[tuple[int, ...]]] = {}
        for req_chunks in (1, 2):
            c21._workspaces.clear()
            refs21: list[tuple[tuple[int, ...], weakref.ReferenceType]] = []

            def _plan_mix(out, p, group=None):
                out[:] = [p, p[:4] + (1, ) + p[5:] if isinstance(p, tuple) and p[0] == "__ccu_mm_rs__" else p]

            def _track_empty(*a, **kw):
                t = orig_empty21(*a, **kw)
                refs21.append((tuple(t.shape), weakref.ref(t)))
                return t

            def _spy_clone(t, *a, _rc=req_chunks, _refs=refs21, **kw):
                live_at_clone[_rc] = [sz for sz, r in _refs if r() is not None]
                return orig_clone21(t, *a, **kw)

            with patch.object(dist, "all_gather_object", _plan_mix), \
                 patch.object(torch, "empty", _track_empty), \
                 patch.object(torch.Tensor, "clone", _spy_clone):
                ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 256), num_chunks=req_chunks)
        assert live_at_clone[1] == [(4, 256)] and live_at_clone[2] == [(4, 256)], live_at_clone

    # 4. Workspace allocation OOM (`ag_mm_buf`, `ar_shard`, `ar_pad_in`, `mm_rs_full`, `mm_rs_gp_0_128`, `mm_rs_gp_1_128`)
    #    and ragged `NestedTensor` inputs propagate collectively across peers with zero launches
    tls_w21 = threading.local()

    def _run_ws_or_nested_pair(case_kind: str):
        gate_w = threading.Barrier(2, timeout=2.0)
        gathers_w: list[list] = [[], []]
        launches_w = [0, 0]

        def _gather_w(dst, payload, group=None):
            rk = tls_w21.rk
            idx = len(gathers_w[rk])
            gathers_w[rk].append(payload)
            gate_w.wait()
            dst[:] = [g[idx] for g in gathers_w]

        def _wk_w(rk: int):
            tls_w21.rk = rk
            c = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = rk, [1 - rk], "cpu", None
            c.ccu_stream = SimpleNamespace(npu_stream=1)
            c.sync_entry_stream = lambda *_a: None
            c.record_completion = lambda _s, async_op: SimpleNamespace(wait=lambda *_a: None) if async_op else None
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.validate_collective_args = ctx_m.CcuContext.validate_collective_args.__get__(c)
            c._workspaces = {}
            real_get_ws = ctx_m.CcuContext.get_workspace.__get__(c)

            def _get_ws(tag: str, *a, **kw):
                if rk == 0 and case_kind.startswith("ws:") and tag.startswith(case_kind[3:]):
                    raise oom_cls(f"Injected OOM allocating {tag}")
                return real_get_ws(tag, *a, **kw)

            c.get_workspace = _get_ws
            c.mark_workspace_used = lambda *_a: None
            c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            c.write_reduce_kernel_for_dtype = lambda _dt: (1, 0)
            c.launch_p2p_multi = lambda *_a, **_kw: launches_w.__setitem__(rk, launches_w[rk] + 1)
            c.launch_write_reduce = lambda *_a, **_kw: launches_w.__setitem__(rk, launches_w[rk] + 1)
            tls_w21.ctx = c

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                x = torch.ones(3) if case_kind == "ws:ar_pad_" else torch.ones(4, 2)
                w = torch.ones(2, 256)
                if rk == 0 and case_kind.startswith("nested:"):
                    x = torch.nested.nested_tensor([torch.ones(1, 2), torch.ones(3, 2)])
                try:
                    if case_kind in ("ws:ar_shard", "ws:ar_pad_", "nested:all_reduce"):
                        ops_m.all_reduce(x)
                    elif case_kind in ("ws:ag_mm_buf", "nested:allgather_matmul"):
                        ops_m.allgather_matmul(x, w)
                    elif case_kind == "nested:all_gather":
                        ops_m.all_gather(x)
                    elif case_kind == "nested:reduce_scatter":
                        ops_m.reduce_scatter(x)
                    elif case_kind == "nested:all_to_all":
                        ops_m.all_to_all(x)
                    else:
                        n_c = 1 if case_kind == "ws:mm_rs_full" else 2
                        ops_m.matmul_reduce_scatter(x, w, num_chunks=n_c)
                    return "ok"
                except Exception as exc:
                    return type(exc).__name__

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", return_value=2), \
             patch.object(dist, "all_gather_object", _gather_w), \
             patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls_w21.ctx), \
             patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
             patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: True)), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             patch.object(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1)), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res_w = list(pool.map(_wk_w, (0, 1)))
        return res_w, list(map(len, gathers_w)), launches_w

    for ws_tag, exp_g in (
        ("ws:ag_mm_buf", [1, 1]),
        ("ws:ar_shard", [1, 1]),
        ("ws:ar_pad_", [1, 1]),
        ("ws:mm_rs_full", [2, 2]),
        ("ws:mm_rs_gp_0_", [2, 2]),
        ("ws:mm_rs_gp_1_", [2, 2]),
    ):
        assert _run_ws_or_nested_pair(ws_tag) == ([oom_cls.__name__, oom_cls.__name__], exp_g, [0, 0]), ws_tag

    for nt_op in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "allgather_matmul",
                  "matmul_reduce_scatter"):
        assert _run_ws_or_nested_pair(f"nested:{nt_op}") == (["TypeError", "TypeError"], [1, 1], [0, 0]), nt_op


def _check_round22_regressions() -> None:
    """Verify Round 22 GEMM failure collective propagation, workspace stream tracking & work joining on failure, and partial-write range versions."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    src_txt = Path(__file__).read_text()
    ns_h: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd in ast.walk(ast.parse(src_txt)):
        if getattr(nd, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt, nd)), ns_h)
    _MockCtxCls = ns_h["_MockMailboxCtx"]
    oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
    orig_mm = torch.matmul

    # 1. Partial-write autograd `_version` tracking only bumps aliases overlapping actually written slices/panels
    s1 = SimpleNamespace(npu_stream=1, wait_event=lambda *_a: None)
    c22 = object.__new__(ctx_m.CcuContext)
    c22.__dict__.update(
        world_size=2,
        rank=0,
        ordered_peers=[1],
        device="cpu",
        device_index=0,
        ccu_stream=s1,
        parent_group=None,
        _workspaces={},
        _k_p2p_multi=1,
        _k_reduce_fp32=1,
        get_workspace=ctx_m.CcuContext.get_workspace.__get__(c22),
        mark_workspace_used=ctx_m.CcuContext.mark_workspace_used.__get__(c22),
        exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c22),
        validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c22),
        tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
        write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
        sync_entry_stream=lambda *_a, **_kw: None,
        launch_p2p_multi=lambda *_a, **_kw: None,
        launch_write_reduce=lambda *_a, **_kw: None,
        record_completion=lambda _s, async_op: SimpleNamespace(wait=lambda *_a: None) if async_op else None,
    )

    def _mirror22(out, payload, group=None):
        out[:] = [payload, payload]

    def _fail_wait(*_a):
        raise RuntimeError("injected wait failure")

    with patch.object(ctx_m.CcuContext, "get", return_value=c22), \
         patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "get_world_size", return_value=2), \
         patch.object(dist, "all_gather_object", _mirror22), \
         patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
         patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: True)), \
         patch.object(torch.npu, "current_stream", lambda: s1):
        # 1a. `allgather_matmul` partial write (`out[:2]` written before `work.wait()` fails; `out[2:]` unwritten)
        c22.record_completion = lambda _s, async_op: SimpleNamespace(wait=_fail_wait) if async_op else None
        for off_ag in (0, 4, 8):
            c22._workspaces.clear()
            buf_ag = torch.arange(1.0, 13.0)
            p_ag = torch.nn.Parameter(torch.from_dlpack(buf_ag[off_ag:]))
            w_ag = p_ag[-4:].view(2, 2)
            out_ag = torch.from_dlpack(buf_ag[:8]).view(4, 2)
            before_ag = p_ag.detach().clone()
            saved_ag = p_ag.square().sum()
            with torch.no_grad(), pytest.raises(RuntimeError, match="injected wait failure"):
                ops_m.allgather_matmul(torch.zeros(2, 2), w_ag, out=out_ag, overlap_threshold=0)
            assert any(int(getattr(b, "_ccu_ws_last_stream", 0)) == 1 for b in c22._workspaces.values())
            if off_ag == 0:
                assert not torch.equal(before_ag, p_ag) and int(p_ag._version) == 1
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    saved_ag.backward()
            else:
                assert torch.equal(before_ag, p_ag) and int(p_ag._version) == 0
                saved_ag.backward()
                assert p_ag.grad is not None and torch.equal(p_ag.grad, 2.0 * before_ag)

        # 1b. `matmul_reduce_scatter` partial write (`dst[:, :128]` written before 2nd panel fails; `dst[:, 128:]` unwritten)
        c22.record_completion = lambda _s, async_op: SimpleNamespace(wait=lambda *_a: None) if async_op else None
        orig_rs_fn = ops_m.ccu_reduce_scatter_tensor
        for off_rs in (0, 128, 256):
            b_rs = torch.arange(1.0, 513.0)
            p_rs = torch.nn.Parameter(torch.from_dlpack(b_rs[off_rs:]))
            w_rs = p_rs[-256:].view(1, 256)
            dst_rs = torch.from_dlpack(b_rs[:256]).view(1, 256)
            before_rs = p_rs.detach().clone()
            saved_rs = p_rs.square().sum()
            rs_cnt = [0]

            def _rs_fail2(*a, _c=rs_cnt, **kw):
                _c[0] += 1
                if _c[0] == 2:
                    raise RuntimeError("second panel failed")
                return orig_rs_fn(*a, **kw)

            with torch.no_grad(), patch.object(ops_m, "ccu_reduce_scatter_tensor", _rs_fail2):
                with pytest.raises(RuntimeError, match="second panel failed"):
                    ops_m.matmul_reduce_scatter(torch.ones(2, 1), w_rs, rs_output=dst_rs, num_chunks=2)
            if off_rs == 0:
                assert not torch.equal(before_rs, p_rs) and int(p_rs._version) == 1
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    saved_rs.backward()
            else:
                assert torch.equal(before_rs, p_rs) and int(p_rs._version) == 0
                saved_rs.backward()
                assert p_rs.grad is not None and torch.equal(p_rs.grad, 2.0 * before_rs)

    # 2. Synchronous GEMM failures (`single_gemm`, `second_gemm`) propagate collectively while tracking workspace streams & joining work
    tls_g22 = threading.local()

    def _run_gemm_pair(fail_at: str):
        gate_g = threading.Barrier(2, timeout=2.5)
        gathers_g: list[list] = [[], []]

        def _gather_g(dst, payload, group=None):
            rk = tls_g22.rk
            idx = len(gathers_g[rk])
            gathers_g[rk].append(payload)
            gate_g.wait()
            dst[:] = [g[idx] for g in gathers_g]

        def _mm_hook(*args, **kwargs):
            rk = getattr(tls_g22, "rk", -1)
            wr = getattr(tls_g22, "writes", None)
            if rk == 0 and wr is not None and ((fail_at == "single_gemm" and not wr) or
                                               (fail_at == "second_gemm" and len(wr) == 1)):
                raise oom_cls("simulated local GEMM OOM")
            res = orig_mm(*args, **kwargs)
            if wr is not None:
                wr.append(int(res.data_ptr()))
            return res

        def _wk_g(rk: int):
            tls_g22.rk = rk
            waits_r: list[int] = []
            joined_r: list[int] = []
            writes_r: list[int] = []
            tls_g22.writes = writes_r
            st1 = SimpleNamespace(npu_stream=1, wait_event=lambda _ev: waits_r.append(1))
            st2 = SimpleNamespace(npu_stream=2, wait_event=lambda _ev: waits_r.append(2))
            tls_g22.cur_stream = st1
            c = _MockCtxCls(2)
            c.rank, c.ordered_peers, c.device, c.parent_group = rk, [1 - rk], "cpu", None
            c.ccu_stream = st1
            c.sync_entry_stream = lambda *_a: None
            c.record_completion = lambda _s, async_op: SimpleNamespace(wait=lambda *_a: joined_r.append(1)
                                                                       ) if async_op else None
            c.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(c)
            c.validate_collective_args = ctx_m.CcuContext.validate_collective_args.__get__(c)
            c._workspaces = {}
            real_ws_fn = ctx_m.CcuContext.get_workspace.__get__(c)

            def _ws_fn(tag: str, *a, **kw):
                if rk == 0 and tag.startswith(fail_at):
                    raise oom_cls(f"Injected OOM allocating {tag}")
                return real_ws_fn(tag, *a, **kw)

            c.get_workspace = _ws_fn
            c.mark_workspace_used = ctx_m.CcuContext.mark_workspace_used.__get__(c)
            c.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            c.write_reduce_kernel_for_dtype = lambda _dt: (1, 0)
            c.launch_p2p_multi = c.launch_write_reduce = lambda *_a, **_kw: None
            tls_g22.ctx = c

            try:
                ops_m.matmul_reduce_scatter(
                    torch.ones(4, 2),
                    torch.ones(2, 256),
                    num_chunks=(1 if fail_at in ("single_gemm", "mm_rs_full") else 2),
                )
                status = "ok"
            except Exception as exc:
                status = type(exc).__name__

            markers_r: list[int] = []
            waits_r.clear()
            tls_g22.cur_stream = st2
            for (tag, shape, dtype, _), buf in list(c._workspaces.items()):
                if int(buf.data_ptr()) in writes_r:
                    markers_r.append(int(buf._ccu_ws_last_stream))
                    real_ws_fn(tag, shape, dtype)
            return (status, len(writes_r), len(joined_r), markers_r, list(waits_r))

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", return_value=2), \
             patch.object(dist, "all_gather_object", _gather_g), \
             patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls_g22.ctx), \
             patch.object(torch, "matmul", _mm_hook), \
             patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
             patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: True)), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             patch.object(torch.npu, "current_stream", side_effect=lambda: tls_g22.cur_stream), \
             ThreadPoolExecutor(max_workers=2) as pool:
            out_g = list(pool.map(_wk_g, (0, 1)))
        return out_g, list(map(len, gathers_g))

    oom_nm = oom_cls.__name__
    assert _run_gemm_pair("control") == (
        [("ok", 2, 2, [1, 1], [2, 1, 2, 1]), ("ok", 2, 2, [1, 1], [2, 1, 2, 1])],
        [3, 3],
    )
    for fa_1 in ("mm_rs_full", "mm_rs_gp_", "single_gemm"):
        assert _run_gemm_pair(fa_1) == (
            [(oom_nm, 0, 0, [], []), (oom_nm, 1, 0, [1], [2, 1])],
            [2, 2],
        ), fa_1
    assert _run_gemm_pair("second_gemm") == (
        [(oom_nm, 1, 1, [1], [2, 1]), (oom_nm, 2, 1, [1, 1], [2, 1, 2, 1])],
        [3, 3],
    )


def _check_round23_regressions() -> None:
    """Verify Round 23 O(1) chunked MM+RS host bookkeeping, pre-launch DLPack parent versions, and failed-wait CCU-stream workspace recording."""
    import gc
    from importlib import import_module
    import tracemalloc
    from types import SimpleNamespace
    from unittest.mock import patch

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    def _noop(*_a, **_kw):
        return None

    def _mirror23(out, payload, group=None):
        out[:] = [payload, payload]

    def _make_local_ctx(s_obj):
        c = object.__new__(ctx_m.CcuContext)
        c.__dict__.update(
            world_size=2,
            rank=0,
            ordered_peers=[1],
            device="cpu",
            device_index=0,
            ccu_stream=s_obj,
            parent_group=None,
            _workspaces={},
            _k_p2p_multi=1,
            _k_reduce_fp32=1,
            get_workspace=ctx_m.CcuContext.get_workspace.__get__(c),
            mark_workspace_used=ctx_m.CcuContext.mark_workspace_used.__get__(c),
            exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c),
            validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c),
            tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
            write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
            sync_entry_stream=_noop,
            launch_p2p_multi=_noop,
            launch_write_reduce=_noop,
            record_completion=_noop,
        )
        return c

    with patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "get_world_size", return_value=2), \
         patch.object(dist, "all_gather_object", _mirror23), \
         patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=_noop, query=lambda: True)), \
         patch.object(torch.Tensor, "record_stream", _noop):
        # 1. Pre-launch DLPack parent version bump in single-chunk `matmul_reduce_scatter` and `ccu_all_reduce`
        s_def = SimpleNamespace(npu_stream=1)
        for kind in ("MM+RS", "all_reduce"):
            for inject_fail in (False, True):
                c_al = _make_local_ctx(s_def)
                if inject_fail:
                    if kind == "MM+RS":
                        c_al.launch_write_reduce = lambda *_a, **_kw: (_ for _ in ()).throw(
                            RuntimeError("injected launch failure following local copy"))
                    else:
                        c_al.launch_p2p_multi = lambda *_a, **_kw: (_ for _ in ()).throw(
                            RuntimeError("injected launch failure following local copy"))
                p_al = torch.nn.Parameter(torch.arange(1.0, 9.0))
                loss_al = p_al.square().sum()
                dst_al = torch.from_dlpack(p_al.detach()[4:]).view(2, 2)
                inp_al = p_al[:4].view(2, 2)
                with patch.object(ctx_m.CcuContext, "get", return_value=c_al), \
                     patch.object(torch.npu, "current_stream", return_value=s_def), \
                     torch.no_grad():
                    if inject_fail:
                        with pytest.raises(RuntimeError, match="injected launch failure"):
                            if kind == "MM+RS":
                                ops_m.matmul_reduce_scatter(torch.zeros(4, 2), inp_al, rs_output=dst_al, num_chunks=1)
                            else:
                                co_m.ccu_all_reduce(dst_al, inp_al)
                    else:
                        if kind == "MM+RS":
                            ops_m.matmul_reduce_scatter(torch.zeros(4, 2), inp_al, rs_output=dst_al, num_chunks=1)
                        else:
                            co_m.ccu_all_reduce(dst_al, inp_al)
                assert int(dst_al._version) >= 1 and int(p_al._version) >= 1, (kind, inject_fail)
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    loss_al.backward()

        # 2. O(1) Python memory bookkeeping in chunked `matmul_reduce_scatter` (no per-row range tuple allocation)
        c_tm = _make_local_ctx(s_def)
        c_tm.record_completion = lambda _s, _a: SimpleNamespace(wait=_noop)
        x_tm = torch.empty(16384, 2, dtype=torch.float16)
        w_tm = torch.empty(2, 2048, dtype=torch.float16)
        with patch.object(ctx_m.CcuContext, "get", return_value=c_tm), \
             patch.object(torch.npu, "current_stream", return_value=s_def), \
             patch.object(torch, "matmul", _noop), \
             patch.object(torch.Tensor, "copy_", _noop):
            ops_m.matmul_reduce_scatter(x_tm, w_tm, num_chunks=4)
            gc.collect()
            tracemalloc.start()
            ops_m.matmul_reduce_scatter(x_tm, w_tm, num_chunks=4)
            peak_bytes = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            assert peak_bytes < 256 * 1024, f"unexpected Python heap spike in chunked MM+RS: {peak_bytes} B"

        # 2b. Multi-row (`m_shard = 2`) strided partial-write prefix check preserves unwritten right-half DLPack slice
        c_mr = _make_local_ctx(s_def)
        c_mr.record_completion = lambda _s, _a: SimpleNamespace(wait=_noop)
        orig_rs_mr = ops_m.ccu_reduce_scatter_tensor
        for sl_start, sl_end, expect_mut in ((128, 256, False), (128, 257, True)):
            b_mr = torch.arange(1.0, 1025.0)
            p_mr = torch.nn.Parameter(torch.from_dlpack(b_mr[sl_start:sl_end]))
            w_mr = torch.ones(1, 256)
            dst_mr = torch.from_dlpack(b_mr[:512]).view(2, 256)
            gb_mr = p_mr.view(-1)
            saved_mr = p_mr.square().sum()
            before_mr = p_mr.detach().clone()
            cnt_mr = [0]

            def _rs_mr(*a, _c=cnt_mr, **kw):
                _c[0] += 1
                if _c[0] == 2:
                    raise RuntimeError("second panel failed")
                return orig_rs_mr(*a, **kw)

            with patch.object(ctx_m.CcuContext, "get", return_value=c_mr), \
                 patch.object(torch.npu, "current_stream", return_value=s_def), \
                 patch.object(ops_m, "ccu_reduce_scatter_tensor", _rs_mr), \
                 torch.no_grad():
                snaps_mr = ops_m._snapshot_candidate_versions(gb_mr)
                matched_mr = ops_m._filter_col_prefix_snapshots(dst_mr, snaps_mr, 128)
                assert bool(matched_mr) is expect_mut
                with pytest.raises(RuntimeError, match="second panel failed"):
                    ops_m.matmul_reduce_scatter(torch.ones(4, 1), w_mr, rs_output=dst_mr, num_chunks=2)
            if not expect_mut:
                assert torch.equal(p_mr, before_mr) and int(p_mr._version) == 0
                saved_mr.backward()

        # 3. Failed `prev_work.wait()` retains unjoined panel on `ctx.ccu_stream` (`stream 2`) so caller reuse waits
        for fail_idx in (None, 1, 2):
            ev_log: list[tuple[str, object]] = []

            class _Ev23:

                def __init__(self):
                    self.stream = None

                def record(self, s):
                    self.stream = s.npu_stream

            n_w = [0]

            def _wait_ev(ev, _f=fail_idx, _n=n_w, _lg=ev_log):
                _n[0] += 1
                if _n[0] == _f:
                    _lg.append(("failed", ev.stream))
                    raise RuntimeError("injected wait failure")
                _lg.append(("waited", ev.stream))

            cons = SimpleNamespace(npu_stream=1, wait_event=_wait_ev)
            ccu_s = SimpleNamespace(npu_stream=2, wait_event=_noop)
            c_wt = _make_local_ctx(ccu_s)
            c_wt._entry_event = _Ev23()
            c_wt._acquire_event_pair = lambda: (_Ev23(), 0)
            c_wt._make_work = lambda e, _ptr: ctx_m.CcuWork(c_wt.ccu_stream, e)
            c_wt.record_completion = ctx_m.CcuContext.record_completion.__get__(c_wt)

            with patch.object(ctx_m.CcuContext, "get", return_value=c_wt), \
                 patch.object(torch.npu, "Event", _Ev23), \
                 patch.object(torch.npu, "current_stream", return_value=cons):
                if fail_idx is None:
                    ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 256), num_chunks=2)
                    assert ev_log == [("waited", 2), ("waited", 2)]
                else:
                    with pytest.raises(RuntimeError, match="injected wait failure"):
                        ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 256), num_chunks=2)
                ev_log.clear()
                reuse_info = {}
                for (tag, shp, dt, _), buf in list(c_wt._workspaces.items()):
                    assert c_wt.get_workspace(tag, shp, dt) is buf
                    reuse_info[tag] = (int(buf._ccu_ws_last_stream), list(ev_log))
                    ev_log.clear()
                if fail_idx is None:
                    assert reuse_info["mm_rs_gp_0_128"] == (1, []) and reuse_info["mm_rs_gp_1_128"] == (1, [])
                elif fail_idx == 1:
                    assert reuse_info["mm_rs_gp_0_128"] == (2, [("waited", 2)])
                    assert reuse_info["mm_rs_gp_1_128"] == (1, [])
                else:
                    assert reuse_info["mm_rs_gp_0_128"] == (1, [])
                    assert reuse_info["mm_rs_gp_1_128"] == (2, [("waited", 2)])


def _check_round24_regressions() -> None:
    """Verify Round 24 post-launch completion failure propagation across multi-stage collectives and CCU stream workspace retention."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from importlib import import_module
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)
    tls24 = threading.local()

    def _noop(*_a, **_kw):
        return None

    def _run_completion_case(case: str, failure: str, stage: int, async_ar: bool = False):
        gate24 = threading.Barrier(2, timeout=2.5)
        gathers24: list[list] = [[], []]

        def _gather24(dst, payload, group=None):
            rk = tls24.rk
            idx = len(gathers24[rk])
            gathers24[rk].append(payload)
            gate24.wait()
            dst[:] = [g[idx] for g in gathers24]

        class _Ev24:

            def __init__(self, completion: bool = False):
                self.completion = completion
                self.stream = None

            def record(self, s):
                self.stream = s.npu_stream
                if (self.completion and getattr(tls24, "rk", -1) == 0 and failure == "record"
                        and len(tls24.launches) == stage):
                    raise RuntimeError("injected record after launch")

            def query(self) -> bool:
                return True

        def _wk24(rk: int):
            tls24.rk = rk
            launches_r: list[str] = []
            waits_r: list[int] = []
            tls24.launches = launches_r

            def _wait_ev(ev):
                if (getattr(ev, "completion", False) and rk == 0 and failure == "wait" and len(launches_r) == stage):
                    raise RuntimeError("injected wait after launch")
                waits_r.append(ev.stream)

            caller = SimpleNamespace(npu_stream=1, wait_event=_wait_ev)
            ccu_s = SimpleNamespace(npu_stream=2, wait_event=_noop)
            tls24.cur_stream = caller
            c = object.__new__(ctx_m.CcuContext)
            c.__dict__.update(
                world_size=2,
                rank=rk,
                ordered_peers=[1 - rk],
                device="cpu",
                device_index=0,
                ccu_stream=ccu_s,
                parent_group=None,
                _workspaces={},
                _k_p2p_multi=1,
                _k_reduce_fp32=1,
                _entry_event=_Ev24(),
                _sync_done_event=_Ev24(True),
                _acquire_event_pair=lambda: (_Ev24(True), 0),
                _make_work=lambda ev, ptr: ctx_m.CcuWork(ccu_s, ev),
                get_workspace=ctx_m.CcuContext.get_workspace.__get__(c),
                mark_workspace_used=ctx_m.CcuContext.mark_workspace_used.__get__(c),
                exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c),
                validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c),
                sync_entry_stream=ctx_m.CcuContext.sync_entry_stream.__get__(c),
                record_completion=ctx_m.CcuContext.record_completion.__get__(c),
                tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
                write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
                launch_p2p_multi=lambda *_a, **_kw: launches_r.append("AG"),
                launch_write_reduce=lambda *_a, **_kw: launches_r.append("RS"),
            )
            tls24.ctx = c
            try:
                if case.startswith("ar"):
                    n_el = int(case[2:])
                    co_m.ccu_all_reduce(torch.empty(n_el), torch.ones(n_el), async_op=async_ar)
                elif case == "ag_sync":
                    ops_m.allgather_matmul(torch.ones(2, 2), torch.ones(2, 4), overlap_threshold=10**9)
                elif case == "ag_async":
                    ops_m.allgather_matmul(torch.ones(2, 2), torch.ones(2, 4), overlap_threshold=0)
                else:
                    ops_m.matmul_reduce_scatter(
                        torch.ones(4, 2),
                        torch.ones(2, 256),
                        num_chunks=(1 if case == "single" else 2),
                    )
                res = "ok"
            except Exception as exc:
                res = f"{type(exc).__name__}:{exc}"

            retry_r = {}
            if rk == 0:
                for (tag, shp, dt, _), buf in list(c._workspaces.items()):
                    waits_r.clear()
                    assert c.get_workspace(tag, shp, dt) is buf
                    retry_r[tag] = (int(buf._ccu_ws_last_stream), list(waits_r))
            return res, list(launches_r), retry_r

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", return_value=2), \
             patch.object(dist, "all_gather_object", _gather24), \
             patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls24.ctx), \
             patch.object(torch.Tensor, "record_stream", _noop), \
             patch.object(torch.npu, "Event", _Ev24), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             patch.object(torch.npu, "current_stream", side_effect=lambda: tls24.cur_stream), \
             ThreadPoolExecutor(max_workers=2) as pool:
            r0, r1 = list(pool.map(_wk24, (0, 1)))
        return r0, r1, [len(g) for g in gathers24]

    # Multi-panel MM+RS: stage-1 record/wait failures propagate to panel 2; stage-2 record failure keeps gp_1 on ccu_stream
    r0, r1, gcnt = _run_completion_case("panels", "record", 1)
    assert "injected record after launch" in r0[0] and "Peer rank 0 failed collective validation" in r1[0]
    assert gcnt == [3, 3] and r0[2] == {"mm_rs_gp_0_128": (2, [2]), "mm_rs_gp_1_128": (0, [])}

    r0, r1, gcnt = _run_completion_case("panels", "wait", 1)
    assert "injected wait after launch" in r0[0] and "Peer rank 0 failed collective validation" in r1[0]
    assert gcnt == [3, 3] and r0[2] == {"mm_rs_gp_0_128": (2, [2]), "mm_rs_gp_1_128": (1, [])}

    r0, r1, gcnt = _run_completion_case("panels", "record", 2)
    assert "injected record after launch" in r0[0] and r1[0] == "ok"
    assert gcnt == [3, 3] and r0[2] == {"mm_rs_gp_0_128": (1, []), "mm_rs_gp_1_128": (2, [2])}

    # Single-chunk MM+RS: record/wait failures keep `mm_rs_full` on `ccu_stream`
    for fm_s in ("record", "wait"):
        r0, r1, gcnt = _run_completion_case("single", fm_s, 1)
        assert f"injected {fm_s} after launch" in r0[0] and r1[0] == "ok"
        assert gcnt == [2, 2] and r0[2] == {"mm_rs_full": (2, [2])}

    # Aligned `ccu_all_reduce` (`numel=4`): stage-1 RS failures propagate to AG; stage-1/2 failures keep `ar_shard` on `ccu_stream`
    for fm_a1 in ("record", "wait"):
        r0, r1, gcnt = _run_completion_case("ar4", fm_a1, 1)
        assert f"injected {fm_a1} after launch" in r0[0] and "Peer rank 0 failed collective validation" in r1[0]
        assert gcnt == [3, 3] and r0[2] == {"ar_shard": (2, [2])}
    for fm_a2 in ("record", "wait"):
        r0, r1, gcnt = _run_completion_case("ar4", fm_a2, 2)
        assert f"injected {fm_a2} after launch" in r0[0] and r1[0] == "ok"
        assert gcnt == [3, 3] and r0[2] == {"ar_shard": (2, [2])}
    r0, r1, gcnt = _run_completion_case("ar4", "record", 2, async_ar=True)
    assert "injected record after launch" in r0[0] and r1[0] == "ok"
    assert gcnt == [3, 3] and r0[2] == {"ar_shard": (2, [2])}

    # Padded `ccu_all_reduce` (`numel=5`): stage-1 RS failures propagate to AG and keep `ar_pad_in`/`ar_pad_shard` on `ccu_stream`;
    # stage-2 AG failures keep `ar_pad_out`/`ar_pad_shard` on `ccu_stream` while `ar_pad_in` is joined on `caller_stream`
    for fm_p1 in ("record", "wait"):
        r0, r1, gcnt = _run_completion_case("ar5", fm_p1, 1)
        assert f"injected {fm_p1} after launch" in r0[0] and "Peer rank 0 failed collective validation" in r1[0]
        assert gcnt == [3, 3] and r0[2] == {
            "ar_pad_in": (2, [2]),
            "ar_pad_out": (0, []),
            "ar_pad_shard": (2, [2]),
        }
    for fm_p2 in ("record", "wait"):
        r0, r1, gcnt = _run_completion_case("ar5", fm_p2, 2)
        assert f"injected {fm_p2} after launch" in r0[0] and r1[0] == "ok"
        assert gcnt == [3, 3] and r0[2] == {
            "ar_pad_in": (1, []),
            "ar_pad_out": (2, [2]),
            "ar_pad_shard": (2, [2]),
        }

    # Synchronous & overlapped `allgather_matmul`: record/wait failures keep `ag_mm_buf` on `ccu_stream`
    for ag_case in ("ag_sync", "ag_async"):
        for fm_ag in ("record", "wait"):
            r0, r1, gcnt = _run_completion_case(ag_case, fm_ag, 1)
            assert f"injected {fm_ag} after launch" in r0[0] and r1[0] == "ok"
            assert gcnt == [1, 1] and r0[2] == {"ag_mm_buf": (2, [2])}


def _check_round25_regressions() -> None:
    """Verify Round 25 pre-agreement entry-stream coordination, temporary DMA tensor `record_stream(ccu_stream)` lifetime, and workspace quarantine on cleanup failure."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    import gc
    from importlib import import_module
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import weakref

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)
    tls25 = threading.local()

    def _noop(*_a, **_kw):
        return None

    # 1. Pre-agreement `sync_entry_stream` coordination ensures matched CCU launch counts across peers
    def _run_entry_case(case: str, stage: int):
        gate25 = threading.Barrier(2, timeout=2.5)
        gathers25: list[list] = [[], []]

        def _gather25(dst, payload, group=None):
            rk = tls25.rk
            idx = len(gathers25[rk])
            gathers25[rk].append(payload)
            gate25.wait()
            dst[:] = [g[idx] for g in gathers25]

        class _Ev25:

            def __init__(self, completion: bool = False):
                self.completion = completion
                self.stream = None

            def record(self, s):
                self.stream = s.npu_stream
                c_cur = getattr(tls25, "ctx", None)
                if (c_cur is not None and self is c_cur._entry_event and tls25.rk == 0
                        and len(tls25.launches) + 1 == stage):
                    raise RuntimeError("injected entry record before launch")

            def query(self) -> bool:
                return True

        def _wk25(rk: int):
            tls25.rk = rk
            launches_r: list[str] = []
            waits_r: list[int] = []
            tls25.launches = launches_r
            caller = SimpleNamespace(npu_stream=1, wait_event=lambda ev: waits_r.append(ev.stream))
            ccu_s = SimpleNamespace(npu_stream=2, wait_event=_noop)
            tls25.cur_stream = caller
            c = object.__new__(ctx_m.CcuContext)
            c.__dict__.update(
                world_size=2,
                rank=rk,
                ordered_peers=[1 - rk],
                device="cpu",
                device_index=0,
                ccu_stream=ccu_s,
                parent_group=None,
                _workspaces={},
                _k_p2p_multi=1,
                _k_reduce_fp32=1,
                _entry_event=_Ev25(),
                _sync_done_event=_Ev25(True),
                _acquire_event_pair=lambda: (_Ev25(True), 0),
                _make_work=lambda ev, ptr: ctx_m.CcuWork(ccu_s, ev),
                get_workspace=ctx_m.CcuContext.get_workspace.__get__(c),
                _evict_workspace_buf=ctx_m.CcuContext._evict_workspace_buf.__get__(c),
                mark_workspace_used=ctx_m.CcuContext.mark_workspace_used.__get__(c),
                exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c),
                validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c),
                sync_entry_stream=ctx_m.CcuContext.sync_entry_stream.__get__(c),
                record_completion=ctx_m.CcuContext.record_completion.__get__(c),
                tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
                write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
                launch_p2p_multi=lambda *_a, **_kw: launches_r.append("AG"),
                launch_write_reduce=lambda *_a, **_kw: launches_r.append("RS"),
            )
            tls25.ctx = c
            try:
                if case.startswith("ar"):
                    n_el = int(case[2:])
                    co_m.ccu_all_reduce(torch.empty(n_el), torch.ones(n_el))
                elif case == "a2a":
                    co_m.ccu_all_to_all_single(torch.empty(4, 2), torch.ones(4, 2))
                else:
                    ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 256), num_chunks=2)
                res = "ok"
            except Exception as exc:
                res = f"{type(exc).__name__}:{exc}"
            return res, list(launches_r)

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", return_value=2), \
             patch.object(dist, "all_gather_object", _gather25), \
             patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls25.ctx), \
             patch.object(torch.Tensor, "record_stream", _noop), \
             patch.object(torch.npu, "Event", _Ev25), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             patch.object(torch.npu, "current_stream", side_effect=lambda: tls25.cur_stream), \
             ThreadPoolExecutor(max_workers=2) as pool:
            r0, r1 = list(pool.map(_wk25, (0, 1)))
        return r0, r1

    for e_case, e_stg, exp_launches in (
        ("panels", 1, []),
        ("panels", 2, ["RS"]),
        ("ar4", 1, []),
        ("ar5", 2, ["RS"]),
        ("a2a", 1, []),
    ):
        r0_e, r1_e = _run_entry_case(e_case, e_stg)
        assert "injected entry record before launch" in r0_e[0], (e_case, e_stg, r0_e)
        assert ("Peer rank 0 failed collective validation" in r1_e[0]
                or "Rank 0 invalid all_to_all splits" in r1_e[0]), (e_case, e_stg, r1_e)
        assert r0_e[1] == exp_launches and r1_e[1] == exp_launches, (e_case, e_stg, r0_e[1], r1_e[1])

    # 2. Temporary DMA tensors (`async AG`, `all_reduce`, `all_gather`, `reduce_scatter`, `allgather_matmul`, `all_to_all`) record `ccu_stream`
    def _mirror25(out, payload, group=None):
        out[:] = [payload, payload]

    for kind25 in ("async_ag", "all_reduce", "all_gather", "reduce_scatter", "ag_mm", "all_to_all"):
        launches_l: list[str] = []
        rec_streams: dict[int, list[int]] = {}
        tok_ptrs: list[int] = []

        class _EvL:

            def record(self, s):
                self.stream = s.npu_stream

            def query(self) -> bool:
                return True

        def _tok_l(t, _tp=tok_ptrs):
            p = int(t.data_ptr())
            if p not in _tp:
                _tp.append(p)
            weakref.ref(t)
            return p, 42

        def _wait_l(_ev, _k=kind25, _ll=launches_l):
            if len(_ll) == (2 if _k == "all_reduce" else 1):
                raise RuntimeError("injected wait_event")

        def _rec_s(t, s, _rs=rec_streams):
            _rs.setdefault(int(t.data_ptr()), []).append(int(s.npu_stream))

        caller_l = SimpleNamespace(npu_stream=1, wait_event=_wait_l)
        ccu_l = SimpleNamespace(npu_stream=2, wait_event=_noop)
        c_l = object.__new__(ctx_m.CcuContext)
        c_l.__dict__.update(
            world_size=2,
            rank=0,
            ordered_peers=[1],
            device="cpu",
            device_index=0,
            ccu_stream=ccu_l,
            parent_group=None,
            _workspaces={},
            _k_p2p_multi=1,
            _k_reduce_fp32=1,
            _entry_event=_EvL(),
            _sync_done_event=_EvL(),
            _acquire_event_pair=lambda: (_EvL(), 0),
            _make_work=lambda ev, ptr: ctx_m.CcuWork(ccu_l, ev),
            get_workspace=ctx_m.CcuContext.get_workspace.__get__(c_l),
            _evict_workspace_buf=ctx_m.CcuContext._evict_workspace_buf.__get__(c_l),
            mark_workspace_used=ctx_m.CcuContext.mark_workspace_used.__get__(c_l),
            exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c_l),
            validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c_l),
            sync_entry_stream=ctx_m.CcuContext.sync_entry_stream.__get__(c_l),
            record_completion=ctx_m.CcuContext.record_completion.__get__(c_l),
            tensor_ptr_and_token=_tok_l,
            write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
            launch_p2p_multi=lambda *_a, **_kw: launches_l.append("AG"),
            launch_write_reduce=lambda *_a, **_kw: launches_l.append("RS"),
        )
        x_nc = torch.ones(4, 2).t()
        w_l = torch.ones(4, 2)
        with patch.object(ctx_m.CcuContext, "get", return_value=c_l), \
             patch.object(torch.npu, "current_stream", return_value=caller_l), \
             patch.object(torch.npu, "Event", _EvL), \
             patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
             patch.object(torch.Tensor, "record_stream", _rec_s), \
             patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "all_gather_object", _mirror25), \
             patch.object(dist, "get_world_size", return_value=2):
            if kind25 == "async_ag":
                out_ag_l = torch.empty(8)
                wk_l = co_m.ccu_all_gather_into_tensor(out_ag_l, torch.ones(4), async_op=True)
                assert isinstance(wk_l, ctx_m.CcuWork)
            else:
                with pytest.raises(RuntimeError, match="injected wait_event"):
                    if kind25 == "all_reduce":
                        ops_m.all_reduce(x_nc)
                    elif kind25 == "all_gather":
                        ops_m.all_gather(x_nc)
                    elif kind25 == "reduce_scatter":
                        ops_m.reduce_scatter(x_nc)
                    elif kind25 == "all_to_all":
                        ops_m.all_to_all(x_nc)
                    else:
                        ops_m.allgather_matmul(x_nc, w_l, overlap_threshold=1)
        gc.collect()
        if kind25 == "ag_mm":
            # `tok_ptrs` order: `[contiguous_input, weight, ag_mm_buf, gemm_output]`
            assert 2 in rec_streams.get(tok_ptrs[0], []) and 2 in rec_streams.get(tok_ptrs[2], []), (kind25,
                                                                                                     rec_streams)
        else:
            for p_dma in tok_ptrs:
                assert 2 in rec_streams.get(p_dma, []), (kind25, p_dma, rec_streams)

    # 3. Workspace cleanup failure evicts/quarantines affected workspace, continues protecting sibling workspaces, and rethrows
    waits_cl: list[int] = []
    fail_once = [True]

    class _EvCl:

        def __init__(self, ws_ev: bool = False):
            self.ws_ev = ws_ev
            self.stream = None

        def record(self, s):
            if self.ws_ev and fail_once[0]:
                fail_once[0] = False
                raise RuntimeError("injected one-off workspace event record failure")
            self.stream = s.npu_stream

        def query(self) -> bool:
            return True

    caller_cl = SimpleNamespace(npu_stream=1, wait_event=lambda ev: waits_cl.append(ev.stream))
    ccu_cl = SimpleNamespace(npu_stream=2, wait_event=_noop)
    cons_cl = SimpleNamespace(npu_stream=3, wait_event=lambda ev: waits_cl.append(ev.stream))
    c_cl = object.__new__(ctx_m.CcuContext)
    c_cl.__dict__.update(
        world_size=2,
        rank=0,
        ordered_peers=[1],
        device="cpu",
        device_index=0,
        ccu_stream=ccu_cl,
        parent_group=None,
        _workspaces={},
        _k_p2p_multi=1,
        _k_reduce_fp32=1,
        _entry_event=_EvCl(False),
        _sync_done_event=_EvCl(False),
        _acquire_event_pair=lambda: (_EvCl(False), 0),
        _make_work=lambda ev, ptr: ctx_m.CcuWork(ccu_cl, ev),
        get_workspace=ctx_m.CcuContext.get_workspace.__get__(c_cl),
        _evict_workspace_buf=ctx_m.CcuContext._evict_workspace_buf.__get__(c_cl),
        mark_workspace_used=ctx_m.CcuContext.mark_workspace_used.__get__(c_cl),
        exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c_cl),
        validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c_cl),
        sync_entry_stream=ctx_m.CcuContext.sync_entry_stream.__get__(c_cl),
        record_completion=ctx_m.CcuContext.record_completion.__get__(c_cl),
        tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
        write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
        launch_p2p_multi=_noop,
        launch_write_reduce=_noop,
    )
    with patch.object(ctx_m.CcuContext, "get", return_value=c_cl), \
         patch.object(torch.npu, "current_stream", return_value=caller_cl), \
         patch.object(torch.npu, "Event", side_effect=lambda: _EvCl(True)), \
         patch.object(torch.npu, "stream", lambda *_: nullcontext()), \
         patch.object(torch.Tensor, "record_stream", _noop), \
         patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "get_world_size", return_value=2), \
         patch.object(dist, "all_gather_object", _mirror25):
        with pytest.raises(RuntimeError, match="injected one-off workspace event record failure"):
            ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 256), num_chunks=2)
        cached_tags = [k[0] for k in c_cl._workspaces]
        assert cached_tags == ["mm_rs_gp_1_128"], cached_tags
        with patch.object(torch.npu, "current_stream", return_value=cons_cl):
            waits_cl.clear()
            b1 = c_cl.get_workspace("mm_rs_gp_1_128", (4, 128), torch.float32)
            assert int(b1._ccu_ws_last_stream) == 1 and waits_cl == [1]
            waits_cl.clear()
            b0_fresh = c_cl.get_workspace("mm_rs_gp_0_128", (4, 128), torch.float32)
            assert int(b0_fresh._ccu_ws_last_stream) == 0 and waits_cl == []


def _check_round26_regressions() -> None:
    """Verify Round 26 async self-copy CCU-stream ordering, pre-launch self-copy workspace dispatch tracking, and mailbox construction/status-pool lifetime safety."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager, nullcontext
    import gc
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import weakref

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    def _noop(*_a, **_kw):
        return None

    def _mirror26(out, payload, group=None):
        out[:] = [payload, payload]

    # 1. Three-stream lazy schedule: `work.wait(consumer)` and `work.synchronize()` cover local self-copies across all async collectives
    orig_copy26 = torch.Tensor.copy_
    orig_mm26 = torch.matmul
    active_s: list = [None]

    class _LazyStream26:

        def __init__(self, sid: int):
            self.npu_stream = sid
            self.ops: list = []
            self.head = 0

        def run(self, n: int | None = None) -> None:
            lim = len(self.ops) if n is None else n
            while self.head < lim:
                op = self.ops[self.head]
                self.head += 1
                op()

        def wait_event(self, ev) -> None:
            drain = ev.synchronize
            self.ops.append(drain)

    class _LazyEvent26:

        def __init__(self):
            self.synchronize = _noop

        def record(self, s: _LazyStream26) -> None:
            n = len(s.ops)
            self.synchronize = lambda: s.run(n)

        def query(self) -> bool:
            return True

    @contextmanager
    def _select_s26(s):
        prev = active_s[0]
        active_s[0] = s
        try:
            yield
        finally:
            active_s[0] = prev

    def _queue_copy26(dst, src, *a, **kw):
        active_s[0].ops.append(lambda: orig_copy26(dst, src, *a, **kw))
        return dst

    class _GM26:

        def __getitem__(self, _grid):

            def _launch_gm_self(out_u8, in_u8, _desc, *_a, **_kw):
                _queue_copy26(out_u8[:8], in_u8[:8])

            return _launch_gm_self

    for kind26 in ("AG", "A2A", "GM", "AR", "AR_PAD", "RS", "A2AR"):
        for mode26 in ("wait_other", "sync"):
            caller26, ccu26, cons26 = _LazyStream26(1), _LazyStream26(2), _LazyStream26(3)
            active_s[0] = caller26
            c26 = object.__new__(ctx_m.CcuContext)
            c26.__dict__.update(
                world_size=2,
                rank=0,
                ordered_peers=[1],
                device="cpu",
                device_index=0,
                ccu_stream=ccu26,
                parent_group=None,
                _workspaces={},
                _k_p2p_multi=1,
                _k_reduce_fp32=1,
                _k_gm_a2av=1,
                _entry_event=_LazyEvent26(),
                _sync_done_event=_LazyEvent26(),
                _acquire_event_pair=lambda: (_LazyEvent26(), 0),
                _make_work=lambda ev, ptr: ctx_m.CcuWork(ccu26, ev),
                get_workspace=ctx_m.CcuContext.get_workspace.__get__(c26),
                _evict_workspace_buf=ctx_m.CcuContext._evict_workspace_buf.__get__(c26),
                mark_workspace_used=ctx_m.CcuContext.mark_workspace_used.__get__(c26),
                exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c26),
                validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c26),
                sync_entry_stream=ctx_m.CcuContext.sync_entry_stream.__get__(c26),
                record_completion=ctx_m.CcuContext.record_completion.__get__(c26),
                tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
                write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
                launch_p2p_multi=_noop,
                launch_write_reduce=_noop,
                launch_gm_a2av=_noop,
            )
            x26 = torch.arange(1.0, 6.0 if kind26 == "AR_PAD" else 5.0)
            out_len26 = 2 if kind26 in ("RS", "A2AR") else (5 if kind26 == "AR_PAD" else 4)
            out26 = torch.full((out_len26, ), -1.0)
            with patch.object(ctx_m.CcuContext, "get", return_value=c26), \
                 patch.object(torch.npu, "current_stream", side_effect=lambda: active_s[0]), \
                 patch.object(torch.npu, "Event", _LazyEvent26), \
                 patch.object(torch.npu, "Stream", _LazyStream26), \
                 patch.object(torch.npu, "stream", _select_s26), \
                 patch.object(torch.Tensor, "copy_", _queue_copy26), \
                 patch.object(torch.Tensor, "record_stream", _noop), \
                 patch.object(dist, "is_initialized", return_value=True), \
                 patch.object(dist, "all_gather_object", _mirror26), \
                 patch.object(dist, "get_world_size", return_value=2), \
                 patch.object(co_m, "_gm_a2av_self_copy_kernel", _GM26()):
                if kind26 == "AG":
                    wk26 = co_m.ccu_all_gather_into_tensor(out26, x26[:2], async_op=True)
                elif kind26 == "A2A":
                    wk26 = co_m.ccu_all_to_all_single(out26, x26, async_op=True)
                elif kind26 == "GM":
                    wk26 = co_m.ccu_all_to_all_v_gm(out26, x26, torch.tensor([0, 8, 0, 8, 8, 8]), async_op=True)
                elif kind26 in ("AR", "AR_PAD"):
                    wk26 = co_m.ccu_all_reduce(out26, x26, async_op=True)
                elif kind26 == "RS":
                    wk26 = co_m.ccu_reduce_scatter_tensor(out26, x26, async_op=True)
                else:
                    wk26 = co_m.ccu_all_to_all_reduce(out26, x26.view(2, 2), async_op=True)
                assert wk26 is not None
                if mode26 == "wait_other":
                    wk26.wait(cons26)
                    cons26.run()
                else:
                    wk26.synchronize()
                assert out26[:2].tolist() == [1.0, 2.0], (kind26, mode26, out26.tolist())

    # 2. Failed `launch_write_reduce` / `launch_p2p_multi` after CCU-stream self-copy retains `ccu_stream` workspace ownership
    def _queued_mm26(a, b, out):
        active_s[0].ops.append(lambda: orig_mm26(a, b, out=out))
        return out

    caller_r, ccu_r = _LazyStream26(1), _LazyStream26(2)
    active_s[0] = caller_r
    c_rt = object.__new__(ctx_m.CcuContext)
    c_rt.__dict__.update(
        world_size=2,
        rank=0,
        ordered_peers=[1],
        device="cpu",
        device_index=0,
        ccu_stream=ccu_r,
        parent_group=None,
        _workspaces={},
        _k_p2p_multi=1,
        _k_reduce_fp32=1,
        _entry_event=_LazyEvent26(),
        _sync_done_event=_LazyEvent26(),
        _acquire_event_pair=lambda: (_LazyEvent26(), 0),
        _make_work=lambda ev, ptr: ctx_m.CcuWork(ccu_r, ev),
        get_workspace=ctx_m.CcuContext.get_workspace.__get__(c_rt),
        _evict_workspace_buf=ctx_m.CcuContext._evict_workspace_buf.__get__(c_rt),
        mark_workspace_used=ctx_m.CcuContext.mark_workspace_used.__get__(c_rt),
        exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c_rt),
        validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c_rt),
        sync_entry_stream=ctx_m.CcuContext.sync_entry_stream.__get__(c_rt),
        record_completion=ctx_m.CcuContext.record_completion.__get__(c_rt),
        tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 42),
        write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
        launch_p2p_multi=_noop,
        launch_write_reduce=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected launch_write_reduce")),
    )
    with patch.object(ctx_m.CcuContext, "get", return_value=c_rt), \
         patch.object(torch.npu, "current_stream", side_effect=lambda: active_s[0]), \
         patch.object(torch.npu, "Event", _LazyEvent26), \
         patch.object(torch.npu, "Stream", _LazyStream26), \
         patch.object(torch.npu, "stream", _select_s26), \
         patch.object(torch.Tensor, "copy_", _queue_copy26), \
         patch.object(torch.Tensor, "record_stream", _noop), \
         patch.object(torch, "matmul", _queued_mm26), \
         patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "all_gather_object", _mirror26), \
         patch.object(dist, "get_world_size", return_value=2):
        out_r1 = torch.full((2, 2), -1.0)
        with pytest.raises(RuntimeError, match="injected launch_write_reduce"):
            ops_m.matmul_reduce_scatter(torch.ones(4, 2), torch.ones(2, 2), rs_output=out_r1, num_chunks=1)
        ws_full = next(iter(c_rt._workspaces.values()))
        assert int(ws_full._ccu_ws_last_stream) == 2
        c_rt.launch_write_reduce = _noop
        out_r2 = torch.full((2, 2), -2.0)
        ops_m.matmul_reduce_scatter(torch.ones(4, 2) * 9.0, torch.ones(2, 2), rs_output=out_r2, num_chunks=1)
        caller_r.run()
        ccu_r.run()
        assert out_r1[0, 0].item() == 2.0 and out_r2[0, 0].item() == 18.0

        # Padded `ccu_all_reduce` stage-1 launch failure also retains `ar_pad_in` and `ar_pad_shard` on `ccu_stream`
        c_rt._workspaces.clear()
        c_rt.launch_write_reduce = lambda *_a, **_kw: (_ for _ in
                                                       ()).throw(RuntimeError("injected pad launch_write_reduce"))
        with pytest.raises(RuntimeError, match="injected pad launch_write_reduce"):
            co_m.ccu_all_reduce(torch.empty(5), torch.ones(5))
        pad_streams = {k[0]: int(v._ccu_ws_last_stream) for k, v in c_rt._workspaces.items()}
        assert pad_streams == {"ar_pad_in": 2, "ar_pad_out": 0, "ar_pad_shard": 2}, pad_streams

    # 3. Mailbox status-pool `record_stream`, prelaunch failure rollback, and construction-time `record_stream` agreement
    src_txt26 = Path(__file__).read_text()
    ns26: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd26 in ast.walk(ast.parse(src_txt26)):
        if getattr(nd26, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt26, nd26)), ns26)
    _MockMbCtx = ns26["_MockMailboxCtx"]

    mb_launches: list = []
    mb_records: list[tuple[int, int]] = []

    def _on_mb_stream(t, s):
        mb_records.append((int(t.untyped_storage().data_ptr()), int(s.npu_stream)))

    with patch.object(torch.Tensor, "record_stream", _on_mb_stream):
        c_mb = _MockMbCtx(2)
        c_mb.device, c_mb.parent_group, c_mb.ccu_stream = "cpu", None, SimpleNamespace(npu_stream=2)
        c_mb.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
        c_mb.exchange_tensor_handles = lambda t, **_kw: [c_mb.tensor_ptr_and_token(t)] * 2
        c_mb.launch = lambda _h, args, **_kw: mb_launches.append(args)
        m_pool = mb_m.CcuPipelinedMailbox(c_mb, torch.ones(2), torch.zeros(2), num_local_slots=1)
        pool_ptr = int(m_pool._launch_status_pool.data_ptr())
        ctrl_ptr = int(m_pool.ctrl_tensor.data_ptr())
        m_pool.prelaunch(0, record_event=False)
        assert mb_launches[0][-1] == pool_ptr
        assert (pool_ptr, 2) in mb_records and (ctrl_ptr, 2) in mb_records
        weakref.ref(m_pool._launch_status_pool)
        del m_pool
        gc.collect()

    # Pre-dispatch failure inside `prelaunch` rolls back status slot, `_launch_seq`, and `dst_tensor._version`
    c_fail_mb = _MockMbCtx(2)
    c_fail_mb.device, c_fail_mb.parent_group, c_fail_mb.ccu_stream = "cpu", None, SimpleNamespace(npu_stream=2)
    c_fail_mb.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
    c_fail_mb.exchange_tensor_handles = lambda t, **_kw: [c_fail_mb.tensor_ptr_and_token(t)] * 2
    c_fail_mb.launch = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected mb launch fail"))
    m_rb = mb_m.CcuPipelinedMailbox(c_fail_mb, torch.ones(2), torch.zeros(2), num_local_slots=1)
    init_free = len(m_rb._free_status_slots)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="injected mb launch fail"):
            m_rb.prelaunch(0, record_event=False)
    assert m_rb._launch_seq == 0 and len(m_rb._free_status_slots) == init_free
    assert not m_rb._stage_status_owners and int(m_rb.dst_tensor._version) == 0

    # One-sided `record_stream` failure during mailbox setup (Stage 1 fixed buffers or Stage 4 meta buffers) strands 0 peers
    for fail_meta_only in (False, True):
        tls_mb = threading.local()
        gate_mb = threading.Barrier(2, timeout=2.5)
        ex_mb: list[list] = [[], []]
        n_mb_launches = [0, 0]
        rs_mb_cnt = [0, 0]

        def _gather_mb(dst, payload, group=None):
            rk = tls_mb.rk
            idx = len(ex_mb[rk])
            ex_mb[rk].append(payload)
            gate_mb.wait()
            dst[:] = [lst[idx] for lst in ex_mb]

        def _fail_mb_rs(_t, _s):
            rk = tls_mb.rk
            rs_mb_cnt[rk] += 1
            if rk == 0 and (not fail_meta_only or rs_mb_cnt[rk] == 7):
                raise RuntimeError("injected rank-0 record_stream failure")

        def _run_mb_rk(rk: int):
            tls_mb.rk = rk
            cm = _MockMbCtx(2)
            cm.rank, cm.ordered_peers = rk, [1 - rk]
            cm.device, cm.parent_group, cm.ccu_stream = "cpu", None, SimpleNamespace(npu_stream=2)
            cm.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
            cm.exchange_tensor_handles = ctx_m.CcuContext.exchange_tensor_handles.__get__(cm)
            cm.validate_collective_args = ctx_m.CcuContext.validate_collective_args.__get__(cm)
            cm.launch = lambda *_a, **_kw: n_mb_launches.__setitem__(rk, n_mb_launches[rk] + 1)
            try:
                mm = mb_m.CcuPipelinedMailbox(cm, torch.ones(2), torch.zeros(2), num_local_slots=1)
                mm.prelaunch(0, record_event=False)
                return "ok"
            except Exception as exc:
                return str(exc)

        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "all_gather_object", _gather_mb), \
             patch.object(torch.Tensor, "record_stream", _fail_mb_rs), \
             ThreadPoolExecutor(max_workers=2) as pool:
            rets_mb = list(pool.map(_run_mb_rk, (0, 1)))
        assert "injected rank-0 record_stream failure" in rets_mb[0]
        assert "Peer rank 0 failed" in rets_mb[1]
        assert n_mb_launches == [0, 0] and len(ex_mb[0]) == len(ex_mb[1])


def _check_round27_regressions() -> None:
    """Verify Round 27 native event-record commit, GM self-copy agreement, PyTorch 2.11 Dynamo fullgraph, explicit prelaunch rollback, event-pool atomicity, stream/split collective agreement, and MoE non-contiguous reshape."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    src_txt27 = Path(__file__).read_text()
    ns27: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd27 in ast.walk(ast.parse(src_txt27)):
        if getattr(nd27, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt27, nd27)), ns27)
    _MockMbCtx27 = ns27["_MockMailboxCtx"]

    # 1. Native `aclrtRecordEvent` failure after `HcommCcuKernelLaunch` marks `_ccu_launched=True` and commits dispatch state
    c_evfail = _MockMbCtx27(2)
    c_evfail.device, c_evfail.parent_group, c_evfail.ccu_stream = "cpu", None, SimpleNamespace(npu_stream=2)
    c_evfail.thread_handle = 3
    c_evfail._ccu_stream_ptr = 5
    c_evfail._events_since_flush = 0
    c_evfail._flush_host_task_queue = None
    c_evfail._has_c_record_event = True
    c_evfail._acquire_event_pair = lambda: (SimpleNamespace(npu_event=7), 7)
    c_evfail.ext.has_record_event = lambda: True

    def _fail_acl_rec(*_a):
        raise RuntimeError("aclrtRecordEvent failed with rc=17")

    c_evfail.ext.launch = _fail_acl_rec
    c_evfail.launch_and_record = ctx_m.CcuContext.launch_and_record.__get__(c_evfail)
    c_evfail.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
    c_evfail.exchange_tensor_handles = lambda t, **_kw: [c_evfail.tensor_ptr_and_token(t)] * 2
    with patch.object(torch.Tensor, "record_stream", lambda *_a: None):
        dst_ev = torch.nn.Parameter(torch.zeros(2))
        mb_ev = mb_m.CcuPipelinedMailbox(c_evfail, dst_ev, dst_ev, num_local_slots=1)
    ver_ev0 = int(dst_ev._version)
    free_ev0 = len(mb_ev._free_status_slots)
    with pytest.raises(RuntimeError, match="aclrtRecordEvent failed with rc=17") as ei_ev:
        mb_ev.prelaunch(0)
    assert bool(getattr(ei_ev.value, "_ccu_launched", False)) is True
    assert mb_ev._launch_seq == 1
    assert len(mb_ev._free_status_slots) == free_ev0 - 1
    assert 0 in mb_ev._stage_status_owners
    assert int(dst_ev._version) > ver_ev0

    # 2. Explicit `expected_epoch` prelaunch failure rolls back stage control override (tensor and `__setitem__`-only)
    c_st = _MockMbCtx27(2)
    c_st.device, c_st.parent_group, c_st.ccu_stream = "cpu", None, SimpleNamespace(npu_stream=2)
    c_st.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
    c_st.exchange_tensor_handles = lambda t, **_kw: [c_st.tensor_ptr_and_token(t)] * 2
    c_st.launch = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("pre-dispatch abort"))
    with patch.object(torch.Tensor, "record_stream", lambda *_a: None):
        mb_st = mb_m.CcuPipelinedMailbox(c_st, torch.ones(2), torch.zeros(2), num_local_slots=1, num_stages=2)
    with pytest.raises(RuntimeError, match="pre-dispatch abort"):
        mb_st.prelaunch(0, expected_epoch=100, record_event=False)
    assert int(mb_st.ctrl_tensor[0, mb_st.ctrl_stage_words - 1].item()) == 0
    assert mb_st._launch_seq == 0

    class _WriteOnlyCtrl:
        val = 0

        def __setitem__(self, _k, v):
            self.val = v

    wo_ctrl = _WriteOnlyCtrl()
    mb_st.ctrl_tensor = wo_ctrl  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="pre-dispatch abort"):
        mb_st.prelaunch(0, expected_epoch=100, record_event=False)
    assert wo_ctrl.val == 0

    # 3. `_reclaim_completed_events` preserves disjoint ownership when a subsequent `ev.query()` throws
    class _SeqEv:

        def __init__(self, seq):
            self._it = iter(seq)
            self.npu_event = id(self)

        def query(self):
            v = next(self._it)
            if v == "err":
                raise RuntimeError("injected event.query failure")
            return bool(v)

    ev_ok = _SeqEv([True, True])
    ev_flaky = _SeqEv(["err", False, False])
    ev_fresh = _SeqEv([False])
    c_pool = object.__new__(ctx_m.CcuContext)
    c_pool._flush_host_task_queue = None
    c_pool._free_events = []
    c_pool.ccu_stream = SimpleNamespace(npu_stream=2)
    c_pool._pending_event_recycle = [(ev_ok, 100, ()), (ev_flaky, 200, ())]
    with pytest.raises(RuntimeError, match="injected event.query failure"):
        c_pool._acquire_event_pair()
    assert c_pool._free_events == []
    assert [t[1] for t in c_pool._pending_event_recycle] == [100, 200]
    c_pool.ext = SimpleNamespace(has_record_event=lambda: True, launch=lambda *_a: True)
    c_pool.thread_handle = 1
    c_pool._ccu_stream_ptr = 1
    with patch.object(torch.npu, "Event", side_effect=lambda: ev_fresh):
        w_ev1 = c_pool.launch_and_record(1, ())
        w_ev2 = c_pool.launch_and_record(2, ())
    assert w_ev1.event is ev_ok and w_ev2.event is ev_fresh and (w_ev1.event is not w_ev2.event)

    # 4. `torch.compile(fullgraph=True, backend="eager")` captures all 6 functional wrappers without `callable()` graph breaks
    if hasattr(torch, "compile") and ops_m._HAS_TORCH_CUSTOM_OP:
        x_meta = torch.empty((4, 4), device="meta")
        tr_mod = sys.modules.get("triton")
        is_stub_triton = tr_mod is not None and not hasattr(tr_mod, "Config")
        saved_tr = {k: sys.modules.pop(k) for k in ("triton", "triton.language") if is_stub_triton and k in sys.modules}
        try:
            with patch.object(dist, "get_world_size", lambda: 2):
                for fn_nm, exp_sh in (
                    ("all_reduce", (4, 4)),
                    ("all_gather", (8, 4)),
                    ("reduce_scatter", (2, 4)),
                    ("all_to_all", (4, 4)),
                    ("allgather_matmul", (8, 4)),
                    ("matmul_reduce_scatter", (2, 4)),
                ):
                    fn_c = getattr(ops_m, fn_nm)
                    c_args = (x_meta, x_meta) if "matmul" in fn_nm else (x_meta, )
                    out_meta = torch.compile(fn_c, fullgraph=True, backend="eager")(*c_args)
                    assert tuple(out_meta.shape) == exp_sh, (fn_nm, out_meta.shape)
        finally:
            sys.modules.update(saved_tr)

    # 5. Two-rank collective agreement on GM self-copy JIT failure, `current_stream()` errors, invalid splits, and MoE combine OOM
    def _run_r27_pair(case27: str):
        tls27 = threading.local()
        gate27 = threading.Barrier(2, timeout=2.5)
        gathers27: list[list] = [[], []]
        launches27 = [0, 0]
        s_dummy = SimpleNamespace(npu_stream=1)

        def _gather27(dst, payload, group=None):
            rk = tls27.rk
            idx = len(gathers27[rk])
            gathers27[rk].append(payload)
            gate27.wait()
            dst[:] = [lst[idx] for lst in gathers27]

        def _cur_stream27():
            rk = getattr(tls27, "rk", 0)
            if rk == 0 and getattr(tls27, "fail_stream", False):
                tls27.fail_stream = False
                raise RuntimeError("stream lookup failed")
            return s_dummy

        class _JitSelfCopy27:

            def __getitem__(self, _grid):

                def _run(*_a, **_kw):
                    if tls27.rk == 0 and case27 == "gm_jit":
                        raise RuntimeError("self-copy compile failed")

                return _run

        orig_contig27 = torch.Tensor.contiguous

        def _contig27(self_t, *a, **kw):
            if getattr(tls27, "rk", -1) == 0 and case27 == "moe_oom" and not self_t.is_contiguous():
                raise torch.OutOfMemoryError("moe reshape contiguous OOM")
            return orig_contig27(self_t, *a, **kw)

        def _worker27(rk: int):
            tls27.rk = rk
            tls27.fail_stream = case27 in ("ag_stream", "rs_stream")
            c27 = object.__new__(ctx_m.CcuContext)
            c27.__dict__.update(
                world_size=2,
                rank=rk,
                ordered_peers=[1 - rk],
                device="cpu",
                device_index=0,
                ccu_stream=s_dummy,
                parent_group=None,
                _workspaces={},
                _k_p2p_multi=1,
                _k_reduce_fp32=1,
                _k_gm_a2av=1,
                tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 55),
                write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
                exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c27),
                validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c27),
                get_workspace=ctx_m.CcuContext.get_workspace.__get__(c27),
                mark_workspace_used=lambda *_a, **_kw: None,
                record_completion=lambda *_a: SimpleNamespace(wait=lambda *_w: None),
                launch_gm_a2av=lambda *_a, **_kw: launches27.__setitem__(rk, launches27[rk] + 1),
                launch_p2p_multi=lambda *_a, **_kw: launches27.__setitem__(rk, launches27[rk] + 1),
                launch_write_reduce=lambda *_a, **_kw: launches27.__setitem__(rk, launches27[rk] + 1),
            )
            tls27.ctx = c27
            a27 = torch.tensor([1.0, 2.0])
            b27 = torch.zeros(2)
            d27 = torch.tensor([[0, 4], [4 * rk, 4 * rk], [4, 4]], dtype=torch.int64)
            try:
                if case27 in ("gm_ok", "gm_jit"):
                    co_m.ccu_all_to_all_v_gm(b27, a27, d27)
                elif case27 == "ag_stream":
                    ops_m.allgather_matmul(torch.ones(4, 4), torch.eye(4), ag_buffer=torch.empty(8, 4))
                elif case27 == "rs_stream":
                    ops_m.matmul_reduce_scatter(torch.ones(4, 4), torch.eye(4), num_chunks=1)
                elif case27 == "split_none":
                    ops_m.all_to_all(a27, [1, 1], [None, 1] if rk == 0 else [1, 1])  # type: ignore[list-item]
                elif case27 == "split_bool":
                    co_m.ccu_all_to_all_single(b27, a27, [1, 1], [True, 1] if rk == 0 else [1, 1])
                elif case27 in ("moe_nc_ok", "moe_oom"):
                    x_nc = torch.arange(12, dtype=torch.float32).view(4, 3).T
                    if case27 == "moe_oom":
                        x_nc = torch.arange(24, dtype=torch.float32).view(4, 6)[::2, :]
                        assert not x_nc.reshape((2, 2, 3)).is_contiguous()
                    y_nc = torch.empty((2, 3), dtype=torch.float32)
                    sh_out, comb_out = ops_m.moe_shared_expert_overlap(
                        lambda: torch.tensor(5.0),
                        x_nc,
                        y_nc,
                        combine_reduce=True,
                    )
                    if case27 == "moe_nc_ok" and rk == 0:
                        assert float(sh_out.item()) == 5.0
                        assert comb_out.tolist() == [[0.0, 3.0, 6.0], [9.0, 1.0, 4.0]]
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls27.ctx), \
             patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", lambda *_a, **_kw: 2), \
             patch.object(dist, "all_gather_object", _gather27), \
             patch.object(co_m, "_gm_a2av_self_copy_kernel", _JitSelfCopy27()), \
             patch.object(torch.npu, "current_stream", _cur_stream27), \
             patch.object(torch.Tensor, "record_stream", lambda *_a, **_kw: None), \
             patch.object(torch.Tensor, "contiguous", _contig27), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res27 = list(pool.map(_worker27, (0, 1)))
        return res27, [len(g) for g in gathers27], launches27

    assert _run_r27_pair("gm_ok") == (["ok", "ok"], [2, 2], [1, 1])
    assert _run_r27_pair("gm_jit") == (["RuntimeError", "RuntimeError"], [2, 2], [0, 0])
    assert _run_r27_pair("ag_stream") == (["RuntimeError", "RuntimeError"], [1, 1], [0, 0])
    assert _run_r27_pair("rs_stream") == (["RuntimeError", "RuntimeError"], [1, 1], [0, 0])
    assert _run_r27_pair("split_none") == (["TypeError", "TypeError"], [1, 1], [0, 0])
    assert _run_r27_pair("split_bool") == (["TypeError", "TypeError"], [1, 1], [0, 0])
    assert _run_r27_pair("moe_nc_ok") == (["ok", "ok"], [1, 1], [1, 1])
    assert _run_r27_pair("moe_oom") == (["OutOfMemoryError", "OutOfMemoryError"], [1, 1], [0, 0])


def _check_round28_regressions() -> None:
    """Verify Round 28 MoE combine DLPack parent version tracking, flush/stream-safe expected_epoch rollback, pre-dispatch _make_work construction, fractional split rejection, and GEMM scalar range agreement."""
    import ast
    from concurrent.futures import ThreadPoolExecutor
    import contextlib
    from importlib import import_module
    import textwrap
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    src_txt28 = Path(__file__).read_text()
    ns28: dict = {"ccu": ccu, "pytest": pytest, "torch": torch}
    for nd28 in ast.walk(ast.parse(src_txt28)):
        if getattr(nd28, "name", "") in {"_RecordingMockExt", "_MockMailboxCtx"}:
            exec(textwrap.dedent(ast.get_source_segment(src_txt28, nd28)), ns28)
    _MockMbCtx28 = ns28["_MockMailboxCtx"]

    # 1. `_make_work` failure after dispatch marks `_ccu_launched=True`, advances `_launch_seq`, and isolates in-flight status slot
    seen_woom: list[tuple[int, int]] = []
    c_woom = object.__new__(ctx_m.CcuContext)
    c_woom.ext = SimpleNamespace(
        has_record_event=lambda: True,
        launch=lambda *_a: (seen_woom.append((_a[2][-1], _a[2][-3])) or True),
    )
    c_woom._make_work = lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("work creation failed"))
    c_woom._events_since_flush = 0
    c_woom.ccu_stream = c_woom._ccu_stream_ptr = 1
    c_woom.thread_handle = 1
    c_woom._free_events = [(1, 2), (3, 4)]
    c_woom._pending_event_recycle = []
    mb_woom = object.__new__(mb_m.CcuPipelinedMailbox)
    mb_woom.ctx = c_woom
    mb_woom.num_stages = mb_woom.stages_per_launch = 1
    mb_woom._launch_status_pool = [1234]  # type: ignore[assignment]
    mb_woom._free_status_slots = [0]
    mb_woom._launch_status_base_ptr = 700
    mb_woom._err_meta_ptr = 710
    mb_woom._launch_seq = 0
    mb_woom._err_ring_slots = 64
    mb_woom._peer_err_base_ptr = 800
    mb_woom._peer_err_tok = 4
    mb_woom._stage_args = [(0, )]
    mb_woom._kernel_handle = 321
    mb_woom._stage_status_owners = {}
    for step_w in range(2):
        with pytest.raises(MemoryError, match="work creation failed") as ei_w:
            mb_woom.prelaunch(0)
        assert bool(getattr(ei_w.value, "_ccu_launched", False)) is True
        assert mb_woom._launch_seq == step_w + 1
    assert seen_woom == [(700, 0), (708, 64)]
    assert len(c_woom._pending_event_recycle) == 2

    # 2. Explicit `expected_epoch` rollback survives `_flush_host_task_queue` exceptions and caller/ccu stream interleaving
    c_ff = _MockMbCtx28(2)
    c_ff.device, c_ff.parent_group, c_ff.ccu_stream = "cpu", None, SimpleNamespace(npu_stream=2)
    c_ff.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
    c_ff.exchange_tensor_handles = lambda t, **_kw: [c_ff.tensor_ptr_and_token(t)] * 2
    with patch.object(torch.Tensor, "record_stream", lambda *_a: None):
        mb_ff = mb_m.CcuPipelinedMailbox(c_ff, torch.ones(2), torch.zeros(2), num_local_slots=1)

    def _fail_flush_once(_dev):
        c_ff._flush_host_task_queue = None
        raise RuntimeError("host task drain failed after stage-gen write")

    c_ff._flush_host_task_queue = _fail_flush_once
    c_ff.launch = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("before launch"))
    with pytest.raises(RuntimeError, match="host task drain failed"):
        mb_ff.prelaunch(0, record_event=False, expected_epoch=100)
    assert int(mb_ff.ctrl_tensor[0, mb_ff.ctrl_stage_words - 1].item()) == 0
    assert mb_ff._launch_seq == 0

    class _DefStream28:

        def __init__(self):
            self.pending: list = []

        def drain(self):
            while self.pending:
                self.pending.pop(0)()

    s_cal28, s_ccu28 = _DefStream28(), _DefStream28()
    act28 = [s_cal28]

    @contextlib.contextmanager
    def _stream_ctx28(st):
        prev = act28[0]
        act28[0] = st
        try:
            yield
        finally:
            act28[0] = prev

    class _DefCtrl28:
        val = 0

        def __getitem__(self, _k):
            return self

        def __setitem__(self, _k, v):

            def _wr():
                self.val = v.val if isinstance(v, _DefCtrl28) else int(v)

            act28[0].pending.append(_wr)

        def clone(self):
            cp = _DefCtrl28()
            act28[0].pending.append(lambda: setattr(cp, "val", self.val))
            return cp

    c_rc = SimpleNamespace(
        ccu_stream=s_ccu28,
        device_index=0,
        _flush_host_task_queue=lambda _d: act28[0].drain(),
        launch=lambda *_a, **_kw: (s_cal28.drain(), (_ for _ in ()).throw(RuntimeError("before dispatch"))),
    )
    mb_rc = object.__new__(mb_m.CcuPipelinedMailbox)
    mb_rc.__dict__.update(
        ctx=c_rc,
        num_stages=4,
        stages_per_launch=1,
        ctrl_stage_words=136,
        ctrl_tensor=_DefCtrl28(),
        _launch_status_pool=[1],
        _launch_status_base_ptr=10,
        _free_status_slots=[0],
        _err_meta_ptr=32,
        _peer_err_base_ptr=111,
        _peer_err_tok=555,
        _err_ring_slots=64,
        _launch_seq=0,
        _kernel_handle=1,
        _stage_args=[()],
        _stage_status_owners={},
    )
    with patch.object(torch.npu, "stream", _stream_ctx28), patch.object(torch.npu, "Stream", _DefStream28):
        with pytest.raises(RuntimeError, match="before dispatch"):
            mb_rc.prelaunch(0, expected_epoch=100, record_event=False)
    assert mb_rc.ctrl_tensor.val == 0 and mb_rc._launch_seq == 0 and mb_rc._free_status_slots == [0]

    # 3. Two-rank collective checks: MoE combine DLPack parent `_version`, fractional splits, `overlap_threshold`, and `num_chunks`
    def _run_r28_pair(case28: str):
        tls28 = threading.local()
        gate28 = threading.Barrier(2, timeout=2.5)
        gathers28: list[list] = [[], []]
        launches28 = [0, 0]
        s_dum28 = SimpleNamespace(npu_stream=1)

        def _gather28(dst, payload, group=None):
            rk = tls28.rk
            idx = len(gathers28[rk])
            gathers28[rk].append(payload)
            gate28.wait()
            dst[:] = [lst[idx] for lst in gathers28]

        def _worker28(rk: int):
            tls28.rk = rk
            c28 = object.__new__(ctx_m.CcuContext)
            c28.__dict__.update(
                world_size=2,
                rank=rk,
                ordered_peers=[1 - rk],
                device="cpu",
                device_index=0,
                ccu_stream=s_dum28,
                parent_group=None,
                _workspaces={},
                _k_p2p_multi=1,
                _k_reduce_fp32=1,
                _k_gm_a2av=1,
                tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 55),
                write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
                exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c28),
                validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c28),
                get_workspace=ctx_m.CcuContext.get_workspace.__get__(c28),
                mark_workspace_used=lambda *_a, **_kw: None,
                record_completion=lambda *_a: SimpleNamespace(wait=lambda *_w: None),
                launch_gm_a2av=lambda *_a, **_kw: launches28.__setitem__(rk, launches28[rk] + 1),
                launch_p2p_multi=lambda *_a, **_kw: launches28.__setitem__(rk, launches28[rk] + 1),
                launch_write_reduce=lambda *_a, **_kw: launches28.__setitem__(rk, launches28[rk] + 1),
            )
            tls28.ctx = c28
            x28, w28 = torch.ones(4, 4), torch.eye(4)
            a28, b28 = torch.tensor([1.0, 2.0]), torch.zeros(2)
            try:
                if case28 == "moe_alias":
                    p28 = torch.nn.Parameter(torch.arange(30.0, dtype=torch.float32).view(5, 6))
                    saved28 = p28.square().sum()
                    send28 = p28[:4:2]
                    recv28 = torch.from_dlpack(p28.detach()[4:].view(2, 3))
                    with torch.no_grad():
                        ops_m.moe_shared_expert_overlap(lambda: torch.zeros(()), send28, recv28, combine_reduce=True)
                    assert int(p28._version) >= 1
                    saved28.backward()
                elif case28 == "frac_split":
                    co_m.ccu_all_to_all_single(b28, a28, [0, 1] if rk == 0 else [1, 1],
                                               [-0.5, 1.75] if rk == 0 else [1, 1])  # type: ignore[list-item]
                elif case28 == "frac_func_a2a":
                    ops_m.all_to_all(a28, [-0.5, 1.75] if rk == 0 else [1, 1], [1, 1])  # type: ignore[list-item]
                elif case28 == "ag_inf_thresh":
                    ops_m.allgather_matmul(x28, w28, ag_buffer=torch.empty(8, 4),
                                           overlap_threshold=float("inf") if rk == 0 else 1)  # type: ignore[arg-type]
                elif case28 == "ag_bool_thresh":
                    ops_m.allgather_matmul(x28, w28, overlap_threshold=True if rk == 0 else 1)  # type: ignore[arg-type]
                elif case28 == "rs_overflow_chunks":
                    ops_m.matmul_reduce_scatter(x28, w28, num_chunks=(1 << 63) if rk == 0 else 1)
                elif case28 == "rs_str_chunks":
                    ops_m.matmul_reduce_scatter(x28, w28, num_chunks="foo" if rk == 0 else 1)  # type: ignore[arg-type]
                elif case28 == "rs_direct_str_chunks":
                    ops_m.matmul_reduce_scatter(x28, w28, rs_output=torch.empty(2, 4),
                                                num_chunks="foo" if rk == 0 else 1)  # type: ignore[arg-type]
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls28.ctx), \
             patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", lambda *_a, **_kw: 2), \
             patch.object(dist, "all_gather_object", _gather28), \
             patch.object(torch.npu, "current_stream", lambda: s_dum28), \
             patch.object(torch.Tensor, "record_stream", lambda *_a, **_kw: None), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res28 = list(pool.map(_worker28, (0, 1)))
        return res28, [len(g) for g in gathers28], launches28

    tr_mod28 = sys.modules.get("triton")
    is_stub_tr28 = tr_mod28 is not None and not hasattr(tr_mod28, "Config")
    saved_tr28 = {k: sys.modules.pop(k) for k in ("triton", "triton.language") if is_stub_tr28 and k in sys.modules}
    try:
        assert _run_r28_pair("moe_alias") == (["RuntimeError", "RuntimeError"], [1, 1], [1, 1])
        assert _run_r28_pair("frac_split") == (["TypeError", "TypeError"], [1, 1], [0, 0])
        assert _run_r28_pair("frac_func_a2a") == (["TypeError", "TypeError"], [1, 1], [0, 0])
        assert _run_r28_pair("ag_inf_thresh") == (["OverflowError", "OverflowError"], [1, 1], [0, 0])
        assert _run_r28_pair("ag_bool_thresh") == (["TypeError", "TypeError"], [1, 1], [0, 0])
        assert _run_r28_pair("rs_overflow_chunks") == (["OverflowError", "OverflowError"], [1, 1], [0, 0])
        assert _run_r28_pair("rs_str_chunks") == (["TypeError", "TypeError"], [1, 1], [0, 0])
        assert _run_r28_pair("rs_direct_str_chunks") == (["TypeError", "TypeError"], [1, 1], [0, 0])
    finally:
        sys.modules.update(saved_tr28)


def _check_round29_regressions(pair_interp_fn=None) -> None:
    """Verify Round 29 collective self-copy & GM-staging agreement, atomic split-mailbox preflight & partial-launch quarantine, monotonic same-stage explicit/timeout epoch floors, async/sync external DLPack storage retention, stage descriptor reset, lazy parameter agreement, CcuWork shallow-copy lease sharing, and zero-D2H GM version contract."""
    from concurrent.futures import ThreadPoolExecutor
    import contextlib
    import copy
    import gc
    from importlib import import_module
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import weakref
    import numpy as np

    co_m = import_module(".collectives", ccu.__name__)
    ctx_m = import_module(".context", ccu.__name__)
    mb_m = import_module(".mailbox", ccu.__name__)
    ops_m = import_module(".ops", ccu.__name__)

    # 1. CcuWork shallow-copy (`copy.copy`) shares one single-fire finalizer lease
    c_cp = object.__new__(ctx_m.CcuContext)
    c_cp._free_events = []
    c_cp._pending_event_recycle = []
    c_cp._flush_host_task_queue = None
    c_cp.ccu_stream = SimpleNamespace(npu_stream=1)
    w_cp = c_cp._make_work(SimpleNamespace(query=lambda: True, npu_event=19), 19)
    other_cp = copy.copy(w_cp)
    s_wait_cp = SimpleNamespace(npu_stream=7, wait_event=lambda *_a: None)
    other_cp.wait(s_wait_cp)
    del other_cp
    gc.collect()
    c_cp._reclaim_completed_events()
    assert not any(w_cp.event is ev for ev, _ in c_cp._free_events)
    del w_cp
    gc.collect()
    c_cp._reclaim_completed_events()
    assert [p for _, p in c_cp._free_events] == [19]

    # 2. External / DLPack `untyped_storage()` retention through async work, early `del work`, and `async_op=False`
    ev_done = [False]
    c_lp = object.__new__(ctx_m.CcuContext)
    c_lp.__dict__.update(
        world_size=2,
        rank=0,
        ordered_peers=[1],
        device="cpu",
        device_index=0,
        ccu_stream=SimpleNamespace(npu_stream=2, wait_event=lambda *_a: None),
        parent_group=None,
        _workspaces={},
        _k_p2p_multi=1,
        tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 12),
        launch_p2p_multi=lambda *_a, **_kw: None,
        sync_entry_stream=lambda *_a: None,
        _sync_done_event=SimpleNamespace(record=lambda *_a: None, query=lambda: ev_done[0]),
        _free_events=[],
        _pending_event_recycle=[],
        _staged_dma_storages=[],
        _sync_inflight_storages=(),
        _events_since_flush=0,
    )

    def _gather_lp(out_l, payload, group=None):
        out_l[:] = [payload, payload]
        if isinstance(payload, tuple) and len(payload) == 8:
            out_l[1] = ([0, 1], [0, 1], *payload[2:])

    s_caller_lp = SimpleNamespace(npu_stream=1, wait_event=lambda *_a: None)
    with patch.object(ctx_m.CcuContext, "get", return_value=c_lp), \
         patch.object(torch.npu, "current_stream", return_value=s_caller_lp), \
         patch.object(torch.npu, "Event", side_effect=lambda: SimpleNamespace(record=lambda *_a: None, query=lambda: ev_done[0])), \
         patch.object(torch.Tensor, "record_stream", lambda *_a: None), \
         patch.object(dist, "is_initialized", return_value=True), \
         patch.object(dist, "all_gather_object", _gather_lp):
        y_lp = torch.empty(1, 8)
        base_lp = np.ones((1, 8), dtype=np.float32)
        ref_lp = weakref.ref(base_lp)
        src_lp = torch.from_dlpack(base_lp)
        del base_lp
        work_lp = co_m.ccu_all_to_all_single(y_lp, src_lp, [1, 0], [1, 0], async_op=True)
        del src_lp
        gc.collect()
        assert ref_lp() is not None and not work_lp.event.query()
        # Dropping `work_lp` early before hardware completion must STILL retain DLPack backing memory
        del work_lp
        gc.collect()
        c_lp._reclaim_completed_events()
        assert ref_lp() is not None
        # Once device completion occurs, reclaiming events releases the external storage cleanly
        ev_done[0] = True
        c_lp._reclaim_completed_events()
        gc.collect()
        assert ref_lp() is None

        # `async_op=False` must also keep external DLPack storage alive while `ccu_stream` is in flight
        ev_done[0] = False
        base_sync = np.ones((1, 8), dtype=np.float32)
        ref_sync = weakref.ref(base_sync)
        src_sync = torch.from_dlpack(base_sync)
        del base_sync
        co_m.ccu_all_to_all_single(y_lp, src_sync, [1, 0], [1, 0], async_op=False)
        del src_sync
        gc.collect()
        assert ref_sync() is not None
        ev_done[0] = True
        c_lp._reclaim_completed_events()
        gc.collect()
        assert ref_sync() is None

    # 3. Split mailbox pre-reserves completion resources before subprogram 0 and quarantines partial failures
    for sp_mode in ("flush", "acquire", "partial", "ev_record", "c_ev_record", "ok"):
        c_sp = _MockMailboxCtx(2)
        c_sp.device, c_sp.parent_group = "cpu", None
        c_sp.ccu_stream = SimpleNamespace(npu_stream=2)
        c_sp.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
        c_sp.exchange_tensor_handles = lambda t, **_kw: [(int(t.data_ptr()), 1)] * 2
        c_sp.launch = ctx_m.CcuContext.launch.__get__(c_sp)
        c_sp.launch_and_record = ctx_m.CcuContext.launch_and_record.__get__(c_sp)
        c_sp._make_work = ctx_m.CcuContext._make_work.__get__(c_sp)
        c_sp._acquire_event_pair = ctx_m.CcuContext._acquire_event_pair.__get__(c_sp)
        c_sp._reclaim_completed_events = ctx_m.CcuContext._reclaim_completed_events.__get__(c_sp)
        rec_should_fail = sp_mode == "ev_record"

        def _rec_ev(*_a):
            if rec_should_fail:
                raise RuntimeError("mid-launch event.record failed")

        c_sp._free_events = [(SimpleNamespace(npu_event=9, record=_rec_ev), 9)]
        c_sp._pending_event_recycle = []
        c_sp._events_since_flush = 63
        mb_sp = mb_m.CcuPipelinedMailbox(c_sp, torch.ones(2), torch.zeros(2), num_local_slots=1, _force_split=True)
        assert isinstance(mb_sp._kernel_handle, tuple) and len(mb_sp._kernel_handle) >= 3
        if sp_mode == "flush":
            c_sp._flush_host_task_queue = lambda *_a: (_ for _ in ()).throw(RuntimeError("64th drain failed"))
        elif sp_mode == "acquire":
            c_sp._free_events = []
            c_sp._pending_event_recycle = [(
                SimpleNamespace(npu_event=9, query=lambda: (_ for _ in ()).throw(RuntimeError("query failed"))),
                9,
                (),
            )]
        elif sp_mode == "partial":
            orig_ext_launch = c_sp.ext.launch

            def _partial_launch(th, kh, ka, *extra):
                if kh == mb_sp._kernel_handle[-1]:
                    raise RuntimeError("final subprogram HcommCcuKernelLaunch failed")
                return orig_ext_launch(th, kh, ka, *extra)

            c_sp.ext.launch = _partial_launch
        elif sp_mode == "ev_record":
            c_sp.ext.has_record_event = lambda: False
        elif sp_mode == "c_ev_record":
            orig_ext_launch_c = c_sp.ext.launch

            def _c_rec_fail(th, kh, ka, *extra):
                orig_ext_launch_c(th, kh, ka)
                if extra and extra[0]:
                    err_c = RuntimeError("aclrtRecordEvent failed after launch")
                    setattr(err_c, "_ccu_launched", True)
                    raise err_c
                return False

            c_sp.ext.launch = _c_rec_fail

        if sp_mode in ("flush", "acquire"):
            with pytest.raises(RuntimeError):
                mb_sp.prelaunch(0)
            assert c_sp.ext.launches == [] and mb_sp._launch_seq == 0 and 0 not in mb_sp._stage_status_owners
            with pytest.raises(RuntimeError, match="no committed launch"):
                mb_sp.check_stage_status(0)
        elif sp_mode == "partial":
            with pytest.raises(RuntimeError) as exc_pt:
                mb_sp.prelaunch(0)
            assert getattr(exc_pt.value, "_ccu_launched", False) is True
            assert [it[1] for it in c_sp.ext.launches] == list(mb_sp._kernel_handle[:-1])
            with pytest.raises(RuntimeError, match="Incomplete split CCU mailbox launch"):
                mb_sp.check_stage_status(0)
            with pytest.raises(RuntimeError, match="cannot be reused after an incomplete split launch"):
                mb_sp.prelaunch(0)
        elif sp_mode in ("ev_record", "c_ev_record"):
            with pytest.raises(RuntimeError) as exc_er:
                mb_sp.prelaunch(0)
            assert getattr(exc_er.value, "_ccu_launched", False) is True
            # Final subprogram (status store + completion barrier) MUST still have been submitted
            assert [it[1] for it in c_sp.ext.launches] == list(mb_sp._kernel_handle)
        else:
            w_ok = mb_sp.prelaunch(0)
            assert w_ok is not None and [it[1] for it in c_sp.ext.launches] == list(mb_sp._kernel_handle)

    # 4. `reset_stage_descriptors` scrubs pending untagged descriptors while preserving packed config & epoch history
    c_rsd = _MockMailboxCtx(2)
    c_rsd.device, c_rsd.parent_group = "cpu", None
    c_rsd.ccu_stream = SimpleNamespace(npu_stream=2)
    c_rsd.tensor_ptr_and_token = lambda t: (int(t.data_ptr()), 1)
    c_rsd.exchange_tensor_handles = lambda t, **_kw: [(int(t.data_ptr()), 1)] * 2
    mb_rsd = mb_m.CcuPipelinedMailbox(c_rsd, torch.ones(4), torch.zeros(4), num_local_slots=2)
    saved_meta4 = int(mb_rsd.ctrl_tensor[0, 4].item())
    csw_rsd = mb_rsd.ctrl_stage_words
    mb_rsd.ctrl_tensor[0, 0] = 1
    mb_rsd.ctrl_tensor[0, 5] = 4
    mb_rsd.ctrl_tensor[0, 8:16] = torch.tensor([0, 0, 16, -2, 64, 64, 24, -2], dtype=torch.int64)
    mb_rsd.ctrl_tensor[0, csw_rsd - 4] = -5
    mb_rsd.ctrl_tensor[0, csw_rsd - 2] = -5
    mb_rsd.reset_stage_descriptors(0)
    assert int(mb_rsd.ctrl_tensor[0, 4].item()) == saved_meta4
    assert mb_rsd.ctrl_tensor[0, 8:16].tolist() == [0] * 8
    assert int(mb_rsd.ctrl_tensor[0, csw_rsd - 4].item()) == -5
    assert int(mb_rsd.ctrl_tensor[0, csw_rsd - 2].item()) == -5

    # 5. Monotonic same-stage explicit `expected_epoch` floor (`1`, `5`, `INT64_MAX`) & lower explicit timeout recovery
    mask64 = (1 << 64) - 1
    max_i64 = (1 << 63) - 1
    for chk29 in (1, 2):
        for split29 in (False, True):
            c_m29 = _MockMailboxCtx(2)
            if chk29 == 1:
                kh29 = mb_m.CcuPipelinedMailbox._register_sidecar_kernel(c_m29, 1, 72, 136, False, True,
                                                                         spin_timeout_iters=2, track_peer_status=True,
                                                                         force_split=split29)
            else:
                kh29 = mb_m.CcuPipelinedMailbox._register_chunked_kernel(c_m29, 2, True, True, spin_timeout_iters=2,
                                                                         track_peer_status=True, force_split=split29)
            assert isinstance(kh29, tuple) if split29 else isinstance(kh29, int)
            ops_m29 = c_m29.ext.ops

            def _mk_s29(mode_v: int, seed_v: int = 1) -> dict:
                return {
                    "seq": 0,
                    "mem": {
                        500_000 + mb_m._ERR_GEN_BYTE_OFF: (-seed_v) & mask64,
                        500_000 + mb_m._ERR_INIT_SEED_BYTE_OFF: (-seed_v) & mask64,
                        500_000 + mb_m._ERR_EPOCH_MODE_BYTE_OFF: mode_v,
                        600_000: 800_000,
                        600_008: 7,
                    },
                }

            def _prep29(st: dict, stg: int, cmt=None, exp=None):
                m = st["mem"]
                sq = st["seq"]
                st["seq"] = sq + 1
                cb = 100_000 + stg * 136 * 8
                rb = 400_000 + stg * 256
                cur_e = (sq % 64) * 64
                clr_e = ((sq + 32) % 64) * 64
                for wi in range(12):
                    m[cb + wi * 8] = 0
                for wi in range(72, 84):
                    m[cb + wi * 8] = 0
                m[cb + 32] = (1 << 32) | 72
                m[cb + 48] = 2 if chk29 == 2 else 0
                if exp is not None:
                    m[cb + 135 * 8] = (-exp) & mask64
                if cmt is not None:
                    m[cb] = 1
                    m[cb + 8] = cmt & mask64
                    m[cb + 16] = (-cmt) & mask64
                    m[cb + 72 * 8] = cmt & mask64
                    m[cb + 64] = 0
                    m[cb + 72] = 0
                    m[cb + 80] = 16
                    if chk29 == 1:
                        m[cb + 88] = cmt & mask64
                    else:
                        m[cb + 88] = 16
                        m[cb + 80 * 8] = cmt & mask64
                ka = ([cb, 200_000, 1, 2, 300_000, 3, rb, 4, 500_000, 5, 600_000, cur_e, clr_e, 700_000]
                      if chk29 == 1 else [cb, 200_000, 1, rb, 300_000, 3, 500_000, 5, 600_000, cur_e, clr_e, 700_000])
                return ka, rb

            def _step29(sa: dict, sb: dict, stg: int, ca=None, cb_v=None, ea=None, eb=None, _ops29=ops_m29):
                kaa, rba = _prep29(sa, stg, ca, ea)
                kab, rbb = _prep29(sb, stg, cb_v, eb)
                assert pair_interp_fn is not None
                dma_a, dma_b = pair_interp_fn(_ops29, kaa, sa["mem"], _ops29, kab, sb["mem"])
                pa = sum(nb for _, d, nb in dma_a if 300_000 <= d < 400_000)
                pb = sum(nb for _, d, nb in dma_b if 300_000 <= d < 400_000)
                ra = mb_m._u64_to_i64(sa["mem"].get(rba, 0))
                rb_o = mb_m._u64_to_i64(sb["mem"].get(rbb, 0))
                return (sa["mem"][700_000], ra, pa), (sb["mem"][700_000], rb_o, pb)

            pay29 = 16 * chk29
            for mode29 in (mb_m._EPOCH_MODE_AUTO, mb_m._EPOCH_MODE_GLOBAL, mb_m._EPOCH_MODE_PER_STAGE):
                for ep29 in (1, 5, max_i64):
                    for later29 in (None, ep29):
                        sa29, sb29 = _mk_s29(mode29, 1), _mk_s29(mode29, 1)
                        assert _step29(sa29, sb29, 0, ep29, ep29) == ((0, ep29, pay29), (0, ep29, pay29))
                        r2_a, r2_b = _step29(sa29, sb29, 0, ep29, ep29, later29, later29)
                        assert r2_a[0] == 2 and r2_a[2] == 0 and r2_b[0] == 2 and r2_b[2] == 0
                # Lower explicit timeout (`2`) after success at `5` must preserve `stage_prev = 5` and reject implicit `5`
                sa_rc, sb_rc = _mk_s29(mode29, 1), _mk_s29(mode29, 1)
                assert _step29(sa_rc, sb_rc, 0, 5, 5) == ((0, 5, pay29), (0, 5, pay29))
                assert _step29(sa_rc, sb_rc, 0, None, None, 2, 2) == ((2, -2, 0), (2, -2, 0))
                r3_a, r3_b = _step29(sa_rc, sb_rc, 0, 5, 5)
                assert r3_a[0] == 2 and r3_a[2] == 0 and r3_b[0] == 2 and r3_b[2] == 0
                # Untouched stage 1 still accepts a lower explicit start (`1`) after `initial_epoch=10`
                sa_ut, sb_ut = _mk_s29(mode29, 10), _mk_s29(mode29, 10)
                assert _step29(sa_ut, sb_ut, 1, 1, 1, 1, 1) == ((0, 1, pay29), (0, 1, pay29))

    # 6. Collective self-copy OOM, GM peer-arg staging failure, `UninitializedParameter`, and zero-D2H GM `_version`
    tls29 = threading.local()
    s_caller29 = SimpleNamespace(npu_stream=1, wait_event=lambda *_a: None)
    s_ccu29 = SimpleNamespace(npu_stream=2, wait_event=lambda *_a: None, synchronize=lambda: None)
    orig_copy29 = torch.Tensor.copy_
    oom_cls29 = getattr(torch, "OutOfMemoryError", RuntimeError)

    def _run_r29_pair(case29: str):
        gate29 = threading.Barrier(2, timeout=5.0)
        gathers29: list[list] = [[], []]
        launches29 = [0, 0]
        joined29 = [0, 0]

        def _gather29(dst, payload, group=None):
            rk = tls29.rk
            idx = len(gathers29[rk])
            gathers29[rk].append(payload)
            gate29.wait()
            dst[:] = [lst[idx] for lst in gathers29]

        def _copy_hook29(self, *args, **kwargs):
            rk = getattr(tls29, "rk", -1)
            if getattr(tls29, "fail_copy", False) and rk == 0 and self.dtype == torch.float32:
                raise oom_cls29("injected self-copy OOM")
            return orig_copy29(self, *args, **kwargs)

        def _worker29(rk: int):
            tls29.rk = rk
            tls29.fail_copy = case29.startswith("copy_")
            c29 = object.__new__(ctx_m.CcuContext)
            c29.__dict__.update(
                world_size=2,
                rank=rk,
                ordered_peers=[1 - rk],
                device="cpu",
                device_index=0,
                ccu_stream=s_ccu29,
                parent_group=None,
                _workspaces={},
                _k_p2p_multi=1,
                _k_reduce_fp32=1,
                _k_gm_a2av=1,
                _use_gm_peer_args=case29.startswith("stage_"),
                thread_handle=1,
                _flush_host_task_queue=None,
                tensor_ptr_and_token=lambda t: (int(t.data_ptr()), 55),
                write_reduce_kernel_for_dtype=lambda _dt: (1, 0),
                sync_entry_stream=lambda *_a: None,
                exchange_tensor_handles=ctx_m.CcuContext.exchange_tensor_handles.__get__(c29),
                validate_collective_args=ctx_m.CcuContext.validate_collective_args.__get__(c29),
                ext=SimpleNamespace(launch=lambda *_a: launches29.__setitem__(rk, launches29[rk] + 1)),
            )
            c29.launch = ctx_m.CcuContext.launch.__get__(c29)
            c29.launch_p2p_multi = ctx_m.CcuContext.launch_p2p_multi.__get__(c29)
            c29.launch_write_reduce = ctx_m.CcuContext.launch_write_reduce.__get__(c29)
            c29.launch_gm_a2av = ctx_m.CcuContext.launch_gm_a2av.__get__(c29)
            c29._stage_gm_peer_args = ctx_m.CcuContext._stage_gm_peer_args.__get__(c29)

            def _rec_comp(_cs, async_op):
                if not async_op:
                    joined29[rk] += 1
                return SimpleNamespace(wait=lambda *_w: None) if async_op else None

            c29.record_completion = _rec_comp
            if case29.startswith("stage_"):
                c29._gm_arg_ring_idx, c29._gm_arg_ring_size = 0, 16
                c29._gm_arg_slot_busy = [False] * 16
                c29._gm_peer_arg_buf = torch.empty((16, 4), dtype=torch.int64)
                c29._host_peer_arg_buf = torch.empty_like(c29._gm_peer_arg_buf)

                def _gm_ev_rec(_s):
                    if rk == 0:
                        raise RuntimeError("GM copy event.record failed")

                c29._gm_arg_copy_events = [SimpleNamespace(record=_gm_ev_rec)] * 16
            tls29.ctx = c29
            try:
                if case29 == "copy_ag":
                    out_ag = torch.zeros(4)
                    in_ag = torch.ones(2) if rk == 0 else out_ag[2:]
                    co_m.ccu_all_gather_into_tensor(out_ag, in_ag)
                elif case29 == "copy_rs":
                    in_rs = torch.ones(4)
                    out_rs = torch.zeros(2) if rk == 0 else in_rs[2:]
                    co_m.ccu_reduce_scatter_tensor(out_rs, in_rs)
                elif case29 == "copy_a2ar":
                    pi_ar = torch.ones(2, 2)
                    out_ar = torch.zeros(2) if rk == 0 else pi_ar[1]
                    co_m.ccu_all_to_all_reduce(out_ar, pi_ar)
                elif case29 == "copy_a2a":
                    in_a2 = torch.ones(2, 2)
                    out_a2 = torch.zeros(2, 2) if rk == 0 else in_a2
                    co_m.ccu_all_to_all_single(out_a2, in_a2)
                elif case29 == "stage_ag":
                    co_m.ccu_all_gather_into_tensor(torch.zeros(4), torch.ones(2))
                elif case29 == "stage_rs":
                    co_m.ccu_reduce_scatter_tensor(torch.zeros(2), torch.ones(4))
                elif case29 == "stage_gm":
                    co_m.ccu_all_to_all_v_gm(torch.zeros(2), torch.ones(2), torch.zeros(3, 2, dtype=torch.int64),
                                             include_self=False)
                elif case29 == "lazy_ag":
                    ops_m.all_gather(torch.nn.parameter.UninitializedParameter() if rk == 0 else torch.ones(2))
                elif case29 == "lazy_rs":
                    ops_m.reduce_scatter(torch.nn.parameter.UninitializedBuffer() if rk == 0 else torch.ones(4))
                elif case29 == "lazy_mm_rs":
                    ops_m.matmul_reduce_scatter(
                        torch.nn.parameter.UninitializedParameter() if rk == 0 else torch.ones(4, 2),
                        torch.ones(2, 4),
                    )
                elif case29 == "gm_zero_desc_ver":
                    p_gm = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
                    loss_gm = p_gm.square().sum()
                    dst_gm = torch.from_dlpack(p_gm.detach())
                    with torch.no_grad():
                        co_m.ccu_all_to_all_v_gm(dst_gm, p_gm, torch.zeros(3, 2, dtype=torch.int64), include_self=False)
                    assert int(p_gm._version) == 1 and int(dst_gm._version) == 1
                    loss_gm.backward()
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with patch.object(ctx_m.CcuContext, "get", side_effect=lambda *_a, **_kw: tls29.ctx), \
             patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_world_size", lambda *_a, **_kw: 2), \
             patch.object(dist, "all_gather_object", _gather29), \
             patch.object(torch.npu, "current_stream", lambda: s_caller29), \
             patch.object(torch.npu, "stream", lambda _s: contextlib.nullcontext()), \
             patch.object(torch.Tensor, "record_stream", lambda *_a, **_kw: None), \
             patch.object(torch.Tensor, "copy_", _copy_hook29), \
             ThreadPoolExecutor(max_workers=2) as pool:
            res29 = list(pool.map(_worker29, (0, 1)))
        return res29, launches29, joined29

    oom_nm29 = oom_cls29.__name__
    for cp_case in ("copy_ag", "copy_rs", "copy_a2ar", "copy_a2a"):
        assert _run_r29_pair(cp_case)[:2] == ([oom_nm29, oom_nm29], [0, 0]), cp_case
    for st_case in ("stage_ag", "stage_rs", "stage_gm"):
        r_st, l_st, j_st = _run_r29_pair(st_case)
        assert r_st == ["RuntimeError", "RuntimeError"] and l_st == [0, 0] and j_st == [1, 1], (st_case, r_st, l_st,
                                                                                                j_st)
    for lz_case in ("lazy_ag", "lazy_rs", "lazy_mm_rs"):
        assert _run_r29_pair(lz_case)[:2] == (["ValueError", "ValueError"], [0, 0]), lz_case
    assert _run_r29_pair("gm_zero_desc_ver")[:2] == (["RuntimeError", "RuntimeError"], [1, 1])


if __name__ == "__main__":
    run_distributed_ccu_verification()
