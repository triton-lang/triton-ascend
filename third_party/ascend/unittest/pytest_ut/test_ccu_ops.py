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

    def __init__(self):
        self._next_id = 100
        self.ops: list[tuple] = []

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
        rc = cb()
        assert rc == 0
        self.ops.append(("registered", ins_handle, die_id, name))
        return 777


def test_ccu_exports_and_jit_extension():
    """Verify native package exports, lazy framework isolation, and zero-header C++17 runtime extension build."""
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
from ccu import CcuProgramBuilder, CCU_DTYPE_FP16, compute_ready_base_word
assert CCU_DTYPE_FP16 == 3 and compute_ready_base_word(16) == 72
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
            "READY_STRIDE",
            "MAX_CCU_WRITE_BYTES",
            "plan_chunk_rows",
            "putmem_nbi",
            "commit",
            "is_ccu_available",
    ):
        assert hasattr(ccu, sym), f"Missing public symbol ccu.{sym}"
    # CANN 9.2 permits channel notification indices 0..3
    assert ccu.CCU_NOTIFY_REDUCE_READY in range(4)
    assert ccu.CCU_NOTIFY_P2P_READY in range(4)
    assert ccu.CCU_NOTIFY_DONE in range(4)

    ext = ccu.load_ccu_ext()
    assert hasattr(ext, "has_hcomm_symbols")
    assert isinstance(ext.has_hcomm_symbols(), bool)


def test_ccu_program_builder_and_mailbox_layout():
    """Verify CcuProgramBuilder multi-event waves, FP16/BF16/FP32 WriteReduce, and mailbox alignment."""
    assert ccu.compute_ready_base_word(1) == 72
    assert ccu.compute_ready_base_word(15) == 72
    assert ccu.compute_ready_base_word(16) == 72
    for slices in (17, 31, 36, 48, 127):
        rbw = ccu.compute_ready_base_word(slices)
        assert rbw >= 8 + slices * 4
        assert (rbw * 8) % 64 == 0

    assert ccu.READY_STRIDE.value == 8
    assert ccu.MAX_CCU_WRITE_BYTES == 256 * 1024 * 1024
    assert ccu.plan_chunk_rows(32768, 6144, 64, 4) == (8192, 4)
    step_big, n_big = ccu.plan_chunk_rows(131072, 6144, 64, 4)
    assert n_big == 4 and step_big * 6144 <= ccu.MAX_CCU_WRITE_BYTES
    step_1ch, n_1ch = ccu.plan_chunk_rows(131068, 6144, 16, 1)
    assert n_1ch == 4 and step_1ch * 6144 <= ccu.MAX_CCU_WRITE_BYTES

    mock = _RecordingMockExt()

    def _build_prog(b: ccu.CcuProgramBuilder):
        a_tok, a_bytes, a_flag = b.args(3)
        evs = b.events(4)
        assert len(evs) == 4
        la = b.local_addr(a_tok)
        ra = b.remote_addr(a_tok)
        b.set_addr(la, a_flag)
        b.set_addr(ra, a_flag)
        m0 = b.write_mem(11, ra, la, a_bytes, evs[0], bit_index=0)
        m15 = b.write_reduce(12, ra, la, a_bytes, ccu.CCU_DTYPE_FP16, ccu.CCU_REDUCE_SUM, evs[3], bit_index=15)
        assert m0 == 1
        assert m15 == (1 << 15)
        b.wait_event(evs[0], m0)
        b.wait_event(evs[3], m15)
        b.spin_wait_l2_flag(a_flag, timeout_iters=64, reset_to_zero=True)
        with pytest.raises(ValueError):
            b.write_mem(11, ra, la, a_bytes, evs[0], bit_index=16)

    kh = ccu.register_ccu_program(99, "ut_prog", _build_prog, ext=mock)
    assert kh == 777
    op_kinds = [entry[0] for entry in mock.ops]
    assert "write_mem" in op_kinds
    assert "write_reduce" in op_kinds
    assert "dowhile_begin" in op_kinds
    assert "dowhile_end" in op_kinds


def test_ccu_torch_custom_ops_meta_shapes():
    """Verify torch.ops.triton_ccu custom op meta/FakeTensor shape & dtype inference."""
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


@triton.jit(do_not_specialize=["rank", "epoch", "stage_src_bytes", "stage_dst_bytes"])
def _ut_mailbox_trigger_kernel(
    stage_ctrl_ptr,
    rank,
    epoch,
    stage_src_bytes,
    stage_dst_bytes,
    N_PEERS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
    READY_BASE_WORD: tl.constexpr = 72,
):
    for slot in tl.static_range(0, NUM_SLOTS):
        ccu.ccu_publish_ready_value(stage_ctrl_ptr, slot, epoch, READY_BASE_WORD=READY_BASE_WORD)
        for pi in tl.static_range(0, N_PEERS):
            slice_idx = slot * N_PEERS + pi
            src_off = stage_src_bytes + slot * SLOT_BYTES
            dst_off = stage_dst_bytes + (rank * NUM_SLOTS + slot) * SLOT_BYTES
            send_bytes = 0 if (slot == 1 and pi == 0) else SLOT_BYTES
            ccu.ccu_publish_slice_desc(stage_ctrl_ptr, slice_idx, src_off, dst_off, send_bytes)
    ccu.ccu_wakeup_stage(stage_ctrl_ptr)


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
            peer = (RANK + step) % WORLD_SIZE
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
        # 1. Native functional collectives (all_gather, reduce_scatter, all_reduce, all_to_all)
        shard = torch.full((64, 256), float(rank + 1), dtype=torch.float16, device=device)
        ag_out = ccu.all_gather(shard)
        ag_ref = torch.empty((world_size * 64, 256), dtype=torch.float16, device=device)
        dist.all_gather_into_tensor(ag_ref, shard)
        torch.npu.synchronize()
        assert torch.equal(ag_out, ag_ref), "ccu.all_gather mismatch"

        for dt in (torch.float16, torch.bfloat16, torch.float32):
            rs_in = torch.full((world_size * 64, 256), float(rank + 1), dtype=dt, device=device)
            rs_out = ccu.reduce_scatter(rs_in)
            expected = float(world_size * (world_size + 1) // 2)
            torch.npu.synchronize()
            assert float((rs_out.float() - expected).abs().max().item()) == 0.0, f"ccu.reduce_scatter {dt} mismatch"

            # AllReduce on both divisible (4096) and prime (1021) element counts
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

        # 2. Zero-D2H GM descriptor AllToAll-V & AllToAllReduce
        row_elems = 128
        row_bytes = row_elems * 2
        counts = [[0 if (s + d) % 3 == 0 else ((s * 2 + d + 1) * 4)
                   for d in range(world_size)]
                  for s in range(world_size)]
        my_in = counts[rank]
        my_out = [counts[s][rank] for s in range(world_size)]
        send_buf = (torch.arange(max(1, sum(my_in)) * row_elems, device=device, dtype=torch.float32) + rank * 50).to(
            torch.bfloat16).reshape(max(1, sum(my_in)), row_elems)
        src_offs, acc = [], 0
        for c in my_in:
            src_offs.append(acc * row_bytes)
            acc += c
        dst_offs = [sum(counts[s][d] for s in range(rank)) * row_bytes for d in range(world_size)]
        nbytes_row = [0 if d == rank else my_in[d] * row_bytes for d in range(world_size)]
        gm_desc = torch.tensor([src_offs, dst_offs, nbytes_row], dtype=torch.int64, device=device)

        recv_v = torch.zeros((max(1, sum(my_out)), row_elems), dtype=torch.bfloat16, device=device)
        if my_in[rank] > 0:
            s0 = sum(my_in[:rank])
            d0 = sum(my_out[:rank])
            recv_v[d0:d0 + my_in[rank]].copy_(send_buf[s0:s0 + my_in[rank]])
        ccu.ccu_all_to_all_v_gm(recv_v, send_buf, gm_desc)
        ref_v = torch.zeros_like(recv_v)
        dist.all_to_all_single(ref_v, send_buf[:sum(my_in)], output_split_sizes=my_out, input_split_sizes=my_in)
        torch.npu.synchronize()
        assert torch.equal(recv_v[:sum(my_out)], ref_v[:sum(my_out)]), "ccu_all_to_all_v_gm mismatch"

        torch.manual_seed(77 + rank)
        peer_contribs = torch.randn((world_size, 32, 256), dtype=torch.float16, device=device) * 0.25
        comb_out = ccu.all_to_all_reduce(peer_contribs)
        recv_all = torch.empty_like(peer_contribs)
        dist.all_to_all_single(recv_all, peer_contribs)
        comb_ref = recv_all.float().sum(dim=0).to(torch.float16)
        torch.npu.synchronize()
        assert torch.allclose(comb_out, comb_ref, rtol=1e-2, atol=1e-2), "ccu.all_to_all_reduce mismatch"

        # 3. Overlapped native GEMM + CCU ops (including prime m_shard=1021 FP16!)
        for dt, m_shard, tol in ((torch.bfloat16, 128, 2e-2), (torch.float16, 1021, 1e-2)):
            torch.manual_seed(42 + rank)
            x_loc = torch.randn((m_shard, 512), dtype=dt, device=device) * 0.1
            torch.manual_seed(99)
            w_mat = torch.randn((512, 512), dtype=dt, device=device) * 0.1

            out_ag_mm = ccu.allgather_matmul(x_loc, w_mat)
            x_full = torch.empty((world_size * m_shard, 512), dtype=dt, device=device)
            dist.all_gather_into_tensor(x_full, x_loc)
            ref_ag_mm = torch.matmul(x_full, w_mat)
            torch.npu.synchronize()
            assert torch.allclose(out_ag_mm, ref_ag_mm, rtol=tol, atol=tol), f"ccu.allgather_matmul {dt} mismatch"

            x_rs = torch.randn((world_size * m_shard, 512), dtype=dt, device=device) * 0.1
            mm_full = torch.matmul(x_rs, w_mat)
            ref_mm_rs = torch.empty((m_shard, 512), dtype=dt, device=device)
            dist.reduce_scatter_tensor(ref_mm_rs, mm_full)
            for n_chunks in (None, 2):
                out_mm_rs = ccu.matmul_reduce_scatter(x_rs, w_mat, num_chunks=n_chunks)
                torch.npu.synchronize()
                assert torch.allclose(out_mm_rs, ref_mm_rs, rtol=tol,
                                      atol=tol), (f"ccu.matmul_reduce_scatter {dt} (chunks={n_chunks}) mismatch")

        # 4. Coherent-L2 @triton.jit <-> CCU pipelined mailbox (both <=16 and >32 multi-wave slices)
        ctx = ccu.CcuContext.get()
        for num_slots in (4, (16 if ctx.n_peers >= 3 else 36)):
            num_stages = 4
            slot_elems = 1024
            slot_bytes = slot_elems * 2
            src_st = torch.zeros((num_stages, num_slots, slot_elems), dtype=torch.bfloat16, device=device)
            dst_st = torch.zeros((num_stages, world_size * num_slots, slot_elems), dtype=torch.bfloat16, device=device)
            base_in = torch.ones((num_slots, slot_elems), dtype=torch.bfloat16, device=device)
            mailbox = ccu.CcuPipelinedMailbox(ctx, src_st, dst_st, num_local_slots=num_slots, num_stages=num_stages)
            rbw = mailbox.ready_base_word

            _ut_mailbox_producer_kernel[(num_slots, )](base_in, src_st[0], rank, 0, ROW_ELEMS=slot_elems,
                                                       NUM_SLOTS=num_slots)
            dummy_ctrl = torch.zeros_like(mailbox.stage_ctrl(0))
            _ut_mailbox_trigger_kernel[(1, )](dummy_ctrl, rank, 1, 0, 0, N_PEERS=ctx.n_peers, NUM_SLOTS=num_slots,
                                              SLOT_BYTES=slot_bytes, READY_BASE_WORD=rbw)
            torch.npu.synchronize()
            dist.barrier()

            for it in range(6):
                stage = it % num_stages
                epoch = it + 1
                dst_st[stage].zero_()
                torch.npu.synchronize()
                dist.barrier()
                work = mailbox.prelaunch(stage)
                _ut_mailbox_producer_kernel[(num_slots, )](base_in, src_st[stage], rank, epoch, ROW_ELEMS=slot_elems,
                                                           NUM_SLOTS=num_slots)
                _ut_mailbox_trigger_kernel[(1, )](
                    mailbox.stage_ctrl(stage),
                    rank,
                    epoch,
                    stage * num_slots * slot_bytes,
                    stage * world_size * num_slots * slot_bytes,
                    N_PEERS=ctx.n_peers,
                    NUM_SLOTS=num_slots,
                    SLOT_BYTES=slot_bytes,
                    READY_BASE_WORD=rbw,
                )
                work.wait()
                torch.npu.synchronize()
                rdy = mailbox.stage_ready(stage).cpu()
                got = dst_st[stage].float().cpu()
                for peer in ctx.ordered_peers:
                    for slot in range(num_slots):
                        assert int(rdy[peer, slot, 0].item()) == epoch
                        skipped = (slot == 1) and (rank == (peer + 1) % world_size)
                        exp_v = 0.0 if skipped else float(1 + peer * 10 + slot + epoch)
                        assert float((got[peer * num_slots + slot] - exp_v).abs().max().item()) == 0.0

        # 5. Fused multi-substage double-buffered CCU DMA (stages_per_launch=2, publish_ready=False, putmem_nbi/commit)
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
        dummy_ms_ctrl = torch.zeros_like(ms_mb.ctrl_tensor[:chunks])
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
            work.wait()
            torch.npu.synchronize()
            got_ms = ms_dst.float().cpu()
            offs_ref = torch.arange(chunk_elems, dtype=torch.float32)
            for peer in ctx.ordered_peers:
                for c in range(chunks):
                    exp_row = (offs_ref + peer * 100 + c * 10 + epoch).to(torch.bfloat16).float()
                    assert torch.equal(got_ms[peer * chunks + c], exp_row), "multi-substage direct CCU DMA mismatch"

        if rank == 0:
            print(f"ALL_TRITON_ASCEND_CCU_OPS_TESTS_PASSED (world_size={world_size})", flush=True)
    finally:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    run_distributed_ccu_verification()
