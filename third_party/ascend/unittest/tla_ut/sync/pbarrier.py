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
"""TLA counting barriers on Ascend950 cube and vector cores."""
import pytest

import triton.language as tl
import triton.language.extra.tla as tla

from utils.tla_test_utils import compile_offline, lower_offline

MAGIC = tl.constexpr(7777)

NUM_PRODUCERS = 20
NUM_CONSUMERS = 8
GRID = NUM_PRODUCERS + NUM_CONSUMERS


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@tla.jit
def pbarrier_static(bar_ptr, payload_ptr, out_ptr, P: tl.constexpr):
    """Compile-time threshold, and the ordering the barrier is there to give.

    Each producer publishes a value only it could have written, then arrives. A
    consumer released by the barrier reads all of them back and counts
    mismatches: zero means every producer's write was visible by the time the
    barrier opened.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        pid = tla.program_id(0)
        if pid < P:
            tla.store_scalar(buf, MAGIC + pid)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(payload_ptr, (1, ), strides=(1, ), offsets=(pid, )))
            tla.sync.pbarrier_arrive(bar_ptr, 0)
        else:
            tla.sync.pbarrier_wait(bar_ptr, 0, P)
            bad = 0
            for p in range(P):
                tla.load_gm_to_ub(tla.view(payload_ptr, (1, ), strides=(1, ), offsets=(p, )), buf)
                tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 1)
                tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 1)
                if tla.load_scalar(buf) != MAGIC + p:
                    bad += 1
            tla.store_scalar(buf, bad)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_dynamic(bar_ptr, expected_ptr, out_ptr, P: tl.constexpr):
    """Threshold read from global memory at run time.

    This is the MoE shape: the arrival count per expert is only known once
    routing has run, so it cannot be a compile-time constant.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        pid = tla.program_id(0)
        if pid < P:
            tla.sync.pbarrier_arrive(bar_ptr, 0)
        else:
            tla.load_gm_to_ub(tla.view(expected_ptr, (1, ), strides=(1, ), offsets=(0, )), buf)
            tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 1)
            tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 1)
            need = tla.load_scalar(buf)
            tla.sync.pbarrier_wait(bar_ptr, 0, need)
            tla.store_scalar(buf, 1)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_array(bar_ptr, out_ptr, NPROD: tl.constexpr, NEXP: tl.constexpr, PER_EXP: tl.constexpr):
    """One barrier per expert.

    Exercises the stride: each consumer waits on its own expert and must not be
    released by a neighbouring counter.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        pid = tla.program_id(0)
        if pid < NPROD:
            tla.sync.pbarrier_arrive(bar_ptr, pid % NEXP)
        else:
            e = (pid - NPROD) % NEXP
            tla.sync.pbarrier_wait(bar_ptr, e, PER_EXP)
            tla.store_scalar(buf, e + 1)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_monotonic(bar_ptr, out_ptr, P: tl.constexpr, K: tl.constexpr):
    """Reuse one barrier across K iterations with rising thresholds.

    Waiters count aggregate arrivals. The test has no per-phase payload.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        pid = tla.program_id(0)
        if pid < P:
            for _ in range(K):
                tla.sync.pbarrier_arrive(bar_ptr, 0)
        else:
            seen = 0
            for k in range(K):
                tla.sync.pbarrier_wait(bar_ptr, 0, (k + 1) * P)
                seen += 1
            tla.store_scalar(buf, seen)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_steal(bar_ptr, out_ptr, NPROD: tl.constexpr, NEXP: tl.constexpr, PER_EXP: tl.constexpr,
                   ROUNDS: tl.constexpr):
    """try_wait: do not block on a barrier that is not ready yet.

    A blocking wait pins the core to one expert. Probing lets the consumer move
    on and come back, which is what a dynamic MoE schedule needs.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        pid = tla.program_id(0)
        if pid < NPROD:
            tla.sync.pbarrier_arrive(bar_ptr, pid % NEXP)
        else:
            done = 0
            for e in range(NEXP):
                got = 0
                for _ in range(ROUNDS):
                    if got == 0:
                        if tla.sync.pbarrier_try_wait(bar_ptr, e, PER_EXP):
                            got = 1
                done += got
            tla.store_scalar(buf, done)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_last(bar_ptr):
    with tla.scope.vector():
        tla.sync.pbarrier_arrive(bar_ptr, 1)


@tla.jit
def pbarrier_cube_on_cube(bar_ptr, P: tl.constexpr):
    """Cube producers releasing cube consumers.

    Both sides of the handoff run in a cube scope.
    """
    with tla.scope.cube():
        pid = tla.program_id(0)
        if pid < P:
            tla.sync.pbarrier_arrive(bar_ptr, 0)
        else:
            tla.sync.pbarrier_wait(bar_ptr, 0, P)


# ---------------------------------------------------------------------------
# Stage `ir`: IR shape and frontend rejections; no device needed
# ---------------------------------------------------------------------------
def _lowered(fn, signature, constexprs):
    module, ctx = compile_offline(fn, signature, constexprs)
    return str(lower_offline(module, ctx))


def test_ir(output_dir=None):
    static = _lowered(pbarrier_static, {
        "bar_ptr": "*i32",
        "payload_ptr": "*i32",
        "out_ptr": "*i32",
    }, {"P": NUM_PRODUCERS})
    assert "hivm.hir.pbarrier_arrive" in static
    # A compile-time threshold folds into the op as an attribute.
    assert f"threshold = {NUM_PRODUCERS}" in static

    dynamic = _lowered(pbarrier_dynamic, {
        "bar_ptr": "*i32",
        "expected_ptr": "*i32",
        "out_ptr": "*i32",
    }, {"P": NUM_PRODUCERS})
    # A runtime threshold stays an operand instead of becoming an attribute.
    assert "threshold = %" in dynamic

    probe = _lowered(pbarrier_steal, {
        "bar_ptr": "*i32",
        "out_ptr": "*i32",
    }, {"NPROD": 16, "NEXP": 4, "PER_EXP": 4, "ROUNDS": 8})
    assert "hivm.hir.pbarrier_try_wait" in probe
    assert "-> i1" in probe

    with pytest.raises(Exception, match="i32"):
        _lowered(pbarrier_dynamic, {
            "bar_ptr": "*i64",
            "expected_ptr": "*i32",
            "out_ptr": "*i32",
        }, {"P": NUM_PRODUCERS})

    @tla.jit
    def invalid_threshold(bar_ptr, THRESHOLD: tl.constexpr):
        with tla.scope.vector():
            tla.sync.pbarrier_wait(bar_ptr, 0, THRESHOLD)

    for threshold in (0, 2**32 + 1):
        with pytest.raises(Exception, match="positive and fit in i32"):
            _lowered(invalid_threshold, {"bar_ptr": "*i32"}, {"THRESHOLD": threshold})

    @tla.jit
    def invalid_index(bar_ptr, INDEX: tl.constexpr):
        with tla.scope.vector():
            tla.sync.pbarrier_arrive(bar_ptr, INDEX)

    with pytest.raises(Exception, match="nonnegative and fit in i64"):
        _lowered(invalid_index, {"bar_ptr": "*i32"}, {"INDEX": 2**63})


# ---------------------------------------------------------------------------
# Stage `run`: execute on the NPU
# ---------------------------------------------------------------------------
def _run_static_threshold():
    import torch
    bar = tla.sync.create_pbarriers()
    payload = torch.zeros(GRID, dtype=torch.int32, device="npu")
    out = torch.full((GRID, ), -1, dtype=torch.int32, device="npu")

    pbarrier_static[(GRID, )](bar, payload, out, P=NUM_PRODUCERS)
    torch.npu.synchronize()

    assert bar[0].item() == NUM_PRODUCERS
    assert payload.cpu().tolist()[:NUM_PRODUCERS] == [MAGIC.value + i for i in range(NUM_PRODUCERS)]
    # Zero mismatches per consumer: everything published before the arrivals
    # was visible once the barrier opened.
    assert out.cpu().tolist()[NUM_PRODUCERS:] == [0] * NUM_CONSUMERS


def _run_dynamic_threshold(nprod):
    import torch
    bar = tla.sync.create_pbarriers()
    expected = torch.tensor([nprod], dtype=torch.int32, device="npu")
    out = torch.zeros(GRID, dtype=torch.int32, device="npu")

    pbarrier_dynamic[(GRID, )](bar, expected, out, P=nprod)
    torch.npu.synchronize()

    assert bar[0].item() == nprod
    assert out.cpu().tolist()[nprod:] == [1] * (GRID - nprod)


def _run_barrier_array():
    import torch
    nexp, per_exp = 4, 4
    nprod = nexp * per_exp
    grid = nprod + nexp

    bar = tla.sync.create_pbarriers(nexp)
    out = torch.zeros(grid, dtype=torch.int32, device="npu")

    pbarrier_array[(grid, )](bar, out, NPROD=nprod, NEXP=nexp, PER_EXP=per_exp)
    torch.npu.synchronize()

    assert bar.cpu().tolist() == [per_exp] * nexp
    assert out.cpu().tolist()[nprod:] == [e + 1 for e in range(nexp)]


def _run_monotonic_reuse():
    import torch
    iters = 4
    bar = tla.sync.create_pbarriers()
    out = torch.zeros(GRID, dtype=torch.int32, device="npu")

    pbarrier_monotonic[(GRID, )](bar, out, P=NUM_PRODUCERS, K=iters)
    torch.npu.synchronize()

    assert bar[0].item() == NUM_PRODUCERS * iters
    assert out.cpu().tolist()[NUM_PRODUCERS:] == [iters] * NUM_CONSUMERS


def _run_try_wait():
    import torch
    nexp, per_exp = 4, 4
    nprod = nexp * per_exp
    grid = nprod + NUM_CONSUMERS

    bar = tla.sync.create_pbarriers(nexp)
    out = torch.zeros(grid, dtype=torch.int32, device="npu")

    pbarrier_steal[(grid, )](bar, out, NPROD=nprod, NEXP=nexp, PER_EXP=per_exp, ROUNDS=4096)
    torch.npu.synchronize()

    host = bar.cpu().tolist()
    assert host == [per_exp] * nexp
    # Each consumer eventually saw every expert ready.
    assert out.cpu().tolist()[nprod:] == [nexp] * NUM_CONSUMERS


def _run_cube_on_cube():
    import torch
    bar = tla.sync.create_pbarriers()

    pbarrier_cube_on_cube[(GRID, )](bar, P=NUM_PRODUCERS)
    torch.npu.synchronize()

    # The counter is the observable: cube cores released cube cores, and the
    # kernel completed rather than deadlocking.
    assert bar[0].item() == NUM_PRODUCERS


def test_run():
    storage = tla.sync.create_pbarriers(3)
    assert storage.shape == (3,)
    assert storage.cpu().tolist() == [0, 0, 0]
    pbarrier_last[(1, )](storage[1:])
    assert storage.cpu().tolist() == [0, 0, 1]

    _run_static_threshold()
    for nprod in (20, 8, 1):
        _run_dynamic_threshold(nprod)
    _run_barrier_array()
    _run_monotonic_reuse()
    _run_try_wait()
    _run_cube_on_cube()
