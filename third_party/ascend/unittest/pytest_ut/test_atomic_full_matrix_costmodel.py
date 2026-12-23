# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# End-to-end CostModel prediction & route guard covering all remaining atomic
# regimes beyond test_atomic_costmodel.py and test_atomic_result_used.py:
#   1. Contiguous (u=0/1, P=1 vs P=56, cas/and, 2D row-strided, discrete mask)
#   2. Semi-structured (64B vs 512B crossover, software-lock cas/and, discrete mask)
#   3. 1D strided & 0D scalar (unknown_address)
#   4. Nonlinear (div/mod & quadratic mod) & implicit transpose route guards

import csv
import json
import os
import shutil
import statistics
from pathlib import Path

import pytest
import torch
import torch_npu
import triton
import triton.language as tl

pytestmark = pytest.mark.skipif(
    os.getenv("TRITON_RUN_ATOMIC_COSTMODEL_GUARDS") != "1",
    reason="atomic full-matrix costmodel guards are opt-in",
)

RELATIVE_TOLERANCE_SHORT = 0.25
RELATIVE_TOLERANCE_LONG = 0.10


# --- Kernels ---
@triton.jit
def k_contig_add(out_ptr, dst_ptr, val_ptr, BLOCK: tl.constexpr, USE_RES: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(val_ptr + offs)
    r = tl.atomic_add(out_ptr + offs, v)
    if USE_RES:
        tl.store(dst_ptr + offs, r)


@triton.jit
def k_contig_cas(out_ptr, cmp_ptr, val_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    c = tl.load(cmp_ptr + offs)
    v = tl.load(val_ptr + offs)
    tl.atomic_cas(out_ptr + offs, c, v)


@triton.jit
def k_contig_and(out_ptr, val_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(val_ptr + offs)
    tl.atomic_and(out_ptr + offs, v)


@triton.jit
def k_contig_2d_strided(out_ptr, val_ptr, BM: tl.constexpr, BN: tl.constexpr, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BM)[:, None]
    c = tl.arange(0, BN)[None, :]
    v = tl.load(val_ptr + r * BN + c)
    tl.atomic_add(out_ptr + pid * (BM * STRIDE) + r * STRIDE + c, v)


@triton.jit
def k_contig_dmask(out_ptr, val_ptr, mask_ptr, BLOCK: tl.constexpr, OP: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(val_ptr + offs)
    m = tl.load(mask_ptr + offs) > 0
    if OP == 0:
        tl.atomic_add(out_ptr + offs, v, mask=m)
    elif OP == 1:
        tl.atomic_xchg(out_ptr + offs, v, mask=m)
    else:
        tl.atomic_and(out_ptr + offs, v, mask=m)


@triton.jit
def k_semi_rmw(out_ptr, ridx_ptr, val_ptr, mask_ptr,
               BM: tl.constexpr, BN: tl.constexpr, STRIDE: tl.constexpr,
               OP: tl.constexpr, HAS_DMASK: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    rows = tl.load(ridx_ptr + r)
    v = tl.load(val_ptr + r[:, None] * BN + c[None, :])
    ptrs = out_ptr + pid * (BM * STRIDE) + rows[:, None] * STRIDE + c[None, :]
    if HAS_DMASK:
        m = tl.load(mask_ptr + r[:, None] * BN + c[None, :]) > 0
        if OP == 0:
            tl.atomic_add(ptrs, v, mask=m)
        else:
            tl.atomic_and(ptrs, v, mask=m)
    else:
        if OP == 0:
            tl.atomic_add(ptrs, v)
        else:
            tl.atomic_and(ptrs, v)


@triton.jit
def k_semi_cas(out_ptr, ridx_ptr, cmp_ptr, val_ptr,
               BM: tl.constexpr, BN: tl.constexpr, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    rows = tl.load(ridx_ptr + r)
    cv = tl.load(cmp_ptr + r[:, None] * BN + c[None, :])
    v = tl.load(val_ptr + r[:, None] * BN + c[None, :])
    ptrs = out_ptr + pid * (BM * STRIDE) + rows[:, None] * STRIDE + c[None, :]
    tl.atomic_cas(ptrs, cv, v)


@triton.jit
def k_1d_stride(out_ptr, val_ptr, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * (BLOCK * STRIDE) + tl.arange(0, BLOCK) * STRIDE
    v = tl.load(val_ptr + tl.arange(0, BLOCK))
    tl.atomic_add(out_ptr + offs, v)


@triton.jit
def k_0d_scalar(out_ptr, val_ptr):
    pid = tl.program_id(0)
    v = tl.load(val_ptr + pid)
    tl.atomic_add(out_ptr + pid, v)


@triton.jit
def k_nonlin(out_ptr, val_ptr, BLOCK: tl.constexpr, PITCH: tl.constexpr, KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(val_ptr + offs)
    if KIND == 0:
        ptrs = out_ptr + pid * (BLOCK * 2) + (offs // 16) * PITCH + (offs % 16)
    else:
        ptrs = out_ptr + pid * BLOCK + ((offs * offs + offs * 3) % BLOCK)
    tl.atomic_add(ptrs, v)


@triton.jit
def k_transpose(out_ptr, val_ptr, BM: tl.constexpr, BN: tl.constexpr, STRIDE_M: tl.constexpr):
    pid = tl.program_id(0)
    om = tl.arange(0, BM)[:, None]
    on = tl.arange(0, BN)[None, :]
    v = tl.load(val_ptr + om * BN + on)
    tl.atomic_add(out_ptr + pid * (BN * STRIDE_M) + on * STRIDE_M + om, v)


@triton.jit
def k_transpose_cas(out_ptr, cmp_ptr, val_ptr, BM: tl.constexpr, BN: tl.constexpr, STRIDE_M: tl.constexpr):
    pid = tl.program_id(0)
    om = tl.arange(0, BM)[:, None]
    on = tl.arange(0, BN)[None, :]
    cv = tl.load(cmp_ptr + om * BN + on)
    v = tl.load(val_ptr + om * BN + on)
    tl.atomic_cas(out_ptr + pid * (BN * STRIDE_M) + on * STRIDE_M + om, cv, v)


def _vector_core_count():
    props = triton.runtime.driver.active.utils.get_device_properties(0)
    for key in ("num_vectorcore", "num_vector_core", "vector_core_num"):
        if key in props:
            return int(props[key])
    return 56


def _aicore_count():
    props = triton.runtime.driver.active.utils.get_device_properties(0)
    return int(props.get("num_aicore", 0))


def _launch_opts(report_path, logical_programs):
    return {
        "num_warps": 4,
        "compile_mode": "simd_simt",
        "auto_simt_scope_mode": "auto",
        "auto_simt_scope_dump": str(report_path),
        "logical_program_count_hint": logical_programs,
        "physical_vector_core_count_hint": _vector_core_count(),
        "physical_aicore_count_hint": _aicore_count(),
    }


def _measure_us(launch, prof_dir, iters=12):
    from torch_npu import profiler
    samples = []
    for _ in range(2):
        shutil.rmtree(prof_dir, ignore_errors=True)
        prof_dir.mkdir(parents=True, exist_ok=True)
        try:
            with profiler.profile(
                activities=[profiler.ProfilerActivity.NPU],
                schedule=profiler.schedule(wait=1, warmup=2, active=iters),
                on_trace_ready=profiler.tensorboard_trace_handler(str(prof_dir)),
            ) as prof:
                for _ in range(1 + 2 + iters):
                    launch()
                    prof.step()
            torch.npu.synchronize()
            for pp in prof_dir.rglob("kernel_details.csv"):
                with pp.open(newline="") as fh:
                    for row in csv.DictReader(fh):
                        if row.get("Duration(us)"):
                            samples.append(float(row["Duration(us)"]))
        finally:
            shutil.rmtree(prof_dir, ignore_errors=True)
    assert samples, "no profiler samples"
    return statistics.median(samples)


def _read_report(report_path, binary):
    if report_path.exists():
        return json.loads(report_path.read_text())
    md = getattr(binary, "metadata", None)
    text = md.get("auto_simt_scope_report") if isinstance(md, dict) else getattr(md, "auto_simt_scope_report", None)
    return json.loads(text) if text else {}


CASES = [
    # (case_id, grid_P, expected_route, check_accuracy)
    ("contig_f32_add_u0_p56", 56, "all_simd", True),
    ("contig_f32_add_u1_p1", 1, "all_simd", True),
    ("contig_i32_cas_p1", 1, "all_simd", True),
    ("contig_i32_cas_p56", 56, "all_simt_only", True),
    ("contig_i32_and_p56", 56, "all_simt_only", True),
    ("contig_2d_strided_p56", 56, "all_simd", True),
    ("contig_dmask_f32_add_u0", 56, "all_simd", True),
    ("contig_dmask_i32_xchg", 56, "all_simt_only", True),
    ("contig_dmask_i32_and", 56, "all_simt_only", True),
    ("semi_f32_add_64B", 56, "all_simt_only", True),
    ("semi_f32_add_512B", 56, "all_simd", True),
    ("semi_i32_cas_256B", 56, "all_simt_only", True),
    ("semi_i32_and_256B", 56, "all_simt_only", True),
    ("semi_dmask_f32_add_64B", 56, "all_simt_only", True),
    ("stride1d_f32_add", 56, None, True),
    ("scalar0d_f32_add", 56, None, True),
    ("nonlin_divmod_f32_add", 56, "all_simt_only", False),
    ("nonlin_quad_f32_add", 56, "all_simt_only", False),
    ("transpose_f32_add", 56, "all_simt_only", False),
    ("transpose_i32_cas", 56, "all_simt_only", False),
    # --- Intermediate P values (P=8, P=28, P=112 F=2 oversubscription) ---
    ("contig_i32_cas_p8", 8, "all_simt_only", False),
    ("contig_i32_cas_p28", 28, "all_simt_only", False),
    ("contig_i32_cas_p112", 112, "all_simt_only", True),
    ("contig_f32_add_u1_p8", 8, "all_simt_only", False),
    ("contig_f32_add_u1_p28", 28, "all_simt_only", False),
    ("contig_f32_add_u1_p112", 112, "all_simt_only", True),
    # --- Edge / extreme shapes (extrapolation below 512 and above 4096) ---
    ("edge_contig_f32_add_B64", 56, "all_simd", False),
    ("edge_contig_f32_add_B8192", 56, "all_simd", True),
    ("edge_semi_f32_add_BM4_BN16", 56, "all_simt_only", False),
    ("edge_semi_f32_add_BM64_BN256", 56, "all_simd", True),
]


def _make_launcher(case_id, grid, opts):
    P = grid
    if case_id == "contig_f32_add_u0_p56":
        out = torch.zeros((P * 1024,), dtype=torch.float32).npu()
        dst = torch.zeros((P * 1024,), dtype=torch.float32).npu()
        val = torch.ones((P * 1024,), dtype=torch.float32).npu()
        return lambda: k_contig_add[(P,)](out, dst, val, BLOCK=1024, USE_RES=0, **opts)
    if case_id in ("contig_f32_add_u1_p1", "contig_f32_add_u1_p8", "contig_f32_add_u1_p28", "contig_f32_add_u1_p112"):
        out = torch.zeros((P * 1024,), dtype=torch.float32).npu()
        dst = torch.zeros((P * 1024,), dtype=torch.float32).npu()
        val = torch.ones((P * 1024,), dtype=torch.float32).npu()
        return lambda: k_contig_add[(P,)](out, dst, val, BLOCK=1024, USE_RES=1, **opts)
    if case_id in ("contig_i32_cas_p1", "contig_i32_cas_p8", "contig_i32_cas_p28", "contig_i32_cas_p56", "contig_i32_cas_p112"):
        out = torch.zeros((P * 1024,), dtype=torch.int32).npu()
        cmp_v = torch.zeros((P * 1024,), dtype=torch.int32).npu()
        val = torch.ones((P * 1024,), dtype=torch.int32).npu()
        return lambda: k_contig_cas[(P,)](out, cmp_v, val, BLOCK=1024, **opts)
    if case_id in ("edge_contig_f32_add_B64", "edge_contig_f32_add_B8192"):
        blk = 64 if "B64" in case_id else 8192
        out = torch.zeros((P * blk,), dtype=torch.float32).npu()
        dst = torch.zeros((P * blk,), dtype=torch.float32).npu()
        val = torch.ones((P * blk,), dtype=torch.float32).npu()
        return lambda: k_contig_add[(P,)](out, dst, val, BLOCK=blk, USE_RES=0, **opts)
    if case_id in ("edge_semi_f32_add_BM4_BN16", "edge_semi_f32_add_BM64_BN256"):
        bm, bn = (4, 16) if "BM4" in case_id else (64, 256)
        stride = max(256, bn)
        out = torch.zeros((P * bm * stride,), dtype=torch.float32).npu()
        ridx = torch.randperm(bm, dtype=torch.int32).npu()
        val = torch.ones((bm * bn,), dtype=torch.float32).npu()
        mask = torch.ones((bm * bn,), dtype=torch.int32).npu()
        return lambda: k_semi_rmw[(P,)](out, ridx, val, mask, BM=bm, BN=bn, STRIDE=stride, OP=0, HAS_DMASK=0, **opts)
    if case_id == "contig_i32_and_p56":
        out = torch.full((P * 1024,), -1, dtype=torch.int32).npu()
        val = torch.full((P * 1024,), 0x55555555, dtype=torch.int32).npu()
        return lambda: k_contig_and[(P,)](out, val, BLOCK=1024, **opts)
    if case_id == "contig_2d_strided_p56":
        out = torch.zeros((P * 16 * 128,), dtype=torch.float32).npu()
        val = torch.ones((16 * 64,), dtype=torch.float32).npu()
        return lambda: k_contig_2d_strided[(P,)](out, val, BM=16, BN=64, STRIDE=128, **opts)
    if case_id.startswith("contig_dmask_"):
        dt = torch.float32 if "f32" in case_id else torch.int32
        op = 0 if "add" in case_id else (1 if "xchg" in case_id else 2)
        out = torch.zeros((P * 1024,), dtype=dt).npu()
        val = torch.ones((P * 1024,), dtype=dt).npu()
        mask = torch.ones((P * 1024,), dtype=torch.int32).npu()
        return lambda: k_contig_dmask[(P,)](out, val, mask, BLOCK=1024, OP=op, **opts)
    if case_id in ("semi_f32_add_64B", "semi_f32_add_512B", "semi_i32_and_256B", "semi_dmask_f32_add_64B"):
        bn = 16 if "64B" in case_id else (128 if "512B" in case_id else 64)
        stride = max(256, bn)
        dt = torch.int32 if "i32" in case_id else torch.float32
        op = 1 if "and" in case_id else 0
        has_dm = 1 if "dmask" in case_id else 0
        out = torch.zeros((P * 16 * stride,), dtype=dt).npu()
        ridx = torch.randperm(16, dtype=torch.int32).npu()
        val = torch.ones((16 * bn,), dtype=dt).npu()
        mask = torch.ones((16 * bn,), dtype=torch.int32).npu()
        return lambda: k_semi_rmw[(P,)](out, ridx, val, mask, BM=16, BN=bn, STRIDE=stride, OP=op, HAS_DMASK=has_dm, **opts)
    if case_id == "semi_i32_cas_256B":
        out = torch.zeros((P * 16 * 256,), dtype=torch.int32).npu()
        ridx = torch.randperm(16, dtype=torch.int32).npu()
        cmp_v = torch.zeros((16 * 64,), dtype=torch.int32).npu()
        val = torch.ones((16 * 64,), dtype=torch.int32).npu()
        return lambda: k_semi_cas[(P,)](out, ridx, cmp_v, val, BM=16, BN=64, STRIDE=256, **opts)
    if case_id == "stride1d_f32_add":
        out = torch.zeros((P * 1024 * 4,), dtype=torch.float32).npu()
        val = torch.ones((1024,), dtype=torch.float32).npu()
        return lambda: k_1d_stride[(P,)](out, val, BLOCK=1024, STRIDE=4, **opts)
    if case_id == "scalar0d_f32_add":
        out = torch.zeros((P,), dtype=torch.float32).npu()
        val = torch.ones((P,), dtype=torch.float32).npu()
        return lambda: k_0d_scalar[(P,)](out, val, **opts)
    if case_id in ("nonlin_divmod_f32_add", "nonlin_quad_f32_add"):
        kind = 0 if "divmod" in case_id else 1
        out = torch.zeros((P * 2048,), dtype=torch.float32).npu()
        val = torch.ones((1024,), dtype=torch.float32).npu()
        return lambda: k_nonlin[(P,)](out, val, BLOCK=1024, PITCH=32, KIND=kind, **opts)
    if case_id == "transpose_f32_add":
        out = torch.zeros((P * 32 * 64,), dtype=torch.float32).npu()
        val = torch.ones((32 * 32,), dtype=torch.float32).npu()
        return lambda: k_transpose[(P,)](out, val, BM=32, BN=32, STRIDE_M=64, **opts)
    if case_id == "transpose_i32_cas":
        out = torch.zeros((P * 32 * 64,), dtype=torch.int32).npu()
        cmp_v = torch.zeros((32 * 32,), dtype=torch.int32).npu()
        val = torch.ones((32 * 32,), dtype=torch.int32).npu()
        return lambda: k_transpose_cas[(P,)](out, cmp_v, val, BM=32, BN=32, STRIDE_M=64, **opts)
    raise ValueError(case_id)


@pytest.mark.parametrize("case_id,grid,expected_route,check_accuracy", CASES)
def test_atomic_full_matrix_costmodel(case_id, grid, expected_route, check_accuracy, tmp_path):
    report_path = tmp_path / f"{case_id}_report.json"
    opts = _launch_opts(report_path, grid)
    launch = _make_launcher(case_id, grid, opts)
    binary = launch()
    torch.npu.synchronize()

    report = _read_report(report_path, binary)
    selected = report.get("decision_kind") or report.get("selected_route")
    pred_obj = report.get("selected_route_elapsed_prediction") or {}
    pred_us = float(pred_obj.get("predicted_microseconds", 0.0))
    meas_us = _measure_us(launch, tmp_path / f"prof_{case_id}")
    rel_err = (pred_us - meas_us) / meas_us if meas_us > 0 else 0.0

    print(
        f"[GUARD] {case_id:28s} route={str(selected):14s} "
        f"pred={pred_us:8.2f}us meas={meas_us:8.2f}us err={rel_err*100:+6.2f}%",
        flush=True,
    )
    if expected_route is not None:
        assert selected == expected_route, f"{case_id}: expected {expected_route}, got {selected}"
    if check_accuracy and pred_us > 0:
        tol = RELATIVE_TOLERANCE_LONG if meas_us >= 20.0 else RELATIVE_TOLERANCE_SHORT
        assert abs(rel_err) <= tol, (
            f"{case_id}: pred={pred_us:.2f}us vs meas={meas_us:.2f}us "
            f"(err={rel_err*100:+.2f}%, tol={tol*100:.0f}%)"
        )
