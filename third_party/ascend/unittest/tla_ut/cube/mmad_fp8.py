"""Ascend950 FP8 ND-to-NZ loads feeding plain MMAD with FP32 accumulation."""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError

from utils.tla_test_utils import check_kernel_binary, compile_offline, get_stages, lower_offline, matrix

FORMATS = {
    "fp8e4nv": ("float8_e4m3fn", "f8E4M3FN"),
    "fp8e5": ("float8_e5m2", "f8E5M2"),
}
CONFIGS = [
    dict(name=dtype + ("_nt" if transpose_b else "_nn"), dtype=dtype, transpose_b=transpose_b)
    for dtype in FORMATS
    for transpose_b in (False, True)
]


@tla.jit
def product(A, B, O, TRANSPOSE_B: tl.constexpr):
    with tla.scope.cube():
        a = tla.alloc((2, 2, 16, 32), A.dtype.element_ty, space="l1")
        if TRANSPOSE_B:
            b = tla.alloc((2, 2, 16, 32), B.dtype.element_ty, space="l1")
            tla.load_gm_to_l1(tla.view(B, (32, 64)), b)
        else:
            b = tla.alloc((1, 4, 16, 32), B.dtype.element_ty, space="l1")
            tla.load_gm_to_l1(tla.view(B, (64, 32)), b)
        acc = tla.alloc((2, 2, 16, 16), tl.float32, space="l0c")
        tla.load_gm_to_l1(tla.view(A, (32, 64)), a)
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 0)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 0)
        tla.cube.mmad(a, b, acc, transpose_b=TRANSPOSE_B, clear_accum=True)
        tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
        tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
        tla.store_l0c_to_gm(acc, tla.view(O, (32, 32)), tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND))


@tla.jit
def load_only(src, SHAPE: tl.constexpr):
    with tla.scope.cube():
        dst = tla.alloc(SHAPE, src.dtype.element_ty, space="l1")
        tla.load_gm_to_l1(tla.view(src, (32, 64)), dst)


@pytest.mark.parametrize("dtype", FORMATS)
@pytest.mark.parametrize("shape", [(32, 64), (4, 2, 16, 16)])
def test_fp8_load_rejects_invalid_nz_destination(dtype, shape):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"TLA API load_gm_to_l1 FP8 is experimental", category=UserWarning)
        with pytest.raises(CompilationError, match="4-D NZ destination with last dimension 32"):
            compile_offline(load_only, {"src": "*" + dtype}, {"SHAPE": shape})


def test_fp16_load_does_not_warn():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"TLA API load_gm_to_l1 .*experimental", category=UserWarning)
        compile_offline(load_only, {"src": "*fp16"}, {"SHAPE": (4, 2, 16, 16)})


@matrix(CONFIGS)
def test_ir(case, output_dir=None):
    ptr = "*" + case["dtype"]
    with pytest.warns(UserWarning, match=r"TLA API (load_gm_to_l1|mmad) FP8 is experimental") as caught:
        module, ctx = compile_offline(product, dict(A=ptr, B=ptr, O="*fp32"), dict(TRANSPOSE_B=case["transpose_b"]),
                                      output_dir=output_dir)
    for api in ("load_gm_to_l1", "mmad"):
        assert any(f"TLA API {api} FP8 is experimental" in str(w.message)
                   and Path(w.filename).resolve() == Path(__file__).resolve() for w in caught)
    text = str(lower_offline(module, ctx, output_dir=output_dir))
    dtype = FORMATS[case["dtype"]][1]
    loads = [line for line in text.splitlines() if "hivm.hir.nd2nz " in line]
    assert len(loads) == 2 and all(line.count(dtype) == 2 for line in loads)
    mmads = [line for line in text.splitlines() if "hivm.hir.mmadL1 " in line]
    assert len(mmads) == 1 and mmads[0].count(dtype) == 2 and "xf32" in mmads[0]
    assert ("b_transpose" in mmads[0]) == case["transpose_b"]
    print("IR PASS:", case["name"])


def launch(case, compile_only=False):
    rng = torch.Generator().manual_seed(7)
    dtype = getattr(torch, FORMATS[case["dtype"]][0])
    tb = case["transpose_b"]
    a = torch.randn((32, 64), generator=rng).to(dtype)
    b = torch.randn((32, 64) if tb else (64, 32), generator=rng).to(dtype)
    # Transfer the bits as bytes, then restore the FP8 pointer type for JIT.
    x, y = (v.view(torch.uint8).npu().view(dtype) for v in (a, b))
    out = torch.full((32, 32), float("nan"), device="npu", dtype=torch.float32)
    options = dict(TRANSPOSE_B=tb, enable_auto_bind_sub_block=False)
    if compile_only:
        return product.warmup(x, y, out, grid=(1, ), **options)
    product[(1, )](x, y, out, **options)
    torch.npu.synchronize()
    return out.cpu(), a.float() @ (b.float().T if tb else b.float())


@matrix(CONFIGS)
def test_compile(case):
    check_kernel_binary(launch(case, compile_only=True))


@matrix(CONFIGS)
def test_run(case):
    actual, expected = launch(case)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)
    print("ACCURACY PASS:", case["name"], "max_abs_error", (actual - expected).abs().max().item())


if __name__ == "__main__":
    do_ir, do_compile, do_run = get_stages()
    for case in CONFIGS:
        if do_ir:
            test_ir(case)
        if do_compile:
            test_compile(case)
        if do_run:
            test_run(case)
