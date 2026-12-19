"""VCI with immediate and runtime bases in both register orders."""
import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, lower_offline

CASES = [
    (tl.int8, "i8", 256, (-128, -1, 127)),
    (tl.int16, "i16", 128, (-32768, 32640, 32767)),
    (tl.int32, "i32", 64, (-2147483648, -17, 2147483647)),
    (tl.float16, "f16", 128, (-3.5, 0.25, 2048.0)),
    (tl.float32, "f32", 64, (-3.5, 0.25, 16777216.0)),
]


@tla.jit
def vci_kernel(out, base, DT: tl.constexpr, N: tl.constexpr, START: tl.constexpr, DIST: tl.constexpr):
    buf = tla.alloc((4, N), DT, space="ub")
    scalar = tla.cast(base, DT)
    with tla.scope.simd():
        tla.simd.vsts(buf[0, 0], tla.simd.vci(START, dtype=DT), dist=DIST)
        tla.simd.vsts(buf[1, 0], tla.simd.vci(START, dtype=DT, reverse=True), dist=DIST)
        tla.simd.vsts(buf[2, 0], tla.simd.vci(scalar, dtype=DT), dist=DIST)
        tla.simd.vsts(buf[3, 0], tla.simd.vci(scalar, dtype=DT, reverse=True), dist=DIST)
    tla.store_ub_to_gm(buf, tla.view(out, (4, N)))


def specialization(case):
    dtype, tag, lanes, _ = case
    sig = dict(out="*" + tag.replace("f", "fp"), base="fp32" if dtype.is_floating() else "i32")
    args = dict(DT=dtype, N=lanes, START=-0.5 if dtype.is_floating() else -3, DIST=f"NORM_B{dtype.primitive_bitwidth}")
    return sig, args


@pytest.mark.parametrize("case", CASES)
def test_ir(case):
    _, tag, lanes, _ = case
    module, ctx = compile_offline(vci_kernel, *specialization(case))
    text = str(lower_offline(module, ctx))
    ops = [line for line in text.splitlines() if "ave.hir.vci " in line]
    for direction in ("INCREASE", "DECREASE"):
        assert sum(f"<{direction}> : {tag}, vector<{lanes}x{tag}>" in line for line in ops) == 2


@pytest.mark.parametrize("case", CASES)
def test_compile(case):
    compile_native_kernel(vci_kernel, *specialization(case))


@pytest.mark.parametrize("case", CASES)
def test_run(case):
    dtype, _, lanes, bases = case
    _, args = specialization(case)
    out_type = getattr(torch, str(dtype).replace("fp", "float"))
    indices = torch.arange(lanes, dtype=torch.float64 if dtype.is_floating() else torch.int64)
    fixed = (indices + args["START"]).to(out_type)
    for base in bases:
        out = torch.empty((4, lanes), dtype=out_type, device="npu")
        vci_kernel[(1, )](out, base, **args)
        runtime = (indices + base).to(out_type)
        expected = torch.stack((fixed, fixed.flip(0), runtime, runtime.flip(0)))
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
