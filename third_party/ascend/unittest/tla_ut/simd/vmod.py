"""Signed remainder under the default predicate, a prefix and a runtime mask."""
import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, lower_offline


@tla.jit
def remainder(X, Y, M, O, T: tl.constexpr, N: tl.constexpr, DIST: tl.constexpr):
    MT: tl.constexpr = tl.int16 if N == 128 else tl.int32
    x = tla.alloc((N, ), T, space="ub")
    y = tla.alloc((N, ), T, space="ub")
    m = tla.alloc((N, ), MT, space="ub")
    out = tla.alloc((3, N), T, space="ub")
    tla.load_gm_to_ub(tla.view(X, (N, )), x)
    tla.load_gm_to_ub(tla.view(Y, (N, )), y)
    tla.load_gm_to_ub(tla.view(M, (N, )), m)
    with tla.scope.simd():
        a = tla.simd.vlds(x[0])
        b = tla.simd.vlds(y[0])
        prefix = tla.simd.pset(2048 // N, "VL8")
        mask = tla.simd.vcmps(tla.simd.vlds(m[0]), 0, op=tla.simd.CMP.NE)
        # Store every lane so the store cannot hide an incorrectly computed tail.
        tla.simd.vsts(out[0, 0], tla.simd.vmod(a, b), dist=DIST)
        tla.simd.vsts(out[1, 0], tla.simd.vmod(a, b, prefix), dist=DIST)
        tla.simd.vsts(out[2, 0], tla.simd.vmod(a, b, mask=mask), dist=DIST)
    tla.store_ub_to_gm(out, tla.view(O, (3, N)))


def specialization(bits):
    ty = f"*i{bits}"
    sig = dict(X=ty, Y=ty, M="*i16" if bits == 16 else "*i32", O=ty)
    args = dict(T=getattr(tl, f"int{bits}"), N=max(64, 2048 // bits), DIST=f"NORM_B{bits}")
    return sig, args


@pytest.mark.parametrize("bits", [16, 32, 64])
def test_ir(bits):
    sig, args = specialization(bits)
    module, ctx = compile_offline(remainder, sig, args)
    lines = str(lower_offline(module, ctx)).splitlines()
    ops = [line for line in lines if "ave.hir.vmod " in line]
    assert len(ops) == 3
    for op, pattern in zip(ops, ("ave.hir.pge <ALL>", "ave.hir.pge <VL8>", "ave.hir.vcmp <NE>")):
        predicate = op.split(" : ")[0].split(", ")[-1]
        assert any(f"{predicate} = {pattern}" in line for line in lines), op


@pytest.mark.parametrize("bits", [16, 32, 64])
def test_compile(bits):
    compile_native_kernel(remainder, *specialization(bits))


@pytest.mark.parametrize("bits", [16, 32, 64])
def test_run(bits):
    _, args = specialization(bits)
    n = args["N"]
    dtype = getattr(torch, f"int{bits}")
    large = (1 << (bits - 2)) + 17
    x = torch.tensor([-10, 10, -10, 10, large, -large, 0, 33] * (n // 8), dtype=dtype)
    y = torch.tensor([3, -3, -3, 3, 37, -37, 9, 11] * (n // 8), dtype=dtype)
    ref = torch.fmod(x, y)
    lanes = torch.arange(n)
    out = torch.empty((3, n), dtype=dtype, device="npu")
    for active in (lanes % 3 == 1, lanes < 0):
        mask = active.to(torch.int16 if bits == 16 else torch.int32)
        remainder[(1, )](x.npu(), y.npu(), mask.npu(), out, **args)
        expected = torch.stack([ref, ref * (lanes < 8), ref * active])
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
