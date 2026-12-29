"""Per-load L2 policies for Exp and SwiGLU, and an indexed UB read for ScatterBlockUpdate."""
import sys
from pathlib import Path

# Do not let this category's copy.py shadow Python's standard library.
_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, get_stages, lower_offline

SIGNATURE = {"X": "*fp32", "Y": "*fp32"}
SCATTER = {"X": "*fp32", "Ids": "*i32", "Y": "*fp32"}


@tla.jit
def activation_tile(X, Y, GATED: tl.constexpr):
    x = tla.alloc((64, ), tl.float32)
    y = tla.alloc((64, ), tl.float32)
    if GATED:
        gate = tla.alloc((64, ), tl.float32)
        stream: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_CLEAN)
        tla.load_gm_to_ub(tla.view(X, (64, )), x, stream)
        tla.load_gm_to_ub(tla.view(X + 64, (64, )), gate, stream)
    else:
        keep: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_KEEP)
        tla.load_gm_to_ub(tla.view(X, (64, )), x, keep)
    with tla.scope.simd():
        a = tla.simd.vlds(x[0])
        if GATED:
            b = tla.simd.vlds(gate[0])
            denom = tla.simd.vadds(tla.simd.vexp(tla.simd.vneg(a)), 1.0)
            tla.simd.vsts(y[0], tla.simd.vmul(tla.simd.vdiv(a, denom), b))
        else:
            tla.simd.vsts(y[0], tla.simd.vexp(a))
    tla.store_ub_to_gm(y, tla.view(Y, (64, )))


@tla.jit
def scatter_block(X, Ids, Y):
    with tla.scope.vector():
        ids = tla.alloc((128, ), tl.int32)
        block = tla.alloc((64, ), tl.float32)
        tla.load_gm_to_ub(tla.view(Ids, (128, )), ids)
        tla.load_gm_to_ub(tla.view(X, (64, )), block)
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
        row = tla.load_scalar(tla.subview(ids, (64, ), (1, )))
        tla.store_ub_to_gm(block, tla.view(Y + row * 64, (64, )))


def test_ir():
    for gated, mode, count in ((False, 4, 1), (True, 5, 2)):
        mod, ctx = compile_offline(activation_tile, SIGNATURE, {"GATED": gated})
        text = str(lower_offline(mod, ctx))
        loads = [line for line in text.splitlines() if "hivm.hir.load " in line]
        assert len(loads) == count and all(f"l2_cache_mode = {mode} : i32" in line for line in loads)
        store = next(line for line in text.splitlines() if "hivm.hir.store " in line)
        assert "l2_cache_mode" not in store
    mod, ctx = compile_offline(scatter_block, SCATTER, {})
    text = str(lower_offline(mod, ctx))
    index = next(line for line in text.splitlines() if "memref.load " in line)
    assert "memref<1xi32" in index and "offset: 64" in index and "address_space<ub>" in index
    assert "hivm.hir.store " in text


def test_compile():
    for gated in (False, True):
        compile_native_kernel(activation_tile, SIGNATURE, {"GATED": gated})
    compile_native_kernel(scatter_block, SCATTER, {})


def test_run():
    x = torch.linspace(-3, 3, 128)
    y = torch.empty(64, device="npu")
    for gated in (False, True):
        activation_tile[(1, )](x.npu(), y, GATED=gated)
        expected = torch.nn.functional.silu(x[:64]) * x[64:] if gated else x[:64].exp()
        torch.testing.assert_close(y.cpu(), expected, rtol=1e-5, atol=1e-6)
    ids = torch.zeros(128, dtype=torch.int32)
    ids[64] = 2
    output = torch.full((3, 64), -1., device="npu")
    scatter_block[(1, )](x.npu(), ids.npu(), output)
    expected = torch.full((3, 64), -1.)
    expected[2] = x[:64]
    torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)


if __name__ == "__main__":
    do_ir, do_compile, do_run = get_stages()
    if do_ir:
        test_ir()
    if do_compile:
        test_compile()
    if do_run:
        test_run()
