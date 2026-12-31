"""NCHW GM -> NC1HWC0 L1 -> ND UB -> GM, including offset and channel padding."""
import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, lower_offline, matrix

CASES = [
    dict(name="conv2d", dtype=torch.bfloat16, sig="*bf16", c=128, w=256, c0=16),
    dict(name="channel_tail", dtype=torch.float16, sig="*fp16", c=17, w=16, c0=16),
    dict(name="fp32", dtype=torch.float32, sig="*fp32", c=9, w=16, c0=8),
]


@tla.jit
def dn2nz(X, Y, C: tl.constexpr, W: tl.constexpr, C0: tl.constexpr):
    dtype: tl.constexpr = X.dtype.element_ty
    C1: tl.constexpr = (C + C0 - 1) // C0
    out = tla.alloc((W, C1 * C0), dtype)
    with tla.scope.cube():
        src = tla.view(X, (1, C, 1, W), offsets=(0, 0, 0, 16))
        dst = tla.alloc((1, C1, 1, W, C0), dtype, space="l1")
        tla.load_gm_to_l1(src, dst, tla.LoadGM2L1Params(mode=tla.LoadGM2L1Mode.ENABLE_DN2NZ))
        tla.copy_l1_to_ub(tla.reshape(dst, (C1, W // 16, 16, C0)), out)
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, 0)
    with tla.scope.vector():
        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
        if tla.sub_block_id() == 0:
            tla.store_ub_to_gm(out, tla.view(Y, (W, C1 * C0)))


def _args(case):
    return {"X": case["sig"], "Y": case["sig"]}, {"C": case["c"], "W": case["w"], "C0": case["c0"]}


@matrix(CASES)
def test_ir(case):
    mod, ctx = compile_offline(dn2nz, *_args(case))
    text = str(lower_offline(mod, ctx))
    assert text.count("hivm.hir.nchw2nc1hwc0 ") == 1
    assert "hivm.hir.nd2nz " not in text


@matrix(CASES)
def test_compile(case):
    compile_native_kernel(dn2nz, *_args(case))


@matrix(CASES)
def test_run(case):
    c, w, c0 = case["c"], case["w"], case["c0"]
    x = (torch.arange(c * w + 16) % 251).to(case["dtype"])
    expected = torch.zeros((w, triton.cdiv(c, c0) * c0), dtype=x.dtype)
    expected[:, :c] = x[16:].reshape(c, w).T
    y = torch.full((expected.numel() + 32, ), -1, dtype=x.dtype, device="npu")
    dn2nz[(1, )](x.npu(), y[16:-16], c, w, c0)
    torch.testing.assert_close(y.cpu(), torch.nn.functional.pad(expected.flatten(), (16, 16), value=-1), rtol=0, atol=0)


def test_fp8_rejected_by_dn2nz(capfd):
    with pytest.raises(RuntimeError, match="verification failed"):
        compile_offline(dn2nz, {"X": "*fp8e4nv", "Y": "*fp8e4nv"}, {"C": 32, "W": 16, "C0": 32})
    assert "hivm.hir.nchw2nc1hwc0" in capfd.readouterr().err


@tla.jit
def invalid(X, SRC: tl.constexpr, DST: tl.constexpr, STRIDES: tl.constexpr, CACHE: tl.constexpr):
    with tla.scope.cube():
        src = tla.view(X, SRC) if STRIDES is None else tla.view(X, SRC, strides=STRIDES)
        dst = tla.alloc(DST, tl.float16, space="l1")
        tla.load_gm_to_l1(src, dst, tla.LoadGM2L1Params(mode=tla.LoadGM2L1Mode.ENABLE_DN2NZ, l2_cache_ctrl=CACHE))


@pytest.mark.parametrize("src,dst,strides,cache,message", [
    ((1, 127, 1, 128), (1, 8, 1, 128, 16), (32512, 256, 128, 1), None, "contiguous"),
    ((1, 64, 1, 128), (1, 4, 1, 128, 16), (65536, 1024, 128, 1), None, "contiguous"),
    ((16, 16), (1, 1, 1, 16, 16), None, None, "rank-4 NCHW source"),
    ((1, 17, 1, 16), (1, 1, 1, 16, 16), None, None, "destination C1 dimension"),
    ((1, 16, 1, 16), (1, 1, 1, 16, 8), None, None, "destination C0 dimension"),
    ((4096, 16, 1, 1), (4096, 1, 1, 1, 16), None, None, "N <= 4095"),
    ((1, 16, 1, 16385), (1, 1, 1, 16385, 16), None, None, "H*W <= 16384"),
    ((1, 64, 1, 16384), (1, 4, 1, 16384, 16), None, None, "C1*H*W <= 65535"),
    ((1, 16, 1, 16), (1, 1, 1, 16, 16), None, 1, "l2_cache_ctrl"),
])
def test_invalid(src, dst, strides, cache, message, capfd):
    with pytest.raises(Exception) as exc:
        compile_offline(invalid, {"X": "*fp16"}, {"SRC": src, "DST": dst, "STRIDES": strides, "CACHE": cache})
    assert message in str(exc.value) or message in capfd.readouterr().err
