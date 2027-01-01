"""NCHW GM -> NC1HWC0 L1 -> ND UB -> GM, including offset and channel padding."""
import pytest
import torch
import triton
from triton.compiler.errors import CompilationError
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, lower_offline, matrix

CASES = [
    dict(name="conv2d", dtype=torch.bfloat16, sig="*bf16", c=128, w=256, c0=16),
    dict(name="channel_tail", dtype=torch.float16, sig="*fp16", c=17, w=16, c0=16),
    dict(name="fp32", dtype=torch.float32, sig="*fp32", c=9, w=16, c0=8),
    dict(name="pitched_channels", c=127, w=128, p=256, l=128, offset=128, dtype=torch.bfloat16, sig="*bf16", c0=16),
    dict(name="interleaved_heads", c=64, w=128, p=1024, l=128, offset=384, dtype=torch.float16, sig="*fp16", c0=16),
    dict(name="l1_tail", c=127, w=127, p=255, l=128, offset=128, dtype=torch.bfloat16, sig="*bf16", c0=16),
    dict(name="fp32_panel", c=64, w=64, p=256, l=64, offset=64, dtype=torch.float32, sig="*fp32", c0=8),
]


@tla.jit
def dn2nz(X, Y, C: tl.constexpr, W: tl.constexpr, P: tl.constexpr, L: tl.constexpr, OFFSET: tl.constexpr,
          C0: tl.constexpr):
    dtype: tl.constexpr = X.dtype.element_ty
    C1: tl.constexpr = (C + C0 - 1) // C0
    out = tla.alloc((L, C1 * C0), dtype)
    with tla.scope.cube():
        src = tla.view(X, (1, C, 1, W), strides=(C * P, P, W, 1), offsets=(0, 0, 0, OFFSET))
        tile = tla.alloc((1, C1, 1, L, C0), dtype, space="l1")
        params: tl.constexpr = tla.LoadGM2L1Params(mode=tla.LoadGM2L1Mode.ENABLE_DN2NZ)
        if W < L:
            # Seed the untouched columns from a different panel.
            seed = tla.view(X, (1, C, 1, L), strides=(C * P, P, L, 1))
            tla.load_gm_to_l1(seed, tile, params)
            dst = tla.subview(tile, (0, 0, 0, 0, 0), (1, C1, 1, W, C0))
        else:
            dst = tile
        tla.load_gm_to_l1(src, dst, params)
        tla.copy_l1_to_ub(tla.reshape(tile, (C1, L // 16, 16, C0)), out)
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, 0)
    with tla.scope.vector():
        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
        if tla.sub_block_id() == 0:
            tla.store_ub_to_gm(out, tla.view(Y, (L, C1 * C0)))


def _args(case):
    # W logical columns, GM channel pitch P and physical L1 width L.
    args = dict(C=case["c"], W=case["w"], C0=case["c0"], P=case.get("p", case["w"]), L=case.get("l", case["w"]),
                OFFSET=case.get("offset", 16))
    return {"X": case["sig"], "Y": case["sig"]}, args


@matrix(CASES)
def test_ir(case):
    mod, ctx = compile_offline(dn2nz, *_args(case))
    text = str(lower_offline(mod, ctx))
    assert text.count("hivm.hir.nchw2nc1hwc0 ") == (2 if case["w"] < case.get("l", case["w"]) else 1)
    assert "hivm.hir.nd2nz " not in text


@matrix(CASES)
def test_compile(case):
    compile_native_kernel(dn2nz, *_args(case))


@matrix(CASES)
def test_run(case):
    _, args = _args(case)
    c, w, c0, pitch, width, offset = (args[k] for k in ("C", "W", "C0", "P", "L", "OFFSET"))
    x = (torch.arange(c * pitch + offset) % 251).to(case["dtype"])
    expected = torch.zeros((width, triton.cdiv(c, c0) * c0), dtype=x.dtype)
    expected[:, :c] = x[:c * pitch].reshape(c, pitch)[:, :width].T
    expected[:w, :c] = x[offset:].reshape(c, pitch)[:, :w].T
    y = torch.full((expected.numel() + 32, ), -1, dtype=x.dtype, device="npu")
    dn2nz[(1, )](x.npu(), y[16:-16], **args)
    torch.testing.assert_close(y.cpu(), torch.nn.functional.pad(expected.flatten(), (16, 16), value=-1), rtol=0, atol=0)


def test_fp8_rejected_by_dn2nz(capfd):
    with pytest.raises(RuntimeError, match="verification failed"):
        compile_offline(dn2nz, {"X": "*fp8e4nv", "Y": "*fp8e4nv"}, dict(C=32, W=16, C0=32, P=16, L=16, OFFSET=0))
    assert "hivm.hir.nchw2nc1hwc0" in capfd.readouterr().err


@tla.jit
def invalid(X, SRC: tl.constexpr, DST: tl.constexpr, STRIDES: tl.constexpr, CACHE: tl.constexpr):
    with tla.scope.cube():
        src = tla.view(X, SRC) if STRIDES is None else tla.view(X, SRC, strides=STRIDES)
        dst = tla.alloc(DST, tl.float16, space="l1")
        tla.load_gm_to_l1(src, dst, tla.LoadGM2L1Params(mode=tla.LoadGM2L1Mode.ENABLE_DN2NZ, l2_cache_ctrl=CACHE))


@pytest.mark.parametrize("src,dst,strides,cache,message", [
    ((1, 16, 1, 128), (1, 1, 1, 128, 16), (1024, 64, 128, 1), None, "non-overlapping"),
    ((1, 16, 2, 16), (1, 1, 2, 16, 16), (1024, 64, 32, 1), None, "contiguous spatial"),
    ((1, 16, 1, 16), (1, 1, 1, 16, 16), (512, 32, 32, 2), None, "contiguous spatial"),
    ((2, 16, 1, 16), (2, 1, 1, 16, 16), (1024, 32, 16, 1), None, "batch stride"),
    ((16, 16), (1, 1, 1, 16, 16), None, None, "rank-4 NCHW source"),
    ((1, 17, 1, 16), (1, 1, 1, 16, 16), None, None, "destination C1 dimension"),
    ((1, 16, 1, 16), (1, 1, 1, 16, 8), None, None, "destination C0 dimension"),
    ((4096, 16, 1, 1), (4096, 1, 1, 1, 16), None, None, "N <= 4095"),
    ((1, 16, 1, 16385), (1, 1, 1, 16385, 16), None, None, "H*W <= 16384"),
    ((1, 64, 1, 16384), (1, 4, 1, 16384, 16), None, None, "C1*pitch <= 65535"),
    ((1, 16, 1, 16), (1, 1, 1, 16, 16), None, 1, "l2_cache_ctrl"),
])
def test_invalid(src, dst, strides, cache, message, capfd):
    with pytest.raises(Exception) as exc:
        compile_offline(invalid, {"X": "*fp16"}, {"SRC": src, "DST": dst, "STRIDES": strides, "CACHE": cache})
    assert message in str(exc.value) or message in capfd.readouterr().err


@tla.jit
def wide_parent(X, C1: tl.constexpr, WIDTH: tl.constexpr):
    with tla.scope.cube():
        src = tla.view(X, (1, C1 * 16, 1, 16))
        tile = tla.alloc((1, C1, 1, WIDTH, 16), tl.float16, space="l1")
        dst = tla.subview(tile, (0, 0, 0, 0, 0), (1, C1, 1, 16, 16))
        tla.load_gm_to_l1(src, dst, tla.LoadGM2L1Params(mode=tla.LoadGM2L1Mode.ENABLE_DN2NZ))


@pytest.mark.parametrize("c1,width", [(1, 16385), (4, 16384)])
def test_physical_pitch_limits(c1, width):
    # The logical tile fits. Its parent pitch does not fit MTE2_NZ_PARA.
    with pytest.raises(CompilationError, match="C1 pitch"):
        compile_offline(wide_parent, {"X": "*fp16"}, dict(C1=c1, WIDTH=width))
