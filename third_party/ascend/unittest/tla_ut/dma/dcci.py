"""GM and UB DCache maintenance and scalar refresh after a vector write."""

from types import SimpleNamespace

import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import (
    compile_offline,
    lower_offline,
    check_kernel_binary,
)


@tla.jit
def refresh(X, OUT, ENTIRE: tl.constexpr):
    with tla.scope.vector():
        buf = tla.alloc((64, ), tl.float32)
        first = tla.subview(buf, (0, ), (1, ))
        tla.set_ctrl(True, 49)
        tla.load_gm_to_ub(tla.view(X, (64, )), buf)
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
        old = tla.load_scalar(first)
        with tla.scope.simd():
            tla.simd.vsts(buf[0], tla.simd.vdup(old + 1, tl.float32))
        tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.S, 0)
        tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.S, 0)
        tla.dcci(first, entire=ENTIRE)
        new = tla.load_scalar(first)
        tla.set_ctrl(False, 49)
        tla.store_scalar(tla.view(OUT, (1, )), old)
        tla.store_scalar(tla.view(OUT + 1, (1, )), new)


@pytest.mark.parametrize("entire", [False, True])
def test_ir(entire):
    module, ctx = compile_offline(refresh, {"X": "*fp32", "OUT": "*fp32"}, {"ENTIRE": entire})
    text = str(lower_offline(module, ctx))
    mode = "all_cache_lines" if entire else "single_cache_line"
    assert f"dcci(<{mode}>, <ub>" in text


@tla.jit
def refresh_gm(X, ENTIRE: tl.constexpr):
    with tla.scope.vector():
        tla.dcci(tla.view(X, (1, )), entire=ENTIRE)


@pytest.mark.parametrize("entire", [False, True])
def test_ir_gm(entire):
    module, ctx = compile_offline(refresh_gm, {"X": "*fp32"}, {"ENTIRE": entire})
    text = str(lower_offline(module, ctx))
    mode = "all_cache_lines" if entire else "single_cache_line"
    assert f"dcci(<{mode}>, <out>" in text


@pytest.mark.parametrize("space", ["gm", "ub"])
@pytest.mark.parametrize("entire", [False, True])
def test_dcci_arguments(space, entire):
    calls = []
    builder = SimpleNamespace(create_tla_dcci=lambda *args: calls.append(args))
    buf = tla.buffer(object(), tla.buffer_type((1, ), tl.float32, space))
    tla.dcci(buf, entire=tl.constexpr(entire), _semantic=SimpleNamespace(builder=builder))
    assert calls == [(buf.handle, entire)]


def test_dcci_rejects_invalid_arguments():
    buf = tla.buffer(object(), tla.buffer_type((1, ), tl.float32, "ub"))
    l1 = tla.buffer(object(), tla.buffer_type((1, ), tl.float32, "l1"))
    with pytest.raises(TypeError, match="GM or UB"):
        tla.dcci(l1, _semantic=object())
    with pytest.raises(TypeError, match="compile-time bool"):
        tla.dcci(buf, entire=1, _semantic=object())
    builder = SimpleNamespace(_tla_context=SimpleNamespace(vf_mode="simd"))
    with pytest.raises(ValueError, match="SIMD VF"):
        tla.dcci(buf, _semantic=SimpleNamespace(builder=builder))


@pytest.mark.parametrize("entire", [False, True])
def test_run(entire):
    import torch
    import torch_npu  # noqa: F401

    x = torch.full((64, ), 3.0, dtype=torch.float32, device="npu")
    out = torch.empty((2, ), dtype=torch.float32, device="npu")
    kernel = refresh[(1, )](x, out, entire, enable_auto_bind_sub_block=False)
    check_kernel_binary(kernel)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [3.0, 4.0]
