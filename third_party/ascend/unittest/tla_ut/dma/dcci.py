"""Scalar UB cache refresh after a vector write, in line and whole-cache modes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import (
    compile_offline,
    lower_offline,
    get_stages,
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


@pytest.mark.parametrize("entire", [False, True])
def test_run(entire):
    if not get_stages()[2]:
        pytest.skip("NPU execution not requested")
    import torch
    import torch_npu

    x = torch.full((64, ), 3.0, dtype=torch.float32, device="npu")
    out = torch.empty((2, ), dtype=torch.float32, device="npu")
    kernel = refresh[(1, )](x, out, entire, enable_auto_bind_sub_block=False)
    check_kernel_binary(kernel)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [3.0, 4.0]
