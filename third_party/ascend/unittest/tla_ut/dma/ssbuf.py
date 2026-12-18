"""Two sibling AIV i32 votes are observed by one native AIC i64 load."""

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
def vote_pair(OUT):
    words = tla.alloc((2, ), tl.int32, space="ssbuf")
    pair = tla.reinterpret(words, tl.int64)
    with tla.scope.vector():
        lane = tla.sub_block_id()
        tla.store_scalar(tla.subview(words, (lane, ), (1, )), lane + 10)
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 1)
    with tla.scope.cube():
        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
        tla.store_scalar(tla.view(OUT, (1, )), tla.load_scalar(pair))
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 1)


def test_ir():
    module, ctx = compile_offline(vote_pair, {"OUT": "*i64"}, {})
    text = str(lower_offline(module, ctx))
    assert text.count("hivm.hir.ssbuf_load") == 1
    assert text.count("hivm.hir.ssbuf_store") == 1
    assert "-> i64" in text
    assert "memref.alloc" not in text


@pytest.mark.parametrize("dtype", [tl.float32, tl.int16])
def test_invalid_dtype(dtype):
    with pytest.raises(TypeError, match="32/64-bit"):
        tla.alloc((1, ), dtype, space="ssbuf", _semantic=object())


@tla.jit
def reserve(N: tl.constexpr):
    tla.alloc((1, ), tl.int32, space="ssbuf")
    words = tla.alloc((N, ), tl.int32, space="ssbuf")
    tla.reinterpret(words, tl.int64)


def test_reservation():
    module, _ = compile_offline(reserve, {}, {"N": 2})
    assert "32 : i64" in str(module)
    from triton.compiler.errors import CompilationError
    with pytest.raises(CompilationError, match="whole number"):
        compile_offline(reserve, {}, {"N": 3})
    with pytest.raises(CompilationError, match="capacity"):
        compile_offline(reserve, {}, {"N": 768})


def test_run():
    if not get_stages()[2]:
        pytest.skip("NPU execution not requested")
    import torch
    import torch_npu

    out = torch.empty((1, ), dtype=torch.int64, device="npu")
    kernel = vote_pair[(1, )](out, enable_auto_bind_sub_block=False)
    check_kernel_binary(kernel)
    torch.npu.synchronize()
    assert out.item() == (11 << 32) | 10


@tla.jit
def wide_store(OUT):
    with tla.scope.vector():
        slot = tla.alloc((1, ), tl.int64, space="ssbuf")
        tla.store_scalar(slot, 0x1122334455667788)
        tla.store_scalar(tla.view(OUT, (1, )), tla.load_scalar(slot))


def test_run_wide_store():
    if not get_stages()[2]:
        pytest.skip("NPU execution not requested")
    import torch
    import torch_npu
    out = torch.empty((1, ), dtype=torch.int64, device="npu")
    kernel = wide_store[(1, )](out, enable_auto_bind_sub_block=False)
    check_kernel_binary(kernel)
    torch.npu.synchronize()
    assert out.item() == 0x1122334455667788
