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
    assert text.count("memref_ext.load volatile") == 1
    assert text.count("memref_ext.store volatile") == 1
    assert "memref<1xi64, #hivm.address_space<ssbuf>>" in text
    assert "memref.alloc" not in text


@tla.jit
def _words():
    return tla.alloc((2, ), tl.int32, space="ssbuf")


@tla.jit
def _as_pair(words):
    return tla.reinterpret(words, tl.int64)


@tla.jit
def wide_store(OUT):
    with tla.scope.vector():
        first = _words()
        second = _words()
        tla.store_scalar(_as_pair(first), 0x1122334455667788)
        tla.store_scalar(_as_pair(second), 7)
        # Chained reinterpret across a nested scope aliases the same slot.
        roundtrip = tla.reinterpret(_as_pair(first), tl.int32)
        tla.store_scalar(tla.view(OUT, (1, )), tla.load_scalar(tla.reinterpret(roundtrip, tl.int64)))
        tla.store_scalar(tla.view(OUT + 1, (1, )), tla.load_scalar(_as_pair(second)))


def test_ir_helper_allocations():
    module, ctx = compile_offline(wide_store, {"OUT": "*i64"}, {})
    text = str(lower_offline(module, ctx))
    assert "arith.constant 32 : i64" in text
    assert "memref.alloc" not in text


def test_reinterpret_rejects_subview():
    buf = tla.buffer(None, tla.buffer_type((2, ), tl.int32, "ssbuf", offset=None))
    with pytest.raises(ValueError, match="static contiguous SSBUF allocation"):
        tla.reinterpret(buf, tl.int64, _semantic=object())


@pytest.mark.parametrize("kernel,expected", [
    (vote_pair, [(11 << 32) | 10]),
    (wide_store, [0x1122334455667788, 7]),
])
def test_run(kernel, expected):
    import torch
    import torch_npu  # noqa: F401

    out = torch.empty((len(expected), ), dtype=torch.int64, device="npu")
    compiled = kernel[(1, )](out, enable_auto_bind_sub_block=False)
    check_kernel_binary(compiled)
    torch.npu.synchronize()
    assert out.cpu().tolist() == expected
