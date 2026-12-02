# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Explicit scalar DCache policy, including DMA scalar fallback."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import compile_offline, lower_offline, get_stages

DTYPES = ["i32", "i64", "fp16", "fp32"]


@tla.jit
def scalar_dcache(X, Y, index, BYPASS: tl.constexpr):
    with tla.scope.vector():
        src = tla.view(X + index * 3 + 1, (1, ))
        dst = tla.view(Y + index * 5 + 2, (1, ))
        value = tla.load_scalar(src, bypass_dcache=BYPASS)
        tla.store_scalar(dst, value, bypass_dcache=BYPASS)


@tla.jit
def scalar_default(X, Y):
    with tla.scope.vector():
        value = tla.load_scalar(tla.view(X, (1, )))
        tla.store_scalar(tla.view(Y, (1, )), value)


@tla.jit
def invalid_policy(X, runtime, POLICY: tl.constexpr, STORE: tl.constexpr, UB: tl.constexpr):
    with tla.scope.vector():
        if UB:
            buf = tla.alloc((1, ), tl.int32, space="ub")
        else:
            buf = tla.view(X, (1, ))
        if POLICY == "runtime":
            policy = runtime
        else:
            policy: tl.constexpr = POLICY
        if STORE:
            tla.store_scalar(buf, 1, bypass_dcache=policy)
        else:
            tla.load_scalar(buf, bypass_dcache=policy)


@tla.jit
def dma_dcache(P, Alias, Out, BYPASS: tl.constexpr):
    with tla.scope.vector():
        # Keeping the whole buffer live preserves this unaligned UB offset.
        storage = tla.alloc((16, ), tl.int32, space="ub")
        tla.fill(storage, 0)
        tile = tla.subview(storage, (1, ), (3, ))
        src = tla.view(P + 1, (3, ))
        tla.load_gm_to_ub(src, tile, bypass_dcache=BYPASS)
        tla.store_ub_to_gm(storage, tla.view(Out, (16, )))
        tla.sync.barrier(tla.sync.PIPE.ALL)
        old = tla.atomic_xchg(Alias + 1, 19)
        tla.sync.barrier(tla.sync.PIPE.ALL)
        tla.load_gm_to_ub(src, tile, bypass_dcache=BYPASS)
        tla.store_ub_to_gm(storage, tla.view(Out + 16, (16, )))
        tla.store_scalar(tla.view(Out + 32, (1, )), old, bypass_dcache=True)


@pytest.mark.parametrize("tag", DTYPES)
@pytest.mark.parametrize("bypass", [False, True])
def test_ir_scalar_policy(tag, bypass):
    module, ctx = compile_offline(scalar_dcache, {"X": "*" + tag, "Y": "*" + tag, "index": "i32"}, dict(BYPASS=bypass))
    text = str(lower_offline(module, ctx))
    accesses = [line for line in text.splitlines() if "memref.load " in line or "memref.store " in line]
    assert len(accesses) == 2
    assert all(("disableDCache" in line) == bypass for line in accesses)


def test_ir_scalar_default():
    module, ctx = compile_offline(scalar_default, {"X": "*i32", "Y": "*i32"}, {})
    assert "disableDCache" not in str(lower_offline(module, ctx))


@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("policy,ub,message", [(1, False, "compile-time bool"), ("yes", False, "compile-time bool"),
                                               ("runtime", False, "compile-time bool"),
                                               (True, True, "requires a GM buffer")])
def test_invalid_scalar_policy(store, policy, ub, message):
    with pytest.raises(Exception, match=message):
        compile_offline(invalid_policy, {"X": "*i32", "runtime": "i1"}, dict(POLICY=policy, STORE=store, UB=ub))


@pytest.mark.parametrize("bypass", [False, True])
def test_ir_dma_policy(bypass):
    module, ctx = compile_offline(dma_dcache, {"P": "*i32", "Alias": "*i32", "Out": "*i32"}, dict(BYPASS=bypass))
    text = str(lower_offline(module, ctx))
    loads = [line for line in text.splitlines() if "hivm.hir.load " in line]
    assert len(loads) == 2
    assert all(("disableDCache" in line) == bypass for line in loads)


def test_run_dma_alias():
    if not get_stages()[2]:
        pytest.skip("requires NPU execution")
    import torch
    import torch_npu  # noqa: F401
    p = torch.arange(2, 18, dtype=torch.int32, device="npu")
    out = torch.full((33, ), -1, dtype=torch.int32, device="npu")
    dma_dcache[(1, )](p, p, out, BYPASS=True)
    torch.npu.synchronize()
    first = [0, 3, 4, 5] + [0] * 12
    second = [0, 19, 4, 5] + [0] * 12
    assert out.cpu().tolist() == first + second + [3]
    assert p.cpu()[1].item() == 19


@pytest.mark.parametrize("store", [False, True])
def test_ir_ub_default(store):
    module, ctx = compile_offline(invalid_policy, {"X": "*i32", "runtime": "i1"},
                                  dict(POLICY=False, STORE=store, UB=True))
    assert "disableDCache" not in str(lower_offline(module, ctx))


@pytest.mark.parametrize("policy", [1, "yes"])
def test_invalid_dma_policy(policy):
    with pytest.raises(Exception, match="bool"):
        compile_offline(dma_dcache, {"P": "*i32", "Alias": "*i32", "Out": "*i32"}, dict(BYPASS=policy))


@pytest.mark.parametrize("bypass", [False, True])
@pytest.mark.parametrize("dtype,bits", [
    ("int8", 0x80),
    ("int16", 0x8000),
    ("int32", 0x80000000),
    ("int64", 0x8000000000000000),
    ("float16", 0x7e35),
    ("bfloat16", 0x7fc5),
    ("float32", 0x7fc12345),
    ("float64", 0x7ff8123456789abc),
])
def test_run_scalar_bits(dtype, bits, bypass):
    if not get_stages()[2]:
        pytest.skip("requires NPU execution")
    import torch
    import torch_npu  # noqa: F401
    dtype = getattr(torch, dtype)
    size = torch.empty((), dtype=dtype).element_size()
    source = torch.full((32 * size, ), 0x35, dtype=torch.uint8)
    source[7 * size:8 * size] = torch.tensor(list(bits.to_bytes(size, "little")), dtype=torch.uint8)
    expected = torch.full((32 * size, ), 0xa5, dtype=torch.uint8)
    x, y = source.view(dtype).npu(), expected.view(dtype).npu()
    scalar_dcache[(1, )](x, y, 2, BYPASS=bypass)
    torch.npu.synchronize()
    expected[12 * size:13 * size] = source[7 * size:8 * size]
    assert torch.equal(y.cpu().view(torch.uint8), expected)
    assert torch.equal(x.cpu().view(torch.uint8), source)
