"""Inclusive scans and indexed UB reads through the native TLA path."""
import math
import sys
from pathlib import Path

import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.tla_test_utils import compile_native_kernel, compile_offline, lower_offline, matrix

CASES = [
    dict(name="table", op="vgather", shape=(320, ), out=(129, ), dtype="i32"),
    dict(name="rows", op="vgather", shape=(32, 128), out=(1, 128)),
    dict(name="sum", op="vcumsum", shape=(65, )),
    dict(name="sum_cross_block", op="vcumsum", shape=(1025, )),
    dict(name="suffix_cross_block", op="vcumsum", shape=(1025, ), reverse=True),
    dict(name="suffix", op="vcumsum", shape=(64, 16), reverse=True, comp=True),
    dict(name="volume", op="vcumsum", shape=(64, 8, 8)),
    dict(name="compensated", op="vcumsum", shape=(17, 2, 8), comp=True),
    dict(name="product", op="vcumprod", shape=(3, )),
    dict(name="reverse_product", op="vcumprod", shape=(7, 16), reverse=True),
    dict(name="product_3d", op="vcumprod", shape=(5, 2, 8)),
]


@tla.jit
def indexed_roundtrip(X, Y):
    with tla.scope.vector():
        offsets = tla.alloc((32,), tl.int64)
        mask = tla.alloc((32,), tl.int8)
        other = tla.alloc((32,), tl.float32)
        data = tla.alloc((32,), tl.float32)
        shifted = tla.alloc((32,), tl.int32)
        tla.indirect_load(X, offsets, data, mask=mask, other=other, is_volatile=False)
        bits = tla.bitcast_view(data, tl.int32)
        tla.vshr(bits, 23, shifted, is_signed=False, rounding=False)
        tla.indirect_store(data, offsets, Y, mask=mask)


def test_indexed_roundtrip_ir():
    module, ctx = compile_offline(indexed_roundtrip, {"X": "*fp32", "Y": "*fp32"}, {})
    lowered = lower_offline(module, ctx)
    assert lowered.verify()
    text = str(lowered)
    assert text.count("hivm.hir.indirect_load ") == 1
    assert text.count("hivm.hir.indirect_store ") == 1
    assert "isVolatile = false" in text
    assert "memref<32xi64" in text
    assert "hivm.hir.bitcast " in text
    shift = next(line for line in text.splitlines() if "hivm.hir.vshr " in line)
    assert "is_signed : false" in shift
    assert "round : false" in shift


@tla.jit
def _kernel(X, I, Y, OP: tl.constexpr, DTYPE: tl.constexpr, SHAPE: tl.constexpr, OUT: tl.constexpr,
            REVERSE: tl.constexpr, COMP: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc(SHAPE, DTYPE)
        dst = tla.alloc(OUT, DTYPE)
        tla.load_gm_to_ub(tla.view(X, SHAPE), src)
        if OP == "vgather":
            indices = tla.alloc(OUT, tl.int32)
            tla.load_gm_to_ub(tla.view(I, OUT), indices)
            tla.load_gm_to_ub(tla.view(Y, OUT), dst)
            tla.vgather(src, indices, dst)
        elif OP == "vcumsum":
            tla.vcumsum(src, dst, axis=0, reverse=REVERSE, needs_compensation=COMP)
        else:
            tla.vcumprod(src, dst, reverse=REVERSE)
        tla.store_ub_to_gm(dst, tla.view(Y, OUT))


def _args(case):
    dtype = case.get("dtype", "fp32")
    signature = dict(X="*" + dtype, I="*i32", Y="*" + dtype)
    constants = dict(
        OP=case["op"],
        DTYPE=tl.int32 if dtype == "i32" else tl.float32,
        SHAPE=case["shape"],
        OUT=case.get("out", case["shape"]),
        REVERSE=case.get("reverse", False),
        COMP=case.get("comp", False),
    )
    return signature, constants


@matrix(CASES)
def test_ir(case):
    signature, constants = _args(case)
    module, ctx = compile_offline(_kernel, signature, constants)
    text = str(lower_offline(module, ctx))
    assert text.count("hivm.hir." + case["op"] + " ") == 1
    assert ("needs_compensation" in text) == constants["COMP"]
    assert ("temp_buffer(" in text) == (case["op"] == "vcumsum" and len(case["shape"]) == 1)
    if case["op"] == "vgather":
        assert "gather_axis = 0" in text and "#hivm.vf_mode<SIMT>" in text
    else:
        assert "cum_dims = [0] reverse = " + str(constants["REVERSE"]).lower() in text


@matrix(CASES)
def test_compile(case):
    kernel = compile_native_kernel(_kernel, *_args(case))
    simt = case["op"] == "vgather" or (case["op"] == "vcumsum" and len(case["shape"]) == 1)
    assert kernel.metadata.parallel_mode == ("mix_simd_simt" if simt else "simd")


@matrix(CASES)
def test_run(case):
    _, args = _args(case)
    shape, out = args["SHAPE"], args["OUT"]
    data = torch.arange(math.prod(shape)).reshape(shape)
    if case["op"] == "vgather":
        x = data.to(torch.int32 if args["DTYPE"] == tl.int32 else torch.float32)
        bound = shape[0]
        values = [7, -1, bound, -bound, -bound - 1, 0, 2**31 - 1, -(2**31)]
        idx = torch.tensor(values, dtype=torch.int32)[torch.arange(math.prod(out)) % len(values)].reshape(out)
        valid = (idx >= -bound) & (idx < bound)
        expected = torch.where(valid, x.gather(0, idx.long() % bound), -73)
    else:
        idx = torch.zeros(1, dtype=torch.int32)
        x = ((data * 3 + data // 7) % 7 - 3).float()
        if args["COMP"]:
            # A float32 running sum would lose 1 between the two large terms.
            x[:3] = torch.tensor([2**25, 1, -(2**25)]).reshape((3, ) + (1, ) * (x.ndim - 1))
        op = torch.cumsum if case["op"] == "vcumsum" else torch.cumprod
        expected = op(x.double(), 0).float()
        if args["REVERSE"]:
            expected = op(x.flip(0).double(), 0).flip(0).float()
    result = torch.full(out, -73, dtype=x.dtype, device="npu")
    _kernel[(1, )](x.npu(), idx.npu(), result, **args)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@tla.jit
def _invalid(X, flag, CASE: tl.constexpr):
    with tla.scope.vector():
        a = tla.alloc((2, 8), tl.float32)
        b = tla.alloc((2, 8), tl.float32)
        i = tla.alloc((2, 8), tl.int32)
        if CASE == "axis":
            tla.vgather(a, i, b, axis=1)
        elif CASE == "indices":
            tla.vgather(a, b, b)
        elif CASE == "shape":
            tla.vgather(a, i, tla.alloc((1, 8), tl.float32))
        elif CASE == "columns":
            tla.vgather(tla.alloc((3, 16), tl.float32), i, b)
        elif CASE == "alias":
            tla.vgather(a, i, a)
        elif CASE == "alias_indices":
            tla.vgather(tla.alloc((3, 8), tl.int32), i, i)
        elif CASE == "gm":
            tla.vcumprod(tla.view(X, (2, 8)), b)
        elif CASE == "offset":
            tla.vcumsum(tla.subview(a, (1, 0), (1, 8)), b)
        elif CASE == "dtype":
            tla.vcumsum(i, b)
        elif CASE == "rank":
            tla.vcumsum(tla.reshape(a, (16, )), tla.reshape(b, (16, )), needs_compensation=True)
        elif CASE == "reverse":
            tla.vcumprod(a, b, reverse=flag)
        elif CASE == "compensation":
            tla.vcumsum(a, b, needs_compensation=1)
        elif CASE == "alignment":
            tla.vcumsum(tla.reshape(a, (4, 4)), tla.reshape(b, (4, 4)))
        elif CASE == "reshape":
            tla.vcumsum(tla.reshape(a, (16, )), tla.reshape(a, (16, )))
        elif CASE == "vf":
            with tla.scope.simd():
                tla.vcumprod(a, b)


@pytest.mark.parametrize("case,error", [
    ("axis", "constexpr axis"),
    ("indices", "int32 indices"),
    ("shape", "indices shaped like dst"),
    ("columns", "non-axis dimensions"),
    ("alias", "separate destination"),
    ("alias_indices", "separate destination"),
    ("gm", "UB buffers"),
    ("offset", "offset zero"),
    ("dtype", "float32 buffers"),
    ("rank", "requires a 2D or 3D"),
    ("reverse", "compile-time bool"),
    ("compensation", "compile-time bool"),
    ("alignment", "multiple of 8"),
    ("reshape", "separate destination"),
    ("vf", "outside a VF"),
])
def test_invalid(case, error):
    with pytest.raises(CompilationError, match=error):
        compile_offline(_invalid, dict(X="*fp32", flag="i32"), dict(CASE=case))
