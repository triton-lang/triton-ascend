"""Strided GM access, padding and preservation of untouched GM elements."""
import sys
from pathlib import Path

# Do not let this category's copy.py shadow Python's standard library.
_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))

import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError
from utils.tla_test_utils import compile_offline, lower_offline, compile_native_kernel, matrix, get_stages

DTYPES = {
    "fp16": (tl.float16, torch.float16), "bf16": (tl.bfloat16, torch.bfloat16), "fp32": (tl.float32, torch.float32),
    "i32": (tl.int32, torch.int32)
}
CASES = [
    dict(name="vector", dtype="bf16", shape=(32, ), strides=(7, ), numels=(17, )),
    dict(name="rows", dtype="fp32", shape=(4, 16), strides=(96, 3), numels=(3, 11)),
    dict(name="transpose", dtype="fp16", shape=(4, 16), strides=(2, 9), numels=(5, 16)),
    dict(name="volume", dtype="i32", shape=(2, 4, 8), strides=(320, 64, 5), numels=(2, 3, 6)),
]


@tla.jit
def transfer(X, Y, Z, off: tl.int64, pitch: tl.int32, n: tl.int32, pad: tl.float32, DTYPE: tl.constexpr,
             SHAPE: tl.constexpr, STEPS: tl.constexpr, COUNTS: tl.constexpr):
    with tla.scope.vector():
        tile = tla.alloc(SHAPE, DTYPE)
        src = tla.view(X, (1024, ), offsets=(3, ))
        dst = tla.view(Z, (1024, ), offsets=(5, ))
        if DTYPE == tl.float32:
            tla.stride_load(src, tile, off, pad, (pitch, ) + STEPS, (n, ) + COUNTS)
        else:
            tla.stride_load(src, tile, off, -7, (pitch, ) + STEPS, (n, ) + COUNTS)
        # Observe the entire tile, including positions masked out by the load.
        tla.store_ub_to_gm(tile, tla.view(Y, SHAPE))
        tla.stride_store(tile, dst, off, (pitch, ) + STEPS, (n, ) + COUNTS)


def _signature(case):
    ptr = "*" + case["dtype"]
    return dict(X=ptr, Y=ptr, Z=ptr, off="i64", pitch="i32", n="i32", pad="fp32")


def _constants(case):
    return dict(DTYPE=DTYPES[case["dtype"]][0], SHAPE=case["shape"], STEPS=case["strides"][1:],
                COUNTS=case["numels"][1:])


@matrix(CASES)
def test_ir(case, output_dir=None):
    mod, ctx = compile_offline(transfer, _signature(case), _constants(case), output_dir=output_dir)
    text = str(lower_offline(mod, ctx, output_dir=output_dir))
    assert text.count("hivm.hir.stride_load ") == 1
    assert text.count("hivm.hir.stride_store ") == 1
    assert 'parallel_mode = "mix_simd_simt"' in text


@matrix(CASES)
def test_compile(case):
    kernel = compile_native_kernel(transfer, _signature(case), _constants(case))
    assert kernel.metadata.parallel_mode == "mix_simd_simt"


@matrix(CASES)
def test_run(case):
    dtype = DTYPES[case["dtype"]][1]
    x = (torch.arange(1040) % 113).to(dtype)
    shape, strides = case["shape"], case["strides"]
    device_x = x.npu()
    for n in (0, case["numels"][0], shape[0] + 1):
        offset = 11
        valid = (min(n, shape[0]), ) + case["numels"][1:]
        slices = tuple(slice(k) for k in valid)
        pad = n + 0.25
        expected_y = torch.full(shape, pad if dtype == torch.float32 else -7, dtype=dtype)
        expected_z = torch.full_like(x, -41)
        expected_y[slices] = x.as_strided(valid, strides, 3 + offset)
        expected_z.as_strided(valid, strides, 5 + offset).copy_(expected_y[slices])
        y = torch.full(shape, 71, dtype=dtype, device="npu")
        z = torch.full_like(device_x, -41)
        transfer[(1, )](device_x, y, z, offset, strides[0], n, pad, **_constants(case))
        torch.testing.assert_close(y.cpu(), expected_y, rtol=0, atol=0)
        torch.testing.assert_close(z.cpu(), expected_z, rtol=0, atol=0)


@tla.jit
def _write(X, OFFSET: tl.constexpr, STEPS: tl.constexpr, COUNTS: tl.constexpr):
    with tla.scope.vector():
        ub = tla.alloc((2, 8), tl.float32)
        tla.stride_store(ub, tla.view(X, (32, )), OFFSET, STEPS, COUNTS)


@pytest.mark.parametrize("offset,steps,counts,error", [
    (0, (7, 1), (2, 8), "non-overlapping"),
    (0, (8, 0), (2, 8), "stride must be"),
    (-1, (8, 1), (2, 8), "offset must be"),
    (0, (8, 1), (2, -1), "numel must be"),
    (0, (8, ), (2, 8), "one stride"),
    (0, (8, 1), (8, ), "one numel"),
    (17, (8, 1), (2, 8), "exceeds the GM view"),
    (2**31 - 1, (8, 1), (1, 1), "int32 address"),
])
def test_invalid_access(offset, steps, counts, error):
    with pytest.raises(CompilationError, match=error):
        compile_offline(_write, {"X": "*fp32"}, dict(OFFSET=offset, STEPS=steps, COUNTS=counts))


@tla.jit
def _invalid(X, pitch, CASE: tl.constexpr):
    ub = tla.alloc((32, ), tl.float32)
    gm = tla.view(X, (64, ))
    if CASE == "cube":
        with tla.scope.cube():
            tla.stride_store(ub, gm, 0, (1, ), (32, ))
    with tla.scope.vector():
        if CASE == "vf":
            with tla.scope.simd():
                tla.stride_load(gm, ub, 0, 0, (1, ), (32, ))
        elif CASE == "layout":
            tla.stride_load(tla.view(X, (32, ), strides=(2, )), ub, 0, 0, (1, ), (32, ))
        elif CASE == "subview":
            tla.stride_store(tla.subview(ub, (8, ), (16, )), gm, 0, (1, ), (16, ))
        elif CASE == "dtype":
            tla.stride_load(gm, tla.alloc((32, ), tl.float16), 0, 0, (1, ), (32, ))
        elif CASE == "other":
            tla.stride_load(gm, ub, 0, pitch, (1, ), (32, ))
        elif CASE == "direction":
            tla.stride_store(gm, ub, 0, (1, ), (32, ))
        elif CASE == "overlap":
            tla.stride_store(tla.alloc((2, 2, 8), tl.float32), gm, 0, (pitch, 7, 1), (2, 2, 8))
        elif CASE == "bounds":
            tla.stride_load(gm, ub, 33, 0, (pitch, ), (32, ))


@pytest.mark.parametrize("case,error", [
    ("cube", "requires tla.scope.vector"),
    ("vf", "outside a VF"),
    ("layout", "unit-stride GM"),
    ("subview", "offset zero"),
    ("dtype", "matching"),
    ("other", "scalar other"),
    ("direction", "UB to GM"),
    ("overlap", "non-overlapping"),
    ("bounds", "exceeds the GM view"),
])
def test_invalid_operands(case, error):
    with pytest.raises(CompilationError, match=error):
        compile_offline(_invalid, {"X": "*fp32", "pitch": "i32"}, dict(CASE=case))


if __name__ == "__main__":
    do_ir, do_compile, do_run = get_stages()
    for case in CASES:
        if do_ir:
            test_ir(case)
        if do_compile:
            test_compile(case)
        if do_run:
            test_run(case)
