"""Host-only native binding and lowering coverage for UB-to-UB copy."""
import sys
from pathlib import Path

import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def ub_copy(X, Y, offset, n, DTYPE: tl.constexpr, DYNAMIC: tl.constexpr):
    with tla.scope.vector():
        source = tla.alloc((8, 32), DTYPE)
        dest = tla.alloc((8, 64), DTYPE)
        tla.load_gm_to_ub(tla.view(X, (8, 32)), source)
        rows = 4
        if DYNAMIC:
            rows = n
        src = tla.subview(source, (1, 0), (rows, 16))
        dst = tla.subview(dest, (offset, 8), (rows, 16))
        tla.copy_ub_to_ub(src, dst)
        tla.store_ub_to_gm(dst, tla.view(Y, (rows, 16)))


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32", "i8", "i16", "i32", "i64"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_copy_ir(dtype, dynamic):
    module, ctx = compile_offline(ub_copy, {"X": "*" + dtype, "Y": "*" + dtype, "offset": "i32", "n": "i32"},
                                  {"DTYPE": tl.str_to_ty(dtype, None), "DYNAMIC": dynamic})
    text = str(module)
    assert text.count("hivm.hir.copy") == 1
    assert "strided<[32, 1], offset: ?>" in text
    assert "strided<[64, 1], offset: ?>" in text
    assert lower_offline(module, ctx).verify()


@tla.jit
def invalid_copy(X, CASE: tl.constexpr):
    with tla.scope.vector():
        source = tla.alloc((8, 16), tl.float32)
        if CASE == "space":
            dest = tla.view(X, (8, 16))
        elif CASE == "dtype":
            dest = tla.alloc((8, 16), tl.int32)
        elif CASE == "shape":
            dest = tla.alloc((8, 32), tl.float32)
        elif CASE == "rank":
            dest = tla.alloc((128, ), tl.float32)
        else:
            dest = tla.alloc((8, 16), tl.float32)
        if CASE == "simd":
            with tla.scope.simd():
                tla.copy_ub_to_ub(source, dest)
        else:
            tla.copy_ub_to_ub(source, dest)


@pytest.mark.parametrize("case,reason", [
    ("space", "DMA interface expects"),
    ("dtype", "matching element types"),
    ("shape", "destination shape must match"),
    ("rank", "matching ranks"),
    ("simd", "SIMD"),
])
def test_invalid_copy(case, reason):
    with pytest.raises(CompilationError, match=reason):
        compile_offline(invalid_copy, {"X": "*fp32"}, {"CASE": case})
