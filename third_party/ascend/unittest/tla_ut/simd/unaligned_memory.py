"""The prefix length controls exactly how much of an unaligned register is stored."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from triton.compiler.errors import CompilationError
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import compile_offline


@tla.jit
def unaligned_prefix(X, Y, COUNT: tl.constexpr, MODE: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((160, ), tl.bfloat16)
        dst = tla.alloc((160, ), tl.bfloat16)
        tla.load_gm_to_ub(tla.view(X, (160, )), src)
        with tla.scope.simd():
            if MODE == "distribution":
                value = tla.simd.vlds(src, (1, ), dist="UNPK_B16", unaligned=True)
            else:
                value = tla.simd.vlds(src, (1, ), unaligned=True)
            if MODE == "mask":
                mask = tla.simd.pset(16, tla.simd.PAT.VL1)
                tla.simd.vsts(dst, (3, ), value, dist="NORM_B16", mask=mask, unaligned_count=COUNT)
            else:
                tla.simd.vsts(dst, (3, ), value, dist="NORM_B16", unaligned_count=COUNT)
        tla.store_ub_to_gm(dst, tla.view(Y, (160, )))


@pytest.mark.parametrize("count", (1, 37, 128))
def test_prefix_ir(count):
    module, _ = compile_offline(unaligned_prefix, dict(X="*bf16", Y="*bf16"), dict(COUNT=count, MODE="prefix"))
    ir = str(module)
    assert f"arith.constant {count} : index" in ir
    assert "ave.hir.plt" in ir
    for operation in ("ave.hir.vload", "ave.hir.masked_store"):
        assert any(operation in line and "ave.unaligned_ub_access" in line for line in ir.splitlines())


@pytest.mark.parametrize("count,mode,message", (
    (0, "prefix", "positive compile-time lane count"),
    (129, "prefix", "positive compile-time lane count"),
    (1, "mask", "mutually exclusive"),
    (1, "distribution", "unaligned vlds requires NORM"),
))
def test_invalid_prefix(count, mode, message):
    with pytest.raises(CompilationError, match=message):
        compile_offline(unaligned_prefix, dict(X="*bf16", Y="*bf16"), dict(COUNT=count, MODE=mode))
