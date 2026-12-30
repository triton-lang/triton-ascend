"""Explicit physical slots in TLA allocations."""
import pytest
import triton.language as tl
import triton.language.extra.tla as tla

from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def allocate(X, DEPTH: tl.constexpr):
    with tla.scope.vector():
        buf = tla.alloc((2, 64), tl.float32, buffering=DEPTH)
        last = tla.subview(buf, ((DEPTH - 1) * 2, 0), (2, 64))
        tla.load_gm_to_ub(tla.view(X, (2, 64)), last)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_physical_slots(depth):
    module, ctx = compile_offline(allocate, {"X": "*fp32"}, {"DEPTH": depth})
    text = str(lower_offline(module, ctx))
    assert f"memref<{2 * depth}x64xf32" in text
    assert "hivm.multi_buffer" not in text


@pytest.mark.parametrize("depth", [0, -1, True])
def test_invalid_depth(depth):
    from triton.compiler.errors import CompilationError

    with pytest.raises(CompilationError, match="buffering"):
        compile_offline(allocate, {"X": "*fp32"}, {"DEPTH": depth})
