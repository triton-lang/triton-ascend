"""Raw UB-to-GM cache control is opt-in."""
import sys
from pathlib import Path

# Do not let this category's copy.py shadow Python's standard library.
_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))
import pytest
from triton.compiler.errors import CompilationError
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def store_cache(X, Y, CACHE: tl.constexpr, ATOMIC: tl.constexpr, EXTENT: tl.constexpr):
    with tla.scope.vector():
        tile = tla.alloc((4, 128), tl.float16)
        tla.load_gm_to_ub(tla.view(X, (4, 128)), tile)
        params: tl.constexpr = tla.StoreUB2GMParams(atomic_kind=ATOMIC, l2_cache_mode=CACHE, valid_extent=EXTENT)
        tla.store_ub_to_gm(tile, tla.view(Y, (4, 128)), params)


@pytest.mark.parametrize("cache,atomic", [(None, None), (0, None), (1, None), (2, None), (4, None), (12, None),
                                          (0, tla.AtomicKind.ADD), (12, tla.AtomicKind.ADD), (1, tla.AtomicKind.MAX),
                                          (2, tla.AtomicKind.MIN), (4, tla.AtomicKind.NONE)])
def test_ir(cache, atomic):
    constants = dict(CACHE=cache, ATOMIC=atomic, EXTENT=None)
    module, ctx = compile_offline(store_cache, dict(X="*fp16", Y="*fp16"), constants)
    text = str(lower_offline(module, ctx))
    store, = (line for line in text.splitlines() if "hivm.hir.store " in line)
    if cache is None:
        assert "l2_cache_mode" not in store
    else:
        assert f"l2_cache_mode = {cache} : i32" in store
    if atomic in (None, tla.AtomicKind.NONE):
        assert "atomic =" not in store
    else:
        assert f"atomic = <{atomic.value}>" in store


@pytest.mark.parametrize("cache", (-1, 3, 5, 6, 7, 8, 13))
def test_invalid(cache):
    with pytest.raises(CompilationError, match="invalid l2_cache_mode for StoreL2CachePolicy"):
        compile_offline(store_cache, dict(X="*fp16", Y="*fp16"), dict(CACHE=cache, ATOMIC=None, EXTENT=None))


def test_atomic_rejects_valid_extent():
    constants = dict(CACHE=12, ATOMIC=tla.AtomicKind.ADD, EXTENT=(0, 2))
    with pytest.raises(CompilationError, match="valid_extent requires a non-atomic"):
        compile_offline(store_cache, dict(X="*fp16", Y="*fp16"), constants)
