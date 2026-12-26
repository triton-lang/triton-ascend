"""Raw GM-to-UB cache control is explicit and preserves the default load policy."""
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
def load_cache(X, Y, CACHE: tl.constexpr):
    with tla.scope.vector():
        tile = tla.alloc((4, 128), tl.float16)
        params: tl.constexpr = tla.LoadGM2UBParams(l2_cache_mode=CACHE)
        tla.load_gm_to_ub(tla.view(X, (4, 128)), tile, params)
        tla.store_ub_to_gm(tile, tla.view(Y, (4, 128)))


@pytest.mark.parametrize("cache", (None, 0, 1, 2, 4, 5, 6))
def test_ir(cache):
    module, ctx = compile_offline(load_cache, dict(X="*fp16", Y="*fp16"), dict(CACHE=cache))
    text = str(lower_offline(module, ctx))
    load, = (line for line in text.splitlines() if "hivm.hir.load " in line)
    assert f"l2_cache_mode = {0 if cache is None else cache} : i32" in load


@pytest.mark.parametrize("cache", (-1, 3, 7, 8, 12, 15, 16))
def test_reject_invalid_control(cache):
    with pytest.raises(CompilationError, match="invalid l2_cache_mode for LoadL2CachePolicy"):
        compile_offline(load_cache, dict(X="*fp16", Y="*fp16"), dict(CACHE=cache))
