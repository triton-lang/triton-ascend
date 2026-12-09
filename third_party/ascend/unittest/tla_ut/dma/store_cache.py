"""Raw UB-to-GM cache control is opt-in."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def store_cache(X, Y, CACHE: tl.constexpr, ATOMIC: tl.constexpr):
    with tla.scope.vector():
        tile = tla.alloc((4, 128), tl.float16)
        tla.copy(tla.view(X, (4, 128)), tile)
        params: tl.constexpr = tla.StoreUB2GMParams(atomic_kind=ATOMIC, l2_cache_ctrl=CACHE)
        tla.store_ub_to_gm(tile, tla.view(Y, (4, 128)), params)


@pytest.mark.parametrize("cache", (None, 0, 8))
def test_ir(cache):
    module, ctx = compile_offline(store_cache, dict(X="*fp16", Y="*fp16"),
                                  dict(CACHE=cache, ATOMIC=None))
    text = str(lower_offline(module, ctx))
    if cache is None:
        assert "hivm.l2_cache_mode" not in text
    else:
        assert f"hivm.l2_cache_mode = {cache} : i32" in text


@pytest.mark.parametrize("cache,atomic,message", ((7, None, "must be 0, 1, 2, 4 or 8"),
                                                    (8, tla.AtomicKind.ADD, "requires a non-atomic store")))
def test_invalid(cache, atomic, message):
    with pytest.raises(Exception, match=message):
        compile_offline(store_cache, dict(X="*fp16", Y="*fp16"),
                        dict(CACHE=cache, ATOMIC=atomic))
