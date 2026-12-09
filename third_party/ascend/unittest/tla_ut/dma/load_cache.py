"""Raw GM-to-UB cache control is explicit and preserves the legacy default."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def load_cache(X, Y, CACHE: tl.constexpr, POLICY: tl.constexpr):
    with tla.scope.vector():
        tile = tla.alloc((4, 128), tl.float16)
        params: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=CACHE, eviction_policy=POLICY)
        tla.load_gm_to_ub(tla.view(X, (4, 128)), tile, params)
        tla.copy(tile, tla.view(Y, (4, 128)))


@pytest.mark.parametrize("cache", (None, 0, 4, 15))
def test_ir(cache):
    module, ctx = compile_offline(load_cache, dict(X="*fp16", Y="*fp16"),
                                  dict(CACHE=cache, POLICY=None))
    text = str(lower_offline(module, ctx))
    if cache is None:
        assert "hivm.l2_cache_mode" not in text
    else:
        assert f"hivm.l2_cache_mode = {cache} : i32" in text


@pytest.mark.parametrize("cache", (-1, 7, 16))
def test_reject_invalid_control(cache):
    with pytest.raises(Exception, match="l2_cache_ctrl must be in 0-6 or 8-15"):
        compile_offline(load_cache, dict(X="*fp16", Y="*fp16"),
                        dict(CACHE=cache, POLICY=None))


def test_reject_conflicting_policy():
    with pytest.raises(Exception, match="l2_cache_ctrl and eviction_policy are mutually exclusive"):
        compile_offline(load_cache, dict(X="*fp16", Y="*fp16"),
                        dict(CACHE=4, POLICY=tla.EvictionPolicy.EvictLast))
