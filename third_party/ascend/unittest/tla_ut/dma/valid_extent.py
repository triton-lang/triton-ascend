"""DMA prefixes carry the same runtime extent through both memref operands."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def copy_prefix(X, Y, length, AXIS: tl.constexpr):
    with tla.scope.vector():
        tile = tla.alloc((32, 64), tl.float16)
        tla.load_gm_to_ub(tla.view(X, (32, 64)), tile,
                          tla.LoadGM2UBParams(valid_extent=(AXIS, length)))
        tla.store_ub_to_gm(tile, tla.view(Y, (32, 64)),
                          tla.StoreUB2GMParams(valid_extent=(AXIS, length)))


@pytest.mark.parametrize("axis,shape", ((0, r"\?x64xf16"), (1, r"32x\?xf16")))
def test_dynamic_prefix(axis, shape):
    module, ctx = compile_offline(copy_prefix,
                                  dict(X="*fp16", Y="*fp16", length="i32"),
                                  dict(AXIS=axis))
    text = str(lower_offline(module, ctx))
    for op in ("load", "store"):
        assert re.search(rf"hivm\.hir\.{op} ins\([^\n]*{shape}[^\n]*outs\([^\n]*{shape}", text)
    subview_lengths = re.findall(r"memref\.subview [^\n]*?\] \[([^\]]+)\]", text)
    assert subview_lengths
    lengths = {sizes.split(", ")[axis] for sizes in subview_lengths}
    casts = dict(re.findall(r"(%\w+) = arith\.index_cast (%\w+) : i32 to index", text))
    assert lengths <= casts.keys()
    assert len({casts[length] for length in lengths}) == 1


def test_invalid_axis():
    with pytest.raises(Exception, match="matching view ranks and a valid axis"):
        compile_offline(copy_prefix, dict(X="*fp16", Y="*fp16", length="i32"),
                        dict(AXIS=2))
