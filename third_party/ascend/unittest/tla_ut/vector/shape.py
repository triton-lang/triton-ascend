"""Offline native verification and lowering for explicit buffer rank changes."""
import sys
from pathlib import Path

import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def shape_roundtrip(X, SHAPE: tl.constexpr, STRIDES: tl.constexpr, GROUPS: tl.constexpr, OFFSET: tl.constexpr):
    source = tla.view(X, SHAPE, strides=STRIDES, offsets=OFFSET)
    collapsed = tla.collapse_shape(source, GROUPS)
    tla.expand_shape(collapsed, SHAPE, GROUPS)


@pytest.mark.parametrize("shape,strides,groups", [
    ((4, 2, 32), (128, 64, 1), ((0, 1), (2, ))),
    ((8, 16), (32, 2), ((0, 1), )),
    ((4, 1, 8, 1), (16, 999, 2, 77), ((0, 1, 2, 3), )),
    ((2, 3, 4), (12, 4, 1), ((0, ), (1, 2))),
    ((1, 4), (999, 1), ((0, 1), )),
])
@pytest.mark.parametrize("offset", [0, 1])
def test_static_rank_changes(shape, strides, groups, offset):
    constants = {"SHAPE": shape, "STRIDES": strides, "GROUPS": groups, "OFFSET": (offset, ) + (0, ) * (len(shape) - 1)}
    module, ctx = compile_offline(shape_roundtrip, {"X": "*fp32"}, constants)
    text = str(module)
    assert text.count("memref.collapse_shape") == 1
    assert text.count("memref.expand_shape") == 1
    assert "memref.reshape" not in text
    assert lower_offline(module, ctx).verify()


@tla.jit
def ub_rank_changes(UNIT_AXIS: tl.constexpr):
    with tla.scope.vector():
        if UNIT_AXIS:
            source = tla.alloc((1, 4), tl.float16)
        else:
            source = tla.alloc((8, 16), tl.float16)
        collapsed = tla.collapse_shape(source, ((0, 1), ))
        tla.expand_shape(collapsed, source.shape, ((0, 1), ))


@pytest.mark.parametrize("unit_axis", [False, True])
def test_ub_identity_layout(unit_axis):
    module, ctx = compile_offline(ub_rank_changes, {}, {"UNIT_AXIS": unit_axis})
    assert str(module).count("memref.collapse_shape") == 1
    assert str(module).count("memref.expand_shape") == 1
    assert lower_offline(module, ctx).verify()


@tla.jit
def dynamic_groups(X, n):
    source = tla.view(X, (n, 2, 32), strides=(128, 64, 1), offsets=(1, 0, 0))
    collapsed = tla.collapse_shape(source, ((0, 1), (2, )))
    tla.expand_shape(collapsed, (n, 2, 32), ((0, 1), (2, )))


@pytest.mark.parametrize("index_type", ["i32", "u32", "i64"])
def test_dynamic_groups(index_type):
    module, ctx = compile_offline(dynamic_groups, {"X": "*fp32", "n": index_type}, {})
    text = str(module)
    assert text.count("memref.collapse_shape") == 1
    assert text.count("memref.expand_shape") == 1
    assert text.count("[[0, 1], [2]]") == 2
    assert "strided<[64, 1], offset: ?>" in text
    assert "strided<[128, 64, 1], offset: ?>" in text
    assert lower_offline(module, ctx).verify()


@tla.jit
def dynamic_expand(X, m, n):
    source = tla.view(X, (m * n, ), strides=(2, ))
    expanded = tla.expand_shape(source, (m, n), ((0, 1), ))
    tla.collapse_shape(expanded, ((0, 1), ))


def test_multiple_dynamic_expand_dimensions():
    module, ctx = compile_offline(dynamic_expand, {"X": "*fp32", "m": "i32", "n": "i32"}, {})
    text = str(module)
    assert "output_shape [" in text
    assert "strided<[?, 2], offset: ?>" in text
    assert lower_offline(module, ctx).verify()


@tla.jit
def dynamic_inner_collapse(X, n, OUTER: tl.constexpr):
    source = tla.view(X, (OUTER, n), strides=(2 * n, 2))
    tla.collapse_shape(source, ((0, 1), ))


@pytest.mark.parametrize("outer", [1, 4])
def test_dynamic_inner_collapse(outer):
    module, ctx = compile_offline(dynamic_inner_collapse, {"X": "*fp32", "n": "i32"}, {"OUTER": outer})
    assert "memref.collapse_shape" in str(module)
    assert "strided<[?], offset: ?>" in str(module)
    assert lower_offline(module, ctx).verify()


@tla.jit
def collapse_literal_groups(X):
    source = tla.view(X, (4, 2, 32), strides=(128, 64, 1))
    collapsed = tla.collapse_shape(source, ((0, 1), (2, )))
    tla.expand_shape(collapsed, (4, 2, 32), ((0, 1), (2, )))


def test_jit_literal_groups():
    module, ctx = compile_offline(collapse_literal_groups, {"X": "*fp32"}, {})
    assert str(module).count("[[0, 1], [2]]") == 2
    assert lower_offline(module, ctx).verify()


@tla.jit
def invalid_collapse(X, GROUPS: tl.constexpr, GAPPED: tl.constexpr):
    stride: tl.constexpr = 64 if GAPPED else 32
    source = tla.view(X, (4, 2, 32), strides=(2 * stride, stride, 1))
    tla.collapse_shape(source, GROUPS)


@pytest.mark.parametrize("groups,gapped,reason", [
    ((), False, "reassociation"),
    (((0, ), (2, )), False, "reassociation"),
    (((0, 2), (1, )), False, "reassociation"),
    (((0, 1, 2), ()), False, "reassociation"),
    (((0, True), (2, )), False, "compile-time integers"),
    (((0, ), (1, ), (2, )), False, "reassociation"),
    (((0, 1, 2), ), True, "non-contiguous"),
])
def test_invalid_collapse(groups, gapped, reason):
    with pytest.raises(CompilationError, match=reason):
        compile_offline(invalid_collapse, {"X": "*fp32"}, {"GROUPS": groups, "GAPPED": gapped})


@tla.jit
def invalid_expand(X, n, CASE: tl.constexpr):
    if CASE == "static_product":
        source = tla.view(X, (8, 32))
        tla.expand_shape(source, (4, 4, 16), ((0, 1), (2, )))
    elif CASE == "dynamicity":
        source = tla.view(X, (n, ))
        tla.expand_shape(source, (4, 8), ((0, 1), ))
    elif CASE == "rank":
        source = tla.view(X, (4, 8))
        tla.expand_shape(source, (8, 4), ((0, ), (1, )))
    elif CASE == "nonpositive":
        source = tla.view(X, (32, ))
        tla.expand_shape(source, (0, 32), ((0, 1), ))


@pytest.mark.parametrize("case,reason", [
    ("static_product", "incompatible sizes"),
    ("dynamicity", "static/dynamic"),
    ("rank", "reassociation"),
    ("nonpositive", "positive compile-time"),
])
def test_invalid_expand(case, reason):
    with pytest.raises(CompilationError, match=reason):
        compile_offline(invalid_expand, {"X": "*fp32", "n": "i32"}, {"CASE": case})
