# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Explicit buffer rank changes with MLIR reassociation groups."""
from triton.language.core import builtin, int64, tuple as tl_tuple, _unwrap_if_constexpr

from .core import buffer, buffer_type, _row_major_strides
from .view import _check_dim, _is_dynamic, _numel, _to_ir_dim


def _sequence(value, name):
    value = _unwrap_if_constexpr(value)
    if isinstance(value, tl_tuple):
        value = value.values
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{name} must be a compile-time tuple or list")
    return value


def _reassociation(value, expanded_rank, name, collapsed_rank=None):
    groups = [[_unwrap_if_constexpr(axis) for axis in _sequence(group, name)] for group in _sequence(value, name)]
    if any(type(axis) is not int for group in groups for axis in group):
        raise TypeError(f"{name} reassociation axes must be compile-time integers")
    if (not groups or len(groups) >= expanded_rank or any(not group for group in groups)
            or (collapsed_rank is not None and len(groups) != collapsed_rank)
            or [axis for group in groups for axis in group] != list(range(expanded_rank))):
        raise ValueError(f"{name} reassociation must partition the higher-rank axes into contiguous nonempty groups")
    return groups


def _product(shape):
    return None if None in shape else _numel(shape)


def _identity_layout(src):
    if src.offset != 0 or None in src.shape or None in src.strides:
        return False
    return all(size == 1 or stride == expected
               for size, stride, expected in zip(src.shape, src.strides, _row_major_strides(src.shape)))


def _collapse_strides(src, groups, shape):
    if _identity_layout(src):
        return _row_major_strides(shape)
    strides = []
    for group in groups:
        significant = list(group)
        while len(significant) > 1 and src.shape[significant[-1]] == 1:
            significant.pop()
        last = significant[-1]
        stride = src.strides[last]
        if src.shape[last] is None and len(significant) > 1:
            stride = None
        strides.append(stride)
        for axis in reversed(group[1:]):
            stride = None if stride is None or src.shape[axis] is None else stride * src.shape[axis]
            if src.shape[axis - 1] != 1 and stride is not None and src.strides[axis - 1] is not None:
                if stride != src.strides[axis - 1]:
                    raise ValueError("tla.collapse_shape cannot collapse non-contiguous dimensions")
    return tuple(strides)


@builtin
def collapse_shape(src, reassociation, _semantic=None):
    """Alias ``src`` by merging each explicit group of consecutive axes.

    Emits one ``memref.collapse_shape``. Groups partition all source axes;
    the result rank must be smaller. Result extents are inferred from the
    source, including dynamic extents. Only axes merged together must be
    contiguous. Storage, dtype, memory space and offset are preserved.
    Dynamic contiguity is a runtime precondition; no checks are inserted.
    """
    if not isinstance(src, buffer):
        raise TypeError("tla.collapse_shape expects a tla.buffer")
    groups = _reassociation(reassociation, len(src.shape), "tla.collapse_shape")
    shape = tuple(_product(tuple(src.shape[axis] for axis in group)) for group in groups)
    strides = _collapse_strides(src, groups, shape)
    ty = buffer_type(shape, src.dtype, src.space, strides, offset=src.offset)
    builder = _semantic.builder
    return buffer(builder.create_tla_collapse_shape(src.handle, ty.to_ir(builder), groups), ty)


@builtin
def expand_shape(src, shape, reassociation, _semantic=None):
    """Alias ``src`` by splitting each source axis into an explicit group.

    Emits one ``memref.expand_shape``. ``shape`` contains positive integers
    or runtime scalar integer tensors. Groups partition all result axes;
    the result rank must be larger. Each group product must match its source
    extent, including static/dynamic status. Storage, dtype, memory space,
    offset and base strides are preserved. Dynamic products and positive
    runtime extents are caller preconditions; no checks are inserted.
    """
    if not isinstance(src, buffer):
        raise TypeError("tla.expand_shape expects a tla.buffer")
    sizes = tuple(_check_dim(size, "shape") for size in _sequence(shape, "tla.expand_shape shape"))
    groups = _reassociation(reassociation, len(sizes), "tla.expand_shape", len(src.shape))
    shape = tuple(None if _is_dynamic(size) else size for size in sizes)
    if any(_product(tuple(shape[axis] for axis in group)) != dim for group, dim in zip(groups, src.shape)):
        raise ValueError("tla.expand_shape has incompatible sizes or static/dynamic dimensions")
    if _identity_layout(src):
        strides = _row_major_strides(shape)
    else:
        strides = [None] * len(shape)
        for source_stride, group in zip(src.strides, groups):
            stride = source_stride
            for axis in reversed(group):
                strides[axis] = stride
                stride = None if stride is None or shape[axis] is None else stride * shape[axis]
    ty = buffer_type(shape, src.dtype, src.space, strides, offset=src.offset)
    output_shape = [
        _to_ir_dim(_semantic,
                   _semantic.cast(size, int64) if _is_dynamic(size) and size.dtype.is_int_unsigned() else size)
        for size in sizes
    ]
    builder = _semantic.builder
    return buffer(builder.create_tla_expand_shape(src.handle, ty.to_ir(builder), groups, output_shape), ty)
