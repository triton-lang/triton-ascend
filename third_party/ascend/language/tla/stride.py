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
"""Element-strided transfers between GM and UB on Ascend950."""
from triton.language.core import builtin, int32, int64, tensor, _unwrap_if_constexpr

from .core import buffer, _row_major_strides
from .shape import _sequence

_INT32_MAX = 2**31 - 1


def _index(value, name, minimum=0):
    value = _unwrap_if_constexpr(value)
    if isinstance(value, tensor):
        if value.shape or value.dtype not in (int32, int64):
            raise TypeError(f"{name} must be an int32 or int64 scalar")
    elif type(value) is not int:
        raise TypeError(f"{name} must be an integer scalar")
    elif not minimum <= value <= _INT32_MAX:
        raise ValueError(f"{name} must be in [{minimum}, {_INT32_MAX}]")
    return value


def _check_access(gm, ub, offset, strides, numels, store):
    # Use lower bounds for dynamic indices. A dynamic pitch cannot hide
    # an overflow or an overlap on the other, statically known axes.
    counts = [0 if isinstance(n, tensor) else min(n, size) for n, size in zip(numels, ub.shape)]
    steps = [1 if isinstance(s, tensor) else s for s in strides]
    start = 0 if isinstance(offset, tensor) else offset
    if start + sum(n * s for n, s in zip(counts, steps)) > _INT32_MAX:
        raise ValueError("strided transfer exceeds the int32 address range")
    if any(isinstance(n, int) and n == 0 for n in numels):
        return
    last = start + sum((n - 1) * s for n, s in zip(counts, steps) if n)
    if gm.shape[0] is not None and last >= gm.shape[0]:
        raise ValueError("strided transfer exceeds the GM view")
    if not store:
        return
    known = [(s, n) for s, n in zip(strides, counts) if isinstance(s, int) and n > 1]
    span = 0
    for step, count in sorted(known):
        # Each new slice must start beyond all faster-varying axes.
        if step <= span:
            raise ValueError("tla.stride_store requires non-overlapping GM slices")
        span += (count - 1) * step


def _operands(gm, ub, offset, strides, numels, semantic, *, store):
    name = "tla.stride_store" if store else "tla.stride_load"
    context = getattr(semantic.builder, "_tla_context", None)
    if context is None or context.core_mode != "vector" or context.vf_mode is not None:
        raise ValueError(f"{name} requires tla.scope.vector() outside a VF")
    if not isinstance(gm, buffer) or not isinstance(ub, buffer):
        raise TypeError(f"{name} expects two tla.buffer operands")
    if gm.space != "gm" or ub.space != "ub":
        raise ValueError(f"{name} expects {'UB to GM' if store else 'GM to UB'} buffers")
    if gm.dtype != ub.dtype or gm.dtype.name not in ("fp16", "bf16", "fp32", "int32"):
        raise TypeError(f"{name} requires matching float16, bfloat16, float32 or int32 buffers")
    if gm.strides != (1, ):
        raise ValueError(f"{name} requires a one-dimensional unit-stride GM view")
    rank = len(ub.shape)
    if (not 1 <= rank <= 3 or None in ub.shape or ub.offset != 0 or ub.strides != _row_major_strides(ub.shape)):
        raise ValueError(f"{name} requires a contiguous static 1D to 3D UB buffer at offset zero")
    offset = _index(offset, "offset")
    strides = [_index(s, "stride", 1) for s in _sequence(strides, "strides")]
    numels = [_index(n, "numel") for n in _sequence(numels, "numels")]
    if len(strides) != rank or len(numels) != rank:
        raise ValueError(f"{name} requires one stride and one numel per UB dimension")
    _check_access(gm, ub, offset, strides, numels, store)

    def handle(value):
        return semantic.cast(semantic.to_tensor(value), int64).handle

    return handle(offset), [handle(s) for s in strides], [handle(n) for n in numels]


def _padding(other, dtype, semantic):
    other = _unwrap_if_constexpr(other)
    if isinstance(other, tensor):
        if other.shape or other.dtype != dtype:
            raise TypeError("tla.stride_load requires a scalar other of the buffer element type")
        return other.handle
    if type(other) not in (int, float) or (dtype == int32 and type(other) is not int):
        raise TypeError("tla.stride_load requires a numeric other compatible with the buffer element type")
    if dtype == int32 and not -(2**31) <= other <= _INT32_MAX:
        raise ValueError("tla.stride_load other does not fit int32")
    return semantic.cast(semantic.to_tensor(other), dtype).handle


@builtin
def stride_load(src, dst, offset, other, strides, numels, _semantic=None):
    """Load a strided GM region into a contiguous UB tile, filling its tail.

    For each UB coordinate i, read src[offset + sum(i * strides)] if every
    i[d] < numels[d]. Otherwise write other. Offset and strides count elements
    from the start of the one-dimensional, unit-stride GM view. The UB tile
    has one to three static dimensions. Both buffers must use the same
    float16, bfloat16, float32 or int32 element type.

    Call inside tla.scope.vector() outside a VF. Pass a numeric constant or a
    scalar of the element type for other. Each stride must be positive, and
    offset and valid counts non-negative. For runtime indices the caller must
    ensure that accesses stay inside the view and offset + sum(count * stride)
    fits signed int32, with each count clipped to the UB extent.

    :return: None. Writes dst in place.
    """
    offset, strides, numels = _operands(src, dst, offset, strides, numels, _semantic, store=False)
    pad = _padding(other, dst.dtype, _semantic)
    _semantic.builder.create_tla_stride_load(src.handle, dst.handle, offset, pad, strides, numels)


@builtin
def stride_store(src, dst, offset, strides, numels, _semantic=None):
    """Store a contiguous UB tile into a strided GM region.

    Write dst[offset + sum(i * strides)] only for UB coordinates i with every
    i[d] < numels[d]. All other GM elements keep their previous values.
    The scope, buffer types and index bounds follow stride_load. GM slices
    must be disjoint. In increasing stride order, each non-singleton axis
    must step past the span of all preceding axes. The caller must ensure
    this for runtime strides and counts.

    :return: None. Writes dst in place.
    """
    offset, strides, numels = _operands(dst, src, offset, strides, numels, _semantic, store=True)
    _semantic.builder.create_tla_stride_store(src.handle, dst.handle, offset, strides, numels)
