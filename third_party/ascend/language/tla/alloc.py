# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
"""Explicit on-chip TLA memref allocation."""
from triton.language.core import builtin, _unwrap_if_constexpr
from .core import buffer, buffer_type, _normalize_space, _row_major_strides
from .scope import _check_not_in_vf


@builtin
def alloc(shape, dtype, space=None, _semantic=None):
    """Allocates an uninitialized, contiguous on-chip buffer.

    :param shape: Non-empty sequence of positive compile-time extents in
        elements, for example ``(16, 32)``. Strides are row-major.
    :type shape: tuple[int, ...] or list[int]
    :param dtype: Compile-time element type, for example ``tl.float16``.
    :type dtype: triton.language.dtype
    :param space: Compile-time address space, for example ``tla.AddressSpace.L0C``
        or the legacy string ``"l0c"``. If omitted, allocates in UB.
    :type space: tla.AddressSpace, str or None
    :return: The allocated buffer. Initialize its contents before reading them.
    :rtype: tla.buffer

    .. note::
        Allocations do not impose unique physical storage. Backend memory
        planning decides whether storage can be reused; use views to express
        explicit sharing of a logical buffer.

        GM memory must be supplied as a kernel argument and wrapped with
        ``tla.view``. SSBUF allocations start on 32-byte boundaries and share
        a 1 KiB budget per kernel (3 KiB for 1:2 MIX). Synchronize accesses
        between Cube and Vector explicitly.
        L0A/L0B explicit allocations require additional backend memory
        planning support. BT/FB allocation
        is likewise backend-dependent. L0A_SF/L0B_SF have no native mapping
        and raise ``NotImplementedError`` before emitting an allocation.
        Allocate Cube-local buffers inside ``tla.scope.cube()``.

    Example inside a ``@tla.jit`` kernel::

        with tla.scope.cube():
            acc = tla.alloc((4, 1, 16, 16), tl.float32, space=tla.AddressSpace.L0C)

    Use ``tla.annotate_multi_buffer(buf, n)`` to request multi-buffering
    for the allocated buffer.
    """
    space = _unwrap_if_constexpr(space)
    space = _normalize_space(space if space is not None else "ub")
    if space == "gm":
        raise ValueError("GM buffers must be supplied as kernel arguments")
    ty = buffer_type(shape, dtype, space)
    if space == "ssbuf":
        _check_not_in_vf("tla.alloc", _semantic)
        _check_ssbuf_dtype(ty.element_ty)
    return buffer(_semantic.builder.create_tla_alloc(ty.to_ir(_semantic.builder)), ty)


def _check_ssbuf_dtype(dtype):
    if not dtype.is_int() or dtype.primitive_bitwidth not in (32, 64):
        raise TypeError("SSBUF requires 32/64-bit integer elements")


@builtin
def reinterpret(src, dtype, _semantic=None):
    """Alias a whole SSBUF allocation, preserving the byte width of each row."""
    _check_not_in_vf("tla.reinterpret", _semantic)
    if not isinstance(src, buffer) or src.space != "ssbuf":
        raise TypeError("reinterpret requires an SSBUF allocation")
    if any(dim is None for dim in src.shape) or src.offset != 0 or src.strides != _row_major_strides(src.shape):
        raise ValueError("reinterpret requires a static contiguous SSBUF allocation")
    dtype = _unwrap_if_constexpr(dtype)
    _check_ssbuf_dtype(dtype)
    width, remainder = divmod(src.shape[-1] * src.dtype.primitive_bitwidth, dtype.primitive_bitwidth)
    if remainder:
        raise ValueError("SSBUF row must contain a whole number of target elements")
    ty = buffer_type((*src.shape[:-1], width), dtype, src.space)
    builder = _semantic.builder
    return buffer(builder.create_tla_reinterpret(src.handle, ty.to_ir(builder)), ty)
