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
"""Gather and inclusive scans on Ascend 950 UB buffers."""
from triton.language.core import builtin, _unwrap_if_constexpr

from .core import buffer, _row_major_strides


def _check_buffers(name, semantic, axis, *operands):
    context = getattr(semantic.builder, "_tla_context", None)
    if context is None or context.core_mode != "vector" or context.vf_mode is not None:
        raise ValueError(f"{name} requires tla.scope.vector() outside a VF")
    axis = _unwrap_if_constexpr(axis)
    if type(axis) is not int or axis != 0:
        raise ValueError(f"{name} requires a constexpr axis of 0")
    for operand in operands:
        if not isinstance(operand, buffer):
            raise TypeError(f"{name} expects tla.buffer operands")
        if operand.space != "ub":
            raise ValueError(f"{name} requires UB buffers")
        if not operand.shape or any(n is None or n <= 0 for n in operand.shape):
            raise ValueError(f"{name} requires positive static dimensions")
        if operand.offset != 0 or operand.strides != _row_major_strides(operand.shape):
            raise ValueError(f"{name} requires contiguous buffers at offset zero")
    return axis


def _flag(value, name):
    value = _unwrap_if_constexpr(value)
    if type(value) is not bool:
        raise TypeError(f"{name} must be a constexpr bool")
    return value


def _check_scan(name, semantic, src, dst, axis):
    axis = _check_buffers(name, semantic, axis, src, dst)
    if src.dtype.name != "fp32" or src.dtype != dst.dtype:
        raise TypeError(f"{name} requires float32 buffers")
    if src.shape != dst.shape or len(src.shape) > 3:
        raise ValueError(f"{name} requires identical 1D to 3D shapes")
    # The axis-0 templates round the innermost row to a 32-byte block.
    if len(src.shape) > 1 and src.shape[-1] % 8:
        raise ValueError(f"{name} requires a multiple of 8 elements in the last dimension")
    return axis


@builtin
def vgather(src, indices, dst, axis=0, _semantic=None):
    """Gather elements along axis 0 into a separate UB buffer on Ascend 950.

    In a Vector scope outside a VF, pass contiguous, zero-offset 1D or 2D
    buffers with positive static dimensions. src and dst have matching
    float32 or int32 types and the same non-axis dimensions. indices has
    dtype int32 and the shape of dst. For example, dst[i, j] receives
    src[indices[i, j], j]. Negative indices wrap once by src.shape[0].
    Invalid indices leave dst unchanged, so initialize dst if needed.

    :return: None. Writes dst in place.
    """
    axis = _check_buffers("tla.vgather", _semantic, axis, src, indices, dst)
    if src.dtype != dst.dtype or src.dtype.name not in ("fp32", "int32") or indices.dtype.name != "int32":
        raise TypeError("tla.vgather requires matching float32 or int32 data and int32 indices")
    if len(src.shape) > 2 or indices.shape != dst.shape or src.shape[1:] != dst.shape[1:]:
        raise ValueError(
            "tla.vgather requires 1D or 2D buffers, indices shaped like dst and matching non-axis dimensions")
    _semantic.builder.create_tla_vgather(src.handle, indices.handle, dst.handle, axis)


@builtin
def vcumsum(src, dst, axis=0, reverse=False, needs_compensation=False, _semantic=None):
    """Compute an inclusive sum along axis 0 on Ascend 950.

    Use separate contiguous float32 UB buffers of the same static 1D to
    3D shape at offset zero inside a Vector scope outside a VF. For 2D
    and 3D buffers the last extent must be a multiple of 8. Set reverse
    to accumulate from the last row toward the first, keeping the original
    output coordinates. Set needs_compensation for the compensated 2D or
    3D sum template. Both flags must be compile-time booleans.

    :return: None. Writes dst in place.
    """
    axis = _check_scan("tla.vcumsum", _semantic, src, dst, axis)
    reverse = _flag(reverse, "reverse")
    compensate = _flag(needs_compensation, "needs_compensation")
    if compensate and len(src.shape) == 1:
        raise ValueError("tla.vcumsum needs_compensation requires a 2D or 3D buffer")
    _semantic.builder.create_tla_vcumsum(src.handle, dst.handle, axis, reverse, compensate)


@builtin
def vcumprod(src, dst, axis=0, reverse=False, _semantic=None):
    """Compute an inclusive product along axis 0 on Ascend 950.

    The buffer and scope requirements match vcumsum. A compile-time
    reverse=True accumulates from the last row toward the first, keeping
    the original output coordinates.

    :return: None. Writes dst in place.
    """
    axis = _check_scan("tla.vcumprod", _semantic, src, dst, axis)
    _semantic.builder.create_tla_vcumprod(src.handle, dst.handle, axis, _flag(reverse, "reverse"))
