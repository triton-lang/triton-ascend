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
from triton.language.core import builtin, tensor, dtype as triton_dtype, int32, int64, int8, int1, _unwrap_if_constexpr

from .core import buffer, buffer_type, _row_major_strides


def _indexed_operands(gm, offsets, data, mask, semantic):
    context = getattr(semantic.builder, "_tla_context", None)
    if context is None or context.core_mode != "vector" or context.vf_mode is not None:
        raise ValueError("indexed GM transfers require Vector scope outside a VF")
    if isinstance(gm, tensor) and not gm.shape and gm.dtype.is_ptr():
        if gm.dtype.address_space != 1:
            raise ValueError("indexed transfer pointer must address GM")
        ty = buffer_type((None,), gm.dtype.element_ty, "gm", (1,))
        gm = buffer(semantic.builder.create_tla_indexed_base(gm.handle, ty.to_ir(semantic.builder)), ty)
    if not isinstance(gm, buffer) or gm.space != "gm" or gm.strides != (1,):
        raise ValueError("indexed transfer requires a flat unit-stride GM buffer or pointer")
    for value in (offsets, data, *(() if mask is None else (mask,))):
        if not isinstance(value, buffer) or value.space != "ub":
            raise ValueError("indexed transfer metadata and data must be UB buffers")
        if value.shape != data.shape or not 1 <= len(value.shape) <= 5 or any(n is None or n <= 0 for n in value.shape):
            raise ValueError("indexed transfer requires matching positive static 1D to 5D tiles")
    if offsets.dtype not in (int32, int64) or gm.dtype != data.dtype:
        raise TypeError("indexed transfer requires i32/i64 offsets and matching GM/UB data types")
    if mask is not None and mask.dtype not in (int1, int8):
        raise TypeError("indexed transfer mask must be i1 or i8")
    return gm


@builtin
def indirect_load(src, offsets, dst, mask=None, other=None, is_volatile=True, _semantic=None):
    """Native indexed GM read; offsets are elements, not bytes, and stay i64.

    Active addresses must be valid. Inactive addresses are not read; other
    supplies their values. A masked load requires a UB fallback tile. Input
    tiles must not overlap dst. No index narrowing or bounds inference occurs.
    """
    mask, other = _unwrap_if_constexpr(mask), _unwrap_if_constexpr(other)
    src = _indexed_operands(src, offsets, dst, mask, _semantic)
    if mask is None or other is None:
        raise ValueError("indirect_load requires mask and other (native load ABI)")
    if other is not None:
        compatible = (isinstance(other, buffer) and
                      (other.dtype == dst.dtype or (dst.dtype.name == "fp64" and other.dtype.name == "fp32")))
        if not compatible or other.space != "ub" or other.shape != dst.shape:
            raise ValueError("indirect_load other must match the UB destination")
    volatile = _flag(is_volatile, "is_volatile")
    _semantic.builder.create_tla_indirect_load(src.handle, offsets.handle, dst.handle,
                                              None if mask is None else mask.handle,
                                              None if other is None else other.handle, volatile)


@builtin
def indirect_store(src, offsets, dst, mask=None, _semantic=None):
    """Native masked indexed GM write. Active offsets must be valid and unique
    across concurrent writers; duplicate-address stores have no defined order.
    Inactive addresses are not written. Offsets are measured in elements.
    """
    mask = _unwrap_if_constexpr(mask)
    dst = _indexed_operands(dst, offsets, src, mask, _semantic)
    _semantic.builder.create_tla_indirect_store(src.handle, offsets.handle, dst.handle,
                                               None if mask is None else mask.handle)


@builtin
def bitcast_view(src, dtype, _semantic=None):
    """Alias UB storage using an equal-width element type, without copying.
    Shape, strides and offset are preserved; writes through either view alias.
    """
    dtype = _unwrap_if_constexpr(dtype)
    if not isinstance(src, buffer) or src.space != "ub":
        raise TypeError("bitcast_view requires a UB buffer")
    if not isinstance(dtype, triton_dtype) or not (dtype.is_int() or dtype.is_floating()):
        raise TypeError("bitcast_view requires an integer or floating-point dtype")
    if src.dtype.primitive_bitwidth != dtype.primitive_bitwidth:
        raise ValueError("bitcast_view requires equal-width element types")
    ty = buffer_type(src.shape, dtype, src.space, src.strides, src.offset)
    return buffer(_semantic.builder.create_tla_bitcast_view(src.handle, ty.to_ir(_semantic.builder)), ty)


@builtin
def vshr(src, amount, dst, is_signed=True, rounding=True, _semantic=None):
    """Native buffer right shift with explicit signedness and rounding.
    src/dst are matching static integer UB tiles; amount is a same-type
    scalar or matching UB tile. Native backend defines rounding semantics.
    """
    _check_buffers("tla.vshr", _semantic, 0, src, dst)
    if src.shape != dst.shape or src.dtype != dst.dtype or not src.dtype.is_int() or src.dtype.primitive_bitwidth not in (8, 16, 32, 64):
        raise ValueError("vshr requires matching integer UB buffers")
    if isinstance(amount, buffer):
        if amount.space != "ub" or amount.shape != src.shape or amount.dtype != src.dtype:
            raise ValueError("vshr amount buffer must match src")
        shift = amount.handle
    else:
        amount = _semantic.to_tensor(_unwrap_if_constexpr(amount))
        if amount.shape or not amount.dtype.is_int():
            raise TypeError("vshr amount must be an integer scalar or matching UB tile")
        shift = _semantic.cast(amount, src.dtype).handle
    _semantic.builder.create_tla_vshr(src.handle, shift, dst.handle,
                                     _flag(is_signed, "is_signed"), _flag(rounding, "rounding"))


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
