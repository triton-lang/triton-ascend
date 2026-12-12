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
"""Scalar expressions for explicit TLA programs."""

import math

from triton.language import core as tl
from triton.language.math import abs as _triton_abs

from .core import buffer
from .view import subview
from .scope import _check_not_in_simd

__all__ = [
    "load_scalar", "store_scalar", "select", "abs", "maximum", "minimum", "cast", "max_value", "cdiv", "infinity",
    "clamp"
]


def _check_scalar_type(dtype, name, *, allow_bfloat16=False, require_byte_addressable=False):
    is_numeric_scalar = not dtype.is_block() and (dtype.is_int() or dtype.is_floating())
    if require_byte_addressable and (not is_numeric_scalar or dtype.primitive_bitwidth % 8):
        raise TypeError(f"{name} requires a byte-addressable integer or floating-point element type")
    if not is_numeric_scalar:
        raise TypeError(f"{name} must be a boolean, integer, or floating-point scalar; got {dtype}")
    if dtype.is_fp8():
        raise TypeError(f"{name} does not support float8 dtype {dtype}")
    if dtype == tl.bfloat16 and not allow_bfloat16:
        raise TypeError(f"{name} does not support bfloat16")


def _check_scalar(value, name, *, allow_bfloat16=False):
    value = tl._unwrap_if_constexpr(value)
    if isinstance(value, tl.tensor):
        _check_scalar_type(value.type, name, allow_bfloat16=allow_bfloat16)
    elif type(value) not in (bool, int, float):
        raise TypeError(f"{name} must be a boolean, integer, or floating-point scalar; got {type(value).__name__}")
    return value


def _check_scalar_buffer(buf, name):
    buf = tl._unwrap_if_constexpr(buf)
    if not isinstance(buf, buffer) or buf.space not in ("gm", "ub", "ssbuf"):
        raise TypeError(f"{name} expects a GM, UB or SSBUF tla.buffer")
    if any(extent != 1 for extent in buf.shape):
        raise ValueError(f"{name} requires a single-element buffer with every extent equal to 1")
    _check_scalar_type(buf.dtype, name, allow_bfloat16=True, require_byte_addressable=True)
    if buf.space == "ssbuf" and (not buf.dtype.is_int() or buf.dtype.primitive_bitwidth not in (32, 64)):
        raise TypeError(f"{name} SSBUF access requires 32/64-bit integer elements")
    return buf


def _bypass_scalar_dcache(buf, bypass_dcache, name):
    bypass_dcache = tl._unwrap_if_constexpr(bypass_dcache)
    if type(bypass_dcache) is not bool:
        raise TypeError(f"{name} bypass_dcache must be a compile-time bool")
    return buf.space == "gm" and bypass_dcache


@tl.builtin
def load_scalar(buf, indices=None, *, bypass_dcache=True, _semantic=None):
    """Load a singleton GM, UB or SSBUF buffer outside a SIMD VF.

    For int32 UB buffers, pass one index per dimension or a single index
    for rank one. Runtime indices must be in bounds.

    GM reads bypass the Scalar DCache by default. UB reads are independent of
    ``bypass_dcache``. SSBUF reads are always volatile 32/64-bit loads and
    require explicit synchronization with writers.
    """
    _check_not_in_simd("tla.load_scalar", _semantic)
    indices = tl._unwrap_if_constexpr(indices)
    if indices is not None:
        if not isinstance(buf, buffer) or buf.space != "ub" or buf.dtype != tl.int32:
            raise TypeError("indexed load_scalar requires an int32 UB buffer")
        if not isinstance(indices, (tuple, list, tl.tuple)):
            indices = (indices, )
        buf = subview(buf, indices, (1, ) * len(buf.shape), _semantic=_semantic)
    buf = _check_scalar_buffer(buf, "tla.load_scalar")
    bypass_dcache = _bypass_scalar_dcache(buf, bypass_dcache, "tla.load_scalar")
    handle = _semantic.builder.create_tla_load_scalar(buf.handle, bypass_dcache)
    return tl.tensor(handle, buf.dtype)


@tl.builtin
def store_scalar(buf, value, *, bypass_dcache=True, _semantic=None):
    """Store to the only element of a GM, UB or SSBUF buffer outside a SIMD VF.

    GM writes bypass the Scalar DCache by default. UB writes are independent of
    ``bypass_dcache``.
    SSBUF writes are always volatile 32/64-bit stores.
    Conversion to the buffer element type follows the numeric conversion
    restrictions of ``tla.cast``.
    """
    _check_not_in_simd("tla.store_scalar", _semantic)
    buf = _check_scalar_buffer(buf, "tla.store_scalar")
    bypass_dcache = _bypass_scalar_dcache(buf, bypass_dcache, "tla.store_scalar")
    value = _check_scalar(value, "tla.store_scalar value", allow_bfloat16=True)
    value = _semantic.to_tensor(value)
    if value.dtype != buf.dtype:
        value = cast(value, buf.dtype, _semantic=_semantic)
    _semantic.builder.create_tla_store_scalar(buf.handle, value.handle, bypass_dcache)


@tl.builtin
def select(condition, true_value, false_value, _semantic=None):
    """Scalar-only ``tl.where``, with identical conversion and promotion rules.

    Bfloat16 and float8 inputs are unsupported. Condition conversion,
    branch type promotion, and diagnostics follow ``tl.where`` directly.
    Both value expressions are evaluated before the selection. This operation
    cannot guard side effects or out-of-bounds accesses.
    """
    _check_not_in_simd("tla.select", _semantic)
    condition = _check_scalar(condition, "tla.select condition")
    true_value = _check_scalar(true_value, "tla.select true_value")
    false_value = _check_scalar(false_value, "tla.select false_value")
    return tl.where(condition, true_value, false_value, _semantic=_semantic)


@tl.builtin
def abs(x, _semantic=None):
    """Return the absolute value of a scalar, following ``tl.abs``.

    Accepts Python and runtime boolean, integer, float16 and float32
    scalars. Runtime inputs retain their dtype; unsigned integers and booleans
    are unchanged. Signed integer minima retain their fixed-width value,
    without saturation or widening. Floating-point absolute value clears the
    sign of zero, infinity and NaN; NaN payload preservation is not guaranteed.

    Bfloat16, float64 and float8 inputs are unsupported. Buffers, memory access
    positions, SIMD registers and Blocks require their explicit interfaces.
    This operation allocates no buffer and performs no SIMD broadcast.
    """
    _check_not_in_simd("tla.abs", _semantic)
    x = _check_scalar(x, "tla.abs x")
    if isinstance(x, tl.tensor) and x.dtype.is_floating() and x.dtype not in (tl.float16, tl.float32):
        raise TypeError(f"tla.abs does not support dtype {x.dtype}")
    return _triton_abs(x, _semantic=_semantic)


@tl.builtin
def maximum(a, b, propagate_nan: tl.constexpr = tl.PropagateNan.NONE, _semantic=None):
    """Scalar-only ``tl.maximum`` with standard type promotion.

    Float16, bfloat16 and float8 inputs are unsupported. ``propagate_nan`` defaults to
    ``tl.PropagateNan.NONE``; use ``ALL`` to propagate either input NaN.
    With ``NONE``, exactly one NaN input is temporarily unsupported on Ascend.
    """
    _check_not_in_simd("tla.maximum", _semantic)
    a = _check_scalar(a, "tla.maximum a")
    b = _check_scalar(b, "tla.maximum b")
    for name, value in (("a", a), ("b", b)):
        if isinstance(value, tl.tensor) and value.dtype == tl.float16:
            raise TypeError(f"tla.maximum {name} does not support float16")
    return tl.maximum(a, b, propagate_nan=propagate_nan, _semantic=_semantic)


@tl.builtin
def minimum(a, b, propagate_nan: tl.constexpr = tl.PropagateNan.NONE, _semantic=None):
    """Scalar-only ``tl.minimum`` with standard type promotion.

    Float16, bfloat16 and float8 inputs are unsupported. ``propagate_nan`` defaults to
    ``tl.PropagateNan.NONE``.
    With ``NONE``, exactly one NaN input is temporarily unsupported on Ascend.
    """
    _check_not_in_simd("tla.minimum", _semantic)
    a = _check_scalar(a, "tla.minimum a")
    b = _check_scalar(b, "tla.minimum b")
    for name, value in (("a", a), ("b", b)):
        if isinstance(value, tl.tensor) and value.dtype == tl.float16:
            raise TypeError(f"tla.minimum {name} does not support float16")
    return tl.minimum(a, b, propagate_nan=propagate_nan, _semantic=_semantic)


@tl.builtin
def cdiv(x, div, _semantic=None, _generator=None):
    """Scalar-only ``tl.cdiv``, with identical promotion and division rules.

    :param x: Python or runtime scalar dividend.
    :param div: Python or runtime scalar divisor. Must be nonzero.
    :return: The scalar result of standard Triton ``tl.cdiv``.

    Delegates to Triton's ``(x + (div - 1)) // div`` implementation.
    Integer overflow and signed division follow standard Triton semantics;
    this does not provide overflow-safe ceiling division. Bfloat16 and float8 inputs
    are unsupported.
    """
    _check_not_in_simd("tla.cdiv", _semantic)
    from triton.language import cdiv as triton_cdiv

    x = _check_scalar(x, "tla.cdiv x")
    div = _check_scalar(div, "tla.cdiv div")
    # tl.cdiv is a JIT helper; the existing frontend pipeline inlines the call.
    return _generator.call_JitFunction(triton_cdiv, [x, div], {})


@tl.builtin
def cast(input, dtype, fp_downcast_rounding=None, bitcast=False, _semantic=None):
    """Scalar-only ``tl.cast``, with identical conversion and rounding rules.

    Accepts Python and runtime scalars. ``bitcast=True``
    reinterprets equal-width scalar bit patterns. Buffers and SIMD registers
    require their explicit memory and SIMD interfaces. Bfloat16 and float8
    source and destination types are unsupported. Numeric fp64 conversions to narrower
    floating-point types are unsupported because they can require implicit buffers.
    """
    _check_not_in_simd("tla.cast", _semantic)
    input = _check_scalar(input, "tla.cast input")
    dtype = tl._unwrap_if_constexpr(dtype)
    _check_scalar_type(dtype, "tla.cast")
    input = _semantic.to_tensor(input)
    bitcast = tl._unwrap_if_constexpr(bitcast)
    if input.dtype == tl.float64 and not bitcast and dtype.is_floating() and dtype.primitive_bitwidth < 64:
        raise TypeError("tla.cast does not support fp64 narrowing")
    return tl.cast(input, dtype, fp_downcast_rounding=fp_downcast_rounding, bitcast=bitcast, _semantic=_semantic)


@tl.builtin
def max_value(dtype, _semantic=None):
    """Return the largest finite scalar value representable by ``dtype``.

    :param dtype: Compile-time scalar dtype, for example ``tla.float32``.
        Supports bool, signed and unsigned 8/16/32/64-bit integers,
        float16, bfloat16, float32 and float64.
    :type dtype: triton.language.dtype
    :return: A scalar constant with the requested dtype. Floating-point
        results are finite; integer results are the type's upper bound.

    Examples inside ``@tla.jit`` kernels::

        limit = tla.max_value(tla.float32)
        upper = tla.max_value(tla.int32)

    This operation creates no buffer and performs no runtime conversion.
    Constants may be constructed inside or outside SIMD VF.
    Pointer, block, buffer, SIMD vector and float8 types are unsupported.
    """
    dtype = tl._unwrap_if_constexpr(dtype)
    if not isinstance(dtype, tl.dtype) or dtype.is_ptr() or dtype.is_block():
        raise TypeError("tla.max_value dtype must be a compile-time scalar dtype")
    if dtype.is_int():
        value = dtype.get_int_max_value()
    elif dtype.is_standard_floating():
        value = math.ldexp(2.0 - 2.0**(-dtype.fp_mantissa_width), dtype.exponent_bias)
    else:
        raise ValueError(f"tla.max_value does not support dtype {dtype}")
    return _semantic.scalar_constant(value, dtype)


@tl.builtin
def infinity(dtype, _semantic=None):
    """Return a positive infinity scalar with exactly the requested dtype.

    ``dtype`` must be a compile-time ``float16``, ``bfloat16`` or ``float32``
    dtype. The result is a scalar, with no buffer allocation or SIMD
    broadcast. Use ``-tla.infinity(dtype)`` for negative infinity and
    ``tla.simd.vdup`` to broadcast it explicitly.
    Constants may be constructed inside or outside SIMD VF.
    """
    dtype = tl._unwrap_if_constexpr(dtype)
    if not isinstance(dtype, tl.dtype):
        raise TypeError("tla.infinity expects a compile-time dtype")
    if dtype not in (tl.float16, tl.bfloat16, tl.float32):
        raise ValueError(f"tla.infinity supports float16, bfloat16 and float32; got {dtype}")
    return tl.full((), float("inf"), dtype, _semantic=_semantic)


@tl.builtin
def clamp(x, min, max, propagate_nan: tl.constexpr = tl.PropagateNan.NONE, _semantic=None):
    """Scalar-only ``tl.clamp`` with standard type promotion.

    Clamp ``x`` to [min, max]. Accepts Python and runtime numeric scalars;
    float16, bfloat16 and float8 inputs are unsupported. Triton requires a floating-point
    computation. ``propagate_nan`` defaults to ``tl.PropagateNan.NONE`` and applies
    only to ``x``. With ``NONE``, NaN ``x`` is temporarily unsupported on Ascend.
    Behavior is undefined if either bound is NaN or ``min > max``.
    No buffer allocation or SIMD broadcast is performed. Compute the scalar
    outside SIMD VF and broadcast it explicitly inside VF.
    """
    _check_not_in_simd("tla.clamp", _semantic)
    x = _check_scalar(x, "tla.clamp x")
    min = _check_scalar(min, "tla.clamp min")
    max = _check_scalar(max, "tla.clamp max")
    for name, value in (("x", x), ("min", min), ("max", max)):
        if isinstance(value, tl.tensor) and value.dtype == tl.float16:
            raise TypeError(f"tla.clamp {name} does not support float16")
    return tl.clamp(x, min, max, propagate_nan=propagate_nan, _semantic=_semantic)
