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
"""Buffer interfaces to Ascend template-library custom operations."""

import triton.language as tl
from triton.language.core import builtin, _unwrap_if_constexpr

from .core import buffer

__all__ = ["cos", "sin", "sincos", "tanh", "rint"]


def _check_buffer(value, name, dtype, api, ranks=(1, )):
    if not isinstance(value, buffer):
        raise TypeError(f"{api} {name} must be a tla.buffer")
    if value.space != "ub" or value.dtype != dtype:
        raise ValueError(f"{api} {name} must be a {dtype} UB buffer")
    strides = []
    stride = 1
    for dim in reversed(value.shape):
        if type(dim) is not int or dim <= 0:
            raise ValueError(f"{api} {name} must have a positive static shape")
        strides.insert(0, stride)
        stride *= dim
    if len(value.shape) not in ranks or value.strides != tuple(strides) or value.offset != 0:
        dimensions = "one-dimensional" if ranks == (1, ) else "one- or two-dimensional"
        raise ValueError(f"{api} {name} must be static, contiguous, {dimensions} and at offset zero")


def _check_vector_scope(api, semantic):
    context = getattr(semantic.builder, "_tla_context", None)
    if context is not None and (context.core_mode != "vector" or context.vf_mode is not None):
        raise ValueError(f"{api} requires Vector execution outside a VF")


def _emit_custom(symbol, vf_mode, inputs, outputs, semantic):
    builder = semantic.builder
    attrs = {
        "symbol": builder.get_string_attr(symbol),
        "bitcode": builder.get_string_attr(""),
        "hivm.tcore_type": builder.parse_attr("#hivm.tcore_type<VECTOR>"),
        "hivm.vf_mode": builder.parse_attr(f"#hivm.vf_mode<{vf_mode}>"),
        "hivm.pipe": builder.parse_attr("#hivm.pipe<PIPE_V>"),
        "hivm.inline_mode": builder.parse_attr("#hivm.inline_mode<always_inline>"),
    }
    builder.create_custom_op(symbol, attrs, [value.handle for value in inputs],
                             [value.handle for value in outputs], [])


def _trig(name, src, table, outputs, semantic):
    api = f"tla.libdevice.{name}"
    _check_vector_scope(api, semantic)
    _check_buffer(src, "src", tl.float32, api, ranks=(1, 2))
    _check_buffer(table, "table", tl.int32, api)
    for label, dst in outputs:
        _check_buffer(dst, label, tl.float32, api, ranks=(1, 2))
        if src.shape != dst.shape:
            raise ValueError(f"{api} src and {label} must have matching shapes")
    if table.shape != (320, ):
        raise ValueError(f"{api} table must have shape (320,)")
    buffers = [("src", src), ("table", table), *outputs]
    for index, (label, value) in enumerate(buffers):
        for other_label, other in buffers[:index]:
            if value.handle is other.handle:
                raise ValueError(f"{api} {other_label} and {label} must not overlap")
    _emit_custom(f"{name}_fp32_simt_{len(src.shape)}d", "SIMT", [src, table],
                 [dst for _, dst in outputs], semantic)


@builtin
def cos(src, table, dst, _semantic=None):
    """Write FP32 cosine to a separate UB destination on Ascend 950.

    Emit the native ``cos_fp32_simt_1d`` or ``cos_fp32_simt_2d`` operation
    using the existing TA custom-op builder. ``src`` and ``dst`` must have
    the same positive static rank-one or rank-two shape and dtype ``tl.float32``.
    ``table`` must be a ``(320,)`` ``tl.int32`` UB buffer containing the
    compiler's Payne-Hanek lookup table, staged by the caller. All three
    buffers must be contiguous and have zero offset. Their storage must not
    overlap; the caller is responsible for this precondition and table data.

    Invoke outside a VF, on the Vector core (for example inside
    ``tla.scope.vector()``). The compiler template library supplies the callee;
    no external bitcode path is required. The destination is written in
    place and the call returns ``None``. This interface accepts buffers,
    rather than Triton block tensors or SIMD registers.
    """
    _trig("cos", src, table, [("dst", dst)], _semantic)


@builtin
def sin(src, table, dst, _semantic=None):
    """Write FP32 sine to a separate UB destination on Ascend 950.

    Emit the native ``sin_fp32_simt_1d`` or ``sin_fp32_simt_2d`` operation
    using the existing TA custom-op builder. ``src`` and ``dst`` must have
    the same positive static rank-one or rank-two shape and dtype ``tl.float32``.
    ``table`` must be a ``(320,)`` ``tl.int32`` UB buffer containing the
    compiler's Payne-Hanek lookup table, staged by the caller. All three
    buffers must be contiguous and have zero offset. Their storage must not
    overlap; the caller is responsible for this precondition and table data.

    Invoke outside a VF, on the Vector core (for example inside
    ``tla.scope.vector()``). The compiler template library supplies the callee;
    no external bitcode path is required. The destination is written in
    place and the call returns ``None``. This interface accepts buffers,
    rather than Triton block tensors or SIMD registers.
    """
    _trig("sin", src, table, [("dst", dst)], _semantic)


@builtin
def sincos(src, table, dst_sin, dst_cos, _semantic=None):
    """Write FP32 sine and cosine to separate UB destinations on Ascend 950.

    Emit one native ``sincos_fp32_simt_1d`` or ``sincos_fp32_simt_2d`` operation,
    with sine as the first output and cosine as the second. ``src``,
    ``dst_sin`` and ``dst_cos`` must have the same positive static
    rank-one or rank-two shape and dtype ``tl.float32``. ``table`` must be a
    ``(320,)`` ``tl.int32`` UB buffer containing the compiler's Payne-Hanek
    lookup table, staged by the caller. All four buffers must be contiguous,
    have zero offset and occupy disjoint storage. The caller is responsible
    for this non-overlap precondition and the table data.

    Invoke outside a VF on the Vector core, for example inside
    ``tla.scope.vector()``. The compiler template library supplies the callee.
    Both destinations are written in place and the call returns ``None``.
    """
    _trig("sincos", src, table, [("dst_sin", dst_sin), ("dst_cos", dst_cos)], _semantic)


@builtin
def tanh(src, dst, high_precision=False, _semantic=None):
    """Write FP32 hyperbolic tangent to a UB destination on Ascend 950.

    Emit the native ``fast_tanh_fp32`` custom operation by default, or
    ``tanh_fp32`` when the compile-time bool ``high_precision`` is ``True``.
    Both use the SIMD custom ABI and require no lookup table or workspace.
    ``src`` and ``dst`` must be contiguous, zero-offset FP32 UB buffers with
    the same positive static one-dimensional shape. Their storage must be
    disjoint or they must be the same buffer; the caller is responsible for
    this aliasing precondition.

    Invoke outside a VF on the Vector core, for example inside
    ``tla.scope.vector()``. The compiler library supplies the callee.
    The destination is written in place and the call returns ``None``.
    """
    api = "tla.libdevice.tanh"
    high_precision = _unwrap_if_constexpr(high_precision)
    if not isinstance(high_precision, bool):
        raise TypeError(f"{api} high_precision must be a bool argument")
    _check_vector_scope(api, _semantic)
    _check_buffer(src, "src", tl.float32, api)
    _check_buffer(dst, "dst", tl.float32, api)
    if src.shape != dst.shape:
        raise ValueError(f"{api} src and dst must have matching shapes")
    symbol = "tanh_fp32" if high_precision else "fast_tanh_fp32"
    _emit_custom(symbol, "SIMD", [src], [dst], _semantic)


@builtin
def rint(src, dst, _semantic=None):
    """Round FP32 values to nearest integers, with ties to even.

    Emit the native ``rint_fp32`` SIMD custom operation outside a VF on
    the Vector core. Input and output are contiguous, zero-offset FP32 UB
    buffers with the same positive static one-dimensional shape. Their
    storage must be disjoint or they must be the same buffer; the caller
    is responsible for this aliasing precondition. The result remains FP32.
    No lookup table or workspace is needed. The destination is written in
    place and the call returns ``None``.
    """
    api = "tla.libdevice.rint"
    _check_vector_scope(api, _semantic)
    _check_buffer(src, "src", tl.float32, api)
    _check_buffer(dst, "dst", tl.float32, api)
    if src.shape != dst.shape:
        raise ValueError(f"{api} src and dst must have matching shapes")
    _emit_custom("rint_fp32", "SIMD", [src], [dst], _semantic)
