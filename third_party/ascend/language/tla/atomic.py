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
"""Scalar GM atomic operations on Ascend950.

Each call returns the old value and executes once per participating scalar
context. Operations are relaxed: use explicit synchronization to publish
unrelated data. CAS compares bit patterns, including float32 NaNs and signed
zero. Addresses must be naturally aligned.

Ordinary accesses to potentially overlapping cache lines must bypass DCache.
Use bypass_dcache=True for ordinary scalar GM loads/stores of such state,
including aliases, and for load_gm_to_ub when scalar fallback is possible.
Keep shared state on cache lines isolated from cached data.
Callers must clean/invalidate dirty cached state before entering this regime;
atomic operations do not change the cache policy of unrelated accesses.
Atomic operations inside explicitly preloaded loops are unsupported and are
rejected by the TLA frontend after helper inlining. Each atomic has one execution core; separate
cube/vector atomics may access the same address, but their scalar old values
cannot be passed directly between cores. See docs/tla-scalar-atomics.md for
checker diagnostics and operator-agent guidance.
"""

from triton.language import core as tl

from .scalar import _check_scalar_buffer
from .scope import _check_not_in_simd
from .view import view

__all__ = ["atomic_cas", "atomic_xchg", "atomic_add", "atomic_max", "atomic_min"]


def _atomic(kind, ptr, values, semantic):
    name = f"tla.atomic_{kind}"
    _check_not_in_simd(name, semantic)
    context = getattr(semantic.builder, "_tla_context", None)
    if context is not None and context.vf_mode == "simt":
        raise ValueError(f"{name} requires scalar execution outside SIMD/SIMT scopes")
    ptr = tl._unwrap_if_constexpr(ptr)
    if isinstance(ptr, tl.tensor) and ptr.type.is_ptr():
        ptr = view(ptr, (1, ), _semantic=semantic)
    ptr = _check_scalar_buffer(ptr, name)
    if ptr.space != "gm":
        raise TypeError(f"{name} requires a GM pointer or single-element GM buffer; "
                        "place shared atomic state in GM and pass a one-element view")
    dtype = ptr.dtype
    if dtype not in (tl.int32, tl.uint32, tl.int64, tl.uint64, tl.float32):
        raise TypeError(f"{name} supports int32, uint32, int64, uint64 and float32")
    operands = []
    for value in values:
        value = tl._unwrap_if_constexpr(value)
        if isinstance(value, tl.tensor):
            if value.type != dtype:
                raise TypeError(f"{name} scalar operands must have destination dtype {dtype}; "
                                "cast the scalar explicitly without changing the shared location type")
        elif type(value) in (int, float):
            if dtype.is_int() and (type(value) is not int
                                   or not dtype.get_int_min_value() <= value <= dtype.get_int_max_value()):
                raise ValueError(f"{name} constant is not representable in {dtype}")
            value = semantic.scalar_constant(value, dtype)
        else:
            raise TypeError(f"{name} requires scalar operands")
        operands.append(value.handle)
    core = context.core_mode if context is not None else ""
    old = semantic.builder.create_tla_scalar_atomic(kind, ptr.handle, operands, dtype.is_int_unsigned(), core)
    return tl.tensor(old, dtype)


@tl.builtin
def atomic_cas(ptr, expected, desired, _semantic=None):
    """Compare bit patterns, conditionally replace, and return the old value."""
    return _atomic("cas", ptr, (expected, desired), _semantic)


@tl.builtin
def atomic_xchg(ptr, value, _semantic=None):
    """Atomically replace the GM element and return its old value."""
    return _atomic("xchg", ptr, (value, ), _semantic)


@tl.builtin
def atomic_add(ptr, value, _semantic=None):
    """Atomically add to the GM element and return its old value."""
    return _atomic("add", ptr, (value, ), _semantic)


@tl.builtin
def atomic_max(ptr, value, _semantic=None):
    """Atomically take the maximum and return the old value."""
    return _atomic("max", ptr, (value, ), _semantic)


@tl.builtin
def atomic_min(ptr, value, _semantic=None):
    """Atomically take the minimum and return the old value."""
    return _atomic("min", ptr, (value, ), _semantic)
