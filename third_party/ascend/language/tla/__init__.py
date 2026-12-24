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
"""
TLA (Triton Language for Ascend) namespace.

Independent ``tla.*`` programming namespace for Ascend NPU kernels, migrated
from the TLA repo's SIMD VF additions.  It does **not** reuse the existing
``al``/``bl`` general interfaces (different programming paradigm).

Exports: ``alloc`` (on-chip buffer),
``fill`` (scalar fill of a contiguous UB buffer),
``vbs32``, ``merge_sort`` and ``sort_pairs`` (UB pair sorting),
explicit DMA routes, ``view`` (GM view), ``scope`` (core-mode scopes:
``tla.scope.simd()`` / ``tla.scope.simt()`` / ``tla.scope.cube()``),
``simd`` (vector-register ops), ``simt`` (UB Buffer pointer conversion),
``where`` (eager scalar/SIMD select),
``annotate_multi_buffer``, and scalar dtypes.

Scalar types share Triton's dtype protocol, so ``tla.float32`` can be passed
directly to buffer, vector, and cast APIs.  The re-exported names map to the
following Triton dtypes:

``bfloat16`` -> ``bf16``, ``float16`` -> ``fp16``, ``float32`` -> ``fp32``,
``int8``/``int16``/``int32``/``int64`` keep their names, and
``uint8``/``uint16``/``uint32``/``uint64`` keep their names.  The ``dtype``
constructor uses Triton's canonical names (for example, ``dtype("fp32")``).

.. note::
    The scalar dtype objects are re-exported unchanged from
    :mod:`triton.language.core`; they are the same objects as
    ``triton.language.float32`` and the other public dtype names.
"""

# Re-export Triton's scalar dtype objects unchanged.  Using the original
# objects keeps ``tla.buffer_type``, ``tla.vector_type``, casts and ``@tla.jit``
# interoperable with ``triton.language`` without wrappers or conversions.
# These are dtype objects, not functions; their public spellings are the
# Triton names above, while ``tla.dtype(...)`` accepts canonical names such as
# ``"fp32"``.
from triton.language.core import (
    bfloat16,
    dtype,
    float16,
    float32,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
)

# Shared kernel control flow and compile-time values.
from triton.language.core import constexpr, program_id, range, static_assert, static_range

from ._decorator import experimental
from .core import AddressSpace, buffer, buffer_type, vector, vector_type
from .scope import pipeline, scope
from . import simt
from .alloc import alloc, reinterpret
from .atomic import atomic_cas, atomic_xchg, atomic_add, atomic_max, atomic_min
from .fill import fill
from .sort import vbs32, merge_sort, sort_pairs
from .buffer_ops import vgather, vcumsum, vcumprod, indirect_load, indirect_store, bitcast_view, vshr
from .stride import stride_load, stride_store
from .dma import (
    LoadL2CachePolicy,
    StoreL2CachePolicy,
    AtomicKind,
    UnitFlagMode,
    FixpipeDMAMode,
    FixpipeDualDstMode,
    FixpipeSubBlock,
    FixpipePreQuantMode,
    FixpipePreReluMode,
    LoadGM2UBParams,
    PadMode,
    StoreUB2GMParams,
    LoadGM2L1Mode,
    LoadGM2L1Params,
    CopyL12BTParams,
    CopyL12FBParams,
    CopyL1ToL0Params,
    FixpipeL0C2GMParams,
    FixpipeL0C2L1Params,
    FixpipeL0C2UBParams,
    load_gm_to_ub,
    store_ub_to_gm,
    load_gm_to_l1,
    load_gm_to_l1_mx_scale,
    copy_ub_to_ub,
    copy_ub_to_l1,
    copy_l1_to_ub,
    copy_l1_to_bt,
    copy_l1_to_fb,
    copy_l1_to_l0,
    store_l0c_to_gm,
    copy_l0c_to_ub,
    copy_l0c_to_l1,
    set_ctrl,
    dcci,
    set_atomic,
)

from .view import view, subview, reshape
from .shape import collapse_shape, expand_shape
from .scalar import load_scalar, store_scalar, select, abs, maximum, minimum, cast, max_value, cdiv, infinity, clamp
from .aux_ops import annotate_multi_buffer, assume

from . import math
from . import libdevice
from .math import compensated_rstd, truncmod, sqrt
from .debug import device_assert, device_print

# SIMD vector-register ops.  ``simd`` is exported as a module so its ``cast``
# (ave.hir.vextf) does not shadow unrelated top-level names.
from . import simd

# Cube-core ops (``mmad``/``mmad_mx``).
from . import cube
from .cube import MxFormat

# Explicit pipeline / global synchronization.
from . import sync
from .sync import sub_block_id

from .jit import TLAJITFunction as _TLAJITFunction


def jit(fn=None, **kwargs):
    """JIT-compile a kernel with the TLA frontend.

    At launch, pass ``npuir_extra_options=["--mlir-print-ir-after-all"]``
    to append raw argv entries to ``bishengir-compile``. Each list or tuple
    element is one argument. The compiler interprets the flags and values.
    Nonempty argument sequences specialize the compiled kernel.
    """

    def decorator(f):
        return _TLAJITFunction(f, **kwargs)

    return decorator(fn) if fn is not None else decorator


__all__ = [
    "atomic_cas",
    "atomic_xchg",
    "atomic_add",
    "atomic_max",
    "atomic_min",
    "indirect_load", "indirect_store", "bitcast_view", "vshr",
    # scalar dtypes (shared with triton.language)
    "bfloat16",
    "dtype",
    "float16",
    "float32",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "constexpr",
    "program_id",
    "range",
    "static_assert",
    "static_range",
    "AddressSpace",
    "LoadL2CachePolicy",
    "StoreL2CachePolicy",
    "AtomicKind",
    "UnitFlagMode",
    "FixpipeDMAMode",
    "FixpipeDualDstMode",
    "FixpipeSubBlock",
    "FixpipePreQuantMode",
    "FixpipePreReluMode",
    "LoadGM2UBParams",
    "PadMode",
    "StoreUB2GMParams",
    "LoadGM2L1Mode",
    "LoadGM2L1Params",
    "CopyL12BTParams",
    "CopyL12FBParams",
    "CopyL1ToL0Params",
    "FixpipeL0C2GMParams",
    "FixpipeL0C2L1Params",
    "FixpipeL0C2UBParams",
    "load_gm_to_ub",
    "store_ub_to_gm",
    "stride_load",
    "stride_store",
    "vgather",
    "vcumsum",
    "vcumprod",
    "load_gm_to_l1",
    "load_gm_to_l1_mx_scale",
    "copy_ub_to_ub",
    "copy_ub_to_l1",
    "copy_l1_to_ub",
    "copy_l1_to_bt",
    "copy_l1_to_fb",
    "copy_l1_to_l0",
    "store_l0c_to_gm",
    "copy_l0c_to_ub",
    "copy_l0c_to_l1",
    "set_ctrl",
    "dcci",
    "set_atomic",
    "buffer",
    "buffer_type",
    "vector",
    "vector_type",

    # buffer alloc / view
    "alloc",
    "reinterpret",
    "fill",
    "vbs32",
    "merge_sort",
    "sort_pairs",
    "view",
    "subview",
    "reshape",
    "collapse_shape",
    "expand_shape",

    # scalar expressions
    "load_scalar",
    "store_scalar",
    "select",
    "abs",
    "maximum",
    "minimum",
    "cast",
    "max_value",
    "cdiv",
    "infinity",
    "clamp",

    # core and vector-function scopes
    "scope",
    "pipeline",

    # math helpers / diagnostics
    "math",
    "libdevice",
    "compensated_rstd",
    "truncmod",
    "sqrt",
    "device_assert",
    "device_print",

    # aux ops
    "annotate_multi_buffer",
    "assume",

    # vector-function operations
    "simd",
    "simt",

    # cube ops
    "cube",
    "MxFormat",

    # explicit synchronization
    "sync",
    "sub_block_id",

    # decorators
    "jit",
    "experimental",
]
