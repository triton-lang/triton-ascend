import warnings

from triton.backends.ascend.utils import is_register_based_arch
from triton._C.libtriton.ascend import ir as _ascend_ir

# MLIR affine bindings (same objects as triton._C.libtriton.ascend.ir).
affine_expr = _ascend_ir.affine_expr
affine_constant_expr = _ascend_ir.affine_constant_expr
affine_dim_expr = _ascend_ir.affine_dim_expr
affine_symbol_expr = _ascend_ir.affine_symbol_expr
affine_binary_op_expr = _ascend_ir.affine_binary_op_expr
affine_map = _ascend_ir.affine_map

AffineExpr = affine_expr
AffineConstantExpr = affine_constant_expr
AffineDimExpr = affine_dim_expr
AffineSymbolExpr = affine_symbol_expr
AffineBinaryOpExpr = affine_binary_op_expr
AffineMap = affine_map

from .core import (
    ascend_address_space,
    builtin,
    CORE,
    copy_from_ub_to_l1,
    copy,
    debug_barrier,
    fixpipe,
    FixpipeDMAMode,
    FixpipeDualDstMode,
    FixpipePreQuantMode,
    FixpipePreReluMode,
    int64,
    is_builtin,
    MODE,
    PIPE,
    SYNC_HINT,
    EVENT_ID,
    IteratorType,
    sub_vec_id,
    sub_vec_num,
    sync_block_all,
    sync_block_set,
    sync_block_wait,
    SYNC_IN_VF,
    conv1d,
    dot,
    conv2d,
    AddressSpace,
    DataLayout,
)

from .scope import scope

from .custom_op import (
    custom,
    custom_semantic,
    register_custom_op,
    SyncEventSlot,
)

from . import builtin_custom_ops

# These three aliases are deprecated. Importing ``math_ops`` here would emit a
# FutureWarning per alias at import time, because ``_deprecated`` warns while
# decorating a JITFunction (it cannot wrap one without breaking the code
# generator), so every ``import triton`` printed three warnings even when none
# of the aliases was used. Resolve them lazily instead: the first access warns
# once per name, later accesses stay quiet, and the returned object is still the
# original JITFunction.
_DEPRECATED_MATH_OPS = {
    "atan2": "triton.language.extra.cann.libdevice.atan2",
    "isfinited": "triton.language.extra.cann.libdevice.isfinited",
    "finitef": "triton.language.extra.cann.libdevice.finitef",
}
_deprecated_math_ops_warned: set[str] = set()


def __getattr__(name: str):
    if name in _DEPRECATED_MATH_OPS:
        with warnings.catch_warnings():
            # Decorating the aliases re-emits the same message; the accessor
            # below reports it once, for the name actually requested.
            warnings.simplefilter("ignore", FutureWarning)
            from . import math_ops

        fn = getattr(math_ops, name)
        if name not in _deprecated_math_ops_warned:
            _deprecated_math_ops_warned.add(name)
            # Kept byte-identical to the message `_deprecated` builds.
            warnings.warn(
                f"triton.language.extra.cann.extension.{name} is deprecated and "
                f"will be removed in the next release; use "
                f"{_DEPRECATED_MATH_OPS[name]} instead.",
                FutureWarning,
                stacklevel=2,
            )
        return fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from .aux_ops import (
    parallel,
    compile_hint,
    multibuffer,
)

from .vec_ops import (
    insert_slice,
    extract_slice,
    get_element,
    sort,
    flip,
    cast,
)

from .mem_ops import (
    index_put,
    gather_out_to_ub,
    scatter_ub_to_out,
    index_select_simd,
    sparse_gather_load_to_L1buffer,
)

__all__ = [
    # core
    "builtin",
    "copy_from_ub_to_l1",
    "copy",
    "CORE",
    "debug_barrier",
    "fixpipe",
    "FixpipeDMAMode",
    "FixpipeDualDstMode",
    "FixpipePreQuantMode",
    "FixpipePreReluMode",
    "int64",
    "is_builtin",
    "MODE",
    "PIPE",
    "SYNC_HINT",
    "EVENT_ID",
    "IteratorType",
    "sub_vec_id",
    "sub_vec_num",
    "sync_block_all",
    "SYNC_IN_VF",
    "conv1d",
    "conv2d",
    "DataLayout",

    # address space
    "ascend_address_space",
    "AddressSpace",

    # ascend IR affine (MLIR)
    "affine_expr",
    "affine_constant_expr",
    "affine_dim_expr",
    "affine_symbol_expr",
    "affine_binary_op_expr",
    "affine_map",
    "AffineExpr",
    "AffineConstantExpr",
    "AffineDimExpr",
    "AffineSymbolExpr",
    "AffineBinaryOpExpr",
    "AffineMap",

    # scope
    "scope",

    # custom op
    "custom",
    "custom_semantic",
    "register_custom_op",
    "SyncEventSlot",

    # math ops
    "atan2",
    "isfinited",
    "finitef",

    # aux ops
    "sync_block_set",
    "sync_block_wait",
    "parallel",
    "compile_hint",
    "multibuffer",

    # vec ops
    "insert_slice",
    "extract_slice",
    "get_element",
    "sort",
    "flip",
    "cast",

    # mem ops
    "index_put",
    "gather_out_to_ub",
    "scatter_ub_to_out",
    "index_select_simd",
    "sparse_gather_load_to_L1buffer",

    # utils
    "is_register_based_arch",

    # dot ops
    "dot",
]
