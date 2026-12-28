"""Explicit DMA routes and configuration objects passed through to HIVM.

Construct params inline, pass them as a host constexpr argument, or assign a
local configuration with ``p: tl.constexpr = tla.LoadGM2UBParams(...)``. Scalar
operand fields may contain runtime scalar tensors; attribute fields are static.
Shape, dtype and hardware restrictions are checked by the backend verifier.
"""
from dataclasses import dataclass
from enum import Enum, IntEnum

from triton.language.core import (builtin, dtype as triton_dtype, float32, float16, bfloat16, int8, int16, int32,
                                  float8e4nv, float8e5, _unwrap_if_constexpr)
from ._decorator import experimental
from .core import buffer, _row_major_strides


def _is_fp8_buffer(value):
    return isinstance(value, buffer) and value.dtype in (float8e4nv, float8e5)


class LoadL2CachePolicy(Enum):
    """L2 cache control for GM loads (MTE2 descriptor cache field).

    - ``NORMAL_FV``: L2 enabled, first-victim (evict first).
    - ``NORMAL_LV``: L2 enabled, last-victim (evict last / keep).
    - ``NORMAL_PERSISTENT``: L2 enabled, persistent lines.
    - ``NOTALLOC_KEEP``: bypass L2, keep existing cache lines.
    - ``NOTALLOC_CLEAN``: bypass L2, keep existing lines marked clean.
    - ``NOTALLOC_DROP``: bypass L2, drop existing lines for the address.

    The policy does not change correctness; the backend decides whether a
    target honors it. Values follow the AscendC load cache-mode field; 3 is
    not a valid policy.
    """

    NORMAL_FV = 0
    NORMAL_LV = 1
    NORMAL_PERSISTENT = 2
    NOTALLOC_KEEP = 4
    NOTALLOC_CLEAN = 5
    NOTALLOC_DROP = 6


class StoreL2CachePolicy(Enum):
    """L2 cache control for UB-to-GM DMA (MTE3 descriptor cache field).

    Store encodings are independent of :class:`LoadL2CachePolicy`:
    ``NOTALLOC_CLEAN`` is 4 on stores and 5 on loads.
    """

    NORMAL_FV = 0
    NORMAL_LV = 1
    NORMAL_PERSISTENT = 2
    NOTALLOC_CLEAN = 4
    WT_SHARE_FIRST_VICTIM = 12


class PadMode(Enum):
    """Padding mode for GM-to-UB loads.

    - ``PadNull``: no padding.
    - ``PadFirstElem``: pad using the first element.
    - ``PadValue``: pad using the configured pad value.

    Whether a mode is valid with the supplied pad value or padding counts is
    checked by the backend.
    """

    PadNull = "PadNull"
    PadFirstElem = "PadFirstElem"
    PadValue = "PadValue"


class AtomicKind(Enum):
    """Atomic update for :class:`StoreUB2GMParams` or :func:`set_atomic`.

    ``ADD``, ``MAX`` and ``MIN`` select the update operation. ``NONE`` omits
    the per-store attribute or resets the mode when passed to :func:`set_atomic`.
    """

    NONE = "none"
    ADD = "add"
    MAX = "max"
    MIN = "min"


class UnitFlagMode(IntEnum):
    """UnitFlag synchronization mode for Cube transfers.

    - ``DISABLED`` (0): UnitFlag disabled.
    - ``RESERVED`` (1): reserved value.
    - ``ENABLED_WITHOUT_UPDATE`` (2): enabled without updating the flag.
    - ``ENABLED_WITH_UPDATE`` (3): enabled and updating the flag.

    An unset ``unit_flag_ctrl`` differs from explicitly disabling UnitFlag;
    see :class:`FixpipeL0C2GMParams` for the manual-mode launch option.
    """

    DISABLED = 0
    RESERVED = 1
    ENABLED_WITHOUT_UPDATE = 2
    ENABLED_WITH_UPDATE = 3


class FixpipeDMAMode(Enum):
    """Layout conversion performed by an L0C Fixpipe transfer.

    - ``NZ2ND``: convert the fractal NZ layout to row-major ND.
    - ``NZ2DN``: convert to transposed ND.
    - ``NZ2NZ``: keep the fractal layout.

    Which modes a destination supports is checked by the backend.
    """

    NZ2ND = "nz2nd"
    NZ2DN = "nz2dn"
    NZ2NZ = "normal"


class FixpipeDualDstMode(Enum):
    """UB destination split for an L0C->UB Fixpipe transfer.

    For an ``M x N`` matrix in L0C:

    - ``NO_DUAL``: write the whole matrix to the UB indicated by the selected
      AIV sub-block.
    - ``ROW_SPLIT``: write ``M/2 x N`` to each UB; ``M`` must be a multiple of
      2.
    - ``COLUMN_SPLIT``: write ``M x N/2`` to each UB; ``N`` must be a multiple
      of 32.
    """

    NO_DUAL = "NO_DUAL"
    ROW_SPLIT = "ROW_SPLIT"
    COLUMN_SPLIT = "COLUMN_SPLIT"


class FixpipeSubBlock(Enum):
    """Target AIV sub-block for a single-destination Fixpipe transfer.

    ``SUB_BLOCK_0`` and ``SUB_BLOCK_1`` select the first or second sub-block.
    In a dual split, omit this attribute so the split mode determines both
    destinations.
    """

    SUB_BLOCK_0 = "sub_block_0"
    SUB_BLOCK_1 = "sub_block_1"


class FixpipePreQuantMode(Enum):
    """Pre-quantization conversion applied by an L0C Fixpipe transfer.

    - ``NO_QUANT``: default mode. For compatibility, the TA frontend emits
      explicit ``DEQF16`` for ``int32`` to ``float16`` with a scalar ``quant_scale``.
    - ``F322F16``: ``float32`` to ``float16``.
    - ``S322I8``: ``int32`` to ``int8``.
    - ``DEQF16``: scale ``int32`` by ``quant_scale`` and write ``float16``
      to GM on Ascend950. Prefer this explicit mode for scaled writes.
    - ``QF322F32_PRE``: quantized ``float32`` to ``float32``.
    - ``F322BF16``: ``float32`` to ``bfloat16``.
    - ``QF322BF16_PRE``: scale ``float32`` by ``quant_scale`` before rounding
      to ``bfloat16`` on Ascend 950.

    The source and destination dtypes must match the selected conversion; the
    backend validates the combination.
    """

    NO_QUANT = "NO_QUANT"
    F322F16 = "F322F16"
    S322I8 = "S322I8"
    DEQF16 = "DEQF16"
    QF322F32_PRE = "QF322F32_PRE"
    F322BF16 = "F322BF16"
    QF322BF16_PRE = "QF322BF16_PRE"


class FixpipePreReluMode(Enum):
    """Pre-activation applied by an L0C Fixpipe transfer.

    - ``NO_RELU``: no activation.
    - ``NORMAL_RELU``: standard ReLU.
    - ``LEAKY_RELU``: leaky ReLU.
    - ``P_RELU``: PReLU.

    Activation support depends on the backend and target.
    """

    NO_RELU = "NO_RELU"
    NORMAL_RELU = "NORMAL_RELU"
    LEAKY_RELU = "LEAKY_RELU"
    P_RELU = "P_RELU"


def _buffers(src, dst):
    if not isinstance(src, buffer) or not isinstance(dst, buffer):
        raise TypeError("TLA DMA expects two tla.buffer operands")


def _enum_attr(value, enum, mnemonic, semantic):
    value = _unwrap_if_constexpr(value)
    if value is None:
        return None
    if not isinstance(value, enum):
        raise TypeError(f"expected {enum.__name__}, got {value!r}")
    return semantic.builder.parse_attr(f"#hivm.{mnemonic}<{value.value}>")


def _integer(value, name, bits=64):
    value = _unwrap_if_constexpr(value)
    if type(value) is not int or not -(2**(bits - 1)) <= value < 2**(bits - 1):
        raise ValueError(f"{name} must be a compile-time i{bits} integer")
    return value


def _boolean(value, name):
    value = _unwrap_if_constexpr(value)
    if type(value) is not bool:
        raise TypeError(f"{name} must be a compile-time bool")
    return value


def _scalar(value, semantic, dtype=None):
    value = _unwrap_if_constexpr(value)
    if value is None:
        return None
    result = semantic.to_tensor(value)
    if result.shape:
        raise TypeError("DMA scalar operands must be scalar values")
    if dtype is not None:
        result = semantic.cast(result, dtype)
    elif not result.dtype.is_int() or result.dtype.is_bool():
        raise TypeError("DMA index operands must be integers")
    return result.handle


def _unit_flag_args(control, group_id):
    """Unwrap static inputs; native op builders encode the HIVM attributes."""
    control = _unwrap_if_constexpr(control)
    if control is not None:
        if isinstance(control, UnitFlagMode):
            control = control.value
        control = _integer(control, "unit_flag_ctrl", bits=32)
    group_id = _unwrap_if_constexpr(group_id)
    if group_id is not None:
        group_id = _integer(group_id, "unit_flag_group_id")
    return control, group_id


@dataclass(frozen=True)
class LoadGM2UBParams:
    """GM-to-UB settings for named policy, raw cache mode and partial copies.

    ``l2_cache_ctrl`` takes a ``LoadL2CachePolicy`` and defaults to ``NORMAL_FV``.
    ``l2_cache_mode`` alternatively takes the raw Ascend950 MTE2 encoding.
    ``valid_extent=(axis, length)`` copies an unpadded prefix with the original
    strides. Runtime lengths must fit both views. Padding counts must be
    nonnegative. Explicit right padding requires Ascend960.
    """
    l2_cache_ctrl: LoadL2CachePolicy = None
    pad_mode: PadMode = None
    pad_value: object = None
    left_padding_num: object = None
    right_padding_num: object = None
    valid_extent: tuple = None
    l2_cache_mode: int = None


@dataclass(frozen=True)
class StoreUB2GMParams:
    """Configuration for :func:`store_ub_to_gm`.

    ``l2_cache_ctrl`` takes a ``StoreL2CachePolicy``. ``l2_cache_mode``
    alternatively takes the raw Ascend950 MTE3 encoding. When both are
    omitted the backend uses its default store policy.
    ``atomic_kind`` selects ADD, MAX or MIN for this store. ``valid_extent``
    selects an unpadded prefix and requires a non-atomic store.
    """
    l2_cache_ctrl: StoreL2CachePolicy = None
    atomic_kind: AtomicKind = None
    valid_extent: tuple = None
    l2_cache_mode: int = None


class LoadGM2L1Mode(Enum):
    """Supported GM-to-L1 transfer modes."""

    ENABLE_ND2NZ = "enable_nd2nz"


@dataclass(frozen=True)
class LoadGM2L1Params:
    """Configuration for :func:`load_gm_to_l1`.

    :param l2_cache_ctrl: Compile-time MTE2 cache mode from 0 to 4. ``None`` omits the attribute, selecting mode 0.
    :type l2_cache_ctrl: int or None
    :param mode: Compile-time GM-to-L1 transfer mode. Only ND-to-NZ is supported.
    :type mode: LoadGM2L1Mode
    """
    l2_cache_ctrl: int = None
    mode: LoadGM2L1Mode = LoadGM2L1Mode.ENABLE_ND2NZ


@dataclass(frozen=True)
class CopyL12BTParams:
    """Configuration for :func:`copy_l1_to_bt`.

    :param n: Native L12BT ``n`` index operand. ``None`` (default) uses
        ``src.shape[-1]``. A runtime tensor must be a scalar integer;
        backend layout and extent restrictions still apply.
    :type n: int, scalar integer tl.tensor or None
    """
    n: object = None


@dataclass(frozen=True)
class CopyL12FBParams:
    """Reserved configuration for :func:`copy_l1_to_fb`.

    This immutable configuration has no fields. Constructing it is supported,
    but the copy operation itself always raises ``NotImplementedError``.
    """


@dataclass(frozen=True)
class CopyL1ToL0Params:
    """Configuration for :func:`copy_l1_to_l0`.

    :param is_transpose: Compile-time bool selecting the native source layout
        and transpose form. Defaults to ``False``; existing layout hints apply.
    :type is_transpose: bool

    Views specify the complete matrix region. Select K partitions
    with ``tla.subview``; there are no public K-partition attributes.
    """
    is_transpose: bool = False


@dataclass(frozen=True)
class FixpipeL0C2GMParams:
    """Configuration for :func:`store_l0c_to_gm`.

    :param dma_mode: Compile-time layout conversion. ``NZ2NZ`` (default)
        preserves NZ, ``NZ2ND`` produces ND, and ``NZ2DN`` produces transposed ND.
    :type dma_mode: tla.FixpipeDMAMode
    :param pre_quant: Compile-time conversion mode. Defaults to ``NO_QUANT``.
        See :class:`FixpipePreQuantMode` for the supported conversions.
    :type pre_quant: tla.FixpipePreQuantMode
    :param pre_relu: Compile-time activation mode. Defaults to ``NO_RELU``.
        Other enum members are ``NORMAL_RELU``, ``LEAKY_RELU`` and ``P_RELU``;
        support depends on the backend and target.
    :type pre_relu: tla.FixpipePreReluMode
    :param quant_scale: Optional scalar scale, converted to ``tl.float32``.
        Required combinations with ``pre_quant`` are backend-dependent.
        ``None`` (default) omits the operand.
        For scaled INT32 to FP16 on Ascend950, prefer
        ``pre_quant=tla.FixpipePreQuantMode.DEQF16`` with a scalar
        ``quant_scale``. This requires 4D L0C to 2D GM, ``NZ2ND`` and
        ``NO_RELU`` without splitting. For the same types and a supplied scale
        (including zero), the TA frontend converts ``NO_QUANT`` or ``None`` to
        explicit ``DEQF16`` in HIVM IR. Without a scale, the default is unchanged.
    :type quant_scale: int, float, scalar tl.tensor or None
    :param unit_flag_ctrl: Compile-time UnitFlag mode. ``None`` (default)
        leaves it unset. ``DISABLED`` (0), ``ENABLED_WITHOUT_UPDATE`` (2) and
        ``ENABLED_WITH_UPDATE`` (3) encode explicit modes. Value 1 is reserved.
    :type unit_flag_ctrl: tla.UnitFlagMode, int or None
    :param unit_flag_group_id: Compile-time signed 64-bit group ID, or ``None``
        (default) to omit it. Match the corresponding MMAD protocol;
        valid hardware IDs are backend-dependent.
    :type unit_flag_group_id: int or None

    .. note::
        ``None`` is different from explicitly disabling UnitFlag. To preserve
        manual modes, launch with ``unit_flag=False`` to disable automatic
        UnitFlag inference. Enum membership alone does not guarantee support
        for every dtype or target.
    """
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    quant_scale: object = None
    unit_flag_ctrl: UnitFlagMode = None
    unit_flag_group_id: int = None


@dataclass(frozen=True)
class FixpipeL0C2L1Params:
    """Configuration for :func:`copy_l0c_to_l1`.

    :param dma_mode: Compile-time layout mode. Defaults to ``NZ2NZ``.
        The backend checks which modes are supported for an L1 destination.
    :type dma_mode: tla.FixpipeDMAMode
    :param pre_quant: Compile-time conversion mode. Defaults to ``NO_QUANT``.
        The destination dtype must match the selected conversion.
    :type pre_quant: tla.FixpipePreQuantMode
    :param pre_relu: Compile-time activation mode. Defaults to ``NO_RELU``.
    :type pre_relu: tla.FixpipePreReluMode
    :param channel_split: Compile-time native channel-split flag for the L1
        destination. Defaults to ``False``.
    :type channel_split: bool
    :param c0_pad_en: Compile-time native C0-padding flag. Defaults to ``True``.
    :type c0_pad_en: bool
    :param unit_flag_ctrl: Compile-time UnitFlag mode. ``None`` (default)
        omits it. Modes 0, 2 and 3 mean disabled, enabled without update and
        enabled with update, respectively. Value 1 is reserved.
    :type unit_flag_ctrl: tla.UnitFlagMode, int or None
    :param unit_flag_group_id: Compile-time signed 64-bit group ID, or ``None``
        (default) to omit it. Match the corresponding MMAD protocol.
    :type unit_flag_group_id: int or None
    :param quant_scale: Optional scalar scale, converted to ``tl.float32``.
        ``None`` (default) omits the operand.
    :type quant_scale: int, float, scalar tl.tensor or None

    See :class:`FixpipeL0C2GMParams` for enum meanings and the manual UnitFlag
    launch option. Supported mode/dtype combinations and group IDs depend
    on the backend's L1-destination implementation.
    """
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    channel_split: bool = False
    c0_pad_en: bool = True
    unit_flag_ctrl: UnitFlagMode = None
    unit_flag_group_id: int = None
    quant_scale: object = None


@dataclass(frozen=True)
class FixpipeL0C2UBParams:
    """Configuration for :func:`copy_l0c_to_ub`.

    :param dma_mode: Compile-time layout mode. Defaults to ``NZ2NZ``.
        ``NZ2ND`` produces ND; ``NZ2DN`` produces transposed ND.
    :type dma_mode: tla.FixpipeDMAMode
    :param dual_dst_mode: Compile-time UB destination selection: ``NO_DUAL``
        (default), ``ROW_SPLIT`` or ``COLUMN_SPLIT`` across two AIV sub-blocks.
    :type dual_dst_mode: tla.FixpipeDualDstMode
    :param sub_block_idx: AIV sub-block selected in single-destination mode.
        Defaults to ``SUB_BLOCK_0``; ``SUB_BLOCK_1`` selects the other sub-block.
        For a dual split, pass ``None`` to omit this attribute and let the split
        mode determine the two destinations.
    :type sub_block_idx: tla.FixpipeSubBlock or None
    :param pre_quant: Compile-time conversion mode. Defaults to ``NO_QUANT``.
        The destination dtype must match the selected conversion.
    :type pre_quant: tla.FixpipePreQuantMode
    :param pre_relu: Compile-time activation mode. Defaults to ``NO_RELU``.
    :type pre_relu: tla.FixpipePreReluMode
    :param quant_scale: Optional scalar scale, converted to ``tl.float32``.
        ``None`` (default) omits the operand.
    :type quant_scale: int, float, scalar tl.tensor or None
    :param unit_flag_ctrl: Compile-time UnitFlag mode. ``None`` (default)
        omits it. Modes 0, 2 and 3 mean disabled, enabled without update and
        enabled with update, respectively. Value 1 is reserved.
    :type unit_flag_ctrl: tla.UnitFlagMode, int or None
    :param unit_flag_group_id: Compile-time signed 64-bit group ID, or ``None``
        (default) to omit it. Match the corresponding MMAD protocol.
    :type unit_flag_group_id: int or None

    See :class:`FixpipeL0C2GMParams` for enum meanings and the manual UnitFlag
    launch option. Supported mode/dtype combinations and group IDs depend
    on the backend's UB-destination implementation.
    """
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    dual_dst_mode: FixpipeDualDstMode = FixpipeDualDstMode.NO_DUAL
    sub_block_idx: FixpipeSubBlock = FixpipeSubBlock.SUB_BLOCK_0
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    quant_scale: object = None
    unit_flag_ctrl: UnitFlagMode = None
    unit_flag_group_id: int = None


def _params(value, cls):
    value = _unwrap_if_constexpr(value)
    if value is None:
        return cls()
    if type(value) is not cls:
        raise TypeError(f"expected {cls.__name__}, got {type(value).__name__}")
    return value


def _route(src, dst, spaces):
    _buffers(src, dst)
    if (src.space, dst.space) not in spaces:
        raise ValueError(f"DMA interface expects {spaces}, got {(src.space, dst.space)}")


def _dma_cache_mode(params, policy_type, default=None):
    policy = _unwrap_if_constexpr(params.l2_cache_ctrl)
    mode = _unwrap_if_constexpr(params.l2_cache_mode)
    if policy is not None:
        if not isinstance(policy, policy_type):
            raise TypeError(f"l2_cache_ctrl must be a tla.{policy_type.__name__} or None")
        if mode is not None:
            raise ValueError("l2_cache_ctrl and l2_cache_mode are mutually exclusive")
        return policy.value
    if mode is None:
        return default
    if type(mode) is not int or mode not in {member.value for member in policy_type}:
        raise ValueError(f"invalid l2_cache_mode for {policy_type.__name__}: {mode!r}")
    return mode


def _dma_prefix_handles(src, dst, extent, semantic):
    extent = _unwrap_if_constexpr(extent)
    if extent is None:
        return src.handle, dst.handle
    axis, length = extent
    axis = _integer(axis, "valid_extent axis")
    if len(src.shape) != len(dst.shape) or not 0 <= axis < len(src.shape):
        raise ValueError("valid_extent requires matching view ranks and a valid axis")
    if src.shape[:axis] != dst.shape[:axis] or src.shape[axis + 1:] != dst.shape[axis + 1:]:
        raise ValueError("DMA view shapes must match outside the valid_extent axis")
    length = _unwrap_if_constexpr(length)
    if type(length) is int and (length < 0 or any(cap is not None and length > cap
                                                  for cap in (src.shape[axis], dst.shape[axis]))):
        raise ValueError("valid_extent length is outside the view capacities")
    length = _scalar(length, semantic)
    if length is None:
        raise TypeError("valid_extent length must be an integer scalar")
    prefix = semantic.builder.create_tla_dma_prefix
    return prefix(src.handle, axis, length), prefix(dst.handle, axis, length)


def _ub_pair(src, dst, name):
    _route(src, dst, (("ub", "ub"), ))
    if src.dtype != dst.dtype:
        raise TypeError(f"{name} requires matching element types")
    if src.dtype.name not in {
            "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "fp16", "bf16", "fp32", "fp8e4nv",
            "fp8e5"
    }:
        raise TypeError(f"{name} requires a supported byte-addressable integer or floating-point type")
    if len(src.shape) != len(dst.shape):
        raise ValueError(f"{name} requires matching ranks")


def _compatible_shape(shape, expected, name):
    if any(actual is not None and wanted is not None and actual != wanted for actual, wanted in zip(shape, expected)):
        raise ValueError(f"{name} destination shape must match {expected}")


@experimental
@builtin
def copy_ub_to_ub(src, dst, *, _semantic=None):
    """Copy a UB buffer into another UB buffer without changing element order.

    Emits one ``hivm.hir.copy``; returns None and updates ``dst`` in place.
    Both operands must have matching rank, logical shape and element type.
    Strided subviews and nonzero/runtime offsets are passed through unchanged.
    Dynamic extents must agree at runtime; no runtime checks are inserted.
    Call in a Vector scope outside a SIMD VF. Accesses must remain in bounds
    and satisfy backend alignment constraints. Overlapping copies do not have
    memmove semantics; use disjoint source/destination regions.
    """
    from .scope import _check_not_in_vf

    _check_not_in_vf("tla.copy_ub_to_ub", _semantic)
    _ub_pair(src, dst, "tla.copy_ub_to_ub")
    _compatible_shape(dst.shape, src.shape, "tla.copy_ub_to_ub")
    _semantic.builder.create_tla_copy(src.handle, dst.handle, {})


@builtin
def load_gm_to_ub(src, dst, params=None, _semantic=None):
    """Loads global memory into UB using ``hivm.hir.load``.

    :param src: GM source with ``space="gm"``, typically created with ``tla.view``.
    :type src: tla.buffer
    :param dst: UB destination with ``space="ub"`` and the same element type
        as ``src`` and a backend-compatible shape.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.LoadGM2UBParams()``. See :class:`LoadGM2UBParams` for field formats.
    :type params: tla.LoadGM2UBParams or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Pass buffer views, not raw pointers or buffer element accesses.
        Normal mode fills each burst to a 32-byte boundary.

    Example inside a ``@tla.jit`` kernel::

        tile = tla.alloc((16, 32), tl.float16)
        tla.load_gm_to_ub(tla.view(X, (16, 32)), tile)
    """
    _route(src, dst, (("gm", "ub"), ))
    p = _params(params, LoadGM2UBParams)
    mode = _dma_cache_mode(p, LoadL2CachePolicy, LoadL2CachePolicy.NORMAL_FV.value)
    if _unwrap_if_constexpr(p.valid_extent) is not None and any(
            _unwrap_if_constexpr(value) is not None
            for value in (p.pad_mode, p.pad_value, p.left_padding_num, p.right_padding_num)):
        raise ValueError("valid_extent requires an unpadded GM-to-UB copy")
    left = _unwrap_if_constexpr(p.left_padding_num)
    right = _unwrap_if_constexpr(p.right_padding_num)
    if any(type(count) is int and count < 0 for count in (left, right)):
        raise ValueError("DMA padding counts must be nonnegative")
    if type(right) is int and right == 0:
        right = None
    if right is not None:
        from triton.language.extra.cann.libdevice import _is_a6_target

        if not _is_a6_target(_semantic):
            raise ValueError("explicit right_padding_num requires Ascend960")
    src_handle, dst_handle = _dma_prefix_handles(src, dst, p.valid_extent, _semantic)
    _semantic.builder.create_tla_load(src_handle, dst_handle, mode, _enum_attr(p.pad_mode, PadMode, "padmode",
                                                                               _semantic),
                                      _scalar(p.pad_value, _semantic, src.dtype), _scalar(left, _semantic),
                                      _scalar(right, _semantic))


@builtin
def store_ub_to_gm(src, dst, params=None, _semantic=None):
    """Stores UB data to global memory using ``hivm.hir.store``.

    :param src: UB source with ``space="ub"``.
    :type src: tla.buffer
    :param dst: GM destination with ``space="gm"``, typically created with
        ``tla.view``. Its element type must match ``src``.
    :type dst: tla.buffer
    :param params: Optional StoreUB2GMParams for atomic, prefix or cache controls.
    :type params: tla.StoreUB2GMParams or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Source and destination views must describe a backend-compatible tile.
        Use :func:`set_atomic` to control the mode for following GM stores,
        synchronize their completion, then explicitly reset the mode with
        ``AtomicKind.NONE``.
    """
    _route(src, dst, (("ub", "gm"), ))
    p = _params(params, StoreUB2GMParams)
    mode = _dma_cache_mode(p, StoreL2CachePolicy)
    atomic = _unwrap_if_constexpr(p.atomic_kind)
    if atomic is AtomicKind.NONE:
        atomic = None
    if _unwrap_if_constexpr(p.valid_extent) is not None and atomic is not None:
        raise ValueError("valid_extent requires a non-atomic UB-to-GM copy")
    src_handle, dst_handle = _dma_prefix_handles(src, dst, p.valid_extent, _semantic)
    _semantic.builder.create_tla_store(src_handle, dst_handle, mode,
                                       _enum_attr(atomic, AtomicKind, "atomic_kind", _semantic))


@experimental(when=lambda src, dst, *args, **kwargs: _is_fp8_buffer(src) or _is_fp8_buffer(dst), feature="FP8")
@builtin
def load_gm_to_l1(src, dst, params=None, _semantic=None):
    """Loads GM data into L1 with ND-to-NZ conversion using ``hivm.hir.nd2nz``.

    :param src: GM source in ND layout with a contiguous last dimension.
        On Ascend950, source and destination use matching float16,
        bfloat16, float32, or experimental FP8 (E4M3FN or E5M2). For float32,
        effective addresses, source row stride and transfer width must be
        32-byte aligned.
    :type src: tla.buffer
    :param dst: L1 destination with ``space="l1"`` in NZ layout. For
        a logical source shape ``(M, N)``, the physical shape is
        ``(N // C, M // 16, 16, C)`` with C=8 for float32 and C=16 for
        float16 and bfloat16, or C=32 for FP8.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.LoadGM2L1Params()``.
    :type params: tla.LoadGM2L1Params or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit this Cube transfer in ``tla.scope.cube()``. The two views must
        describe the same logical tile in their respective layouts. The
        backend checks dtype and layout alignment.
    """
    _route(src, dst, (("gm", "l1"), ))
    if (_is_fp8_buffer(src) or _is_fp8_buffer(dst)) and (len(dst.shape) != 4 or dst.shape[-1] != 32):
        raise ValueError("tla.load_gm_to_l1 FP8 requires a 4-D NZ destination with last dimension 32")
    p = _params(params, LoadGM2L1Params)
    mode = _unwrap_if_constexpr(p.mode)
    if not isinstance(mode, LoadGM2L1Mode):
        raise TypeError("mode must be a compile-time LoadGM2L1Mode")
    if mode is not LoadGM2L1Mode.ENABLE_ND2NZ:
        raise ValueError("unsupported GM-to-L1 transfer mode")
    cache = _unwrap_if_constexpr(p.l2_cache_ctrl)
    attrs = {}
    if cache is not None:
        if type(cache) is not int:
            raise TypeError("l2_cache_ctrl must be a compile-time integer or None")
        if not 0 <= cache <= 4:
            raise ValueError("l2_cache_ctrl must be between 0 and 4")
        attrs["l2_cache_mode"] = _semantic.builder.get_int32_attr(cache)
    _semantic.builder.create_tla_nd2nz(src.handle, dst.handle, attrs)


@builtin
def load_gm_to_l1_mx_scale(src, dst, params=None, _semantic=None):
    """Loads an MX E8M0 scale tensor into L1 using ``hivm.hir.load_scale``.

    The native MX scale DMA converts the GM row-major scale layout into the
    zZ (A) / nN (B) fractal layout consumed by :func:`tla.cube.mmad_mx`.
    Unlike :func:`load_gm_to_l1`, this route does not emit an ND-to-NZ
    conversion, which cannot express the scale fractal.

    :param src: GM scale source with ``space="gm"`` and logical shape
        ``(rows, K // 32)``, typically created with ``tla.view``.
    :type src: tla.buffer
    :param dst: L1 destination with ``space="l1"`` and element type
        ``int8``/``uint8``. Its 4-D fractal shape is
        ``(rows // 16, (K // 32 + 1) // 2, 16, 2)``.
    :type dst: tla.buffer
    :param params: Reserved configuration object; must be ``None``.
    :type params: None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit this Cube transfer in ``tla.scope.cube()``. The scale tile must
        be contiguous along the ``K // 32`` axis. The backend checks the
        dtype, rank and alignment of both operands.
    """
    _route(src, dst, (("gm", "l1"), ))
    if _unwrap_if_constexpr(params) is not None:
        raise TypeError("tla.load_gm_to_l1_mx_scale takes no configuration")
    _semantic.builder.create_hivm_load_mx_scale(src.handle, dst.handle, is_transposed=False)


@builtin
def copy_ub_to_l1(src, dst, *, _semantic=None):
    """Copies UB data into L1 using ``hivm.hir.copy``.

    :param src: UB source with ``space="ub"``.
    :type src: tla.buffer
    :param dst: L1 destination with ``space="l1"`` and a backend-compatible
        shape and element type.
    :type dst: tla.buffer
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        This route does not implicitly perform the GM-to-L1 ND2NZ conversion.
        On Ascend950, use matching float16, bfloat16 or float32 buffers
        with compatible physical layouts and a contiguous last dimension.
        Effective addresses, row widths and row strides must be 32-byte
        aligned, and the transfer must stay within each allocation.
        Synchronize the handoff from the Vector scope to the Cube scope.
    """
    _route(src, dst, (("ub", "l1"), ))
    _semantic.builder.create_tla_copy(src.handle, dst.handle, {})


@builtin
def copy_l1_to_ub(src, dst, *, _semantic=None):
    """Copies L1 NZ data into UB ND layout using ``hivm.hir.l12ub``.

    :param src: L1 source with ``space="l1"`` in NZ layout.
    :type src: tla.buffer
    :param dst: UB destination with ``space="ub"`` in the corresponding ND layout.
    :type dst: tla.buffer
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit this Cube transfer in ``tla.scope.cube()``. Before a Vector scope
        consumes the destination, synchronize the handoff and select the AIV
        sub-block that owns the written UB.
        On Ascend950, use matching float16, bfloat16 or float32.
        The NZ source uses contiguous (16, C) blocks, where
        C = 32 / sizeof(dtype). Outer strides must be 32-byte aligned
        and the source blocks must not overlap. The ND destination has
        a contiguous last dimension. Effective addresses and the
        destination row stride must be 32-byte aligned. Accesses must
        stay within each allocation.
    """
    _route(src, dst, (("l1", "ub"), ))
    _semantic.builder.create_tla_l12ub(src.handle, dst.handle)


@builtin
def copy_l1_to_bt(src, dst, params=None, _semantic=None):
    """Copies L1 data into the bias buffer using ``hivm.hir.l12bt``.

    :param src: L1 source with ``space="l1"``.
    :type src: tla.buffer
    :param dst: Bias-buffer destination with ``space="bt"``.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.CopyL12BTParams()``. Its ``n`` operand defaults to ``src.shape[-1]``.
        See :class:`CopyL12BTParams` for the scalar format.
    :type params: tla.CopyL12BTParams or None
    :return: None. The emitted operation writes to ``dst``.
    :rtype: None

    .. note::
        This frontend emits the native operation; standalone compilation
        requires L12BT lowering support in the selected backend. A recognized
        ``"bt"`` address space does not imply support for allocating it with
        ``tla.alloc``. Backend layout and dtype restrictions still apply.
    """
    _route(src, dst, (("l1", "bt"), ))
    p = _params(params, CopyL12BTParams)
    n = src.shape[-1] if _unwrap_if_constexpr(p.n) is None else p.n
    _semantic.builder.create_tla_l12bt(src.handle, dst.handle, _scalar(n, _semantic))


@builtin
def copy_l1_to_fb(src, dst, params=None, _semantic=None):
    """Describes the reserved L1-to-FixBUF transfer interface.

    :param src: L1 source with ``space="l1"``.
    :type src: tla.buffer
    :param dst: FixBUF destination with ``space="fb"``.
    :type dst: tla.buffer
    :param params: Empty configuration object. ``None`` (default) is equivalent
        to ``tla.CopyL12FBParams()``.
    :type params: tla.CopyL12FBParams or None
    :raises NotImplementedError: After validating the inputs, because no
        backend operation has been mapped to this route.

    .. note::
        This interface does not currently emit a copy or return a result.
        Constructing ``CopyL12FBParams`` does not make the route available.
    """
    _route(src, dst, (("l1", "fb"), ))
    _params(params, CopyL12FBParams)
    raise NotImplementedError("PR #4403 has no L1->FixBUF DMA op; mapping requires backend review")


@builtin
def copy_l1_to_l0(src, dst, params=None, _semantic=None):
    """Copies L1 data into L0A/L0B using ``hivm.hir.l12l0``.

    :param src: L1 source view of the complete matrix region.
    :type src: tla.buffer
    :param dst: Matching L0A or L0B matrix view.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.CopyL1ToL0Params()`` (no transpose).
    :type params: tla.CopyL1ToL0Params or None
    :return: None. The destination buffer is updated in place.
    :rtype: None
    Static logical rank-2 and physical rank-4 views are passed through to NPUIR.
    Logical L0A is ``[M,K]`` and L0B is ``[K,N]``. Physical L0A/L0B is
    ``[K/C0,MN/16,16,C0]``. Both physical endpoints must have inner dimensions
    ``(16, C0)``, where ``C0=32/sizeof(dtype)``: 16 for float16/bfloat16 and
    8 for float32 and 32 for int8. Partial or oversized inner fractals are rejected,
    including when ``is_transpose=True``.
    Both endpoints must have the same float16, bfloat16, float32 or int8 dtype.
    On Ascend950, int8 uses one complete 32-aligned K tile. Transposed copies
    to L0A require M aligned to 32. Non-transposed copies to L0B require N
    aligned to 32. No rounding or zero fill is performed. NPUIR interprets
    source transpose and layout hints, checks matrix compatibility and performs
    any required layout conversion.

    .. note::
        Emit in ``tla.scope.cube()``. Use ``tla.subview`` for matrix origins
        and sizes. Input view/subview layouts, offsets and strides are retained
        without copy-specific descriptor rewriting or stride restrictions.
        NPUIR checks target layout support, alignment, physical address ranges
        and L0 capacity. This operation does not multiply matrices, allocate
        L0 slots or synchronize their reuse.

    Examples inside a ``@tla.jit`` cube scope, with compatible views::

        tla.copy_l1_to_l0(src_matrix, dst_matrix)
        src_tile = tla.subview(src, (0, ki * L0_K), (M, L0_K))
        tla.copy_l1_to_l0(src_tile, dst_tile)
    """
    _route(src, dst, (("l1", "l0a"), ("l1", "l0b")))
    p = _params(params, CopyL1ToL0Params)
    transpose = _boolean(p.is_transpose, "is_transpose")
    if src.dtype != dst.dtype or src.dtype not in (float16, bfloat16, float32, int8):
        raise TypeError("copy_l1_to_l0 requires matching float16, bfloat16, float32 or int8 types")
    c0 = 256 // src.dtype.primitive_bitwidth
    for view in (src, dst):
        if len(view.shape) not in (2, 4):
            raise ValueError("copy_l1_to_l0 requires static logical rank-2 or physical rank-4 views")
        if len(view.shape) == 4 and view.shape[-2:] != (16, c0):
            raise ValueError(f"copy_l1_to_l0 physical views require inner dimensions (16, {c0})")
    _semantic.builder.create_tla_l12l0(src.handle, dst.handle, is_transposed=transpose)


def _fixpipe(src, dst, p, semantic):
    quant = _unwrap_if_constexpr(p.pre_quant)
    scale = _scalar(p.quant_scale, semantic, float32)
    i32_to_f16 = src.dtype == int32 and dst.dtype == float16
    if quant in (None, FixpipePreQuantMode.NO_QUANT) and i32_to_f16 and scale is not None:
        quant = FixpipePreQuantMode.DEQF16
    if quant is FixpipePreQuantMode.DEQF16:
        if not i32_to_f16:
            raise ValueError("DEQF16 requires INT32 to FP16")
        if scale is None:
            raise ValueError("DEQF16 requires a scalar quant_scale")
        # Only the UB and L1 routes expose dual-destination and channel splitting.
        if (src.space != "l0c" or dst.space != "gm" or len(src.shape) != 4 or len(dst.shape) != 2
                or _unwrap_if_constexpr(p.dma_mode) is not FixpipeDMAMode.NZ2ND
                or _unwrap_if_constexpr(p.pre_relu) not in (None, FixpipePreReluMode.NO_RELU)):
            raise ValueError("DEQF16 requires 4D L0C to 2D GM with NZ2ND and NO_RELU without splitting")
    attrs = {
        "dma_mode": _enum_attr(p.dma_mode, FixpipeDMAMode, "dma_mode", semantic),
        "pre_quant": _enum_attr(quant, FixpipePreQuantMode, "fixpipe_pre_quant_mode", semantic),
        "pre_relu": _enum_attr(p.pre_relu, FixpipePreReluMode, "fixpipe_pre_relu_mode", semantic),
    }
    if isinstance(p, FixpipeL0C2UBParams):
        dual = _unwrap_if_constexpr(p.dual_dst_mode)
        # Omit the default single-destination mode.
        if dual != FixpipeDualDstMode.NO_DUAL:
            attrs["dual_dst_mode"] = _enum_attr(dual, FixpipeDualDstMode, "fixpipe_dual_dst_mode", semantic)
        attrs["sub_block_idx"] = _enum_attr(p.sub_block_idx, FixpipeSubBlock, "fixpipe_sub_block", semantic)
    if isinstance(p, FixpipeL0C2L1Params):
        attrs["channel_split"] = semantic.builder.get_bool_attr(_boolean(p.channel_split, "channel_split"))
        attrs["c0_pad_en"] = semantic.builder.get_bool_attr(_boolean(p.c0_pad_en, "c0_pad_en"))
    unit_flag_ctrl, unit_flag_group_id = _unit_flag_args(p.unit_flag_ctrl, p.unit_flag_group_id)
    semantic.builder.create_tla_fixpipe(src.handle, dst.handle, attrs, quant_scale=scale, unit_flag_ctrl=unit_flag_ctrl,
                                        unit_flag_group_id=unit_flag_group_id)


@builtin
def store_l0c_to_gm(src, dst, params=None, _semantic=None):
    """Stores the L0C accumulator to GM using ``hivm.hir.fixpipe``.

    :param src: L0C source with ``space="l0c"``, typically the fractal
        accumulator produced by ``tla.cube.mmad``.
    :type src: tla.buffer
    :param dst: GM destination with ``space="gm"``. Its shape and element
        type must match the selected layout and quantization mode.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.FixpipeL0C2GMParams()``. See :class:`FixpipeL0C2GMParams` for
        conversion, activation, scale and UnitFlag fields.
    :type params: tla.FixpipeL0C2GMParams or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit in ``tla.scope.cube()``. Select ``NZ2ND`` for a logical row-major
        GM output, or ``NZ2DN`` for transposed ND. The default ``NZ2NZ`` keeps
        the fractal layout. Dtype conversion is controlled by ``pre_quant``;
        the backend checks the destination layout, dtype and alignment.
    """
    _route(src, dst, (("l0c", "gm"), ))
    _fixpipe(src, dst, _params(params, FixpipeL0C2GMParams), _semantic)


@builtin
def copy_l0c_to_ub(src, dst, params=None, _semantic=None):
    """Copies the L0C accumulator to UB using ``hivm.hir.fixpipe``.

    :param src: L0C source with ``space="l0c"`` in fractal layout.
    :type src: tla.buffer
    :param dst: UB destination with ``space="ub"``. Its shape and element
        type must match the selected layout and quantization mode.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.FixpipeL0C2UBParams()``. The default ``NZ2NZ`` requires a
        four-dimensional blocked destination. Select ``NZ2ND`` explicitly
        for a two-dimensional row-major destination.
    :type params: tla.FixpipeL0C2UBParams or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit in ``tla.scope.cube()`` and synchronize before a Vector consumer.
        With ``NO_DUAL``, only the selected AIV sub-block owns the output;
        with a split mode, each AIV must use its own output portion. Writing
        back unconditionally from both sub-blocks can overwrite valid data.
        Mode, dtype and alignment restrictions are checked by the backend.
        For four-dimensional NZ2NZ, a statically known destination block
        stride must fit in 16 bits (up to 4080 rows for 16-element blocks).
    """
    _route(src, dst, (("l0c", "ub"), ))
    p = _params(params, FixpipeL0C2UBParams)
    mode = _unwrap_if_constexpr(p.dma_mode)
    if not isinstance(mode, FixpipeDMAMode):
        raise TypeError("tla.copy_l0c_to_ub requires dma_mode to be a FixpipeDMAMode")
    if mode == FixpipeDMAMode.NZ2NZ:
        if len(dst.shape) != 4:
            raise ValueError("tla.copy_l0c_to_ub with NZ2NZ requires a 4D blocked destination; "
                             "select NZ2ND for a 2D row-major destination")
        _, m1, m0, _ = dst.shape
        if len(src.shape) == 4 and m1 is not None and m0 is not None:
            # RegBase encodes the destination stride as M * 16 elements.
            dst_stride = m1 * m0 * 16
            if dst_stride > 65535:
                raise ValueError(
                    f"tla.copy_l0c_to_ub NZ2NZ destination block stride {dst_stride} exceeds 65535 elements")
    _fixpipe(src, dst, p, _semantic)


@builtin
def copy_l0c_to_l1(src, dst, params=None, _semantic=None):
    """Copies the L0C accumulator to L1 using ``hivm.hir.fixpipe``.

    :param src: L0C source with ``space="l0c"`` in fractal layout.
    :type src: tla.buffer
    :param dst: L1 destination with ``space="l1"``. Its shape and element
        type must match the selected layout and quantization mode.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.FixpipeL0C2L1Params()``. See :class:`FixpipeL0C2L1Params` for
        conversion, channel-split and C0-padding fields.
    :type params: tla.FixpipeL0C2L1Params or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit in ``tla.scope.cube()``. The backend checks mode, dtype and
        alignment. If the result is subsequently copied to UB, synchronize
        with the Vector consumer and respect UB sub-block ownership.
    """
    _route(src, dst, (("l0c", "l1"), ))
    _fixpipe(src, dst, _params(params, FixpipeL0C2L1Params), _semantic)


@builtin
def dcci(buf, *, entire=False, _semantic=None):
    """Clean and invalidate the scalar DCache for a GM or UB buffer.

    By default this affects the line containing the buffer's first element;
    ``entire=True`` affects all lines of that cache. This performs no pipe or
    cross-core synchronization. Order producers and consumers explicitly.
    """
    from .scope import _check_not_in_vf
    _check_not_in_vf("tla.dcci", _semantic)
    buf = _unwrap_if_constexpr(buf)
    if not isinstance(buf, buffer) or buf.space not in ("gm", "ub"):
        raise TypeError("dcci expects a GM or UB buffer")
    _semantic.builder.create_tla_dcci(buf.handle, _boolean(entire, "entire"))


@builtin
def set_ctrl(enable, idx, _semantic=None):
    """Sets or clears a hardware CTRL bit using ``hivm.hir.set_ctrl``.

    :param enable: Compile-time ``True`` to set the bit or ``False`` to clear it.
    :type enable: bool
    :param idx: Compile-time bit index, representable as a signed 64-bit integer.
        The bit must be supported by the target hardware and backend.
    :type idx: int
    :return: None.
    :rtype: None

    .. note::
        The argument order is ``(enable, idx)``. Pass a numeric bit index,
        not a named mode enum. The previous state is not automatically restored.
        For example, ``tla.set_ctrl(False, 48)`` emits a clear of CTRL bit 48.
    """
    _semantic.builder.create_tla_set_ctrl(_boolean(enable, "enable"), _integer(idx, "idx"))


@builtin
def set_atomic(kind, dtype, _semantic=None):
    """Set the atomic mode for following GM stores; use NONE to reset it."""
    kind = _unwrap_if_constexpr(kind)
    dtype = _unwrap_if_constexpr(dtype)
    if not isinstance(kind, AtomicKind):
        raise ValueError("set_atomic kind must be AtomicKind.NONE, ADD, MAX, or MIN")
    if not isinstance(dtype, triton_dtype) or dtype not in (float32, float16, bfloat16, int8, int16, int32):
        raise ValueError("set_atomic dtype must be tl.float32, float16, bfloat16, int8, int16, or int32")
    _semantic.builder.create_tla_set_atomic(kind.value, dtype.to_ir(_semantic.builder))
