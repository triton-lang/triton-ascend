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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""
SIMD vector-register primitives for the engram_fused_weight decode chains.

SIMD primitives use AVE dialect ops (``ave.hir.*``) built through
``tla_builder.cc`` bindings. Some interfaces compose multiple AVE ops:

============================  ==========================================
API                           AVE op
============================  ==========================================
``vlds``                      ``ave.hir.vload``
``vsts``                      ``ave.hir.masked_store``
``pld`` / ``pst``              i1 load/store with explicit predicate density
``vgather`` / ``vld``          ``ave.hir.vgather`` (16/32-bit elements)
``vunpack``                   ``ave.hir.vextui`` / ``ave.hir.vextsi``
``vcvt`` (int narrowing)      ``ave.hir.vtrunci``
``vextf``                     ``ave.hir.vextf``
``vintlv``                    ``ave.hir.vintlv``
``vbitcast``                  ``vector.bitcast``
``vmul``                      ``ave.hir.vmul`` (optional mask/mode)
``vdiv``                      ``ave.hir.vdiv`` (``cast`` selects signedness)
``vmax`` / ``vmin``           ``ave.hir.vmax``/``vmin``, ``vumax``/``vumin`` if unsigned
``vmaxs``                     ``ave.hir.vmaxs`` / ``ave.hir.vumaxs``
``vexp``                      ``ave.hir.vexp``
``vabs`` / ``vneg``           ``ave.hir.vabs`` / ``ave.hir.vneg``
``vnot`` / ``vrelu``          ``ave.hir.vnot`` / ``ave.hir.vrelu``
``vsqrt``                     ``ave.hir.vsqrt``
``vabsdif`` / ``vexpdif``     ``ave.hir.vabs_diff`` / ``ave.hir.vexpdif``
``vdup`` / ``vdups``          ``ave.hir.broadcast`` (masked ``vdups``)
``vdupv``                     ``ave.hir.vector_broadcast`` (lowest/highest lane)
``vci``                       ``ave.hir.vci`` (ascending or reversed indices)
``ppack`` / ``punpack``        ``ave.hir.preg.pack`` / ``ave.hir.preg.unpack``
``pintlv`` / ``pdintlv``       ``ave.hir.preg.interleave`` / ``ave.hir.preg.deinterleave``
``vselr``                     ``ave.hir.vselr`` (bitwise register gather)
``vcgadd/max/min``            ``ave.hir.group_reduction`` (Ascend950 only)
============================  ==========================================

Element-type support is per op (``_OP_ELEM_SUPPORT``) because the AVE
lowering -- not the name -- decides: ``vexp`` is f16/f32 only, scalar
``vdup``/``vdups`` are 8/16/32-bit only (the 64-bit scalar wrapper drops the
predicate), ``vdupv`` additionally has a real 64-lane i64/u64 form, and
``vmaxs`` has no bf16/f8 scalar slot.  ``mode`` accepts both
``MODE.ZEROING`` and ``MODE.MERGING``.  For the accumulate/predicate family
(``vand``/``vmuls``/``vmula``/``vmadd``/``vaxpy``/``vln``) ``MERGING``
selects the op's own first vector operand for the inactive lanes with
``ave.hir.vsel`` -- for the accumulate ops that operand is ``acc``, which is
exactly CANN's dst-preserving predicate (CANN itself lowers merging to a vsel
against the destination on its V920 software-merge path).  ``vcvt`` has no
same-typed operand and rejects ``MODE.MERGING``.  ``vgather``/``vld`` and
``vunpack`` produce zero inactive results with either mode; their docstrings
describe memory-access and output-mask semantics. The other register ops
forward ``MERGING`` to the TLA C++ builder (``tla_builder.cc``
``applySimdMode``), whose legacy merge source is a same-typed ``+0`` SSA
vector: both modes read inactive lanes as zero there; use an explicit
``vsel(mask, op(...), old_value)`` when inactive lanes must keep their
previous value.  The 16/32-bit unsigned integer division software sequence
does not itself guarantee zero inactive lanes, so ``ZEROING`` appends a
masked select when a caller mask is supplied; ``MERGING``'s builder-side
select covers the same case, so the two select paths never stack.
``precision`` accepts the hardware-SFU tier (``None`` / ``PRECISION.FTZ_TRUE``)
and, for **f32 vdiv only**, the precise tiers (``PRECISION.EXACT`` /
``PRECISION.VDIV_0ULP_FTZ_TRUE``), which map onto ``ave.hir.vdivfhp``.  Plain
strings are not accepted.  ``vexp``'s FTZ-false software tier has no AVE
lowering, so it is not exposed as a ``PRECISION`` member.

The two supported decode chains (see ``TileKernels``
``quant/cast_back_asc.py`` / ``engram/engram_fused_weight_asc.py``):

- BF16: ``vlds(dist='UNPK_B16')`` -> ``vextf(f32, part='part_even')`` -> ``vmul``
- FP8 E4M3FN: ``vlds(dist='UNPK4_B8', elem=fp8e4nv)`` -> ``vextf(f32)`` -> ``vmul``
- store: ``vsts(..., dist='NORM_B32')``

Most full registers span 2048 bits; i64/u64 use 4096 bits. Conversion
result shapes follow their AVE operation contracts.  Dist/part/
pp/pge strings are validated by :mod:`simd_semantic`.
"""

from __future__ import annotations

import enum

import triton.language as tl
from .core import buffer, buffer_access, vector, vector_type, _row_major_strides
from triton.language.core import builtin, int32, tensor, _unwrap_if_constexpr

from . import simd_semantic as ss

__all__ = [
    "MODE",
    "LOAD_DIST",
    "PRECISION",
    "PRED_DIST",
    "SQUEEZE_STORE",
    "CMP",
    "POS",
    "vlds",
    "pld",
    "pst",
    "vgather",
    "vgatherb",
    "vld",
    "vld2",
    "vunpack",
    "vsts",
    "vscatter",
    "vsstb",
    "vsub",
    "vor",
    "vmins",
    "vextf",
    "vintlv",
    "vdintlv",
    "vbitcast",
    "vmul",
    "vadd",
    "vadds",
    "vaddc",
    "vsubc",
    "vaddcs",
    "vsubcs",
    "vcpadd",
    "vsqz",
    "vusqz",
    "vshl",
    "vshls",
    "vshr",
    "vshrs",
    "vdiv",
    "vmax",
    "vmin",
    "vmaxs",
    "vexp",
    "vdup",
    "vdups",
    "vdupv",
    "vcvt",
    "vmula",
    "vxor",
    "vmod",
    "vsel",
    "vabs",
    "vneg",
    "vnot",
    "vrelu",
    "vsqrt",
    "vrsqrt",
    "vlrelu",
    "vprelu",
    "vexp",
    "vabsdif",
    "vexpdif",
    "vreduce",
    "vcadd",
    "vcmax",
    "vcmin",
    "vcmp",
    "vpack",
    "vreduce_min",
    "vci",
    "membar",
    "ppack",
    "punpack",
    "pintlv",
    "pdintlv",
    "vselr",
    "vcgadd",
    "vcgmax",
    "vcgmin",
]


def _lanes_for(tag):
    """Full-register lane count; i64/u64 span 4096 bits (2x VL_BITS)."""
    bits = _ELEM_SPECS[tag]
    if bits == 64:
        return 2 * ss.VL_BITS // 64
    return ss.lanes_for(bits)


# Precise element tags accepted by the AVE builder (ascend_ir.cc
# resolveSimdElementType).  Each tag maps to exactly one MLIR element type, so
# the frontend's declared dtype and the handle's IR type stay identical.
# ``fp8e4nv`` is the Triton spelling of the E4M3FN format (1-4-3, bias 7); the
# builder resolves it to Float8E4M3FNType.
_ELEM_SPECS = {
    "i8": 8,
    "i16": 16,
    "i32": 32,
    "i64": 64,
    "bf16": 16,
    "f16": 16,
    "f32": 32,
    "fp8e4nv": 8,
    "fp8e5": 8,
}

# String spellings accepted by vbitcast()/vdup(), resolved to the canonical
# dtype names of the bundled Triton (``fp16``/``fp32``/``bf16``/``fp8e4nv``,
# ``int8``..``int64``, ``uint8``..``uint64``).  Kept as strings (not dtype
# objects) so this module does not evaluate tl.<dtype> at import time
# (extension/__init__ imports simd while triton.language is still initializing).
_DTYPE_ALIASES = {
    "fp8e5": "fp8e5",
    # TLA / C-like short spellings
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
    "u64": "uint64",
    "f16": "fp16",
    "f32": "fp32",
    "bf16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "bfloat16": "bf16",
    "float8e4nv": "fp8e4nv",
    "fp8e4m3fn": "fp8e4nv",
    "float8e4m3fn": "fp8e4nv",
    # canonical spellings (identity entries keep the accepted set explicit)
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "uint16": "uint16",
    "uint32": "uint32",
    "uint64": "uint64",
    "fp16": "fp16",
    "fp32": "fp32",
    "fp8e4nv": "fp8e4nv",
}


class MODE(str, enum.Enum):
    """Predicate mode for the SIMD register ops.

    * ``ZEROING`` (default) -> the bare masked AVE op, inactive lanes read
      as zero;
    * ``MERGING`` -> ``vsel(mask, result, merge_source)`` for the ops that
      define one::

          vand(a, b, mask, MODE.MERGING)       == vsel(mask, a & b, a)
          vmula(acc, x, y, mask, MODE.MERGING) == vsel(mask, acc + x*y, acc)

    AVE regbase value ops are pure SSA with no mutable destination, so
    ``MERGING`` cannot be CANN's native dst-preserving predicate
    ``OP_m(dst, src0, src1, mask)``.  The accumulate/predicate family
    (``vand``/``vmaxs``/``vmuls``/``vmula``/``vmadd``/``vaxpy``/``vln``) instead merges
    with the op's own first vector operand: for the accumulate ops that
    operand is ``acc``, which matches CANN's dst-preserving semantics exactly
    (CANN itself lowers merging to a vsel against the destination on its V920
    software-merge path).  ``vcvt`` changes dtype and has no same-typed
    operand, so it rejects ``MODE.MERGING``; compose
    ``vsel(mask, vcvt(...), keep)`` explicitly there. ``vgather``/``vld``
    and ``vunpack`` return zero in inactive output lanes under both modes.
    The other register ops forward ``MERGING`` to the C++ builder's legacy
    ``+0`` merge (``tla_builder.cc`` ``applySimdMode``): both modes read
    inactive lanes as zero there.
    """

    ZEROING = "MODE_ZEROING"
    MERGING = "MODE_MERGING"

    def __str__(self):
        return self.value


_MODE_ZEROING_ALIASES = ("MODE_ZEROING", "ZEROING")
_MODE_MERGING_ALIASES = ("MODE_MERGING", "MERGING")
# Builder-side spelling for wrappers using tla_builder.cc::applySimdMode.
# Each API defines its merge source and whether the two modes need distinct IR.
_MODE_BUILDER_NAMES = {MODE.ZEROING: "zeroing", MODE.MERGING: "merging"}


class LOAD_DIST(str, enum.Enum):
    """Load distribution of :func:`vlds` (``ave.hir.vload`` ``dist``).

    Mirrors ``simd_semantic.LOAD_DISTS`` one-to-one, so a member and the plain
    string of the same name are interchangeable; strings stay accepted for
    compatibility with existing kernels.  Only the members listed by a given
    interface are legal there.
    """

    NORM = "NORM"
    UNPK_B8 = "UNPK_B8"
    UNPK_B16 = "UNPK_B16"
    UNPK_B32 = "UNPK_B32"
    UNPK4_B8 = "UNPK4_B8"
    BLK = "BLK"
    BRC_B8 = "BRC_B8"
    BRC_B16 = "BRC_B16"
    BRC_B32 = "BRC_B32"
    BRC_B64 = "BRC_B64"
    DINTLV_B8 = "DINTLV_B8"
    DINTLV_B16 = "DINTLV_B16"
    DINTLV_B32 = "DINTLV_B32"
    BDINTLV = "BDINTLV"
    E2B_B16 = "E2B_B16"
    E2B_B32 = "E2B_B32"
    SPLT2CHN_B8 = "SPLT2CHN_B8"
    SPLT2CHN_B16 = "SPLT2CHN_B16"
    SPLT4CHN_B8 = "SPLT4CHN_B8"
    US_B8 = "US_B8"
    US_B16 = "US_B16"
    DS_B8 = "DS_B8"
    DS_B16 = "DS_B16"
    US = "US"
    DS = "DS"
    PK = "PK"

    def __str__(self):
        return self.value


class PRED_DIST(str, enum.Enum):
    """Distribution of :func:`pld` (``ave.hir.vload`` predicate patterns).

    Mirrors ``simd_semantic.PRED_DISTS``.  The names overlap with
    :class:`LOAD_DIST` but the semantics are bit-level predicate reads, not
    element distribution.
    """

    NORM = "NORM"
    US = "US"
    DS = "DS"

    def __str__(self):
        return self.value


class PRECISION(str, enum.Enum):
    """Precision / FTZ selector of :func:`vdiv`, :func:`vexp` and :func:`vsqrt`.

    Mirrors the documented ``tla.simd.PRECISION`` members.  Only members (or a
    ``tl.constexpr`` wrapping one) and ``None`` are accepted; plain strings are
    rejected.  ``None`` keeps the hardware SFU instruction.
    """

    FTZ_TRUE = "FTZ_TRUE"
    EXACT = "EXACT"
    VDIV_0ULP_FTZ_TRUE = "VDIV_0ULP_FTZ_TRUE"

    def __str__(self):
        return self.value


class SQUEEZE_STORE(str, enum.Enum):
    """Native ``squeeze_store`` selector for :func:`vsqz`.

    This is the hardware operand of the AVE squeeze instruction, mirroring the
    AscendC/TileLang ``MODE_STORED`` / ``MODE_NO_STORED`` spelling.  It is *not*
    a zeroing/merging write mode: it selects how the compacted result is
    stored.  On Ascend950 both values produce the same vector result, with the
    unused tail lanes left at zero.
    """

    STORED = "MODE_STORED"
    NO_STORED = "MODE_NO_STORED"

    def __str__(self):
        return self.value


class POS:
    """Lane selector for :func:`vdupv`.

    ``LOWEST`` duplicates lane 0, ``HIGHEST`` duplicates the last lane of the
    register.  These are single-lane broadcasts, not half-register copies.
    """

    LOWEST = "POS_LOWEST"
    HIGHEST = "POS_HIGHEST"


_POS_LOWEST_ALIASES = ("POS_LOWEST", "LOWEST")
_POS_HIGHEST_ALIASES = ("POS_HIGHEST", "HIGHEST")

# Per-op element-type support, derived from the AVE lowering rather than from
# the TileLang function names:
#   * HIVMAVEToAVEIntrin registries (vector-vector / unary / vector-scalar)
#     pick the *XInstr checks per element width,
#   * the regbase library (bishengir/lib/Template/.../RegBase) only provides
#     64-bit vector-vector / vector-scalar wrappers.
# "unsigned" is the frontend dtype's signedness (``dtype.is_int_unsigned()``);
# MLIR element types are signless, so the frontend must select the unsigned AVE
# op / cast attribute itself.
_OP_ELEM_SUPPORT = {
    "vci": {
        "float": ("f16", "f32"),
        "signed": ("i8", "i16", "i32"),
        "unsigned": (),
        "hint": "i8/i16/i32/f16/f32",
    },
    # VFDivOp: f16/f32 lower to the VdivSX intrinsic.  HIVMAVEToStandard
    # forces 16/32-bit integer VFDivOp to the library wrappers
    # _mlir_ciface_vdiv_{int,uint}{16,32}_t (not to VdivS/VdivU intrinsics),
    # and i64/u64 use _mlir_ciface_vdiv_{int,uint}64_t.  i8/u8/bf16/f8 have
    # no lowering.
    "vdiv": {
        "float": ("f16", "f32"),
        "signed": ("i16", "i32", "i64"),
        "unsigned": ("i16", "i32", "i64"),
        "hint": "f16/f32/i16/i32/i64 and u16/u32/u64",
    },
    # VFExpOp lowers only for F16/F32 (no lib fallback: the op has no
    # getOpLibraryCallName override), so everything else is rejected up front.
    "vexp": {
        "float": ("f16", "f32"),
        "signed": (),
        "unsigned": (),
        "hint": "f16/f32",
    },
    # VFAbsOp lowers to VabsXInstrOp for 8/16/32-bit elements and to the
    # 64-bit library wrapper for i64.  It is a signed absolute value, so
    # unsigned integer inputs are rejected rather than silently using signed
    # hardware semantics.
    "vabs": {
        "float": ("f16", "f32"),
        "signed": ("i8", "i16", "i32", "i64"),
        "unsigned": (),
        "hint": "f16/f32/i8/i16/i32/i64",
    },
    # VFNegOp is two's-complement negation; the bit pattern is the same for
    # signed and unsigned integers, so both frontend signedness variants are
    # accepted.  i64/u64 use the dedicated 64-bit library wrappers.
    "vneg": {
        "float": ("f16", "f32"),
        "signed": ("i8", "i16", "i32", "i64"),
        "unsigned": ("i8", "i16", "i32", "i64"),
        "hint": "f16/f32/i8/i16/i32/i64 and u8/u16/u32/u64",
    },
    # VFNotOp is bitwise-not; all integer widths and float bit patterns are
    # accepted, including the 64-bit library wrappers.
    "vnot": {
        "float": ("f16", "f32"),
        "signed": ("i8", "i16", "i32", "i64"),
        "unsigned": ("i8", "i16", "i32", "i64"),
        "hint": "f16/f32/i8/i16/i32/i64 and u8/u16/u32/u64",
    },
    # VFReluOp has no dedicated 8/16/64-bit lowering; the direct RegBase
    # intrinsic covers f16/f32/i32 only.  Unsigned i32 would use signed
    # semantics, so it is rejected as well.
    "vrelu": {
        "float": ("f16", "f32"),
        "signed": ("i32", ),
        "unsigned": (),
        "hint": "f16/f32/i32",
    },
    # VFSqrtOp lowers only to the f16/f32 SFU intrinsic; there is no integer
    # or 64-bit library fallback.
    "vsqrt": {
        "float": ("f16", "f32"),
        "signed": (),
        "unsigned": (),
        "hint": "f16/f32",
    },
    # VFAbsDiffOp covers f16/f32 through VabsdifSXInstrOp.  The unsigned
    # intrinsic exists in the dialect but is not wired into the lowering yet.
    "vabsdif": {
        "float": ("f16", "f32"),
        "signed": (),
        "unsigned": (),
        "hint": "f16/f32",
    },
    # VFExpdifOp computes exp(lhs - rhs) and lowers only for f16/f32.
    "vexpdif": {
        "float": ("f16", "f32"),
        "signed": (),
        "unsigned": (),
        "hint": "f16/f32",
    },
    # AVE_ShiftOp / AVE_ShiftVecScalarOp lower only the 8/16/32-bit
    # register forms.  The AVE TD accepts I64, but HIVMVShiftOpLowering has no
    # 64-bit path; CCE vector vshl/vshr also has no i64 overload.
    "vshl": {
        "float": (),
        "signed": ("i8", "i16", "i32"),
        "unsigned": ("i8", "i16", "i32"),
        "hint": "i8/i16/i32 and u8/u16/u32",
    },
    "vshr": {
        "float": (),
        "signed": ("i8", "i16", "i32"),
        "unsigned": ("i8", "i16", "i32"),
        "hint": "i8/i16/i32 and u8/u16/u32",
    },
    "vshls": {
        "float": (),
        "signed": ("i8", "i16", "i32"),
        "unsigned": ("i8", "i16", "i32"),
        "hint": "i8/i16/i32 and u8/u16/u32",
    },
    "vshrs": {
        "float": (),
        "signed": ("i8", "i16", "i32"),
        "unsigned": ("i8", "i16", "i32"),
        "hint": "i8/i16/i32 and u8/u16/u32",
    },
    # AVE_VFLRelusOp / AVE_VFPReluOp: f16/f32 only.
    "vlrelu": {
        "float": ("f16", "f32"),
        "signed": (),
        "unsigned": (),
        "hint": "f16/f32",
    },
    "vprelu": {
        "float": ("f16", "f32"),
        "signed": (),
        "unsigned": (),
        "hint": "f16/f32",
    },
    # VFMaxOp/VFMinOp cover f16/bf16 and 8/16/32-bit ints; i64/u64 go through
    # _mlir_ciface_vmax|vmin_int64_t|uint64_t.
    "vmax": {
        "float": ("f16", "bf16", "f32"),
        "signed": ("i8", "i16", "i32", "i64"),
        "unsigned": ("i8", "i16", "i32", "i64"),
        "hint": "f16/bf16/f32/i8/i16/i32/i64 and u8/u16/u32/u64",
    },
    "vmin": {
        "float": ("f16", "bf16", "f32"),
        "signed": ("i8", "i16", "i32", "i64"),
        "unsigned": ("i8", "i16", "i32", "i64"),
        "hint": "f16/bf16/f32/i8/i16/i32/i64 and u8/u16/u32/u64",
    },
    # VFMaxsOp/VMaxsUIOp: the AVE vector-scalar contract has no bf16/f8 scalar
    # slot; i64/u64 use the int64/uint64 library wrappers.
    "vmaxs": {
        "float": ("f16", "f32"),
        "signed": ("i8", "i16", "i32", "i64"),
        "unsigned": ("i8", "i16", "i32", "i64"),
        "hint": "f16/f32/i8/i16/i32/i64 and u8/u16/u32/u64",
    },
    # VFBroadcastScalarMaskOp lowers to the VdupsZ intrinsic, which is
    # 8/16/32-bit only.  The 64-bit library fallback
    # (_mlir_ciface_vdups_int64_t) calls vbr() and drops the predicate, so
    # i64/u64 are rejected instead of producing a silently unmasked broadcast.
    "vdup": {
        "float": ("f16", "bf16", "f32", "fp8e4nv"),
        "signed": ("i8", "i16", "i32"),
        "unsigned": ("i8", "i16", "i32"),
        "hint": "i8/i16/i32/bf16/f16/f32/fp8e4nv and u8/u16/u32",
    },
    # VFBroadcastVectorOp (vector_broadcast) uses the same
    # _mlir_ciface_vdup_<elem> library entry as the scalar form, but the
    # 64-bit entry is a real 64-lane vector broadcast
    # (_mlir_ciface_vdup_int64_t -> ave_vdup_i64 -> vdup POS_LOWEST/HIGHEST)
    # that honours the predicate.  Unlike the VdupsZ scalar path, i64/u64 are
    # therefore representable; see the vdupv docstring for the verified
    # prefix/all-false/arbitrary simulator evidence.
    "vdupv": {
        "float": ("f16", "bf16", "f32", "fp8e4nv"),
        "signed": ("i8", "i16", "i32", "i64"),
        "unsigned": ("i8", "i16", "i32", "i64"),
        "hint": "i8/i16/i32/i64/bf16/f16/f32/fp8e4nv and u8/u16/u32/u64",
    },
}


def _elem_tag(dtype_):
    """Return the precise element tag for a supported SIMD element dtype.

    Foreign E4M3FN spellings are normalized to ``fp8e4nv``. Unsupported
    element types are rejected rather than mapped to an incorrect bit width.
    Signedness remains frontend metadata; the builder uses signless integers.
    """
    name = str(_unwrap_if_constexpr(dtype_))
    tag = {
        "fp8e5": "fp8e5",
        "fp8e4nv": "fp8e4nv",
        "float8e4nv": "fp8e4nv",
        "fp8e4m3fn": "fp8e4nv",
        "float8e4m3fn": "fp8e4nv",
        "bf16": "bf16",
        "bfloat16": "bf16",
        "fp16": "f16",
        "float16": "f16",
        "fp32": "f32",
        "float32": "f32",
        "f32": "f32",
        "int8": "i8",
        "i8": "i8",
        "int16": "i16",
        "int32": "i32",
        "int64": "i64",
        "uint8": "i8",
        "uint16": "i16",
        "uint32": "i32",
        "uint64": "i64",
    }.get(name)
    if tag is None:
        raise ValueError(f"unsupported simd element dtype {dtype_}; supported: "
                         f"i8/i16/i32/i64/bf16/f16/f32/fp8e4nv")
    return tag


def _require_vector(value, name):
    if not isinstance(value, vector):
        raise TypeError(f"{name} must be a tla.vector, got {type(value).__name__}")


def _check_mask(mask, lanes):
    _require_vector(mask, "mask")
    if mask.dtype != tl.int1 or mask.type.lanes != lanes:
        raise ValueError(f"mask must be vector<{lanes}xint1>, got {mask.type}")


class CMP(enum.Enum):
    """Compare type for :func:`vcmp`."""

    EQ = "EQ"
    NE = "NE"
    GT = "GT"
    GE = "GE"
    LT = "LT"
    LE = "LE"
    UGT = "UGT"
    UGE = "UGE"
    ULT = "ULT"
    ULE = "ULE"


def _resolve_mode(mode):
    """Normalize a MODE enum / string / constexpr into its canonical name."""
    mode = _unwrap_if_constexpr(mode)
    if isinstance(mode, MODE):
        mode = mode.value
    if isinstance(mode, str) and mode.upper().startswith("MODE_"):
        mode = mode[5:]
    return ss.check_mode(mode)


def _resolve_cmp(cmp_type):
    """Normalize a CMP enum / string / constexpr into its canonical name."""
    cmp_type = _unwrap_if_constexpr(cmp_type)
    if isinstance(cmp_type, CMP):
        cmp_type = cmp_type.value
    return ss.check_cmp(cmp_type)


def _mask_for(mask, lanes, _semantic):
    """Return ``mask`` or an all-true mask register with ``lanes`` lanes."""
    mask = _unwrap_if_constexpr(mask)
    if mask is None:
        return _all_mask(lanes, _semantic)
    _check_mask(mask, lanes)
    return mask


def _masked_binary(kind, lhs, rhs, mask, mode, _semantic):
    """Elementwise binary op under an explicit mask and predicate mode."""
    return _binary(kind, lhs, rhs, _semantic, mask=mask, mode=mode)


def _fma_accumulate(name, acc, src0, src1, mask, mode, _semantic):
    """Shared body of the accumulate ops (``acc + src0 * src1``)."""
    _require_vector(acc, "acc")
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if acc.type != src0.type or acc.type != src1.type:
        raise ValueError(f"{name} requires same-typed operands, got "
                         f"{acc.type}, {src0.type} and {src1.type}")
    mode = _check_mode(mode)
    lanes = acc.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_vfma(acc.handle, src0.handle, src1.handle, mask.handle,
                                                _MODE_BUILDER_NAMES[MODE.ZEROING])
    return _merge_inactive(vector(handle, acc.type), mask, acc, mode, _semantic)


def _merge_inactive(result, mask, merge_src, mode, _semantic):
    """Keep ``merge_src`` on the inactive lanes under ``MODE.MERGING``.

    The op itself is always built under ZEROING, so its inactive lanes read
    zero; the select then restores the merge source, mirroring CANN's V920
    software-merge lowering ``vsel(op_x_result, dst, mask)``.  For the
    accumulate ops the merge source is ``acc``, which is exactly CANN's
    dst-preserving predicate for an accumulator destination.
    """
    if _check_mode(mode) is MODE.ZEROING:
        return result
    return vsel(mask, result, merge_src, _semantic=_semantic)


def _resolve_base_and_indices(ptr_or_buffer, offsets, _semantic):
    """Return a memref base and scalar index handles from a TLA buffer."""
    if isinstance(ptr_or_buffer, buffer):
        base = ptr_or_buffer.handle
    else:
        raise TypeError("simd load/store expects a tla.buffer, "
                        f"got {type(ptr_or_buffer).__name__}")
    indices = []
    for off in offsets:
        off = _unwrap_if_constexpr(off)
        if isinstance(off, tensor):
            if off.type.is_block() or not off.dtype.is_int():
                raise TypeError("simd load/store indices must be scalar integers")
        else:
            if type(off) is not int:
                raise TypeError("simd load/store indices must be scalar integers")
            off = _semantic.to_tensor(off)
        indices.append(off.handle)
    return base, indices


def _all_mask(lanes, _semantic):
    ty = vector_type(lanes, tl.int1)
    handle = _semantic.builder.create_simd_pge("ALL", lanes)
    return vector(handle, ty)


def _resolve_mask(mask, lanes, _semantic):
    """Return ``mask`` after checking it, or an all-true mask when omitted."""
    if mask is None:
        return _all_mask(lanes, _semantic)
    _check_mask(mask, lanes)
    return mask


def _resolve_pos(pos):
    """Return True for LOWEST and False for HIGHEST; reject anything else."""
    name = str(_unwrap_if_constexpr(pos)).upper()
    if name in _POS_LOWEST_ALIASES:
        return True
    if name in _POS_HIGHEST_ALIASES:
        return False
    raise ValueError(f"invalid pos {pos!r}: only POS_LOWEST/POS_HIGHEST are supported")


def _check_mode(mode):
    """Validate ``mode`` and return the normalized ``MODE.*`` constant.

    Each operation defines its inactive-lane behavior and lowering. This
    helper only validates the spelling; it does not choose a merge source.
    """
    mode = _unwrap_if_constexpr(mode)
    name = (mode.value if isinstance(mode, MODE) else str(mode)).upper()
    if name in _MODE_ZEROING_ALIASES:
        return MODE.ZEROING
    if name in _MODE_MERGING_ALIASES:
        return MODE.MERGING
    raise ValueError(f"invalid mode {mode!r}: supported: "
                     "MODE_ZEROING, MODE_MERGING")


_SQUEEZE_STORE_ALIASES = {
    "MODE_STORED": True,
    "STORED": True,
    "MODE_NO_STORED": False,
    "NO_STORED": False,
}


def _resolve_squeeze_store(mode):
    """Map ``mode`` onto the native ``squeeze_store`` boolean."""
    mode = _unwrap_if_constexpr(mode)
    if isinstance(mode, SQUEEZE_STORE):
        return mode is SQUEEZE_STORE.STORED
    if isinstance(mode, bool):
        return mode
    key = str(mode).strip().upper()
    if key in _SQUEEZE_STORE_ALIASES:
        return _SQUEEZE_STORE_ALIASES[key]
    raise ValueError(f"invalid squeeze_store mode {mode!r}: supported: "
                     "SQUEEZE_STORE.STORED (MODE_STORED), SQUEEZE_STORE.NO_STORED (MODE_NO_STORED)")


def _resolve_load_dist(dist):
    """Return the canonical ``LOAD_DIST`` string for an enum member or string."""
    dist = _unwrap_if_constexpr(dist)
    if isinstance(dist, LOAD_DIST):
        return dist.value
    return ss.check_dist(dist, ss.LOAD_DISTS, "load")


def _resolve_pred_dist(dist):
    """Return the canonical ``PRED_DIST`` string for an enum member or string."""
    dist = _unwrap_if_constexpr(dist)
    if isinstance(dist, PRED_DIST):
        return dist.value
    return ss.check_dist(dist, ss.PRED_DISTS, "pld")


def _check_zeroing_only(mode, op):
    """Reject ``MODE.MERGING`` for ``op`` and return ``MODE.ZEROING``.

    Conversions produce a new dtype, so nothing in the op's own inputs can
    serve as the result-typed merge source that MERGING needs.  Fail loudly
    instead of silently degrading to ZEROING; callers compose
    ``vsel(mask, op(...), keep)`` explicitly when inactive lanes must keep a
    previous value.
    """
    if _check_mode(mode) is MODE.MERGING:
        raise ValueError(f"{op} does not support MODE.MERGING: it has no result-typed "
                         "operand to use as the merge source (CANN's merging needs a "
                         "mutable dst); compose tla.simd.vsel(mask, result, keep) "
                         "explicitly instead")
    return MODE.ZEROING


# Precision selectors.  The hardware tier keeps the bare SFU instruction.
# vdiv's precise tier maps onto the real AVE high-precision division op
# (VFDivFHPOp / ave.hir.vdivfhp), whose pinned regbase lowering
# (bishengir/lib/Template/lib/RegBase/Vector/Vdiv.cpp: vdiv_float_hp) is the
# same 0ULP error-correction sequence TileLang exposes as
# vdiv_0ulp_ftz_true.  It is f32-only, exactly like TileLang's
# ``_precision_annotation`` (the C++ wrapper hardcodes float32).
# vexp's FTZ-false tier would need the multi-op vexp_1ulp_ftz_false algorithm; it
# has no committed AVE lowering yet, so PRECISION does not expose it at all
# (instead of exposing a member that only ever raises).
_PRECISION_HW = ("FTZ_TRUE", )
_PRECISION_VDIV_EXACT = ("EXACT", "VDIV_0ULP_FTZ_TRUE")


def _normalize_precision(precision, op):
    """Validate a per-op precision selector.

    Only a :class:`PRECISION` member (optionally wrapped in ``tl.constexpr``) or
    ``None`` is accepted; plain strings are rejected so callers cannot depend on
    a spelling the enum may rename.

    Returns ``None`` for the hardware SFU tier and ``'exact'`` for vdiv's
    precise tier.
    """
    precision = _unwrap_if_constexpr(precision)
    if precision is None:
        return None
    if not isinstance(precision, PRECISION):
        raise ValueError(f"{op}: precision must be a tla.simd.PRECISION member or None, "
                         f"got {type(precision).__name__} {precision!r}")
    name = precision.value
    if name in _PRECISION_HW:
        return None
    if op == "vdiv" and name in _PRECISION_VDIV_EXACT:
        return "exact"
    supported = "None, PRECISION.FTZ_TRUE"
    if op == "vdiv":
        supported += ", PRECISION.EXACT, PRECISION.VDIV_0ULP_FTZ_TRUE"
    raise ValueError(f"{op}: unsupported precision {precision!r}; supported: {supported}")


def _is_unsigned(dtype_):
    """Frontend signedness of an integer dtype (False for floats)."""
    is_unsigned = getattr(dtype_, "is_int_unsigned", None)
    return bool(is_unsigned()) if is_unsigned is not None else False


def _require_elem_support(op, tag, unsigned):
    """Reject element types the AVE lowering cannot express for ``op``."""
    table = _OP_ELEM_SUPPORT[op]
    if tag in ("f16", "bf16", "f32", "fp8e4nv"):
        supported = tag in table["float"]
    else:
        supported = tag in (table["unsigned"] if unsigned else table["signed"])
    if not supported:
        sign = " (unsigned)" if unsigned else ""
        raise ValueError(f"{op} does not support element type {tag}{sign}; "
                         f"supported: {table['hint']}")


def _resolve_element_dtype(dtype_):
    """Return ``(elem_tag, tl.dtype)`` for a dtype object or dtype name.

    Strings are resolved through :data:`_DTYPE_ALIASES`, so the TLA short
    spellings used elsewhere in this module (``i8``/``i32``/``f16``/``u32``)
    work alongside canonical Triton names (``int32``/``fp16``/``uint32``).
    Signedness is preserved: a name resolving to ``uint*`` keeps a
    ``tl.uint*`` dtype object, so ``_is_unsigned`` still selects the unsigned
    AVE op.  Unknown names raise ``ValueError`` instead of leaking the
    ``tl.dtype`` assertion.
    """
    value = _unwrap_if_constexpr(dtype_)
    if isinstance(value, tl.dtype):
        return _elem_tag(value), value
    name = _DTYPE_ALIASES.get(str(value))
    if name is None:
        valid = ", ".join(sorted(_DTYPE_ALIASES))
        raise ValueError(f"unsupported vdup dtype {value!r}; expected a "
                         f"tl.dtype or one of: {valid}")
    dtype_obj = tl.dtype(name)
    return _elem_tag(dtype_obj), dtype_obj


def _make_scalar(scalar, dtype, tag, op, _semantic):
    """Materialize a scalar operand whose type is exactly ``dtype``.

    Integers go through ``create_simd_scalar_int`` so that i64 values are not
    rounded through a Python double.
    """
    value = _unwrap_if_constexpr(scalar)
    if isinstance(value, tensor):
        if value.type.is_block():
            raise TypeError(f"{op} scalar must be a scalar value, got {value.type}")
        if value.dtype != dtype:
            if value.dtype.is_int() and not value.dtype.is_bool() and dtype.is_int():
                return _semantic.cast(value, dtype).handle
            raise TypeError(f"{op} scalar dtype must match the vector element "
                            f"type {dtype}, got {value.dtype}")
        return value.handle
    if isinstance(value, bool):
        raise TypeError(f"{op} scalar must be a number, got bool")
    if isinstance(value, int):
        if tag.startswith("i"):
            bits = _ELEM_SPECS[tag]
            if _is_unsigned(dtype):
                in_range = 0 <= value < (1 << bits)
                bounds = f"[0, 2**{bits})"
            else:
                in_range = -(1 << (bits - 1)) <= value < (1 << (bits - 1))
                bounds = f"[-2**{bits - 1}, 2**{bits - 1})"
            if not in_range:
                raise ValueError(f"{op} scalar {value} does not fit {dtype} ({bounds})")
            # The exact binding takes an int64_t.  Unsigned 64-bit values in
            # [2**63, 2**64) are passed as the equivalent two's-complement
            # Python int so IntegerAttr gets the exact bits (no float path).
            if bits == 64 and _is_unsigned(dtype) and value >= (1 << 63):
                value -= 1 << 64
            return _semantic.builder.create_simd_scalar_int(tag, value)
        if dtype.is_floating():
            return _semantic.builder.create_simd_scalar(tag, float(value))
        raise TypeError(f"{op} scalar must be numeric, got {type(value).__name__}")
    if isinstance(value, float):
        if not dtype.is_floating():
            raise TypeError(f"{op} scalar {value!r} is a float but the vector "
                            f"element type is {dtype}; pass an int instead")
        return _semantic.builder.create_simd_scalar(tag, value)
    raise TypeError(f"{op} scalar must be a constexpr number or a scalar tensor, "
                    f"got {type(value).__name__}")


@builtin
def pld(ptr, offsets=None, *, width=8, dist=PRED_DIST.NORM, _semantic=None) -> vector:
    """Load a packed predicate from a contiguous byte UB buffer.

    ``width`` (8/16/32) sets the data-lane density and the returned predicate
    has 2048/width lanes. ``dist`` is a :class:`PRED_DIST` member (default
    ``PRED_DIST.NORM``); the plain string of the same name is also accepted.
    Bits are LSB-first within bytes: NORM reads bit i, US reads bit i//2,
    DS reads bit 2*i. Offsets are in bytes. Reserve 32
    readable bytes (64 for DS) at the address, aligned to 32 bytes.
    Dynamic addresses must satisfy the same bounds and alignment constraints.
    This is an unmasked load with no destination-preserving merging mode.
    """
    width = _unwrap_if_constexpr(width)
    if type(width) is not int or width not in (8, 16, 32):
        raise ValueError("pld width must be 8, 16 or 32")
    dist = _resolve_pred_dist(dist)
    if isinstance(ptr, buffer_access):
        ptr, offsets = ptr.buffer, list(ptr.indices)
    if not isinstance(ptr, buffer) or ptr.space != "ub" or ptr.dtype not in (tl.int8, tl.uint8):
        raise TypeError("pld requires an int8/uint8 UB buffer of packed bits")
    if len(ptr.shape) != 1 or ptr.strides != (1, ):
        raise ValueError("pld requires a contiguous one-dimensional buffer")
    if offsets is None or len(offsets) != len(ptr.shape):
        raise ValueError("pld requires one scalar offset per buffer dimension")
    _check_predicate_address(ptr, offsets, 64 if dist == "DS" else 32, "pld")
    base, indices = _resolve_base_and_indices(ptr, offsets, _semantic)
    lanes = 2048 // width
    handle = _semantic.builder.create_simd_pld(base, indices, lanes, dist, f"pb{width}")
    return vector(handle, vector_type(lanes, tl.int1))


def _check_predicate_address(ptr, offsets, size, name):
    offset = _unwrap_if_constexpr(offsets[0])
    if type(offset) is int:
        if offset < 0 or offset + size > ptr.shape[0]:
            raise ValueError(f"{name} byte range is outside the buffer")
        if offset % 32:
            raise ValueError(f"{name} byte offset must be 32-byte aligned")
    # A static subview must preserve the base alignment as well. Dynamic
    # addresses remain the caller's responsibility, as for vlds/vsts.
    if type(ptr.offset) is int and ptr.offset % 32:
        raise ValueError(f"{name} buffer base must be 32-byte aligned")


@builtin
def pst(ptr, offsets_or_val, val=None, _semantic=None):
    """Store a predicate as LSB-first packed bits in a byte UB buffer.

    The predicate's 256/128/64 lanes determine PB8/PB16/PB32 density.
    There is no store mask or merging mode: every predicate bit is stored.
    Writes exactly 32/16/8 bytes respectively. Offsets are in bytes and
    must be 32-byte aligned. Dynamic offsets must satisfy the same bounds
    and alignment requirements as static offsets.
    """
    if isinstance(ptr, buffer_access):
        ptr, offsets, val = ptr.buffer, list(ptr.indices), offsets_or_val
    else:
        offsets = offsets_or_val
    _require_vector(val, "val")
    if val.dtype != tl.int1 or val.type.lanes not in (256, 128, 64):
        raise ValueError("pst requires a 256/128/64-lane predicate")
    if not isinstance(ptr, buffer) or ptr.space != "ub" or ptr.dtype not in (tl.int8, tl.uint8):
        raise TypeError("pst requires an int8/uint8 UB buffer of packed bits")
    if len(ptr.shape) != 1 or ptr.strides != (1, ):
        raise ValueError("pst requires a contiguous one-dimensional buffer")
    if offsets is None or len(offsets) != 1:
        raise ValueError("pst requires one byte offset")
    _check_predicate_address(ptr, offsets, val.type.lanes // 8, "pst")
    base, indices = _resolve_base_and_indices(ptr, offsets, _semantic)
    _semantic.builder.create_simd_pst(base, indices, val.handle, f"pb{2048 // val.type.lanes}")


@builtin
def vgather(ptr, index, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Gather a full register from contiguous UB using element indices.

    Supports signed/unsigned 16/32-bit integers and f16/bf16/f32 data.
    32-bit data requires 64 uint32 indices; 16-bit data requires 128 uint16
    indices. 8-bit data is not supported by this interface yet.

    ``ptr`` is a contiguous row-major buffer or ``buf[base_coordinates]``;
    the base coordinates identify the first element and
    indices are in elements. Active indices must be in bounds. The mask
    has one predicate lane per result lane and suppresses inactive memory
    accesses. Both modes return zero for inactive lanes, using the same
    masked gather without an extra select. Preserve old values with vsel.
    """
    if isinstance(ptr, buffer_access):
        ptr, offsets = ptr.buffer, list(ptr.indices)
    else:
        offsets = [0] * len(ptr.shape) if isinstance(ptr, buffer) else []
    if not isinstance(ptr, buffer) or ptr.space != "ub":
        raise TypeError("vgather requires a UB buffer")
    if not ptr.shape or any(n is None for n in ptr.shape) or ptr.strides != _row_major_strides(ptr.shape) or len(offsets) != len(ptr.shape):
        raise ValueError("vgather requires a contiguous row-major buffer")
    for offset, extent in zip(offsets, ptr.shape):
        offset = _unwrap_if_constexpr(offset)
        if type(offset) is int and not 0 <= offset < extent:
            raise ValueError("vgather base offset is outside the buffer")
    tag = _elem_tag(ptr.dtype)
    if tag not in ("i16", "i32", "f16", "bf16", "f32"):
        raise ValueError("vgather supports only 16/32-bit elements")
    bits = _ELEM_SPECS[tag]
    lanes = _lanes_for(tag)
    _check_mode(mode)
    mask = _mask_for(mask, lanes, _semantic)
    base, indices = _resolve_base_and_indices(ptr, offsets, _semantic)
    _require_vector(index, "index")
    expected = vector_type(lanes, tl.uint32 if bits == 32 else tl.uint16)
    if index.type != expected:
        raise ValueError(f"vgather indices must be {expected}")
    handle = _semantic.builder.create_simd_vgather(base, indices, index.handle, mask.handle, tag, lanes)
    return vector(handle, vector_type(lanes, ptr.dtype))


@builtin
def vld(ptr, index, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Indexed UB load, using :func:`vgather` and its element-index contract.

    This exposes full-register indexed loads without CANN's vector_address
    object or distribution controls. It does not update address state.
    Only 16/32-bit data is supported, using one AVE gather.
    """
    return vgather(ptr, index, mask=mask, mode=mode, _semantic=_semantic)


def _vld2_offset_add(lhs, rhs, _semantic):
    lhs, rhs = _unwrap_if_constexpr(lhs), _unwrap_if_constexpr(rhs)
    for value in (lhs, rhs):
        if isinstance(value, tensor):
            if value.type.is_block() or not value.dtype.is_int():
                raise TypeError("vld2 offsets must be scalar integers")
        elif type(value) is not int:
            raise TypeError("vld2 offsets must be scalar integers")
    if type(lhs) is int and lhs == 0:
        return rhs
    if type(rhs) is int and rhs == 0:
        return lhs
    if type(lhs) is int and type(rhs) is int:
        return lhs + rhs
    return _semantic.add(_semantic.to_tensor(lhs), _semantic.to_tensor(rhs), False)


@builtin
def vld2(src, dist=LOAD_DIST.DINTLV_B16, off=None, _semantic=None) -> tuple[vector, vector]:
    """Load two contiguous registers and return their even/odd lanes.

    ``dist`` is a :class:`LOAD_DIST` member (default ``LOAD_DIST.DINTLV_B16``);
    only ``DINTLV_B16`` / ``DINTLV_B32`` are legal and must match the element
    width.  The plain string of the same name is also accepted.  Loads a
    contiguous one-dimensional UB buffer.
    ``off`` is an additional element offset. The complete two-register
    range must be readable; this load has no mask or address update.
    Dynamic offsets and offsets without 32-byte alignment use two unaligned
    loads followed by deinterleaving in the backend.
    """
    base = 0
    if isinstance(src, buffer_access):
        src, indices = src.buffer, list(src.indices)
        if len(indices) != 1:
            raise ValueError("vld2 requires one element offset")
        base = indices[0]
    if not isinstance(src, buffer) or src.space != "ub" or len(src.shape) != 1 or src.strides != (1, ):
        raise ValueError("vld2 requires a contiguous one-dimensional UB buffer")
    bits = _ELEM_SPECS[_elem_tag(src.dtype)]
    dist = _resolve_load_dist(dist)
    if bits not in (16, 32) or dist != f"DINTLV_B{bits}":
        raise ValueError("vld2 distribution must match 16/32-bit data")
    offset = _vld2_offset_add(base, 0 if off is None else off, _semantic)
    lanes = 2048 // bits
    if type(offset) is int and (offset < 0 or (src.shape[0] is not None and offset + 2 * lanes > src.shape[0])):
        raise ValueError("vld2 range is outside the buffer")
    ptr, indices = _resolve_base_and_indices(src, [offset], _semantic)
    handles = _semantic.builder.create_simd_vld2(ptr, indices, _elem_tag(src.dtype), lanes, dist)
    if type(offset) is not int or src.offset is None or (src.offset + offset) * (bits // 8) % 32:
        handles[0].set_attr("ave.unaligned_ub_access", _semantic.builder.parse_attr("#ave.unaligned_ub_access"))
    ty = vector_type(lanes, src.dtype)
    return tuple(vector(handle, ty) for handle in handles)


@builtin
def vgatherb(base, index, mask=None, _semantic=None) -> vector:
    """Gather eight 32-byte blocks using byte offsets in index lanes 0..7.

    Initially supports int32/uint32/float32 UB data and 64 uint32 indices.
    Offsets must be four-byte aligned and active lanes must be in bounds.
    AVE expands each block into element indices for the existing gather;
    masked lanes do not access memory.
    """
    ptr, offsets = _indexed_memory_base(base, "vgatherb")
    tag = _elem_tag(ptr.dtype)
    if tag not in ("i32", "f32"):
        raise ValueError("vgatherb currently supports 32-bit data")
    _require_vector(index, "index")
    if index.type != vector_type(64, tl.uint32):
        raise ValueError("vgatherb requires 64 uint32 byte offsets")
    mask = _mask_for(mask, 64, _semantic)
    handle, indices = _resolve_base_and_indices(ptr, offsets, _semantic)
    result = _semantic.builder.create_simd_vgatherb(handle, indices, index.handle, mask.handle, tag)
    return vector(result, vector_type(64, ptr.dtype))


def _indexed_memory_base(ptr, op):
    offsets = [0]
    if isinstance(ptr, buffer_access):
        ptr, offsets = ptr.buffer, list(ptr.indices)
    if not isinstance(ptr, buffer) or ptr.space != "ub" or len(ptr.shape) != 1 or ptr.strides != (1, ):
        raise ValueError(f"{op} requires a contiguous one-dimensional UB buffer")
    offset = _unwrap_if_constexpr(offsets[0])
    if type(offset) is int and not 0 <= offset < ptr.shape[0]:
        raise ValueError(f"{op} base offset is outside the buffer")
    return ptr, offsets


@builtin
def vscatter(src, dst, index, mask=None, _semantic=None):
    """Scatter 16/32-bit integer or floating-point data to UB.

    Indices are unsigned integers of the same width as the data. Floating-point
    values retain their original bits, including NaN payloads and signed zeros.

    Active indices must be in bounds and distinct. Inactive lanes do not
    write. Use membar("VST_VLD") before a dependent vector load.
    """
    ptr, offsets = _indexed_memory_base(dst, "vscatter")
    _require_vector(src, "src")
    _require_vector(index, "index")
    tag = _elem_tag(ptr.dtype)
    lanes, index_dtype = (128, tl.uint16) if tag in ("i16", "f16", "bf16") else (64, tl.uint32)
    if tag not in ("i16", "f16", "bf16", "i32", "f32") or src.type != vector_type(lanes, ptr.dtype):
        raise ValueError("vscatter requires a full 16/32-bit integer or floating-point register matching the buffer")
    if index.type != vector_type(lanes, index_dtype):
        raise ValueError(f"vscatter requires {lanes} {index_dtype} element indices")
    mask = _mask_for(mask, lanes, _semantic)
    base, indices = _resolve_base_and_indices(ptr, offsets, _semantic)
    _semantic.builder.create_simd_vscatter(base, indices, index.handle, mask.handle, src.handle)


def _unaligned_address(ptr, offsets, dtype, count, name, _semantic):
    if ptr.space != "ub" or dtype != ptr.dtype or dtype not in (tl.float16, tl.bfloat16, tl.float32):
        raise ValueError(f"unaligned {name} requires matching FP16, BF16 or FP32 UB types")
    if len(offsets) != len(ptr.shape):
        raise ValueError(f"unaligned {name} requires one offset per buffer dimension")
    if ptr.strides[-1] != 1:
        raise ValueError(f"unaligned {name} requires unit inner stride")
    indices = []
    for off, size in zip(offsets, ptr.shape):
        off = _unwrap_if_constexpr(off)
        if type(off) is int and (off < 0 or (size is not None and off >= size)):
            raise ValueError(f"unaligned {name} offset is outside the buffer")
        # The native index cast sign-extends narrow integers.
        if isinstance(off, tensor) and off.dtype.is_int_unsigned():
            off = _semantic.cast(off, tl.int64)
        indices.append(off)

    # A transfer may span packed rows. Only static offsets contribute to the lower bound.
    span, required = 1, count
    for size, stride, off in zip(ptr.shape[::-1], ptr.strides[::-1], indices[::-1]):
        if stride != span:
            break
        if size is None:
            return _resolve_base_and_indices(ptr, indices, _semantic)
        if type(off) is int:
            required += off * stride
        span *= size
    if required > span:
        raise ValueError(f"unaligned {name} range is outside the contiguous buffer region")
    return _resolve_base_and_indices(ptr, indices, _semantic)


@builtin
def vlds(ptr, offsets=None, *, dist=LOAD_DIST.NORM, elem=None, unaligned=False, _semantic=None) -> vector:
    """
    Vector-register load from UB (``ave.hir.vload``).

    :param ptr: ``tla.buffer`` in UB, or a subscripted element range
        ``buf[i0, i1, ...]`` whose indices become the offsets
    :param offsets: index values (int / constexpr / tensor), one per memref
        dim; omit when ``ptr`` is a subscripted buffer
    :param dist: load distribution, a :class:`LOAD_DIST` member (default
        ``LOAD_DIST.NORM``); the plain string of the same name is also
        accepted
    :param elem: result element dtype; defaults to the buffer element type.
        Use ``tl.float8e4nv`` (E4M3FN) for the packed FP8 profile.
    :param unaligned: compile-time bool. On Ascend950, allow element-aligned
        NORM reads of matching FP16, BF16 or FP32 data. The caller must
        ensure all 256 bytes are readable, including at runtime offsets.
    :return: full vector register (2048 bits, or 4096 bits for i64/u64)
    """
    if isinstance(ptr, buffer_access):
        ptr, offsets = ptr.buffer, list(ptr.indices)
    elif offsets is None:
        raise TypeError("vlds needs an index: pass buf[i, ...] or explicit offsets")
    if not isinstance(ptr, buffer):
        raise TypeError("simd.vlds expects a tla.buffer")
    elem_ty = ptr.dtype if elem is None else elem
    dist = _resolve_load_dist(dist)
    if dist in ("DINTLV_B16", "DINTLV_B32"):
        raise ValueError("use vld2 for a deinterleaving load")
    elem_tag = _elem_tag(elem_ty)
    lanes = _lanes_for(elem_tag)
    unaligned = _unwrap_if_constexpr(unaligned)
    if type(unaligned) is not bool:
        raise TypeError("vlds unaligned must be a compile-time bool")
    if unaligned:
        if dist != "NORM":
            raise ValueError("unaligned vlds requires NORM")
        base, indices = _unaligned_address(ptr, offsets, _unwrap_if_constexpr(elem_ty), lanes, "vlds", _semantic)
        handle = _semantic.builder.create_simd_vlds(base, indices, elem_tag, lanes, dist, True)
    else:
        base, indices = _resolve_base_and_indices(ptr, offsets, _semantic)
        handle = _semantic.builder.create_simd_vlds(base, indices, elem_tag, lanes, dist)
    return vector(handle, vector_type(lanes, elem_ty))


@builtin
def vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None, unaligned_count=None, _semantic=None):
    """
    Vector-register masked store to UB (``ave.hir.masked_store``).

    :param ptr: ``tla.buffer`` in UB, or a subscripted element range
        ``buf[i0, i1, ...]`` whose indices become the offsets
    :param offsets_or_val: index values (int / constexpr / tensor), one per
        memref dim; or the vector register to store when ``ptr`` is a
        subscripted buffer
    :param val: vector register to store
    :param dist: store distribution; defaults to ``NORM_B32``
    :param mask: predicate vector; defaults to an all-true ``pge <ALL>`` mask
    :param unaligned_count: compile-time number of leading elements to store
        at an element-aligned UB address on Ascend950. Use 1..128 with
        FP16/BF16 and NORM_B16 or 1..64 with FP32 and NORM_B32. Omit
        ``mask``. The prefix must fit in the view even at runtime offsets.
    """
    if isinstance(ptr, buffer_access):
        ptr, offsets = ptr.buffer, list(ptr.indices)
        val = offsets_or_val
    elif val is None:
        raise TypeError("vsts needs a value: vsts(buf[i, ...], val)")
    else:
        offsets = offsets_or_val
    if not isinstance(ptr, buffer):
        raise TypeError("simd.vsts expects a tla.buffer")
    _require_vector(val, "val")
    val_lanes = val.shape[0]
    dist = _unwrap_if_constexpr(dist)
    if dist is None:
        dist = "NORM_B32"
    ss.check_dist(dist, ss.STORE_DISTS, "vsts")
    unaligned_count = _unwrap_if_constexpr(unaligned_count)
    if unaligned_count is not None:
        if _unwrap_if_constexpr(mask) is not None:
            raise ValueError("vsts unaligned_count and mask are mutually exclusive")
        if type(unaligned_count) is not int or not 1 <= unaligned_count <= val_lanes:
            raise ValueError(f"vsts unaligned_count must be a compile-time integer in [1, {val_lanes}]")
        tag = _elem_tag(val.dtype)
        expected = f"NORM_B{_ELEM_SPECS[tag]}"
        if dist != expected or val_lanes != _lanes_for(tag):
            raise ValueError(f"unaligned vsts requires {expected} and a full register")
        base, indices = _unaligned_address(ptr, offsets, val.dtype, unaligned_count, "vsts", _semantic)
        _semantic.builder.create_simd_vsts(base, indices, val.handle, None, dist, unaligned_count)
        return
    mask = _resolve_mask(mask, val_lanes, _semantic)
    base, indices = _resolve_base_and_indices(ptr, offsets, _semantic)
    _semantic.builder.create_simd_vsts(base, indices, val.handle, mask.handle, dist)


@builtin
def vextf(src, target_dtype, mask=None, part="part_even", _semantic=None) -> vector:
    """
    Widening float conversion (``ave.hir.vextf``), e.g. bf16/f8e4m3fn -> f32.

    The result is a full F32 register: ``2048 // 32 == 64`` lanes.  The ``part``
    selector (``part_even``/``part_odd``) picks which half/quarter of the
    source register the intrinsic reads; it does not change the result width.

    :param src: source vector register
    :param target_dtype: destination element dtype (f32 for the decode chains)
    :param mask: predicate vector; defaults to an all-true mask of result width
    :param part: ``part_even`` / ``part_odd`` sub-register selector
    """
    _require_vector(src, "src")
    part = ss.check_part(_unwrap_if_constexpr(part))
    out_tag = _elem_tag(target_dtype)
    if out_tag != "f32":
        raise ValueError(f"vextf (cast) only widens to f32, got {target_dtype}")
    out_lanes = ss.lanes_for(_ELEM_SPECS[out_tag])
    if mask is None:
        mask = _all_mask(out_lanes, _semantic)
    _check_mask(mask, out_lanes)
    handle = _semantic.builder.create_simd_vcvt("extf", src.handle, mask.handle, out_tag, part)
    return vector(handle, vector_type(out_lanes, target_dtype))


def _interleave(op, src1, src2, _semantic):
    """Shared body of vintlv/vdintlv; they differ only in the builder call."""
    _require_vector(src1, "src1")
    _require_vector(src2, "src2")
    if src1.type != src2.type:
        raise ValueError(f"{op} requires same-typed operands, "
                         f"got {src1.type} and {src2.type}")
    res1, res2 = getattr(_semantic.builder, f"create_simd_{op}")(src1.handle, src2.handle)
    ty = src1.type
    return vector(res1, ty), vector(res2, ty)


@builtin
def vintlv(src1, src2, _semantic=None):
    """
    Pairwise interleave of two vector registers (``ave.hir.vintlv``,
    ``Layout_Change::SPARSE``), returning the two result registers.
    """
    return _interleave("vintlv", src1, src2, _semantic)


@builtin
def vdintlv(src1, src2, _semantic=None):
    """
    Pairwise deinterleave of two vector registers (``ave.hir.vdintlv``,
    ``Layout_Change::SPARSE``), the inverse of :func:`vintlv`.
    """
    return _interleave("vdintlv", src1, src2, _semantic)


@builtin
def vbitcast(src, dtype_str, _semantic=None) -> vector:
    """
    Bit reinterpretation of a vector register (``vector.bitcast``).

    :param dtype_str: destination element type, e.g. ``'f32'`` or ``'bf16'``
    :return: vector with ``src_lanes * src_bits / dst_bits`` lanes
    """
    _require_vector(src, "src")
    dtype_str = _unwrap_if_constexpr(dtype_str)
    target_name = _DTYPE_ALIASES.get(dtype_str, dtype_str)
    target = tl.dtype(target_name)
    src_tag = _elem_tag(src.dtype)
    src_bits = _ELEM_SPECS[src_tag]
    out_tag = _elem_tag(target)
    out_bits = _ELEM_SPECS[out_tag]
    total_bits = src.shape[0] * src_bits
    if total_bits % out_bits != 0:
        raise ValueError(f"bitcast {src.shape[0]}x{src_bits} bits does not divide {out_bits}")
    out_lanes = total_bits // out_bits
    ss.check_total_bits(out_lanes, out_bits, "bitcast result")
    handle = _semantic.builder.create_simd_bitcast(src.handle, out_tag, out_lanes)
    return vector(handle, vector_type(out_lanes, target))


def _binary(name, lhs, rhs, _semantic, mask=None, mode=MODE.ZEROING):
    """Shared body of the elementwise vector binary ops (``ave.hir.v*``)."""
    _require_vector(lhs, "lhs")
    _require_vector(rhs, "rhs")
    if lhs.type != rhs.type:
        raise ValueError(f"{name} requires same-typed operands, "
                         f"got {lhs.type} and {rhs.type}")
    mode = _check_mode(mode)
    lanes = lhs.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_binary(name, lhs.handle, rhs.handle, mask.handle, _MODE_BUILDER_NAMES[mode])
    return vector(handle, lhs.type)


def _binary_op(op, kind, lhs, rhs, _semantic, mask=None, mode=MODE.ZEROING):
    """Binary op with the per-op dtype contract applied before the builder call."""
    _require_vector(lhs, "lhs")
    _require_vector(rhs, "rhs")
    if lhs.type != rhs.type:
        raise ValueError(f"{op} requires same-typed operands, "
                         f"got {lhs.type} and {rhs.type}")
    _require_elem_support(op, _elem_tag(lhs.dtype), _is_unsigned(lhs.dtype))
    return _binary(kind, lhs, rhs, _semantic, mask=mask, mode=mode)


@builtin
def vmul(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector multiply (``ave.hir.vmul``).

    Each active lane computes ``lhs * rhs``.  Both operands must have the same
    dtype and lane count.  No broadcasting or implicit dtype conversion is
    performed.

    :param lhs: First vector register.
    :type lhs: tla.vector
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Product vector with the same dtype and lane count as the inputs.
    :rtype: tla.vector

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Integer results wrap modulo the
    element width.  The i64/u64 vector forms are not wired into this lowering
    path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _masked_binary("mul", lhs, rhs, mask, mode, _semantic)


@builtin
def vadd(src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector add (``ave.hir.vadd``).

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) or ``MODE.MERGING``.  MERGING
        materializes a same-typed ``+0`` merge source and selects it for the
        inactive lanes; it does not preserve ``src0``.
    """
    return _masked_binary("add", src0, src1, mask, mode, _semantic)


def _scalar_handle(src, scalar, _semantic):
    """Build or validate the scalar operand of a vector-scalar op."""
    if isinstance(scalar, vector):
        if scalar.shape[0] != 1:
            raise ValueError(f"scalar register must have one lane, got {scalar.shape[0]}")
        if scalar.dtype != src.dtype:
            raise TypeError(f"scalar dtype {scalar.dtype} does not match src dtype "
                            f"{src.dtype}")
        return scalar.handle
    if isinstance(scalar, tensor):
        if len(scalar.shape) != 0:
            raise ValueError(f"scalar must be rank-0, got shape {list(scalar.shape)}")
        if str(scalar.dtype) != str(src.dtype):
            raise TypeError(f"scalar dtype {scalar.dtype} does not match src dtype "
                            f"{src.dtype}")
        return scalar.handle
    scalar = _unwrap_if_constexpr(scalar)
    dtype = str(src.dtype)
    if dtype.startswith(("int", "uint")):
        if not isinstance(scalar, int) or isinstance(scalar, bool):
            raise TypeError(f"scalar must be an integer for {dtype}, "
                            f"got {type(scalar).__name__}")
        bits = _ELEM_SPECS[_elem_tag(src.dtype)]
        if dtype.startswith("uint"):
            lo, hi = 0, (1 << bits) - 1
        else:
            lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        if not lo <= scalar <= hi:
            raise ValueError(f"scalar {scalar} does not fit in {dtype}")
    elif not isinstance(scalar, (int, float)) or isinstance(scalar, bool):
        raise TypeError(f"scalar must be numeric, got {type(scalar).__name__}")
    return _semantic.builder.create_simd_scalar(_elem_tag(src.dtype), float(scalar))


@builtin
def vadds(src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector-scalar add (``ave.hir.vadds``).

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) or ``MODE.MERGING``
    """
    _require_vector(src, "src")
    lanes = src.type.lanes
    scalar_handle = _scalar_handle(src, scalar, _semantic)
    mode = _check_mode(mode)
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_binary_scalar("adds", src.handle, scalar_handle, mask.handle,
                                                         _MODE_BUILDER_NAMES[mode])
    return vector(handle, src.type)


def _shift_sign(src, op):
    """Validate a shift dtype and return the AVE ``sign`` operand."""
    tag = _elem_tag(src.dtype)
    unsigned = _is_unsigned(src.dtype)
    _require_elem_support(op, tag, unsigned)
    return not unsigned


def _check_shift_scalar(scalar):
    """Reject compile-time shift amounts that do not fit the CCE int16 slot."""
    value = _unwrap_if_constexpr(scalar)
    if isinstance(value, int) and not isinstance(value, bool):
        if not -32768 <= value <= 32767:
            raise ValueError(f"shift scalar {value} does not fit int16")


@builtin
def vshl(src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector left shift (``ave.hir.vshl``).

    Each lane computes ``src0 << src1`` under the predicate.

    :param src0: Value vector register.
    :type src0: tla.vector
    :param src1: Shift-amount vector register with the same dtype and lane
        count as ``src0``.
    :type src1: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Shifted vector with the same dtype and lane count as ``src0``.
    :rtype: tla.vector

    Supported element types: i8/i16/i32 and u8/u16/u32.  The AVE shift
    lowering has no i64 path and CCE has no i64 vector-shift overload.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if src0.type != src1.type:
        raise ValueError(f"vshl requires same-typed operands, got {src0.type} and {src1.type}")
    sign = _shift_sign(src0, "vshl")
    mode = _check_mode(mode)
    lanes = src0.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_shift("shl", src0.handle, src1.handle, mask.handle, sign,
                                                 _MODE_BUILDER_NAMES[mode])
    return vector(handle, src0.type)


@builtin
def vshr(src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector right shift (``ave.hir.vshr``).

    Each lane computes ``src0 >> src1`` under the predicate.  The AVE
    ``sign`` operand selects arithmetic (signed) or logical (unsigned) right
    shift from the frontend dtype.

    :param src0: Value vector register.
    :type src0: tla.vector
    :param src1: Shift-amount vector register with the same dtype and lane
        count as ``src0``.
    :type src1: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Shifted vector with the same dtype and lane count as ``src0``.
    :rtype: tla.vector

    Supported element types: i8/i16/i32 and u8/u16/u32.  The AVE shift
    lowering has no i64 path and CCE has no i64 vector-shift overload.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if src0.type != src1.type:
        raise ValueError(f"vshr requires same-typed operands, got {src0.type} and {src1.type}")
    sign = _shift_sign(src0, "vshr")
    mode = _check_mode(mode)
    lanes = src0.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_shift("shr", src0.handle, src1.handle, mask.handle, sign,
                                                 _MODE_BUILDER_NAMES[mode])
    return vector(handle, src0.type)


@builtin
def vshls(src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise left shift by a scalar amount (``ave.hir.vshls``).

    Each lane computes ``src << scalar`` under the predicate.

    :param src: Value vector register.
    :type src: tla.vector
    :param scalar: Shift amount as a Python/``tl.constexpr`` integer or a
        scalar tensor.  The value is materialized at the vector element type.
    :type scalar: int, tl.constexpr, or scalar tl.tensor
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Shifted vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    Supported element types: i8/i16/i32 and u8/u16/u32.  Compile-time scalar
    values must fit the CCE int16 shift slot; runtime scalar tensors are not
    range-checked at compile time.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _shift_scalar("shls", src, scalar, mask, mode, _semantic)


@builtin
def vshrs(src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """Right shift each lane by a scalar amount (``ave.hir.vshrs``).

    Signed i8/i16/i32 inputs use arithmetic shift; unsigned u8/u16/u32
    inputs use logical shift. The result preserves the source type.
    ``scalar`` may be a Python/constexpr integer or a scalar tensor of the
    source dtype, and its value must fit the CCE int16 shift slot.
    Runtime scalar values are not range-checked at compile time.

    ``mask=None`` enables every lane. Both ZEROING and the existing MERGING
    compatibility mode produce zero in inactive lanes; no prior destination
    value is preserved.
    """
    return _shift_scalar("shrs", src, scalar, mask, mode, _semantic)


def _shift_scalar(kind, src, scalar, mask, mode, _semantic):
    op = "v" + kind
    _require_vector(src, "src")
    sign = _shift_sign(src, op)
    _check_shift_scalar(scalar)
    tag = _elem_tag(src.dtype)
    scalar_handle = _make_scalar(scalar, src.dtype, tag, op, _semantic)
    mode = _check_mode(mode)
    lanes = src.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_shift_scalar(kind, src.handle, scalar_handle, mask.handle, sign,
                                                        _MODE_BUILDER_NAMES[mode])
    return vector(handle, src.type)


@builtin
def vlrelu(src: vector, alpha, mask: vector = None, _semantic=None) -> vector:
    """
    Leaky ReLU with a scalar slope (``ave.hir.vlrelus``).

    Computes ``dst = src >= 0 ? src : alpha * src`` under the predicate.

    :param src: Value vector register.
    :type src: tla.vector
    :param alpha: Slope for negative lanes, as a Python/``tl.constexpr``
        number or a scalar tensor.  It is materialized at the vector element
        type.
    :type alpha: int, float, tl.constexpr, or scalar tl.tensor
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    Only f16/f32 are supported.  Inactive lanes use zeroing predication.
    """
    _require_vector(src, "src")
    tag = _elem_tag(src.dtype)
    unsigned = _is_unsigned(src.dtype)
    _require_elem_support("vlrelu", tag, unsigned)
    scalar_handle = _make_scalar(alpha, src.dtype, tag, "vlrelu", _semantic)
    lanes = src.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_binary_scalar("lrelus", src.handle, scalar_handle, mask.handle, "zeroing")
    return vector(handle, src.type)


@builtin
def vprelu(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Parametric ReLU with per-lane slopes (``ave.hir.vprelu``).

    Computes ``dst = src0 >= 0 ? src0 : src1 * src0`` under the predicate.

    :param src0: Value vector register.
    :type src0: tla.vector
    :param src1: Per-lane slope vector with the same dtype and lane count as
        ``src0``.
    :type src1: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :return: Vector with the same dtype and lane count as ``src0``.
    :rtype: tla.vector

    Only f16/f32 are supported.  Inactive lanes use zeroing predication.
    """
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if src0.type != src1.type:
        raise ValueError(f"vprelu requires same-typed operands, got {src0.type} and {src1.type}")
    tag = _elem_tag(src0.dtype)
    unsigned = _is_unsigned(src0.dtype)
    _require_elem_support("vprelu", tag, unsigned)
    lanes = src0.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_binary("prelu", src0.handle, src1.handle, mask.handle, "zeroing")
    return vector(handle, src0.type)


@builtin
def vaddc(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """
    Vector add with carry-out (``vaddc``) for i32/u32 registers.

    Returns ``(sum, carry)`` where ``sum = src0 + src1`` (modulo 2**32) and
    ``carry`` is an i1 mask holding the two's-complement carry-out of each
    lane, derived as ``sum <u src0``.  The AVE dialect has no dedicated
    ``vaddc`` op, so the result is always zeroing.
    """
    dtype = str(src0.dtype)
    if dtype not in ("int32", "uint32"):
        raise ValueError(f"vaddc only supports int32/uint32, got {dtype}")
    if src1.dtype != src0.dtype:
        raise TypeError(f"vaddc operands must have the same dtype, "
                        f"got {src0.dtype} and {src1.dtype}")
    lanes = src0.type.lanes
    mask = _mask_for(mask, lanes, _semantic)
    total = _masked_binary("add", src0, src1, mask, MODE.ZEROING, _semantic)
    carry = vcmp(total, src0, mask=mask, op=CMP.ULT, _semantic=_semantic)
    return total, carry


def _carry_operands(src0, src1, mask, name, _semantic):
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    dtype = str(src0.dtype)
    if dtype not in ("int32", "uint32"):
        raise ValueError(f"{name} only supports int32/uint32, got {dtype}")
    if src1.dtype != src0.dtype:
        raise TypeError(f"{name} operands must have the same dtype, "
                        f"got {src0.dtype} and {src1.dtype}")
    lanes = src0.type.lanes
    if lanes != 64:
        raise ValueError(f"{name} requires a full 64-lane register")
    mask = _mask_for(mask, lanes, _semantic)
    return lanes, mask


def _ave_carry(kind, src0, src1, carry, mask, name, _semantic):
    lanes, mask = _carry_operands(src0, src1, mask, name, _semantic)
    if carry is not None:
        _check_mask(carry, lanes)
    # CCE subtraction predicates are carry/no-borrow predicates: vsubcs's
    # carrysrcp is true to suppress the incoming borrow.
    sub = kind == "vsubcs"
    carry_in = None
    if carry is not None:
        carry_in = pnot(carry, _semantic=_semantic) if sub else carry
    dst, carry_out = _semantic.builder.create_simd_ave_carry(
        kind,
        src0.handle,
        src1.handle,
        None if carry_in is None else carry_in.handle,
        mask.handle,
        _is_unsigned(src0.dtype),
    )
    carry_vec = vector(carry_out, vector_type(lanes, tl.int1))
    if sub:
        carry_vec = pnot(carry_vec, mask=mask, _semantic=_semantic)
    return vector(dst, src0.type), carry_vec


@builtin
def vaddcs(src0: vector, src1: vector, carry: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """Add two full 64-lane integer registers with carry-in and carry-out.

    :param src0: full 64-lane ``int32`` or ``uint32`` register
    :param src1: register with the same dtype and lane count
    :param carry: required 64-lane predicate; ``True`` adds one to that lane
    :param mask: optional 64-lane predicate; ``None`` selects all lanes
    :return: ``(sum, carry_out)`` where
        ``sum = src0 + src1 + carry`` modulo 2**32 and ``carry_out`` is the
        unsigned carry-out
    :rtype: tuple[tla.vector, tla.vector]

    Inactive lanes return a zero sum and a false carry-out.
    """
    return _ave_carry("vaddcs", src0, src1, carry, mask, "vaddcs", _semantic)


@builtin
def vsubcs(src0: vector, src1: vector, borrow: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """Subtract two full 64-lane integer registers with borrow-in and borrow-out.

    :param src0: full 64-lane ``int32`` or ``uint32`` register
    :param src1: register with the same dtype and lane count
    :param borrow: required 64-lane predicate; ``True`` subtracts one
    :param mask: optional 64-lane predicate; ``None`` selects all lanes
    :return: ``(diff, borrow_out)`` where
        ``diff = src0 - src1 - borrow`` modulo 2**32 and ``borrow_out`` is the
        unsigned borrow-out
    :rtype: tuple[tla.vector, tla.vector]

    Inactive lanes return a zero difference and a false borrow-out.
    """
    return _ave_carry("vsubcs", src0, src1, borrow, mask, "vsubcs", _semantic)


def _histv2_bin(bin):
    """Normalize and validate the histogram bin window selector (0 or 1)."""
    bin = _unwrap_if_constexpr(bin)
    if type(bin) is not int:
        raise TypeError(f"histogram bin must be a compile-time integer 0 or 1, got {bin!r}")
    if bin not in (0, 1):
        raise ValueError(f"histogram bin must be 0 or 1, got {bin}")
    return bin


def _histv2(kind, acc, src, mask, bin, _semantic):
    """Shared body of ``dhistv2``/``chistv2``.

    ``acc`` holds the 128 current bin counters and is read, not modified: the
    updated counters are returned, following the same value semantics as
    :func:`vmula`. ``bin`` selects the 128-value window: 0 covers [0, 127],
    1 covers [128, 255].
    """
    _require_vector(acc, "acc")
    _require_vector(src, "src")
    if _elem_tag(acc.dtype) != "i16":
        raise TypeError(f"{kind}: acc must be a 16-bit integer vector, got {acc.dtype}")
    if _elem_tag(src.dtype) != "i8":
        raise TypeError(f"{kind}: src must be an 8-bit integer vector, got {src.dtype}")
    if acc.type.lanes != 128:
        raise ValueError(f"{kind}: acc must be a full 128-lane register")
    if src.type.lanes != 256:
        raise ValueError(f"{kind}: src must be a full 256-lane register")
    mask = _mask_for(mask, 256, _semantic)
    handle = _semantic.builder.create_simd_ave_histv2(kind, acc.handle, src.handle, mask.handle, _histv2_bin(bin))
    return vector(handle, acc.type)


@builtin
def dhistv2(acc: vector, src: vector, mask: vector = None, bin: tl.constexpr = 0, _semantic=None) -> vector:
    """Vector frequency histogram (``ave.hir.dhistv2``).

    Returns the accumulator updated with the frequencies of one full register of
    uint8 values: lane ``j`` becomes ``acc[j] + count(active src == 128 * bin + j)``.
    Like the other accumulate ops the operand ``acc`` is only read, so chain the
    result: ``acc = tla.simd.dhistv2(acc, src, mask, bin=0)``.

    :param acc: uint16 accumulator register with 128 bin counters
    :param src: uint8 full register (256 lanes)
    :param mask: optional predicate with one lane per source element; defaults
        to an all-true mask
    :param bin: ``0`` histograms values in [0,127], ``1`` in [128,255]
    :return: the updated accumulator
    :rtype: tla.vector
    """
    return _histv2("dhistv2", acc, src, mask, bin, _semantic)


@builtin
def chistv2(acc: vector, src: vector, mask: vector = None, bin: tl.constexpr = 0, _semantic=None) -> vector:
    """Vector cumulative histogram (``ave.hir.chistv2``).

    Same operand contract as :func:`dhistv2`; lane ``j`` becomes
    ``acc[j] + count(active src <= 128 * bin + j)``. The comparison is not
    restricted to the selected window, so with ``bin = 1`` every source value
    below 128 is counted in each of the 128 counters.

    :param acc: uint16 accumulator register with 128 bin counters
    :param src: uint8 full register (256 lanes)
    :param mask: optional predicate with one lane per source element; defaults
        to an all-true mask
    :param bin: ``0`` uses thresholds in [0,127], ``1`` in [128,255]
    :return: the updated accumulator
    :rtype: tla.vector
    """
    return _histv2("chistv2", acc, src, mask, bin, _semantic)


@builtin
def vcpadd(src: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """Sum adjacent source lanes and write the results to the lower half.

    For a full register with ``N`` lanes, result lane ``j < N/2`` is
    ``src[2*j] + src[2*j+1]`` for active inputs; inactive input lanes
    contribute zero.  The native op always leaves the upper half zero.

    :param src: full ``f16`` (128 lanes) or ``f32`` (64 lanes) register
    :param mask: optional predicate with one lane per source element;
        ``None`` selects all lanes
    :param mode: only ``MODE.ZEROING`` is supported; ``MODE.MERGING`` is
        rejected.  Compose ``tla.simd.vsel`` explicitly to keep values.
    :return: pair sums in the lower half; the upper half is zero
    :rtype: tla.vector
    """
    _require_vector(src, "src")
    tag = _elem_tag(src.dtype)
    if tag not in ("f16", "f32"):
        raise ValueError(f"vcpadd supports f16/f32, got {src.dtype}")
    lanes = _lanes_for(tag)
    if src.type.lanes != lanes:
        raise ValueError("vcpadd requires a full register")
    _check_zeroing_only(mode, "vcpadd")
    mask = _mask_for(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_ave_vcpadd(src.handle, mask.handle)
    return vector(handle, src.type)


@builtin
def vsqz(src: vector, mask: vector, mode: tl.constexpr = SQUEEZE_STORE.STORED, _semantic=None) -> vector:
    """Stable-compact selected source lanes into the lower result lanes.

    Active source values are copied in original order to result lanes
    ``0..count-1``, where ``count`` is the number of active mask lanes.
    Remaining lanes are zero. Supported full-register forms are:
    ``u8/i8`` 256 lanes, ``u16/i16`` 128 lanes, ``u32/i32`` 64 lanes,
    ``f16`` 128 lanes and ``f32`` 64 lanes.

    :param src: full source register to compact
    :param mask: required predicate selecting source lanes
    :param mode: native ``squeeze_store`` selector,
        ``SQUEEZE_STORE.STORED`` (default) or ``SQUEEZE_STORE.NO_STORED``.
        It is forwarded 1:1 to the hardware operand and is not a
        zeroing/merging write mode; both values leave the unused tail lanes
        zero, so the compacted result is identical.
    :return: compacted active values followed by zeros
    :rtype: tla.vector
    """
    _require_vector(src, "src")
    tag = _elem_tag(src.dtype)
    if tag not in ("i8", "i16", "i32", "f16", "f32"):
        raise ValueError("vsqz supports i8/i16/i32/f16/f32 registers")
    lanes = _lanes_for(tag)
    if src.type.lanes != lanes:
        raise ValueError("vsqz requires a full register")
    stored = _resolve_squeeze_store(mode)
    _check_mask(mask, lanes)
    handle = _semantic.builder.create_simd_ave_vsqz(src.handle, mask.handle, stored)
    return vector(handle, src.type)


@builtin
def vusqz(mask: vector, dtype="u32", _semantic=None) -> vector:
    """Return the exclusive prefix count of an active-lane predicate.

    For result lane ``i``, the value is the number of active mask lanes with
    index smaller than ``i``. The result width follows ``dtype``:
    ``u8/i8`` uses 256 lanes, ``u16/i16`` uses 128 lanes, and ``u32/i32``
    uses 64 lanes.

    :param mask: required predicate with one lane per result element
    :param dtype: result element dtype; signed or unsigned 8/16/32-bit integer
    :return: exclusive prefix counts; signed results use the same bit pattern
    :rtype: tla.vector
    """
    tag, dtype = _resolve_element_dtype(dtype)
    if tag not in ("i8", "i16", "i32"):
        raise ValueError("vusqz requires an 8/16/32-bit integer dtype")
    lanes = _lanes_for(tag)
    _check_mask(mask, lanes)
    handle = _semantic.builder.create_simd_ave_vusqz(mask.handle, tag, lanes)
    return vector(handle, vector_type(lanes, dtype))


@builtin
def vsubc(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """
    Vector subtract with borrow-out (``vsubc``) for i32/u32 registers.

    Returns ``(diff, borrow)`` where ``diff = src0 - src1`` (modulo 2**32) and
    ``borrow`` is an i1 mask holding the two's-complement borrow-out of each
    lane, derived as ``src0 <u src1``.  The AVE dialect has no dedicated
    ``vsubc`` op, so this is composed from a masked ``ave.hir.vsub`` and an
    unsigned ``ave.hir.vcmp``; the result is always zeroing.

    Both operands must be full 64-lane ``int32`` or ``uint32`` registers with
    the same dtype.  Inactive lanes produce a zero difference and a false
    borrow.

    :param src0: Minuend vector register.
    :type src0: tla.vector
    :param src1: Subtrahend vector register with the same dtype.
    :type src1: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true mask.
    :type mask: tla.vector or None
    :return: ``(diff, borrow)`` vector pair; ``borrow`` is an i1 mask.
    :rtype: tuple[tla.vector, tla.vector]
    """
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    dtype = str(src0.dtype)
    if dtype not in ("int32", "uint32"):
        raise ValueError(f"vsubc only supports int32/uint32, got {dtype}")
    if src1.dtype != src0.dtype:
        raise TypeError(f"vsubc operands must have the same dtype, "
                        f"got {src0.dtype} and {src1.dtype}")
    lanes = src0.type.lanes
    if lanes != 64:
        raise ValueError(f"vsubc requires a full 64-lane register, got {lanes}")
    mask = _mask_for(mask, lanes, _semantic)
    diff = _masked_binary("sub", src0, src1, mask, MODE.ZEROING, _semantic)
    borrow = vcmp(src0, src1, mask=mask, op=CMP.ULT, _semantic=_semantic)
    return diff, borrow


@builtin
def vdiv(src0, src1, mask=None, mode=MODE.ZEROING, precision=None, _semantic=None) -> vector:
    """
    Elementwise vector divide (``ave.hir.vdiv``).

    Unsigned integer operands select the unsigned library form through the
    op's ``cast`` attribute (``cast = #hivm.cast<cast_unsigned>``); signed and
    floating point operands keep the default signed cast.

    :param src0: dividend vector register
    :param src1: divisor vector register, same type as ``src0``
    :param mask: predicate vector; defaults to an all-true ``pge <ALL>`` mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    :param precision: ``None`` or ``PRECISION.FTZ_TRUE`` keep the hardware SFU
        instruction.  ``PRECISION.EXACT`` / ``PRECISION.VDIV_0ULP_FTZ_TRUE``
        select the real high-precision AVE op (``ave.hir.vdivfhp``, VFDivFHPOp),
        whose pinned regbase lowering is TileLang's 0ULP ``vdiv_0ulp_ftz_true``
        sequence; it is f32-only, matching TileLang, and f16 raises
        ``ValueError``.  Only ``tla.simd.PRECISION`` members are accepted (plain
        strings are rejected).  The caller mask is forwarded unchanged.  Note
        this differs from TileLang,
        where ``precision=None`` follows the global fast-math flag; TLA has no
        such flag and always emits the hardware instruction.
    :return: vector register, same type as ``src0``
    Inactive lanes are ``+0`` for both modes (there is no dst to preserve):
    ZEROING relies on the masked AVE op, MERGING explicitly selects a ``+0``
    merge source in the C++ builder.  For unsigned 16/32-bit operands with a
    caller-supplied mask, ZEROING additionally appends an explicit masked
    select because the underlying software division sequence does not zero
    inactive lanes by itself; MERGING reuses its builder-side merge select
    instead of stacking a second one.
    Supported element types: f16/f32/i16/i32/i64 (u16/u32/u64).
    """
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if src0.type != src1.type:
        raise ValueError(f"vdiv requires same-typed operands, "
                         f"got {src0.type} and {src1.type}")
    mode = _check_mode(mode)
    mode_name = _MODE_BUILDER_NAMES[mode]
    precise = _normalize_precision(precision, "vdiv")
    tag = _elem_tag(src0.dtype)
    unsigned = _is_unsigned(src0.dtype)
    _require_elem_support("vdiv", tag, unsigned)
    lanes = src0.shape[0]
    explicit_mask = mask is not None
    mask = _resolve_mask(mask, lanes, _semantic)
    if precise == "exact":
        # VFDivFHPOp has a float-only library wrapper, the same restriction as
        # TileLang's fp32-only precise path.  Reject other dtypes before the
        # builder so the failure is a clear ValueError, not a missing symbol.
        if tag != "f32":
            raise ValueError(f"vdiv: precision={precision!r} requires float32 operands "
                             f"(got {src0.dtype}); non-fp32 always uses the hardware instruction")
        handle = _semantic.builder.create_simd_binary("divfhp", src0.handle, src1.handle, mask.handle, mode_name)
        return vector(handle, src0.type)
    kind = "divu" if unsigned else "div"
    handle = _semantic.builder.create_simd_binary(kind, src0.handle, src1.handle, mask.handle, mode_name)
    res = vector(handle, src0.type)
    # The 16/32-bit unsigned division software sequence computes its quotient
    # under PAT_ALL and returns it unchanged for MODE_ZEROING, so inactive lanes
    # are not guaranteed to be zero.  Make the ZEROING inactive lanes explicit
    # when the caller supplied a mask (no select for the default all-true mask).
    # MERGING is not handled here: the C++ builder already appends its
    # zero-init + vsel merge for that mode, and adding a second select here
    # would duplicate the same predicate/zero pair.
    if mode == MODE.ZEROING and explicit_mask and unsigned and tag in ("i16", "i32"):
        zero = vxor(src0, src0, _semantic=_semantic)
        res = vsel(mask, res, zero, _semantic=_semantic)
    return res


def _minmax(op, signed_kind, unsigned_kind, src0, src1, mask, mode, _semantic):
    """Shared body of vmax/vmin: float/signed -> VFMax/VFMin, unsigned -> U op."""
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if src0.type != src1.type:
        raise ValueError(f"{op} requires same-typed operands, "
                         f"got {src0.type} and {src1.type}")
    mode = _check_mode(mode)
    tag = _elem_tag(src0.dtype)
    unsigned = _is_unsigned(src0.dtype)
    _require_elem_support(op, tag, unsigned)
    lanes = src0.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    kind = unsigned_kind if unsigned else signed_kind
    handle = _semantic.builder.create_simd_binary(kind, src0.handle, src1.handle, mask.handle,
                                                  _MODE_BUILDER_NAMES[mode])
    return vector(handle, src0.type)


@builtin
def vmax(src0, src1, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector maximum (``ave.hir.vmax``).

    Floating point and signed integers use ``ave.hir.vmax``; unsigned integers
    use ``ave.hir.vumax`` so the comparison is not silently signed.

    :param mask: predicate vector; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    Inactive lanes are ``+0`` for both modes: ZEROING relies on the masked AVE
    op, MERGING explicitly selects a ``+0`` merge source in the C++ builder.
    Supported element types: f16/bf16/f32/i8/i16/i32/i64 (u8/u16/u32/u64).
    """
    return _minmax("vmax", "max", "umax", src0, src1, mask, mode, _semantic)


@builtin
def vmin(src0, src1, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector minimum (``ave.hir.vmin``).

    Floating point and signed integers use ``ave.hir.vmin``; unsigned integers
    use ``ave.hir.vumin``.

    :param mask: predicate vector; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    Inactive lanes are ``+0`` for both modes: ZEROING relies on the masked AVE
    op, MERGING explicitly selects a ``+0`` merge source in the C++ builder.
    Supported element types: f16/bf16/f32/i8/i16/i32/i64 (u8/u16/u32/u64).
    """
    return _minmax("vmin", "min", "umin", src0, src1, mask, mode, _semantic)


@builtin
def vmaxs(src0, scalar, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Vector-vs-scalar maximum (``ave.hir.vmaxs`` / ``ave.hir.vumaxs``).

    The scalar operand must have exactly the vector's element type; it is
    either a constexpr number or a same-typed scalar tensor.  Constexpr
    integers are materialized with an exact integer constant (no Python double
    round-trip), so i64 values above 2**53 stay exact.  Unsigned 64-bit
    constexprs are passed as the equivalent two's-complement i64 bits, so the
    whole ``[0, 2**64)`` range is accepted (and out-of-range values raise
    ``ValueError``).

    :param scalar: constexpr number or scalar tensor, element type of ``src0``
    :param mask: predicate vector; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` appends ``vsel(mask, result, src0)`` so inactive
        lanes retain their original ``src0`` values. ZEROING leaves inactive
        lanes zero; because the 64-bit fallback ignores its mask, i64/u64 with
        an explicit mask additionally select zero.
    Supported element types: f16/f32/i8/i16/i32/i64 (u8/u16/u32/u64); the AVE
    vector-scalar contract has no bf16/f8 scalar slot.
    """
    _require_vector(src0, "src0")
    mode = _check_mode(mode)
    tag = _elem_tag(src0.dtype)
    unsigned = _is_unsigned(src0.dtype)
    _require_elem_support("vmaxs", tag, unsigned)
    lanes = src0.shape[0]
    explicit_mask = mask is not None
    mask = _resolve_mask(mask, lanes, _semantic)
    scalar_handle = _make_scalar(scalar, src0.dtype, tag, "vmaxs", _semantic)
    kind = "umaxs" if unsigned else "maxs"
    handle = _semantic.builder.create_simd_binary_scalar(kind, src0.handle, scalar_handle, mask.handle,
                                                         _MODE_BUILDER_NAMES[MODE.ZEROING])
    result = vector(handle, src0.type)
    if mode is MODE.ZEROING and tag == "i64" and explicit_mask:
        # The 64-bit integer fallback ignores its mask, so restore ZEROING here.
        # TODO: remove this workaround once AVE i64 mask support is correct.
        zero_scalar = _semantic.builder.create_simd_scalar_int(tag, 0)
        zero_handle = _semantic.builder.create_simd_vsplat(zero_scalar, tag, lanes)
        zero = vector(zero_handle, src0.type)
        return vsel(mask, result, zero, _semantic=_semantic)
    return _merge_inactive(result, mask, src0, mode, _semantic)


@builtin
def vexp(src, mask=None, mode=MODE.ZEROING, precision=None, _semantic=None) -> vector:
    """
    Elementwise natural exponential (``ave.hir.vexp``).

    :param mask: predicate vector; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    :param precision: ``None`` / ``PRECISION.FTZ_TRUE`` keep the hardware SFU
        instruction; any other member is rejected.  TileLang's FTZ-false tier
        (``vexp_1ulp_ftz_false``, ``exp(x/2)**2`` with a boundary select) has no
        committed AVE lowering, so it is not exposed as a ``PRECISION`` member
        rather than being accepted and rejected later.
    Inactive lanes are ``+0`` for both modes: ZEROING relies on the masked AVE
    op, MERGING explicitly selects a ``+0`` merge source in the C++ builder.
    Supported element types: f16/f32 (VFExpOp has no other lowering).
    """
    _require_vector(src, "src")
    mode = _check_mode(mode)
    _normalize_precision(precision, "vexp")
    tag = _elem_tag(src.dtype)
    _require_elem_support("vexp", tag, _is_unsigned(src.dtype))
    lanes = src.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_unary("exp", src.handle, mask.handle, _MODE_BUILDER_NAMES[mode])
    return vector(handle, src.type)


@builtin
def vdup(scalar, dtype, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Masked scalar broadcast: broadcast ``scalar`` to a full register
    (``ave.hir.broadcast``, the masked ``vdups`` form).

    Register width is ``2048 // elem_bits`` lanes for the supported
    8/16/32-bit elements (a full i64 register would be 4096 bits / 64 lanes,
    but i64 is rejected below).

    :param scalar: constexpr number or scalar tensor of type ``dtype``
    :param dtype: target element dtype, ``tl.dtype`` object or a dtype name
        accepted by :func:`_resolve_element_dtype` (canonical Triton names and
        the TLA ``i8``/``i32``/``f16``/``u32`` short spellings)
    :param mask: predicate vector; defaults to an all-true mask of ``lanes``
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    Inactive lanes are ``+0`` for both modes: ZEROING relies on the masked AVE
    op, MERGING explicitly selects a ``+0`` merge source in the C++ builder.
    Supported element types: i8/i16/i32/bf16/f16/f32/fp8e4nv (u8/u16/u32).
    i64/u64 are rejected: the VdupsZ intrinsic is 8/16/32-bit only, and the
    64-bit library fallback (``_mlir_ciface_vdups_int64_t``) drops the
    predicate and would silently ignore a mask.
    """
    mode = _check_mode(mode)
    tag, dtype_obj = _resolve_element_dtype(dtype)
    unsigned = _is_unsigned(dtype_obj)
    _require_elem_support("vdup", tag, unsigned)
    lanes = _lanes_for(tag)
    mask = _resolve_mask(mask, lanes, _semantic)
    scalar_handle = _make_scalar(scalar, dtype_obj, tag, "vdup", _semantic)
    handle = _semantic.builder.create_simd_vdup(scalar_handle, tag, lanes, mask.handle, _MODE_BUILDER_NAMES[mode])
    return vector(handle, vector_type(lanes, dtype_obj))


@builtin
def vdups(scalar, dtype, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Masked scalar broadcast (``ave.hir.broadcast`` -> ``vdups.z``).

    Alias of :func:`vdup`: the AVE/CCE intrinsic is named ``vdups``, while the
    TileLang-facing spelling has historically been ``vdup``.  Element support,
    lane count, mask handling and mode semantics are identical to :func:`vdup`.
    """
    return vdup(scalar, dtype, mask=mask, mode=mode, _semantic=_semantic)


@builtin
def vdupv(src, mask=None, pos=POS.LOWEST, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Broadcast one lane of ``src`` to the full register.

    Lowers to ``ave.hir.vector_broadcast``: ``pos=POS.LOWEST`` selects lane 0
    (``vdup.z``), ``pos=POS.HIGHEST`` selects the last lane (``vdupm.z``).
    This is a single-lane broadcast, not a half-register copy.

    :param src: source vector register
    :param mask: predicate vector; defaults to an all-true mask of ``src`` lanes
    :param pos: ``POS.LOWEST`` / ``POS.HIGHEST``
    :param mode: ``MODE.ZEROING`` emits the bare masked broadcast;
        ``MODE.MERGING`` emits it plus an ``ave.hir.vsel`` that merges a
        same-typed ``+0`` SSA vector into the inactive lanes.  MERGING is not
        CANN's native dst-preserving predicate (see :class:`MODE`)
    Supported element types: the same set as :func:`vdup` plus i64/u64.
    Unlike the masked scalar ``vdups`` path (whose 64-bit wrapper drops the
    predicate), ``vector_broadcast`` has a real 64-lane library entry
    (``_mlir_ciface_vdup_int64_t`` -> ``ave_vdup_i64``) that forwards the
    predicate and the lowest/highest selector.  i64 and u64 therefore share
    the same 64-lane ``vector<64xi64>`` / ``vector<64xi1>`` ABI; prefix,
    all-false and arbitrary masks were verified with the local simulator.
    """
    _require_vector(src, "src")
    mode = _check_mode(mode)
    tag = _elem_tag(src.dtype)
    _require_elem_support("vdupv", tag, _is_unsigned(src.dtype))
    lanes = src.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    low = _resolve_pos(pos)
    handle = _semantic.builder.create_simd_vbroadcast(src.handle, mask.handle, low, _MODE_BUILDER_NAMES[mode])
    return vector(handle, src.type)


@builtin
def vxor(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise bitwise XOR (``ave.hir.vxor``).

    Each active lane computes ``lhs ^ rhs`` on the raw element bit pattern.
    Both operands must have the same dtype and lane count.  No broadcasting
    or implicit dtype conversion is performed.

    :param lhs: First vector register.
    :type lhs: tla.vector
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: XOR result with the same dtype and lane count as the inputs.
    :rtype: tla.vector

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Floating-point operands are
    XORed as bit patterns, not as floating-point logical values.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _masked_binary("xor", lhs, rhs, mask, mode, _semantic)


@builtin
def vsub(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector subtract (``ave.hir.vsub``).

    Each active lane computes ``lhs - rhs``.  Both operands must have the same
    dtype and lane count.  No broadcasting or implicit dtype conversion is
    performed.

    :param lhs: Minuend vector register.
    :type lhs: tla.vector
    :param rhs: Subtrahend vector register with the same dtype and lane count
        as ``lhs``.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Difference vector with the same dtype and lane count as the
        inputs.
    :rtype: tla.vector

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Integer results wrap modulo the
    element width; unsigned operands use their raw two's-complement bit
    pattern.  The i64/u64 vector forms are not wired into this lowering path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes or ``lhs`` on inactive lanes.
    """
    return _masked_binary("sub", lhs, rhs, mask, mode, _semantic)


@builtin
def vabsdif(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Fused absolute difference (``ave.hir.vabs_diff``).

    Computes ``abs(lhs - rhs)`` in one instruction.  Both operands must have
    the same dtype and lane count.  This op performs no broadcasting and no
    implicit dtype conversion.

    Supported element types: f16/f32.  Full-register lane counts are 128 and
    64 respectively.  The AVE dialect also has integer absolute-difference
    intrinsics, but they are not wired into the current TLA lowering.

    :param lhs: Minuend vector register.
    :type lhs: tla.vector
    :param rhs: Subtrahend vector register with the same dtype and lane count.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as the inputs.
    :rtype: tla.vector
    """
    return _binary_op("vabsdif", "absdiff", lhs, rhs, _semantic, mask=mask, mode=mode)


@builtin
def vexpdif(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Fused exponential difference (``ave.hir.vexpdif``).

    Computes ``exp(lhs - rhs)`` in one instruction.  Both operands must have
    the same dtype and lane count.  This op performs no broadcasting and no
    implicit dtype conversion.

    Supported element types: f32 in the validated TLA contract.  The AVE TD,
    intrinsic lowering and CCE stub also list f16, but the f16 simulator path
    is not part of the current stable test contract.  f32 uses 64 lanes;
    f16, when used, uses 128 lanes.

    :param lhs: First vector register.
    :type lhs: tla.vector
    :param rhs: Second vector register with the same dtype and lane count.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as the inputs.
    :rtype: tla.vector

    .. note::
        ``vexpdif`` is the fused ``exp(lhs - rhs)`` instruction.  Do not
        assume it is interchangeable with ``vexp(lhs - rhs)`` for all
        precisions; the fused instruction has its own hardware rounding.
    """
    return _binary_op("vexpdif", "expdif", lhs, rhs, _semantic, mask=mask, mode=mode)


@builtin
def vor(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise bitwise OR (``ave.hir.vor``).

    Each active lane computes ``lhs | rhs`` on the raw element bit pattern.
    Both operands must have the same dtype and lane count.  No broadcasting
    or implicit dtype conversion is performed.

    :param lhs: First vector register.
    :type lhs: tla.vector
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: OR result with the same dtype and lane count as the inputs.
    :rtype: tla.vector

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Floating-point operands are
    ORed as bit patterns, not as floating-point logical values.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _masked_binary("or", lhs, rhs, mask, mode, _semantic)


@builtin
def vand(src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise bitwise AND (``ave.hir.vand``).

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src0`` there (see :class:`MODE`)
    """
    mask = _resolve_mask(mask, src0.shape[0], _semantic)
    res = _masked_binary("and", src0, src1, mask, MODE.ZEROING, _semantic)
    return _merge_inactive(res, mask, src0, mode, _semantic)


@builtin
def vmuls(src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector-scalar multiply (``ave.hir.vmuls``).

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src`` there (see :class:`MODE`)
    """
    _require_vector(src, "src")
    lanes = src.type.lanes
    scalar_handle = _scalar_handle(src, scalar, _semantic)
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_binary_scalar("muls", src.handle, scalar_handle, mask.handle,
                                                         _MODE_BUILDER_NAMES[MODE.ZEROING])
    return _merge_inactive(vector(handle, src.type), mask, src, mode, _semantic)


@builtin
def vmula(acc: vector, src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING,
          _semantic=None) -> vector:
    """
    Vector multiply-accumulate (``ave.hir.vmula``): ``acc + src0 * src1``.

    :param acc: accumulator vector register
    :param src0: first product operand
    :param src1: second product operand (same type as ``acc``)
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``acc`` there -- exactly CANN's dst-preserving
        predicate for an accumulator destination (see :class:`MODE`)
    """
    return _fma_accumulate("mula", acc, src0, src1, mask, mode, _semantic)


@builtin
def vmadd(acc: vector, src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING,
          _semantic=None) -> vector:
    """
    Vector multiply-add (``ave.hir.vmula``): ``acc + src0 * src1``.

    TileLang-facing alias of :func:`vmula`; both lower to the same
    ``ave.hir.vmula`` meta-op, and ``MODE.MERGING`` keeps ``acc`` on the
    inactive lanes.
    """
    return _fma_accumulate("mula", acc, src0, src1, mask, mode, _semantic)


@builtin
def vaxpy(acc: vector, src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING,
          _semantic=None) -> vector:
    """
    Vector AXPY (``acc + scalar * src``), composed as an unmasked
    ``vmuls`` followed by a masked ``vadd``.

    :param acc: accumulator vector register
    :param src: source vector register (same type as ``acc``)
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``acc`` there, via the merge select on the
        final ``vadd`` (see :class:`MODE`)
    """
    _require_vector(acc, "acc")
    _require_vector(src, "src")
    if acc.type != src.type:
        raise ValueError(f"vaxpy requires same-typed operands, "
                         f"got {acc.type} and {src.type}")
    mask = _resolve_mask(mask, acc.shape[0], _semantic)
    prod = vmuls(src, scalar, _semantic=_semantic)
    res = vadd(acc, prod, mask=mask, _semantic=_semantic)
    return _merge_inactive(res, mask, acc, mode, _semantic)


@builtin
def vln(src: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise natural logarithm (``ave.hir.vln``) for f16/f32 registers.
    ``MODE.MERGING`` keeps ``src`` on the inactive lanes.

    :param src: source vector register
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src`` there (see :class:`MODE`)
    """
    _require_vector(src, "src")
    mode = _check_mode(mode)
    tag = _elem_tag(src.dtype)
    if tag not in ("f16", "f32"):
        raise ValueError(f"vln does not support {src.dtype} registers")
    lanes = src.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_unary("ln", src.handle, mask.handle, _MODE_BUILDER_NAMES[MODE.ZEROING])
    return _merge_inactive(vector(handle, src.type), mask, src, mode, _semantic)


def _preg_binary(kind, name, lhs, rhs, mask, _semantic):
    """Shared body of the predicate binary ops (``ave.hir.preg.*``)."""
    _require_vector(lhs, "lhs")
    _require_vector(rhs, "rhs")
    if lhs.type != rhs.type:
        raise ValueError(f"{name} requires same-typed operands, "
                         f"got {lhs.type} and {rhs.type}")
    if str(lhs.dtype) != "int1":
        raise TypeError(f"{name} operates on predicate registers, got {lhs.dtype}")
    lanes = lhs.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_preg_binary(kind, lhs.handle, rhs.handle, mask.handle)
    return vector(handle, lhs.type)


@builtin
def pand(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Predicate AND (``ave.hir.preg.and``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    :param mask: gating predicate; defaults to an all-true mask
    """
    return _preg_binary("and", "pand", src0, src1, mask, _semantic)


@builtin
def por(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Predicate OR (``ave.hir.preg.or``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    :param mask: gating predicate; defaults to an all-true mask
    """
    return _preg_binary("or", "por", src0, src1, mask, _semantic)


@builtin
def pxor(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Predicate XOR (``ave.hir.preg.xor``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    :param mask: gating predicate; defaults to an all-true mask
    """
    return _preg_binary("xor", "pxor", src0, src1, mask, _semantic)


@builtin
def pnot(src: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Predicate NOT (``ave.hir.preg.not``) on i1 registers.

    :param src: source predicate register
    :param mask: gating predicate; defaults to an all-true mask
    """
    _require_vector(src, "src")
    if str(src.dtype) != "int1":
        raise TypeError(f"pnot operates on predicate registers, got {src.dtype}")
    lanes = src.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_preg_unary("not", src.handle, mask.handle)
    return vector(handle, src.type)


@builtin
def psel(src0: vector, src1: vector, mask: vector, _semantic=None) -> vector:
    """
    Predicate select (``ave.hir.vsel`` over i1 registers): per lane
    ``mask ? src0 : src1``.

    :param src0: predicate chosen where ``mask`` is true
    :param src1: predicate chosen where ``mask`` is false
    :param mask: selector predicate register
    """
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if src0.type != src1.type:
        raise ValueError(f"psel requires same-typed operands, "
                         f"got {src0.type} and {src1.type}")
    if str(src0.dtype) != "int1":
        raise TypeError(f"psel operates on predicate registers, got {src0.dtype}")
    _check_mask(mask, src0.type.lanes)
    handle = _semantic.builder.create_simd_vsel(mask.handle, src0.handle, src1.handle)
    return vector(handle, src0.type)


@builtin
def vcmps(src: vector, scalar, mask: vector = None, op: tl.constexpr = CMP.LT, _semantic=None) -> vector:
    """
    Elementwise vector-scalar compare returning an i1 mask, composed as a
    scalar broadcast followed by ``vcmp``.

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mask: predicate register; defaults to an all-true mask
    :param op: ``CMP`` value (EQ/NE/GT/GE/LT/LE plus unsigned variants)
    """
    _require_vector(src, "src")
    bc = vdup(scalar, src.dtype, _semantic=_semantic)
    return vcmp(src, bc, mask=mask, op=op, _semantic=_semantic)


@builtin
def tail_mask(value, width: tl.constexpr = 32, _semantic=None) -> vector:
    """
    Dynamic prefix predicate (TileLang ``update_mask``): lanes ``[0, value)``
    are true, the rest false.  Composed as ``vci(0) ULT broadcast(value)``
    over a 64-lane i32 register.

    :param value: number of leading true lanes; compile-time int or scalar
        int32 tensor
    :param width: element width of the guarded register; only 32 (the
        64-lane i32 register) is currently supported
    """
    width = _unwrap_if_constexpr(width)
    if width != 32:
        raise ValueError(f"tail_mask currently supports width=32 only, got {width}")
    idx = vci(0, _semantic=_semantic)
    bc = vdup(value, tl.int32, _semantic=_semantic)
    return vcmp(idx, bc, op=CMP.ULT, _semantic=_semantic)


@builtin
def vmull(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """
    Widening multiply (``ave.hir.mull``): the full-precision product
    ``src0 * src1`` returned as ``(low, high)`` halves carried in registers
    of the operand type.

    For i32 operands the 64-bit signed product is split into the low 32 and
    high 32 bits, both in i32 registers.

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mask: predicate register; defaults to an all-true mask
    """
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if src0.type != src1.type:
        raise ValueError(f"vmull requires same-typed operands, "
                         f"got {src0.type} and {src1.type}")
    tag = _elem_tag(src0.dtype)
    if tag not in ("i32", "u32"):
        raise ValueError(f"vmull supports int32/uint32 registers, got {src0.dtype}")
    lanes = src0.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    low, high = _semantic.builder.create_simd_vmull(src0.handle, src1.handle, mask.handle)
    return vector(low, src0.type), vector(high, src0.type)


_FLOAT_TAGS = frozenset(("bf16", "f16", "f32", "fp8e4nv", "fp8e5"))

_UNSIGNED_SPELLINGS = frozenset(("uint8", "uint16", "uint32", "uint64", "u8", "u16", "u32", "u64"))


class ROUND:
    """Rounding modes for :func:`vcvt` (hivm RoundMode spellings).

    ``R`` nearest-ties-even, ``A`` nearest-ties-away, ``F`` floor,
    ``C`` ceil, ``Z`` toward zero, ``O`` round to odd.
    """
    R = "rint"
    A = "round"
    F = "floor"
    C = "ceil"
    Z = "trunc"
    O = "odd"


_ROUND_MODES = frozenset(("rint", "round", "floor", "ceil", "trunc", "odd", "truncwithoverflow"))


class PART:
    """Sub-register selector for width-changing conversions."""
    EVEN = "part_even"
    ODD = "part_odd"
    LOWER = "lower"
    HIGHER = "higher"


class PAT:
    """Predicate patterns for :func:`pset` (``ave.hir.pge`` pattern set)."""
    ALL = "ALL"
    VL1 = "VL1"
    VL2 = "VL2"
    VL3 = "VL3"
    VL4 = "VL4"
    VL8 = "VL8"
    VL16 = "VL16"
    VL32 = "VL32"
    VL64 = "VL64"
    VL128 = "VL128"
    M3 = "M3"
    M4 = "M4"
    H = "H"
    Q = "Q"
    ALLF = "ALLF"


_PGE_PATTERNS = frozenset(
    ("ALL", "VL1", "VL2", "VL3", "VL4", "VL8", "VL16", "VL32", "VL64", "VL128", "M3", "M4", "H", "Q", "ALLF"))


@builtin
def pset(elem_width: tl.constexpr, dist: tl.constexpr = PAT.ALL, _semantic=None) -> vector:
    """
    Predicate register set by pattern (``ave.hir.pge <pattern>``).

    :param elem_width: element width (8/16/32/64) of the guarded register;
        the predicate has ``2048 // elem_width`` lanes
    :param dist: :class:`PAT` pattern (or its spelling), e.g. ``PAT.ALL``,
        ``PAT.VL32``, ``PAT.H``, ``PAT.M4``, ``PAT.ALLF``
    """
    elem_width = _unwrap_if_constexpr(elem_width)
    if elem_width not in (8, 16, 32, 64):
        raise ValueError(f"elem_width must be one of 8/16/32/64, got {elem_width}")
    lanes = 2048 // int(elem_width)
    pattern = str(_unwrap_if_constexpr(dist)).upper()
    if pattern not in _PGE_PATTERNS:
        raise ValueError(f"unknown predicate pattern {dist!r}; expected one of {sorted(_PGE_PATTERNS)}")
    ty = vector_type(lanes, tl.int1)
    handle = _semantic.builder.create_simd_pge(pattern, lanes)
    return vector(handle, ty)


def _check_integer_conversion_part(op, src_tag, out_tag, part, pp):
    if pp not in ("pp0", "pp1", "pp2", "pp3"):
        raise ValueError(f"{op} pp must be pp0/pp1/pp2/pp3")
    if {src_tag, out_tag} == {"i8", "i32"}:
        if part != PART.EVEN:
            raise ValueError(f"{op} between 8 and 32 bits selects lanes with pp only")
    elif pp != "pp0":
        raise ValueError(f"{op} pp is only available between 8 and 32 bits")
    elif "i64" in (src_tag, out_tag) and part != PART.EVEN:
        raise ValueError(f"{op} between 32 and 64 bits requires PART.EVEN")


def _zero_inactive(value, mask, _semantic):
    zero = vxor(value, value, _semantic=_semantic)
    return vsel(mask, value, zero, _semantic=_semantic)


@builtin
def vunpack(src: vector, target_dtype, mask=None, part=PART.EVEN, pp="pp0", signed=False, mode=MODE.ZEROING,
            _semantic=None) -> vector:
    """Widen selected integer lanes to a full register through AVE extension.

    For 8->16 and 16->32 bit registers,
    EVEN/ODD selects src[0::2]/src[1::2]. For 8->32, ppN selects src[N::4]
    and part must remain EVEN. 32->64 widens all 64 lanes into two registers
    and requires the default EVEN and pp0. ``signed`` chooses sign or zero extension
    independently of the source and result integer dtype signedness.

    The mask describes output lanes. Both modes produce zero inactive
    results; preserve an old destination with an explicit vsel. Extension
    uses an all-true source predicate. With a mask, select on the 32-bit
    input for 32->64 and on the result for all other conversions.
    """
    _require_vector(src, "src")
    target_dtype = _unwrap_if_constexpr(target_dtype)
    if not isinstance(target_dtype, tl.dtype):
        raise TypeError("vunpack target_dtype must be a tl.dtype")
    src_tag, out_tag = _elem_tag(src.dtype), _elem_tag(target_dtype)
    if (src_tag, out_tag) not in (("i8", "i16"), ("i16", "i32"), ("i8", "i32"), ("i32", "i64")):
        raise ValueError("vunpack supports integer 8->16, 16->32, 8->32 and 32->64 conversions")
    if src.type.lanes != _lanes_for(src_tag):
        raise ValueError("vunpack requires a full source register")
    signed = _unwrap_if_constexpr(signed)
    if type(signed) is not bool:
        raise ValueError("vunpack signed must be a compile-time bool")
    part = ss.check_part(_unwrap_if_constexpr(part))
    pp = _unwrap_if_constexpr(pp)
    _check_integer_conversion_part("vunpack", src_tag, out_tag, part, pp)
    _check_mode(mode)
    lanes = _lanes_for(out_tag)
    mask = _unwrap_if_constexpr(mask)
    if mask is not None:
        _check_mask(mask, lanes)
        if out_tag == "i64":
            # Both sides have 64 lanes. The library cast ignores its predicate.
            src = _zero_inactive(src, mask, _semantic)
    handle = _semantic.builder.create_simd_vunpack(src.handle, out_tag, part, pp, signed)
    result = vector(handle, vector_type(lanes, target_dtype))
    if mask is not None and out_tag != "i64":
        result = _zero_inactive(result, mask, _semantic)
    return result


def _narrow_integer(src, target_dtype, mask, part, pp, sat, rounding, _semantic):
    src_tag, out_tag = _elem_tag(src.dtype), _elem_tag(target_dtype)
    if (src_tag, out_tag) not in (("i16", "i8"), ("i32", "i8"), ("i32", "i16"), ("i64", "i32")):
        raise ValueError("integer vcvt supports 16->8, 32->8, 32->16 and 64->32; use vunpack for widening")
    if src.type.lanes != _lanes_for(src_tag):
        raise ValueError("integer vcvt requires a full source register")
    if rounding != ROUND.R:
        raise ValueError("integer vcvt has no rounding mode; leave round at ROUND.R")
    if type(sat) is not bool:
        raise ValueError("integer vcvt sat must be a compile-time bool")
    _check_integer_conversion_part("vcvt", src_tag, out_tag, part, pp)
    predicate = _resolve_mask(mask, src.type.lanes, _semantic)
    src_unsigned = _is_unsigned(src.dtype)
    dst_unsigned = _is_unsigned(target_dtype)
    if sat and target_dtype == tl.int8:
        # VCVTII has only u8 destinations. Clamp in the source domain, then
        # keep the low byte so that negative values retain their sign bit.
        if not src_unsigned:
            src = vmaxs(src, -128, _semantic=_semantic)
        src = vmins(src, 127, _semantic=_semantic)
    if src_tag != "i64" and (not sat or (target_dtype == tl.int8 and not src_unsigned)):
        # CTRL[60] can force saturation even for sat=False. Present the low
        # bits as a value in the unsigned destination range without modifying
        # kernel-wide control state. The 64->32 library already extracts them.
        low = vdup((1 << _ELEM_SPECS[out_tag]) - 1, src.dtype, _semantic=_semantic)
        src = vand(src, low, _semantic=_semantic)
        if out_tag == "i16":
            dst_unsigned = True
    uni = ("ui" if src_unsigned else "si") + "2" + ("ui" if dst_unsigned else "si")
    handle = _semantic.builder.create_simd_vtrunci(src.handle, predicate.handle, out_tag, part, pp, sat, uni)
    result = vector(handle, vector_type(_lanes_for(out_tag), target_dtype))
    if src_tag == "i64" and mask is not None:
        # The 64->32 library cast can discard its mask, but preserves lane order.
        result = _zero_inactive(result, mask, _semantic)
    return result


@builtin
def vcvt(src: vector, target_dtype, mask: vector = None, round: tl.constexpr = ROUND.R, sat: tl.constexpr = True,
         part: tl.constexpr = PART.EVEN, mode: tl.constexpr = MODE.ZEROING, pp: tl.constexpr = "pp0",
         _semantic=None) -> vector:
    """
    Elementwise dtype conversion selected by the source/target dtypes:

    * fp -> narrower fp: ``ave.hir.vtruncf`` (lane count grows)
    * fp16 -> bf16: 128 lanes on Ascend950, ROUND.R and PART.EVEN only
    * fp -> wider fp: ``ave.hir.vextf`` (lane count shrinks)
    * int -> fp: ``ave.hir.vcasti``-family (``s2f``/``u2f`` by signedness)
    * fp -> int: ``ave.hir.vcastf``-family (``f2s``/``f2u`` by signedness,
      with ``round`` and ``sat``)

    * integer narrowing: ``ave.hir.vtrunci``. For 16->8 and 32->16 write
      lane ``2*i + part`` (EVEN=0, ODD=1). For 32->8 write ``4*i + pp``.
      For 64->32 convert all 64 lanes in order, with the default selectors.
      Unselected and masked lanes are zero. Integer inputs must fill a register.

    Floating-point conversions follow ``total_bits / out_bits``. The predicate
    granularity follows the **source** element in both directions (measured on
    Ascend950PR): ``f16 -> f32`` takes the f16 register's 128-lane ``b16``
    mask and gates the source lane each output reads, while ``f32 -> f16``
    takes the f32 register's 64-lane ``b32`` mask and gates whole lane pairs.
    Each f32 lane ``i`` pairs with the f16 lanes ``(2i, 2i+1)``: widening
    reads ``f16[2i]``/``f16[2i+1]`` into ``f32[i]`` and narrowing writes
    ``f16(x[i])`` into lane ``2i``/``2i+1``; ``part`` selects the pair element.

    :param src: source vector register
    :param target_dtype: destination element dtype
    :param mask: predicate register over the source lanes;
        defaults to an all-true mask
    :param round: :class:`ROUND` rounding mode. Integer narrowing requires ``ROUND.R``.
    :param sat: for integer narrowing, clamp to the target range if True,
        keep the low bits otherwise. Also applies to fp -> int.
    :param pp: for integer 32->8, pp0/pp1/pp2/pp3 with part EVEN
    :param part: :class:`PART` sub-register selector for width changes
    :param mode: only ``MODE.ZEROING`` is supported.  The result dtype
        differs from every operand, so no merge source exists and
        ``MODE.MERGING`` raises. To preserve other lanes, use an explicit
        ``vsel`` with a predicate matching the output layout.
    """
    _require_vector(src, "src")
    src_tag = _elem_tag(src.dtype)
    out_tag = _elem_tag(target_dtype)
    if out_tag not in _ELEM_SPECS:
        raise ValueError(f"unsupported target dtype {target_dtype}")
    mode = _check_zeroing_only(mode, "vcvt")
    round_s = str(_unwrap_if_constexpr(round)).lower()
    if round_s not in _ROUND_MODES:
        raise ValueError(f"unknown round mode {round!r}; expected one of {sorted(_ROUND_MODES)}")
    part_s = ss.check_part(_unwrap_if_constexpr(part))
    pp = _unwrap_if_constexpr(pp)
    sat = _unwrap_if_constexpr(sat)
    if src_tag not in _FLOAT_TAGS and out_tag not in _FLOAT_TAGS:
        target_dtype = _unwrap_if_constexpr(target_dtype)
        if not isinstance(target_dtype, tl.dtype):
            raise TypeError("integer vcvt target_dtype must be a tl.dtype")
        return _narrow_integer(src, target_dtype, _unwrap_if_constexpr(mask), part_s, pp, sat, round_s, _semantic)
    if pp != "pp0":
        raise ValueError("vcvt pp is only available for integer 32->8")
    sat_b = bool(sat)
    src_bits = _ELEM_SPECS[src_tag]
    out_bits = _ELEM_SPECS[out_tag]
    out_lanes = src.shape[0] * src_bits // out_bits
    src_float = src_tag in _FLOAT_TAGS
    out_float = out_tag in _FLOAT_TAGS
    out_name = str(_unwrap_if_constexpr(target_dtype))
    out_unsigned = out_name in _UNSIGNED_SPELLINGS
    if src_float and out_float:
        if src_tag == "f16" and out_tag == "bf16" and (round_s != ROUND.R or part_s != PART.EVEN):
            raise ValueError("FP16 to BF16 vcvt requires ROUND.R and PART.EVEN")
        kind = "truncf" if out_bits < src_bits else "extf"
    elif not src_float and out_float:
        kind = "u2f" if _is_unsigned(src.dtype) else "s2f"
        if src_bits == 64 and out_tag == "f32":
            out_lanes = src.shape[0]
    else:
        kind = "f2u" if out_unsigned else "f2s"
    lanes = src.type.lanes
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_vcvt(kind, src.handle, mask.handle, out_tag, part_s, round_s, sat_b,
                                                _MODE_BUILDER_NAMES[mode])
    return vector(handle, vector_type(out_lanes, target_dtype))


@builtin
def vmins(src, scalar, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Vector-scalar minimum (``ave.hir.vmins`` / ``ave.hir.vumins``).

    Each active lane computes ``min(src_lane, scalar)``.  Unsigned integer
    inputs select the unsigned AVE form; signed and floating-point inputs use
    the signed form.  No vector broadcasting or implicit dtype conversion is
    performed.

    :param src: Source vector register.
    :type src: tla.vector
    :param scalar: Scalar bound as a Python/``tl.constexpr`` number or a
        scalar tensor.  It is materialized at the vector element type.
    :type scalar: int, float, tl.constexpr, or scalar tl.tensor
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Minimum vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    Supported element types are f16/f32, i8/i16/i32 and u8/u16/u32.  bf16,
    fp8, i64 and u64 are not supported by this vector-scalar path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve
        ``src`` or the previous destination lanes.
    """
    _require_vector(src, "src")
    tag = _elem_tag(src.dtype)
    if tag not in ("i8", "i16", "i32", "f16", "f32"):
        raise ValueError(f"vmins does not support {src.dtype} registers")
    mode = _check_mode(mode)
    mask = _resolve_mask(mask, src.type.lanes, _semantic)
    scalar_handle = _make_scalar(scalar, src.dtype, tag, "vmins", _semantic)
    handle = _semantic.builder.create_simd_binary_scalar("umins" if _is_unsigned(src.dtype) else "mins", src.handle,
                                                         scalar_handle, mask.handle, _MODE_BUILDER_NAMES[mode])
    return vector(handle, src.type)


@builtin
def vsstb(src, dst, stride, mask=None, update=False, _semantic=None):
    """
    Masked strided store of a vector to a 2-D UB buffer
    (``ave.hir.store_with_stride``).

    The source vector is written as consecutive 32-byte blocks.  Block ``k``
    starts ``k * stride`` elements after the destination start offset in
    row-major order.  The destination start is supplied by the two indices of
    a ``tla.buffer`` or a subscripted buffer access such as ``dst[row, col]``.
    This op has no return value.

    :param src: Source vector register.
    :type src: tla.vector
    :param dst: Two-dimensional UB buffer, or a subscripted buffer access
        carrying two indices.  Its element dtype must match ``src``.
    :type dst: tla.buffer or tla.buffer_access
    :param stride: Positive compile-time element stride between consecutive
        32-byte blocks.  It must be a multiple of ``32 / element_bytes``
        elements, and ``stride // (32 / element_bytes)`` must fit in 16 bits.
    :type stride: int or tl.constexpr
    :param mask: Optional predicate with one ``i1`` lane per source lane;
        ``None`` selects an all-true mask.  Inactive lanes are not written.
    :type mask: tla.vector or None
    :param update: Compile-time bool.  Only ``False`` is supported; ``True``
        raises ``NotImplementedError``.
    :type update: bool or tl.constexpr
    :return: This function has no return value.
    :rtype: None

    Supported element types are i8/i16/i32, u8/u16/u32, bf16/f16/f32,
    fp8e4nv and fp8e5.  The source and destination element dtypes must match.
    There is no predication ``mode`` parameter for this store.
    """
    if isinstance(dst, buffer_access):
        dst, offsets = dst.buffer, list(dst.indices)
    elif isinstance(dst, buffer):
        offsets = [0] * len(dst.shape)
    else:
        raise TypeError("vsstb expects a tla.buffer or subscripted buffer")
    if dst.space != "ub" or len(dst.shape) != 2 or len(offsets) != 2:
        raise ValueError("vsstb requires a two-dimensional UB buffer and two indices")
    update = _unwrap_if_constexpr(update)
    if type(update) is not bool:
        raise ValueError("vsstb update must be a compile-time bool")
    if update:
        raise NotImplementedError("vsstb update=True is not supported")
    _require_vector(src, "src")
    tag = _elem_tag(src.dtype)
    if src.dtype != dst.dtype:
        raise ValueError("vsstb source and destination element dtypes must match")
    stride = ss.check_vsstb_stride(_unwrap_if_constexpr(stride), _ELEM_SPECS[tag])
    ss.check_total_bits(src.type.lanes, _ELEM_SPECS[tag], "vsstb")
    mask = _mask_for(mask, src.type.lanes, _semantic)
    base, indices = _resolve_base_and_indices(dst, offsets, _semantic)
    _semantic.builder.create_simd_vsstb(base, indices, stride, src.handle, mask.handle)


@builtin
def vmod(lhs, rhs, mask=None, _semantic=None) -> vector:
    """
    Compute signed integer remainders (``ave.hir.vmod``).

    The quotient is truncated toward zero, so the remainder of -10
    divided by 3 is -1. Inactive lanes return zero.

    :param lhs: Dividend vector with 128 int16, 64 int32 or 64 int64 lanes.
    :param rhs: Divisor vector with the same dtype and lane count as
        ``lhs``. Active divisors must be nonzero.
    :param mask: Optional predicate with one ``i1`` per lane. By default
        all lanes are active.
    :return: Remainder vector with the same type as ``lhs``.
    """
    _require_vector(lhs, "lhs")
    if lhs.dtype not in (tl.int16, tl.int32, tl.int64) or lhs.type.lanes != _lanes_for(_elem_tag(lhs.dtype)):
        raise ValueError("vmod requires 128 int16, 64 int32 or 64 int64 lanes")
    return _binary("mod", lhs, rhs, _semantic, mask=_unwrap_if_constexpr(mask))


@builtin
def vsel(mask, true_val, false_val, _semantic=None) -> vector:
    """
    Bitwise select (``ave.hir.vsel``): ``mask ? true_val : false_val``.
    """
    _require_vector(true_val, "true_val")
    _require_vector(false_val, "false_val")
    if true_val.type != false_val.type:
        raise ValueError("select requires same-typed value operands, "
                         f"got {true_val.type} and {false_val.type}")
    _check_mask(mask, true_val.type.lanes)
    handle = _semantic.builder.create_simd_vsel(mask.handle, true_val.handle, false_val.handle)
    return vector(handle, true_val.type)


def _unary(name, src, _semantic):
    _require_vector(src, "src")
    lanes = src.shape[0]
    mask = _all_mask(lanes, _semantic)
    handle = _semantic.builder.create_simd_unary(name, src.handle, mask.handle)
    return vector(handle, src.type)


def _unary_op(op, kind, src, mask, mode, _semantic):
    """Unary op with the per-op dtype contract applied before the builder call."""
    _require_vector(src, "src")
    mode = _check_mode(mode)
    _require_elem_support(op, _elem_tag(src.dtype), _is_unsigned(src.dtype))
    lanes = src.shape[0]
    mask = _resolve_mask(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_unary(kind, src.handle, mask.handle, _MODE_BUILDER_NAMES[mode])
    return vector(handle, src.type)


@builtin
def vabs(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Elementwise absolute value (``ave.hir.vabs``).

    Computes ``abs(src)`` for each active lane and returns a vector with the
    same dtype and lane count as ``src``.  The operation is a signed absolute
    value; unsigned integer registers are rejected instead of being silently
    interpreted with signed hardware semantics.

    Supported element types: f16/f32 and signed i8/i16/i32/i64.  Full-register
    lane counts are 256 (i8), 128 (i16/f16), 64 (i32/f32), and 64 for i64
    (4096-bit).

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    .. note::
        For unsigned integer values use an explicit select/compare sequence
        when the value range can include the sign bit.
    """
    return _unary_op("vabs", "abs", src, mask, mode, _semantic)


@builtin
def vneg(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Elementwise negation (``ave.hir.vneg``).

    Computes two's-complement negation for integer registers and floating
    point negation for f16/f32.  The result has the same dtype and lane count
    as ``src``; no implicit dtype conversion is performed.

    Supported element types: f16/f32 and signed or unsigned 8/16/32/64-bit
    integers.  Full-register lane counts are 256 (8-bit), 128 (16-bit/f16),
    64 (32-bit/f32), and 64 for 64-bit integers (4096-bit).  The 64-bit forms
    use the dedicated 2xVL library wrappers.

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector
    """
    return _unary_op("vneg", "neg", src, mask, mode, _semantic)


@builtin
def vnot(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Elementwise bitwise NOT (``ave.hir.vnot``).

    Inverts every bit of each active lane.  For floating-point registers this
    is a bit-pattern operation, not a logical negation and not a comparison
    result.  The returned vector has the same dtype and lane count as ``src``.

    Supported element types: f16/f32 and signed or unsigned 8/16/32/64-bit
    integers.  Full-register lane counts are 256 (8-bit), 128 (16-bit/f16),
    64 (32-bit/f32), and 64 for 64-bit integers (4096-bit).

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    .. note::
        This is a bitwise operation.  For logical conditions use
        :func:`vcmp` and :func:`vsel`.
    """
    return _unary_op("vnot", "not", src, mask, mode, _semantic)


@builtin
def vrelu(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Elementwise rectified linear unit (``ave.hir.vrelu``).

    Computes ``max(src, 0)`` for each active lane.  The result has the same
    dtype and lane count as ``src``; no implicit dtype conversion is
    performed.

    Supported element types: f16/f32/i32.  Full-register lane counts are 128
    (f16), 64 (f32), and 64 (i32).  There is no dedicated 8/16/64-bit or
    unsigned-integer ReLU lowering.

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    .. note::
        For other supported dtypes use ``vmax(src, vdup(0, dtype))``.
    """
    return _unary_op("vrelu", "relu", src, mask, mode, _semantic)


@builtin
def vsqrt(src, mask=None, mode=MODE.ZEROING, precision=None, _semantic=None) -> vector:
    """Elementwise square root (``ave.hir.vsqrt``).

    Computes the square root of each active lane using the hardware SFU
    instruction.  The result has the same dtype and lane count as ``src``.
    Negative inputs follow the hardware specification; this wrapper does not
    clamp or sanitize them.

    Supported element types: f16/f32.  Full-register lane counts are 128 and
    64 respectively.  There is no integer or 64-bit square-root lowering.

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :param precision: ``None`` or ``PRECISION.FTZ_TRUE`` keeps the hardware SFU
        instruction.  Other precision tiers have no committed AVE lowering and
        are rejected.  Only ``tla.simd.PRECISION`` members are accepted (plain
        strings are rejected).
    :type precision: tla.simd.PRECISION or None
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector
    """
    _normalize_precision(precision, "vsqrt")
    return _unary_op("vsqrt", "sqrt", src, mask, mode, _semantic)


@builtin
def vrsqrt(src, _semantic=None) -> vector:
    """Elementwise reciprocal square root (``ave.hir.vrsqrt``)."""
    return _unary("rsqrt", src, _semantic)


@builtin
def vreduce(src, kind, mask=None, _semantic=None) -> vector:
    """
    Horizontal reduction (``ave.hir.reduction``) of a vector register.

    ``kind`` is ``add`` / ``min`` / ``max`` / ``umin`` / ``umax``; the
    combining result is placed at the first lane (AVE reduction semantics).
    """
    _require_vector(src, "src")
    kind = _unwrap_if_constexpr(kind)
    kind = str(kind).lower()
    if kind not in ("add", "min", "max", "umin", "umax"):
        raise ValueError(f"reduce kind must be add/min/max/umin/umax, got {kind!r}")
    lanes = src.type.lanes
    mask = _mask_for(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_vreduce(src.handle, mask.handle, kind)
    return vector(handle, src.type)


@builtin
def vcadd(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Sum active lanes using AVE reduction; the sum is in lane zero.

    Other lanes follow the existing reduction contract. MERGING is not
    supported because this interface has no destination to preserve.
    """
    _check_zeroing_only(mode, "vcadd")
    return vreduce(src, "add", mask, _semantic=_semantic)


def _reduce_horiz(op, src, kind, mask, mode, _semantic):
    """Masked horizontal reduction shared by vcadd/vcmax/vcmin."""
    mode = _resolve_mode(mode)
    if mode != "ZEROING":
        raise NotImplementedError(f"{op} only supports MODE.ZEROING; MERGING needs a destination "
                                  "register and is not exposed by the AVE dialect")
    return vreduce(src, kind, mask=mask, _semantic=_semantic)


@builtin
def vcmax(src: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Horizontal max reduction (``vcmax`` -> ``ave.hir.reduction``).

    The maximum is placed in lane 0 of the result register.  Unsigned integer
    inputs use the ``umax`` combining kind.  Only ``MODE.ZEROING`` is
    supported.
    """
    kind = "umax" if _is_unsigned(src.dtype) else "max"
    return _reduce_horiz("vcmax", src, kind, mask, mode, _semantic)


@builtin
def vcmin(src: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Horizontal min reduction (``vcmin`` -> ``ave.hir.reduction``).

    The minimum is placed in lane 0 of the result register.  Unsigned integer
    inputs use the ``umin`` combining kind.  Only ``MODE.ZEROING`` is
    supported.
    """
    kind = "umin" if _is_unsigned(src.dtype) else "min"
    return _reduce_horiz("vcmin", src, kind, mask, mode, _semantic)


_UNSIGNED_CMP = {
    "GT": "UGT",
    "GE": "UGE",
    "LT": "ULT",
    "LE": "ULE",
}


@builtin
def vcmp(src0: vector, src1: vector, mask: vector = None, op: tl.constexpr = CMP.EQ, _semantic=None) -> vector:
    """
    Elementwise compare (``ave.hir.vcmp``) returning an i1 mask.

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mask: predicate register; defaults to an all-true mask
    :param op: ``CMP`` value (EQ/NE/GT/GE/LT/LE plus the explicit unsigned
        UGT/UGE/ULT/ULE variants).  For unsigned integer operands the ordered
        comparisons are mapped to their unsigned counterparts automatically.
    """
    # Backwards compatibility: the old signature took the compare type as the
    # third positional argument, e.g. vcmp(a, b, "ne").
    if isinstance(_unwrap_if_constexpr(mask), (str, CMP)):
        op, mask = mask, None
    op = _resolve_cmp(op)
    _require_vector(src0, "src0")
    _require_vector(src1, "src1")
    if src0.type != src1.type:
        raise ValueError("vcmp requires same-typed operands, "
                         f"got {src0.type} and {src1.type}")
    if op in ("UGT", "UGE", "ULT", "ULE"):
        if not str(src0.dtype).startswith(("int", "uint")):
            raise TypeError(f"{op} requires integer operands, got {src0.dtype}")
    elif _is_unsigned(src0.dtype):
        op = _UNSIGNED_CMP.get(op, op)
    lanes = src0.type.lanes
    mask = _mask_for(mask, lanes, _semantic)
    handle = _semantic.builder.create_simd_vcmp(op, src0.handle, src1.handle, mask.handle)
    return vector(handle, vector_type(lanes, tl.int1))


@builtin
def vpack(src: vector, part: tl.constexpr = "part_even", _semantic=None) -> vector:
    """
    Pack wider lanes to narrower lanes (``ave.hir.vpack``).

    The source lanes are narrowed and written into one half of the
    destination register.

    :param src: Source vector register.
    :type src: tla.vector
    :param part: ``part_even`` (default, low destination half) or
        ``part_odd`` (high destination half), matching :func:`vextf` /
        :func:`vcvt`.
    :type part: str or tl.constexpr
    :return: Vector with twice as many lanes and half the element width.
    :rtype: tla.vector

    The AVE verifier only permits b16 -> b8 and b32 -> b16 narrowing, so the
    supported source types are i16/u16 and i32/u32.  The low/high selector
    chooses which half of the destination register receives the narrowed
    bytes; the other half is unspecified for a single ``part_even`` /
    ``part_odd`` call.  Issue a matching operation into the same destination
    when both halves must be defined.

    .. note::
        A single call does not guarantee the unwritten destination half is
        zero or contains the original destination value.
    """
    _require_vector(src, "src")
    part = ss.check_part(_unwrap_if_constexpr(part))
    tag = _elem_tag(src.dtype)
    unsigned = _is_unsigned(src.dtype)
    if tag == "i16":
        out_tag, out_bits, out_name = "i8", 8, "uint8" if unsigned else "int8"
    elif tag == "i32":
        out_tag, out_bits, out_name = "i16", 16, "uint16" if unsigned else "int16"
    else:
        raise ValueError(f"vpack supports only i16/u16 and i32/u32 sources, got {src.dtype}")
    out_lanes = src.shape[0] * _ELEM_SPECS[tag] // out_bits
    ss.check_total_bits(out_lanes, out_bits, "vpack result")
    out_dtype = tl.dtype(out_name)
    part_code = 0 if part == "part_even" else 1
    handle = _semantic.builder.create_simd_vpack(src.handle, part_code, out_tag, out_lanes)
    return vector(handle, vector_type(out_lanes, out_dtype))


def _reduce_across(regs, kind, _semantic):
    """
    Reduce a single register or a tuple/list of registers to the elementwise
    max/min, then horizontally reduce and broadcast lane 0 to the full
    register (``ave.hir.vmax``/``vmin`` + ``reduction`` + ``vector_broadcast``).

    Mirrors the TileKernels ``S.vdupv(S.vcmax(...))`` chain: the result is the
    global max/min (over all registers and lanes) replicated across every lane,
    so it can be fed directly into :func:`vcmp` with the original registers.
    """
    if isinstance(regs, (list, tuple)):
        regs = list(regs)
    elif isinstance(regs, tl.tuple):
        # triton visit_List materializes [a, b] as tl.tuple; unwrap it.
        regs = list(regs.values)
    else:
        regs = [regs]
    if not regs:
        raise ValueError(f"{kind}-across requires at least one register")
    for reg in regs:
        _require_vector(reg, "reduction operand")
        if reg.type != regs[0].type:
            raise ValueError(f"{kind}-across requires same-typed registers")
    acc = regs[0]
    for r in regs[1:]:
        lanes = acc.shape[0]
        mask = _all_mask(lanes, _semantic)
        kind_op = ("max" if kind == "max" else "min")
        handle = _semantic.builder.create_simd_binary(kind_op, acc.handle, r.handle, mask.handle)
        acc = vector(handle, acc.type)
    reduced = vreduce(acc, kind, _semantic=_semantic)
    return vdupv(reduced, _semantic=_semantic)


@builtin
def vreduce_min(regs, _semantic=None) -> vector:
    """
    Reduce a register or list of registers to the global min across all lanes
    and registers, broadcast to every lane.
    """
    return _reduce_across(regs, "min", _semantic)


@builtin
def vci(base, dtype=int32, reverse=False, _semantic=None) -> vector:
    """
    Generate one full register of consecutive values with ``ave.hir.vci``.
    For ``N = 2048 // dtype.primitive_bitwidth``, lane ``i`` holds
    ``base + i`` or, with ``reverse=True``, ``base + (N - 1 - i)``.
    Integer results wrap on overflow. Floating-point results are rounded
    to the selected format and can repeat.

    :param base: compile-time number or a scalar tensor of exactly ``dtype``.
        Integer registers require an in-range integer base.
    :param dtype: ``tl.int8``, ``tl.int16``, ``tl.int32`` (default),
        ``tl.float16`` or ``tl.float32``.
    :param reverse: compile-time bool selecting the reversed sequence.
    """
    dtype = _unwrap_if_constexpr(dtype)
    if not isinstance(dtype, tl.dtype):
        raise ValueError("vci dtype must be a tl.dtype")
    tag = _elem_tag(dtype)
    _require_elem_support("vci", tag, _is_unsigned(dtype))
    reverse = _unwrap_if_constexpr(reverse)
    if type(reverse) is not bool:
        raise TypeError("vci reverse must be a compile-time bool")
    base = _unwrap_if_constexpr(base)
    if isinstance(base, tensor):
        if base.type.is_block() or base.dtype != dtype:
            raise TypeError(f"vci base must be a scalar {dtype}")
    elif type(base) is not int and not (dtype.is_floating() and type(base) is float):
        raise ValueError(f"vci base must be a compile-time {dtype} or scalar {dtype} tensor")
    base_handle = _make_scalar(base, dtype, tag, "vci", _semantic)
    lanes = _lanes_for(tag)
    handle = _semantic.builder.create_simd_vci(base_handle, tag, lanes, reverse)
    return vector(handle, vector_type(lanes, dtype))


@builtin
def membar(scope, _semantic=None):
    """
    Memory barrier inside a VF (``ave.hir.membar``).

    ``scope`` names the AVE membar kind, e.g. ``VST_VLD`` (vector-store ->
    vector-load, used before reading values written by masked stores) or
    ``VV_ALL``.  Accepted scopes: VV_ALL, VST_VLD, VLD_VST, VST_VST, VS_ALL,
    VST_LD, VLD_ST, VST_ST, SV_ALL, ST_VLD, LD_VST, ST_VST, SS_ALL, ST_LD,
    LD_ST, ST_ST.
    """
    scope = str(_unwrap_if_constexpr(scope)).upper()
    _semantic.builder.create_simd_vmembar(scope)


def _predicate_lanes(src, name):
    _require_vector(src, name)
    if src.dtype != tl.int1 or src.type.lanes not in (64, 128, 256):
        raise ValueError(f"{name} requires a 64/128/256-lane predicate")
    return src.type.lanes


def _predicate_pack(src, part, unpack, _semantic):
    lanes = _predicate_lanes(src, "punpack" if unpack else "ppack")
    part = _unwrap_if_constexpr(part)
    if part not in (PART.LOWER, PART.HIGHER):
        raise ValueError("predicate pack/unpack part must be LOWER or HIGHER")
    allowed = (256, 128) if unpack else (128, 64)
    if lanes not in allowed:
        raise ValueError(f"{'punpack' if unpack else 'ppack'} requires {allowed} logical lanes")
    out_lanes = lanes // 2 if unpack else lanes * 2
    handle = _semantic.builder.create_simd_pred_pack(src.handle, unpack, int(part == PART.HIGHER))
    return vector(handle, vector_type(out_lanes, tl.int1))


@builtin
def ppack(src, part=PART.LOWER, _semantic=None):
    """Pack a 64/128-lane predicate into half of a 128/256-lane predicate.

    LOWER/HIGHER places all source lanes in the first/second result half;
    the other half is false. This changes density by two using native ppack.
    """
    return _predicate_pack(src, part, False, _semantic)


@builtin
def punpack(src, part=PART.LOWER, _semantic=None):
    """Select LOWER/HIGHER half of a 256/128-lane predicate, returning 128/64 lanes.

    The selected logical bits are unchanged; native punpack adjusts their
    physical spacing to the wider data-lane density. No extra mask or mode.
    """
    return _predicate_pack(src, part, True, _semantic)


def _predicate_interleave(a, b, inverse, _semantic):
    _predicate_lanes(a, "predicate interleave")
    _predicate_lanes(b, "predicate interleave")
    if a.type != b.type:
        raise ValueError("predicate interleave requires identical mask densities")
    lo, hi = _semantic.builder.create_simd_pred_interleave(a.handle, b.handle, inverse)
    return vector(lo, a.type), vector(hi, a.type)


@builtin
def pintlv(src0, src1, _semantic=None):
    """Interleave logical predicate lanes; return the first and second halves.

    Inputs must have identical 256/128/64-lane density, selecting native
    pintlv.b8/b16/b32 respectively. Output density matches the inputs.
    """
    return _predicate_interleave(src0, src1, False, _semantic)


@builtin
def pdintlv(src0, src1, _semantic=None):
    """Deinterleave two concatenated predicates into even and odd logical lanes.

    Inverse of pintlv at matching 256/128/64-lane density. Both outputs have
    the input density; padding physical bits are not exposed as logical lanes.
    """
    return _predicate_interleave(src0, src1, True, _semantic)


@builtin
def vselr(src, index, mask=None, mode=MODE.ZEROING, _semantic=None):
    """Permute a full register: result[i] = src[index[i]], using native vselr.

    Supports integer 8/16/32-bit, f16/bf16/f32 and fp8e4nv/fp8e5. Indices
    must be a full unsigned register with the same lane width, and every
    index must be in range (including masked-off lanes). Repeated indices
    are allowed. An optional result mask zeros inactive lanes in both modes;
    preserving old values requires explicit vsel. No UB round-trip.
    """
    _require_vector(src, "src")
    _require_vector(index, "index")
    tag = _elem_tag(src.dtype)
    if tag not in ("i8", "i16", "i32", "f16", "bf16", "f32", "fp8e4nv", "fp8e5"):
        raise ValueError("vselr supports 8/16/32-bit data")
    bits, lanes = _ELEM_SPECS[tag], _lanes_for(tag)
    if src.type.lanes != lanes or index.type != vector_type(lanes, {8: tl.uint8, 16: tl.uint16, 32: tl.uint32}[bits]):
        raise ValueError("vselr requires a full source and same-width unsigned indices")
    _check_mode(mode)
    mask = _mask_for(mask, lanes, _semantic)
    return vector(_semantic.builder.create_simd_vselr(src.handle, index.handle, mask.handle), src.type)


def _group_reduce_native(kind, src, mask, mode, _semantic):
    _require_vector(src, "src")
    tag = _elem_tag(src.dtype)
    if tag not in ("i16", "i32", "f16", "f32") or src.type.lanes != _lanes_for(tag):
        raise ValueError(
            "group reduction requires a full i16/i32/f16/f32 register; native i8 is unavailable on Ascend950")
    _check_mode(mode)
    mask = _mask_for(mask, src.type.lanes, _semantic)
    handle = _semantic.builder.create_simd_group_reduce(kind, src.handle, mask.handle, _is_unsigned(src.dtype))
    out_type = vector_type(
        64, tl.uint32 if _is_unsigned(src.dtype) else tl.int32) if kind == "add" and tag == "i16" else src.type
    return vector(handle, out_type)


@builtin
def vcgadd(src, mask=None, mode=MODE.ZEROING, _semantic=None):
    """Sum active lanes in each 32-byte group on Ascend950 via AVE.

    Returns a full register: eight group results in lanes 0..7, zeros after.
    Native 8-bit group reductions are unavailable on Ascend950 and rejected.
    Mask density matches the source. Empty groups sum to zero; integer sums
    widen from i16/u16 to i32/u32 (64 output lanes), while i32/u32 wrap
    to 32 bits. Floating sums use the hardware reduction order.
    Both modes use the same native result, with no old destination operand.
    """
    return _group_reduce_native("add", src, mask, mode, _semantic)


@builtin
def vcgmax(src, mask=None, mode=MODE.ZEROING, _semantic=None):
    """Ascend950 maximum of active lanes per 32-byte group; eight results then zeros.

    Returns the input dtype, including i16/u16. Empty groups use the
    native maximum-reduction identity. Floating special values follow the
    target's native reduction semantics, not a sequential Python max.
    """
    return _group_reduce_native("max", src, mask, mode, _semantic)


@builtin
def vcgmin(src, mask=None, mode=MODE.ZEROING, _semantic=None):
    """Ascend950 minimum of active lanes per 32-byte group; eight results then zeros.

    Returns the input dtype, including i16/u16. Empty groups use the
    native minimum-reduction identity. Floating special values follow the
    target's native reduction semantics, not a sequential Python min.
    """
    return _group_reduce_native("min", src, mask, mode, _semantic)
