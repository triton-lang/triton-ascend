"""Descending, non-stable FP32 score/index sorting in UB."""
from triton.language.core import builtin, _unwrap_if_constexpr
from .core import buffer


def _ub_vector(value, dtype):
    """Return the element count of one contiguous rank-one UB buffer.

    ``dtype`` is the canonical dtype name (``"fp32"`` or ``"uint32"``).
    """
    if not isinstance(value, buffer):
        raise TypeError("expected a tla.buffer")
    if value.space != "ub":
        raise ValueError("expected a UB buffer")
    if len(value.shape) != 1 or value.strides != (1, ):
        raise ValueError("expected a contiguous one-dimensional buffer")
    if value.dtype.name != dtype:
        raise TypeError(f"expected a {dtype} buffer")
    return value.shape[0]


def _check_scores(scores, indices, dst):
    """Validate the ``tla.vbs32`` operand shapes and return the score count.

    ``scores`` holds N FP32 scores, ``indices`` N uint32 payloads and ``dst``
    2*N interleaved FP32 slots.  N is a multiple of 32 in [32, 4096]; unlike
    ``sort_pairs`` it does not have to be a power of two.
    """
    width = _ub_vector(scores, "fp32")
    if not 32 <= width <= 4096 or width % 32:
        raise ValueError("score width must be a multiple of 32 in [32, 4096]")
    if _ub_vector(indices, "uint32") != width or _ub_vector(dst, "fp32") != 2 * width:
        raise ValueError("expected one index and two destination words per score")
    return width


def _check_sort_pairs(scores, indices, dst, scratch):
    """Validate ``sort_pairs`` operands and return the score count.

    Builds on :func:`_ub_vector` so buffer, address-space, rank, stride and
    dtype checks live in one place.  On top of that this adds the contract
    unique to ``sort_pairs``: a power-of-two score count, 32-byte-aligned
    static offsets and non-overlapping storage.
    """
    width = _ub_vector(scores, "fp32")
    for name, value, dtype, size in (
        ("indices", indices, "uint32", width),
        ("dst", dst, "fp32", 2 * width),
        ("scratch", scratch, "uint32", 2 * width),
    ):
        if _ub_vector(value, dtype) != size:
            raise ValueError(f"tla.sort_pairs {name} requires {size} {dtype} words")
    if width < 32 or width > 4096 or width & (width - 1):
        raise ValueError("tla.sort_pairs requires power-of-two N in [32, 4096]")
    values = (scores, indices, dst, scratch)
    for name, value in zip(("scores", "indices", "dst", "scratch"), values):
        if type(value.offset) is not int or value.offset < 0 or value.offset % 8:
            raise ValueError(f"tla.sort_pairs {name} requires a static nonnegative 32-byte-aligned offset; "
                             "subview offsets are not static yet and are not supported")
    for i, value in enumerate(values):
        if any(value.handle is prior.handle for prior in values[:i]):
            raise ValueError("tla.sort_pairs requires non-overlapping buffers")
    return width


@builtin
def vbs32(scores, indices, dst, _semantic=None):
    """Sort each 32-pair block in UB by descending FP32 score.

    Use this in a vector scope outside register SIMD/SIMT scopes. The three
    operands must be disjoint, contiguous rank-one UB buffers with 32-byte
    aligned bases and offsets. Supply N NaN-free FP32 scores and N uint32
    payloads, where N is a multiple of 32 in [32, 4096].

    Writes only ``dst``, a 2*N FP32 buffer alternating scores and the
    original uint32 payload bits. Equal scores may reorder. Use
    :func:`merge_sort` to merge the sorted blocks. Returns None.
    """
    _check_scores(scores, indices, dst)
    _semantic.builder.create_hivm_vbs32(scores.handle, indices.handle, dst.handle)


@builtin
def merge_sort(src, dst, run_size, _semantic=None):
    """Merge one stage of descending score/payload runs in UB.

    Use this in a vector scope outside register SIMD/SIMT scopes. The input
    and output are disjoint, contiguous rank-one UB FP32 buffers of equal
    length (128 to 8192 words), with 32-byte aligned bases and offsets.
    Each pair contains an FP32 score followed by the raw uint32 payload bits.

    ``run_size`` is a compile-time multiple of 32 counting pairs per sorted
    input run. Supply exactly two runs for a two-way merge or a multiple of
    four runs for groups of four. Scores must be NaN-free and descending
    within each run. Equal scores may reorder. Writes only ``dst`` and
    returns None.
    """
    words = _ub_vector(src, "fp32")
    if _ub_vector(dst, "fp32") != words:
        raise ValueError("merge source and destination must hold the same number of words")
    if words > 8192:
        raise ValueError("merge buffers must hold at most 8192 words")
    run = _unwrap_if_constexpr(run_size)
    if type(run) is not int:
        raise TypeError("run_size must be a compile-time int")
    if not 32 <= run <= words // 4 or run % 32 or words % (2 * run):
        raise ValueError("run_size must be a multiple of 32 in [32, words // 4] that divides the word count")
    runs = words // (2 * run)
    if runs != 2 and runs % 4:
        raise ValueError("requires complete two-way or four-way merge groups")
    _semantic.builder.create_hivm_merge_sort(src.handle, dst.handle, run)


@builtin
def sort_pairs(scores, indices, dst, scratch, _semantic=None):
    """Sort FP32 scores descending and preserve each opaque uint32 index payload.

    ``scores`` and ``indices`` contain N elements, where N is a power of two in
    [32, 4096]. ``dst`` holds 2*N FP32 slots alternating scores and raw uint32
    payload bits. Read indices with a bitcast to uint32. ``scratch`` holds
    2*N uint32 words. All buffers must be contiguous UB buffers with a
    32-byte-aligned base and offset. Their accessed ranges must not overlap.
    Only statically known offsets are accepted. ``tla.subview`` results carry no
    static offset and are rejected. Whole allocations at offset 0 are
    supported. The caller must guarantee base alignment and non-aliasing.

    Invoke outside register SIMD/SIMT scopes, normally in
    ``with tla.scope.vector():``. NaN scores are unsupported (a runtime data
    precondition, not a frontend check). Infinities are allowed. Equal scores,
    including +0/-0, may reorder: this is not a stable sort. Index high bits
    are payload bits, not keys, and must be preserved unchanged. uint32
    buffers lower to signless i32 in MLIR, so no bit-level conversion happens.

    Returns None. Writes ``dst`` and uses/clobbers ``scratch``; does not
    modify ``scores`` or ``indices``. For individual sorting stages, use
    :func:`vbs32` and :func:`merge_sort`.
    """
    _check_sort_pairs(scores, indices, dst, scratch)
    _semantic.builder.create_hivm_sort_pairs(scores.handle, indices.handle, dst.handle, scratch.handle)
