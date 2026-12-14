"""Explicit Ascend950 UB sorting with a caller-owned workspace."""

from triton.language.core import builtin, float32, int32

from .core import buffer


@builtin
def sort_f32_with_index(src, values, indices, scratch, _semantic=None):
    """Sort FP32 values descending and return their positions in ``indices``.

    All four operands are disjoint, contiguous 1D UB buffers at offset zero.
    The input length is a positive multiple of 32. The values and indices
    have the input length and scratch contains four FP32 words per input.
    Call in a vector scope outside a SIMD scope and synchronize the producer
    and consumers with the vector pipeline.
    """
    operands = ((src, float32), (values, float32), (indices, int32), (scratch, float32))
    for operand, dtype in operands:
        if not isinstance(operand, buffer):
            raise TypeError("sort_f32_with_index expects four TLA buffers")
        if (operand.space != "ub" or operand.dtype != dtype or operand.offset != 0 or len(operand.shape) != 1
                or operand.strides != (1, )):
            raise ValueError("sort_f32_with_index expects contiguous, zero-offset 1D UB buffers")

    width, = src.shape
    if width <= 0 or width % 32 or values.shape != src.shape or indices.shape != src.shape:
        raise ValueError("sort_f32_with_index requires matching lengths that are multiples of 32")
    if scratch.shape != (4 * width, ):
        raise ValueError("sort_f32_with_index requires four FP32 scratch words per input")
    _semantic.builder.create_tla_sort_f32_with_index(src.handle, values.handle, indices.handle, scratch.handle)
