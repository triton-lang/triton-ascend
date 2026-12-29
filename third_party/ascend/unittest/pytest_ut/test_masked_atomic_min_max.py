import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.ascend.utils import is_register_based_arch


@triton.jit
def _masked_float_min_max(dst_ptr, value_ptr, mask_ptr, old_ptr, IS_MIN: tl.constexpr, BLOCK: tl.constexpr,
                          SAVE_OLD: tl.constexpr = True):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(value_ptr + offsets)
    active = tl.load(mask_ptr + offsets) != 0
    if IS_MIN:
        old = tl.atomic_min(dst_ptr + offsets, values, mask=active)
    else:
        old = tl.atomic_max(dst_ptr + offsets, values, mask=active)
    if SAVE_OLD:
        tl.store(old_ptr + offsets, old, mask=active)


@triton.jit
def _standalone_uint32_max(dst_ptr, value_ptr, mask_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    active = tl.load(mask_ptr + offsets) != 0
    ptrs = (dst_ptr + offsets).to(tl.pointer_type(tl.uint32, 1), bitcast=True)
    bits = tl.load(value_ptr + offsets).to(tl.uint32, bitcast=True)
    # This UMAX has no paired MIN. Its update must survive an unused return value.
    tl.atomic_max(ptrs, bits, mask=active)


def _inputs():
    # Each group has an active and a masked pair. Both signs can win or lose.
    initial = torch.tensor([1.25, -2.5, 3, -4, 5.5, -6.25, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16],
                           dtype=torch.float32, device="cpu")
    values = torch.tensor([17.5, -18.25, 19, -20, 1.25, -2.5, 3, -4, -5, 6, -7, 8, -9, 10, -11, 12],
                          dtype=torch.float32, device="cpu")
    mask = torch.tensor([1, 1, 0, 0] * 4, dtype=torch.int32, device="cpu")
    return initial, values, mask


@pytest.mark.parametrize("op", ["min", "max"])
def test_masked_float_atomic_min_max(op):
    initial, values, mask = _inputs()
    dst = initial.npu()
    old = torch.zeros_like(initial).npu()
    _masked_float_min_max[(1, )](dst, values.npu(), mask.npu(), old, IS_MIN=(op == "min"), BLOCK=initial.numel())

    active = mask.bool()
    reduce_pair = torch.minimum if op == "min" else torch.maximum
    expected = torch.where(active, reduce_pair(initial, values), initial)
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(old.cpu()[active], initial[active], rtol=0, atol=0)


def _uint32_bits(tensor):
    return tensor.view(torch.int32).to(torch.int64) & 0xFFFFFFFF


@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize("save_old", [False, True])
def test_masked_atomic_extrema_bits(op, save_old):
    # Reference the signed/unsigned integer updates in semantic.py. Floating
    # comparisons can lose NaN payloads or treat the two zeros as equal.
    pairs = [
        (0x3FA00000, 0x7FC00000),
        (0x7FC00001, 0x3F800000),
        (0xBF800000, 0xFFC54321),
        (0xFFC00002, 0xBF800000),
        (0x7FC12345, 0x7FC00001),
        (0xFFC00002, 0xFFC54321),
        (0x00000000, 0x80000000),
        (0x80000000, 0x00000000),
        (0x7F800000, 0xFF800000),
        (0xFF800000, 0x7F800000),
        (0x3F800000, 0xBF800000),
        (0xBF800000, 0x3F800000),
        (0x3F800000, 0x7FC00000),
        (0xFFC12345, 0x3F800000),
        (0x00000000, 0x80000000),
        (0x80000000, 0x00000000),
    ]
    initial, values = torch.tensor(pairs, dtype=torch.int64, device="cpu").to(torch.int32).unbind(dim=1)
    active = torch.arange(len(pairs), device="cpu") < 12
    dst = initial.contiguous().npu()
    args = values.contiguous().npu()
    mask = active.int().npu()
    expected = initial
    signed, unsigned = (torch.minimum, torch.maximum) if op == "min" else (torch.maximum, torch.minimum)
    for _ in range(2):
        before = expected
        negative = unsigned(_uint32_bits(before), _uint32_bits(values)).to(torch.int32)
        update = torch.where(values < 0, negative, signed(before, values))
        expected = torch.where(active, update, before)
        old = torch.zeros_like(dst)
        _masked_float_min_max[(1, )](dst.view(torch.float32), args.view(torch.float32), mask, old.view(torch.float32),
                                     IS_MIN=(op == "min"), BLOCK=len(pairs), SAVE_OLD=save_old)
        assert torch.equal(dst.cpu(), expected)
        if save_old:
            assert torch.equal(old.cpu()[active], before[active])


def test_standalone_uint32_atomic_max():
    if not is_register_based_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("uint32 atomic_max requires a register-based target")

    initial, values, mask = _inputs()
    dst = initial.npu()
    _standalone_uint32_max[(1, )](dst, values.npu(), mask.npu(), BLOCK=initial.numel())

    initial_bits = _uint32_bits(initial)
    updated = torch.maximum(initial_bits, _uint32_bits(values))
    expected = torch.where(mask.bool(), updated, initial_bits)
    torch.testing.assert_close(_uint32_bits(dst.cpu()), expected, rtol=0, atol=0)
