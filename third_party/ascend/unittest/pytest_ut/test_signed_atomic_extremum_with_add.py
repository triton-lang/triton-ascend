import struct
from itertools import permutations

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _signed_extremum_and_add(
    signed_ptr,
    float_ptr,
    operands_ptr,
    addends_ptr,
    extremum_mask_ptr,
    add_mask_ptr,
    extremum_old_ptr,
    add_old_ptr,
    IS_MIN: tl.constexpr,
    SAVE_ADD_OLD: tl.constexpr,
    ADD_HAS_HOLES: tl.constexpr,
    BLOCK: tl.constexpr,
    GUARD: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = (pid // 2) * BLOCK + tl.arange(0, BLOCK)
    if pid % 2 == 0:
        extremum_mask = tl.load(extremum_mask_ptr + offsets) != 0
        operands = tl.load(operands_ptr + offsets)
        if IS_MIN:
            extremum_old = tl.atomic_min(
                signed_ptr + GUARD + offsets,
                operands,
                extremum_mask,
                sem="relaxed",
                scope="gpu",
            )
        else:
            extremum_old = tl.atomic_max(
                signed_ptr + GUARD + offsets,
                operands,
                extremum_mask,
                sem="relaxed",
                scope="gpu",
            )
        tl.store(extremum_old_ptr + GUARD + offsets, extremum_old, extremum_mask)
    else:
        addends = tl.load(addends_ptr + offsets)
        if ADD_HAS_HOLES:
            add_mask = tl.load(add_mask_ptr + offsets) != 0
        else:
            add_mask = None
        add_old = tl.atomic_add(float_ptr + GUARD + offsets, addends, add_mask, sem="relaxed", scope="gpu")
        if SAVE_ADD_OLD:
            tl.store(add_old_ptr + GUARD + offsets, add_old.to(tl.int32, bitcast=True), add_mask)


def _f32_bits(value):
    return struct.unpack("<i", struct.pack("<f", value))[0]


def _from_f32_bits(bits):
    return struct.unpack("<f", struct.pack("<i", bits))[0]


def _serial_results(extremum, inputs, extremum_active, add_active, save_add_old, sentinel):
    initial, operand, addend = inputs
    actions = []
    if extremum_active:
        actions.append("extremum")
    if add_active:
        actions.append("add")

    results = set()
    for order in permutations(actions):
        word = _f32_bits(initial)
        extremum_old = add_old = sentinel
        for action in order:
            if action == "extremum":
                extremum_old = word
                word = extremum(word, _f32_bits(operand))
            else:
                if save_add_old:
                    add_old = word
                word = _f32_bits(_from_f32_bits(word) + addend)
        results.add((word, extremum_old, add_old))
    return results


@pytest.mark.parametrize(
    ("op", "save_add_old", "add_has_holes"),
    [
        pytest.param("max", False, False, id="max-full-add"),
        pytest.param("min", False, False, id="min-full-add"),
        pytest.param("max", True, False, id="max-full-add-old"),
        pytest.param("min", True, False, id="min-full-add-old"),
        pytest.param("max", True, True, id="max-masked-add-old"),
    ],
)
def test_signed_atomic_extremum_with_aliasing_float_add(op, save_add_old, add_has_holes):
    # A full 32-word tile makes the old-value ADD eligible for locked block
    # DMA on A2. Give the residual-mask variant fewer tiles and launches.
    block = 32
    tiles, trials = (8, 2) if add_has_holes else (32, 4)
    guard = 8
    words = block * tiles
    old_sentinel = -123456789
    extremum_pattern = (True, False, True, False, False, True, False, True)
    add_pattern = (True, True, False, False, True, False, False, True) if add_has_holes else (True, )
    extremum_mask = [extremum_pattern[lane % len(extremum_pattern)] for lane in range(words)]
    add_mask = [add_pattern[lane % len(add_pattern)] for lane in range(words)]
    if op == "max":
        extremum = max
        cases = [(1., 4., 2.), (-1., -4., -2.), (-1., 2., 0.5)]
    else:
        extremum = min
        cases = [(4., 1., -2.), (-4., -1., 2.), (1., -2., -0.5)]

    # For lanes with two updates, both serial orders change the word at
    # each step. The final word and both old values must agree on one order.
    inputs = [cases[lane % len(cases)] for lane in range(words)]
    start_values, operands, addends = zip(*inputs)
    initial = torch.tensor([7.] * guard + list(start_values) + [-9.] * guard, dtype=torch.float32, device="cpu")
    operand_device = torch.tensor(operands, dtype=torch.float32, device="cpu").view(torch.int32).npu()
    addend_device = torch.tensor(addends, dtype=torch.float32, device="cpu").npu()
    extremum_mask_device = torch.tensor(extremum_mask, dtype=torch.int32, device="cpu").npu()
    add_mask_device = torch.tensor(add_mask, dtype=torch.int32, device="cpu").npu()
    old_initial = torch.full((words + 2 * guard, ), old_sentinel, dtype=torch.int32, device="cpu")
    initial_bits = initial.view(torch.int32).tolist()
    allowed = [
        _serial_results(extremum, input_values, extremum_active, add_active, save_add_old, old_sentinel)
        for input_values, extremum_active, add_active in zip(inputs, extremum_mask, add_mask)
    ]

    for trial in range(trials):
        floats = initial.npu()
        signed = floats.view(torch.int32)
        assert signed.data_ptr() == floats.data_ptr()
        extremum_old = old_initial.npu()
        add_old = old_initial.npu()
        _signed_extremum_and_add[(2 * tiles, )](
            signed,
            floats,
            operand_device,
            addend_device,
            extremum_mask_device,
            add_mask_device,
            extremum_old,
            add_old,
            IS_MIN=(op == "min"),
            SAVE_ADD_OLD=save_add_old,
            ADD_HAS_HOLES=add_has_holes,
            BLOCK=block,
            GUARD=guard,
        )
        final_bits = signed.cpu().tolist()
        extremum_old_bits = extremum_old.cpu().tolist()
        add_old_bits = add_old.cpu().tolist()
        assert final_bits[:guard] == initial_bits[:guard]
        assert final_bits[-guard:] == initial_bits[-guard:]
        for old_bits in (extremum_old_bits, add_old_bits):
            assert old_bits[:guard] == [old_sentinel] * guard
            assert old_bits[-guard:] == [old_sentinel] * guard
        for lane, legal in enumerate(allowed):
            position = guard + lane
            observed = (final_bits[position], extremum_old_bits[position], add_old_bits[position])
            assert observed in legal, (op, trial, lane, extremum_mask[lane], add_mask[lane], inputs[lane], observed,
                                       legal)
