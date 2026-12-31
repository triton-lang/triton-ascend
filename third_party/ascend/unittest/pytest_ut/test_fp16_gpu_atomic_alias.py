import struct

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.ascend.utils import AscendArchGen, arch_generation

BLOCK = 32
PAIRS = 32
GUARD = 16
OLD_SENTINEL = -23.0
FIRST_MASK = (True, True, False, False, False, True, False, True)
ADD_MASK = (True, False, True, False, True, False, False, True)


@triton.jit
def _half_atomic_pair(
    words_ptr,
    old_ptr,
    first_mask_ptr,
    add_mask_ptr,
    USE_CAS: tl.constexpr,
    MASK_ADD: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    GUARD: tl.constexpr,
):
    pid = tl.program_id(0)
    pair = pid // 2
    offsets = pair * BLOCK + tl.arange(0, BLOCK)
    # Alternate the updated halfword between pairs in the stride-two cases.
    words = words_ptr + GUARD + offsets * STRIDE + pair % STRIDE
    old_out = old_ptr + GUARD + offsets
    if pid % 2 == 0:
        one = tl.full((BLOCK, ), 1.0, tl.float16)
        if USE_CAS:
            zero = tl.full((BLOCK, ), 0.0, tl.float16)
            old = tl.atomic_cas(words, zero, one, sem="relaxed", scope="gpu")
            tl.store(old_out, old)
        else:
            first_mask = tl.load(first_mask_ptr + offsets) != 0
            old = tl.atomic_add(words, one, first_mask, sem="relaxed", scope="gpu")
            tl.store(old_out, old, first_mask)
    else:
        two = tl.full((BLOCK, ), 2.0, tl.float16)
        if MASK_ADD:
            add_mask = tl.load(add_mask_ptr + offsets) != 0
            tl.atomic_add(words, two, add_mask, sem="relaxed", scope="gpu")
        else:
            tl.atomic_add(words, two, sem="relaxed", scope="gpu")


# Name, CAS on the first program, residual mask on the second, halfword stride.
CASES = (
    ("cas-add-full", True, False, 1),
    ("cas-add-masked", True, True, 1),
    ("cas-add-full-neighbor", True, False, 2),
    ("cas-add-masked-neighbor", True, True, 2),
    ("add-add-masked-full", False, False, 1),
    ("add-add-masked-masked", False, True, 1),
)


def _f16_bits(value):
    return struct.unpack("<h", struct.pack("<e", value))[0]


def _allowed(use_cas, first_active, add_active):
    # Tuples are (first operation's old value, final value). If the ADD
    # runs before CAS, CAS observes 2 and leaves the target at 2.
    if not first_active:
        values = {(OLD_SENTINEL, 2.0 if add_active else 0.0)}
    elif not add_active:
        values = {(0.0, 1.0)}
    else:
        values = {(0.0, 3.0), (2.0, 2.0 if use_cas else 3.0)}
    return {(_f16_bits(old), _f16_bits(final)) for old, final in values}


@pytest.mark.parametrize(
    ("use_cas", "mask_add", "stride"),
    [pytest.param(use_cas, mask_add, stride, id=name) for name, use_cas, mask_add, stride in CASES],
)
def test_fp16_gpu_atomic_alias(use_cas, mask_add, stride):
    count = PAIRS * BLOCK
    span = stride * count
    positions = [GUARD + stride * lane + (lane // BLOCK) % stride for lane in range(count)]
    first_active = [use_cas or FIRST_MASK[(lane + lane // BLOCK) % len(FIRST_MASK)] for lane in range(count)]
    add_active = [not mask_add or ADD_MASK[(lane + lane // BLOCK) % len(ADD_MASK)] for lane in range(count)]
    allowed = [_allowed(use_cas, first, add) for first, add in zip(first_active, add_active)]

    # Distinct exact halfwords make corruption of a neighbor or guard visible.
    init = torch.tensor([8.0 + lane % 13 for lane in range(span + 2 * GUARD)], dtype=torch.float16, device="cpu")
    init[-GUARD:] *= -1
    init[positions] = 0.0
    init_bits = init.view(torch.int16).tolist()
    old_init = torch.full((count + 2 * GUARD, ), OLD_SENTINEL, dtype=torch.float16, device="cpu")
    old_sentinel_bits = _f16_bits(OLD_SENTINEL)
    first_mask = torch.tensor(first_active, dtype=torch.int32, device="cpu").npu()
    add_mask = torch.tensor(add_active, dtype=torch.int32, device="cpu").npu()

    for trial in range(2 if mask_add or not use_cas else 4):
        words = init.npu()
        old = old_init.npu()
        compiled = _half_atomic_pair[(2 * PAIRS, )](
            words,
            old,
            first_mask,
            add_mask,
            USE_CAS=use_cas,
            MASK_ADD=mask_add,
            STRIDE=stride,
            BLOCK=BLOCK,
            GUARD=GUARD,
        )
        assert compiled.metadata.mix_mode == "aiv"

        final_bits = words.cpu().view(torch.int16).tolist()
        old_bits = old.cpu().view(torch.int16).tolist()
        assert final_bits[:GUARD] == init_bits[:GUARD]
        assert final_bits[-GUARD:] == init_bits[-GUARD:]
        assert old_bits[:GUARD] == [old_sentinel_bits] * GUARD
        assert old_bits[-GUARD:] == [old_sentinel_bits] * GUARD
        for lane, (position, legal) in enumerate(zip(positions, allowed)):
            observed = (old_bits[GUARD + lane], final_bits[position])
            assert observed in legal, (trial, lane, first_active[lane], add_active[lane], observed, legal)
            if stride == 2:
                neighbor = position ^ 1
                assert final_bits[neighbor] == init_bits[neighbor], (trial, lane, neighbor)


@triton.jit
def _half_atomic_word_pair(
    words_ptr,
    old_ptr,
    first_mask_ptr,
    add_mask_ptr,
    USE_CAS: tl.constexpr,
    MASK_ADD: tl.constexpr,
    FIRST_SCOPE: tl.constexpr,
    ADD_SCOPE: tl.constexpr,
    BLOCK: tl.constexpr,
    GUARD: tl.constexpr,
):
    pid = tl.program_id(0)
    pair = pid // 2
    offsets = pair * BLOCK + tl.arange(0, BLOCK)
    # Each lane addresses one 32-bit word. Swap which PID gets the high
    # half on alternating pairs while keeping each group's stride at two.
    half = (pair % 2) ^ (pid % 2)
    words = words_ptr + GUARD + 2 * offsets + half
    if pid % 2 == 0:
        one = tl.full((BLOCK, ), 1.0, tl.float16)
        if USE_CAS:
            zero = tl.full((BLOCK, ), 0.0, tl.float16)
            old = tl.atomic_cas(words, zero, one, sem="relaxed", scope=FIRST_SCOPE)
            tl.store(old_ptr + GUARD + offsets, old)
        else:
            first_mask = tl.load(first_mask_ptr + offsets) != 0
            old = tl.atomic_add(words, one, first_mask, sem="relaxed", scope=FIRST_SCOPE)
            tl.store(old_ptr + GUARD + offsets, old, first_mask)
    else:
        two = tl.full((BLOCK, ), 2.0, tl.float16)
        if MASK_ADD:
            add_mask = tl.load(add_mask_ptr + offsets) != 0
            tl.atomic_add(words, two, add_mask, sem="relaxed", scope=ADD_SCOPE)
        else:
            tl.atomic_add(words, two, sem="relaxed", scope=ADD_SCOPE)


WORD_CASES = (
    ("cas-add-split-word-full", True, False),
    ("cas-add-split-word-masked", True, True),
    ("add-add-split-word-masked-full", False, False),
    ("add-add-split-word-masked-masked", False, True),
)

CTA_WORD_CASES = tuple((f"{name}-{first_scope}-{add_scope}", use_cas, mask_add, first_scope, add_scope)
                       for first_scope, add_scope in (("cta", "gpu"), ("cta", "cta"), ("gpu", "cta"))
                       for name, use_cas, mask_add in WORD_CASES)


@pytest.mark.parametrize(
    ("use_cas", "mask_add", "first_scope", "add_scope"),
    [pytest.param(use_cas, mask_add, "gpu", "gpu", id=name)
     for name, use_cas, mask_add in WORD_CASES] + [pytest.param(*case[1:], id=case[0]) for case in CTA_WORD_CASES],
)
def test_fp16_gpu_atomic_split_word(use_cas, mask_add, first_scope, add_scope):
    options = {}
    if "cta" in (first_scope, add_scope):
        target = triton.runtime.driver.active.get_current_target()
        if arch_generation(target.arch) != AscendArchGen.GEN5:
            pytest.skip("CTA split-word atomics require an Ascend 950 target")
        options["compile_mode"] = "simd_simt_template"
    count = PAIRS * BLOCK
    first_indices = []
    add_indices = []
    first_active = []
    add_active = []
    init_values = [0.0] * (2 * count + 2 * GUARD)
    init_values[:GUARD] = [32.0 + lane for lane in range(GUARD)]
    init_values[-GUARD:] = [-32.0 - lane for lane in range(GUARD)]
    expected = []
    for lane in range(count):
        pair = lane // BLOCK
        first_half = pair % 2
        first_index = GUARD + 2 * lane + first_half
        add_index = GUARD + 2 * lane + 1 - first_half
        first_indices.append(first_index)
        add_indices.append(add_index)
        do_first = use_cas or FIRST_MASK[(lane + pair) % len(FIRST_MASK)]
        do_add = not mask_add or ADD_MASK[(lane + pair) % len(ADD_MASK)]
        first_active.append(do_first)
        add_active.append(do_add)

        first_before = 0.0 if use_cas else -8.0 + lane % 5
        add_before = 16.0 + lane % 7
        init_values[first_index] = first_before
        init_values[add_index] = add_before
        # The two serial orders agree on this exact triple because they
        # update distinct halfwords. The source scopes need not overlap.
        # Both active updates must be present in the final word.
        expected.append((
            _f16_bits(first_before if do_first else OLD_SENTINEL),
            _f16_bits(first_before + 1.0 if do_first else first_before),
            _f16_bits(add_before + 2.0 if do_add else add_before),
        ))

    init = torch.tensor(init_values, dtype=torch.float16, device="cpu")
    init_bits = init.view(torch.int16).tolist()
    old_init = torch.full((count + 2 * GUARD, ), OLD_SENTINEL, dtype=torch.float16, device="cpu")
    old_guard = [_f16_bits(OLD_SENTINEL)] * GUARD
    first_mask = torch.tensor(first_active, dtype=torch.int32, device="cpu").npu()
    add_mask = torch.tensor(add_active, dtype=torch.int32, device="cpu").npu()

    for trial in range(2 if mask_add or not use_cas else 4):
        words = init.npu()
        old = old_init.npu()
        base = words.data_ptr()
        assert base % 4 == 0 and words.element_size() == 2 and words.stride() == (1, )
        for lane, (first_index, add_index) in enumerate(zip(first_indices, add_indices)):
            first_addr = base + 2 * first_index
            add_addr = base + 2 * add_index
            expected_word = base // 4 + GUARD // 2 + lane
            assert first_addr // 4 == add_addr // 4 == expected_word
            expected_halves = (0, 2) if (lane // BLOCK) % 2 == 0 else (2, 0)
            assert (first_addr % 4, add_addr % 4) == expected_halves

        compiled = _half_atomic_word_pair[(2 * PAIRS, )](
            words,
            old,
            first_mask,
            add_mask,
            USE_CAS=use_cas,
            MASK_ADD=mask_add,
            FIRST_SCOPE=first_scope,
            ADD_SCOPE=add_scope,
            BLOCK=BLOCK,
            GUARD=GUARD,
            **options,
        )
        assert compiled.metadata.mix_mode == "aiv"
        if options:
            assert compiled.metadata.compile_on_910_95 is True
            assert compiled.metadata.compile_mode == "simd_simt_template"

        final_bits = words.cpu().view(torch.int16).tolist()
        old_bits = old.cpu().view(torch.int16).tolist()
        assert final_bits[:GUARD] == init_bits[:GUARD]
        assert final_bits[-GUARD:] == init_bits[-GUARD:]
        assert old_bits[:GUARD] == old_bits[-GUARD:] == old_guard
        for lane, (first_index, add_index) in enumerate(zip(first_indices, add_indices)):
            observed = (old_bits[GUARD + lane], final_bits[first_index], final_bits[add_index])
            assert observed == expected[lane], (
                trial,
                lane,
                first_active[lane],
                add_active[lane],
                observed,
                expected[lane],
            )
