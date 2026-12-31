import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

TILE = 16
BLOCK = 32
GUARD = 32
OLD_SENTINEL = -123456789


@triton.jit
def _mixed_atomic_extrema(
    a_ptr,
    b_ptr,
    dot_ptr,
    dst_ptr,
    val_ptr,
    mask_ptr,
    old_ptr,
    add_ptr,
    IS_MIN: tl.constexpr,
    SAVE_OLD: tl.constexpr,
    WITH_ADD: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    GUARD: tl.constexpr,
):
    pid = tl.program_id(0)
    indices = tl.arange(0, TILE)
    tile = indices[:, None] * TILE + indices[None, :]
    a = tl.load(a_ptr + tile)
    b = tl.load(b_ptr + tile)
    dot = tl.dot(a, b, out_dtype=tl.float32)
    tl.store(dot_ptr + (pid * TILE * TILE + tile), dot)

    lane = tl.arange(0, BLOCK)
    values = tl.load(val_ptr + lane)
    active = tl.load(mask_ptr + lane) != 0
    if WITH_ADD:
        active = active & (pid == 0)
    target = dst_ptr + GUARD + lane
    if IS_MIN:
        old = tl.atomic_min(target, values, active)
    else:
        old = tl.atomic_max(target, values, active)
    if SAVE_OLD:
        tl.store(old_ptr + GUARD + lane, old.to(tl.int32, bitcast=True), active)
    if WITH_ADD:
        addends = tl.load(add_ptr + lane)
        tl.atomic_add(target, addends, pid == 1)


def _extremum_words(op, before, value):
    # FP32 extrema use a signed or unsigned integer comparison based on the
    # argument's sign bit. Keep NaN payloads and signed zeros in the reference.
    signed, unsigned = (torch.minimum, torch.maximum) if op == "min" else (torch.maximum, torch.minimum)
    negative = unsigned(before.long() & 0xFFFFFFFF, value.long() & 0xFFFFFFFF).int()
    return torch.where(value < 0, negative, signed(before, value))


def _guarded(words):
    left = 0x3E100020 + torch.arange(GUARD, dtype=torch.int32, device="cpu")
    return torch.cat((left, words, -left))


def _dot_inputs():
    # Small integer products and their sums are exactly representable in FP32.
    positions = torch.arange(TILE * TILE, dtype=torch.int32, device="cpu").reshape(TILE, TILE)
    a = ((positions % 11) - 5).half()
    b = (((positions // 3) % 13) - 6).half()
    return a.npu(), b.npu(), a.float() @ b.float()


@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize("save_old", [False, True])
def test_mixed_masked_atomic_extrema_bits(op, save_old):
    pairs = [
        (0x00000000, 0x80000000),
        (0x80000000, 0x00000000),
        (0x7F800000, 0xFF800000),
        (0xFF800000, 0x7F800000),
        (0x3FA00000, 0x7FC00001),
        (0x7FC00001, 0x3F800000),
        (0xBF800000, 0xFFC00002),
        (0xFFC00002, 0xBF800000),
        (0x7FC00001, 0x7FC12345),
        (0xFFC00002, 0xFFC54321),
        (0x7FC12345, 0xFFC54321),
        (0xFFC54321, 0x7FC12345),
        (0x3F800000, 0x40000000),
        (0xC0000000, 0xBF800000),
        (0x3F800000, 0xBF800000),
        (0xBF800000, 0x3F800000),
    ]
    # Keep both the active words and an identical masked copy in one tile.
    initial, values = torch.tensor(pairs * 2, dtype=torch.int64, device="cpu").int().unbind(dim=1)
    active = torch.arange(BLOCK, device="cpu") < len(pairs)
    mask = active.int().npu()
    dst = _guarded(initial).npu()
    old_initial = _guarded(torch.full_like(initial, OLD_SENTINEL))
    a, b, expected_dot = _dot_inputs()
    expected = initial

    for operands in (values, values.roll(4)):
        before = expected
        expected = torch.where(active, _extremum_words(op, before, operands), before)
        operands = operands.contiguous().npu().view(torch.float32)
        old = old_initial.npu()
        dot = torch.full((TILE, TILE), -1234567.0, dtype=torch.float32, device="npu")
        compiled = _mixed_atomic_extrema[(1, )](
            a,
            b,
            dot,
            dst.view(torch.float32),
            operands,
            mask,
            old,
            operands,
            IS_MIN=(op == "min"),
            SAVE_OLD=save_old,
            WITH_ADD=False,
            TILE=TILE,
            BLOCK=BLOCK,
            GUARD=GUARD,
        )

        assert compiled.metadata.mix_mode == "mix"
        torch.testing.assert_close(dot.cpu(), expected_dot, rtol=0, atol=0)
        torch.testing.assert_close(dst.cpu(), _guarded(expected), rtol=0, atol=0)
        if save_old:
            expected_old = torch.where(active, before, OLD_SENTINEL)
            torch.testing.assert_close(old.cpu(), _guarded(expected_old), rtol=0, atol=0)


@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize("save_old", [False, True])
def test_mixed_atomic_extrema_and_add_order(op, save_old):
    if op == "min":
        cases = [(4., 1., -2.), (-1., -4., -2.), (4., -2., -1.), (4., 1., -4.)]
    else:
        cases = [(1., 4., 2.), (-4., -1., 2.), (-4., 2., 1.), (1., 4., 5.)]
    initial, values, addends = torch.tensor(cases * (BLOCK // len(cases)), dtype=torch.float32,
                                            device="cpu").t().contiguous().unbind()
    active = torch.arange(BLOCK, device="cpu") < BLOCK // 2
    initial_bits, value_bits = initial.view(torch.int32), values.view(torch.int32)
    after_extremum = torch.where(active, _extremum_words(op, initial_bits, value_bits), initial_bits)
    extremum_then_add = (after_extremum.view(torch.float32) + addends).view(torch.int32)
    after_add = (initial + addends).view(torch.int32)
    add_then_extremum = torch.where(active, _extremum_words(op, after_add, value_bits), after_add)

    guarded_initial = _guarded(initial_bits)
    dst = guarded_initial.npu()
    old_initial = _guarded(torch.full_like(initial_bits, OLD_SENTINEL))
    old = old_initial.npu()
    a, b, expected_dot = _dot_inputs()
    dot = torch.full((2, TILE, TILE), -1234567.0, dtype=torch.float32, device="npu")
    compiled = _mixed_atomic_extrema[(2, )](
        a,
        b,
        dot,
        dst.view(torch.float32),
        values.npu(),
        active.int().npu(),
        old,
        addends.npu(),
        IS_MIN=(op == "min"),
        SAVE_OLD=save_old,
        WITH_ADD=True,
        TILE=TILE,
        BLOCK=BLOCK,
        GUARD=GUARD,
    )

    assert compiled.metadata.mix_mode == "mix"
    torch.testing.assert_close(dot.cpu(), expected_dot.expand_as(dot), rtol=0, atol=0)
    observed = dst.cpu()
    assert torch.equal(observed[:GUARD], guarded_initial[:GUARD])
    assert torch.equal(observed[-GUARD:], guarded_initial[-GUARD:])
    result = observed[GUARD:-GUARD]
    matches_first = result == extremum_then_add
    matches_second = result == add_then_extremum
    if save_old:
        # The returned value and final word must come from the same ordering.
        observed_old = old.cpu()
        assert torch.equal(observed_old[:GUARD], old_initial[:GUARD])
        assert torch.equal(observed_old[-GUARD:], old_initial[-GUARD:])
        old_words = observed_old[GUARD:-GUARD]
        matches_first &= old_words == torch.where(active, initial_bits, OLD_SENTINEL)
        matches_second &= old_words == torch.where(active, after_add, OLD_SENTINEL)
    illegal = ~(matches_first | matches_second)
    assert not illegal.any(), (op, save_old, illegal.nonzero().flatten().tolist())
