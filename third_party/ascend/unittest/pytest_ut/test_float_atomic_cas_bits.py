import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

BLOCK = 32
PROGRAMS = 2
GUARD = 32


@triton.jit
def _float_atomic_cas_bits(
    words_ptr,
    compare_ptr,
    replacement_ptr,
    old_ptr,
    SCOPE: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    GUARD: tl.constexpr,
):
    pid = tl.program_id(0)
    lanes = pid * BLOCK + tl.arange(0, BLOCK)
    # In stride-two cases both positions within a pair are targets in separate blocks.
    positions = GUARD + lanes * STRIDE + pid % STRIDE
    compare = tl.load(compare_ptr + lanes)
    replacement = tl.load(replacement_ptr + lanes)
    old = tl.atomic_cas(words_ptr + positions, compare, replacement, sem="relaxed", scope=SCOPE)
    tl.store(old_ptr + GUARD + lanes, old)


CASES = [(f"{dtype}-{scope}-stride{stride}", dtype, scope, stride)
         for dtype in ("fp32", "fp16")
         for scope in ("gpu", "cta")
         for stride in (1, 2)]

# Width, integer storage dtype, floating pointer dtype, and encodings by name.
FORMATS = {
    "fp32": (32, torch.int32, tl.float32, {
        "+0": 0x00000000,
        "-0": 0x80000000,
        "+inf": 0x7F800000,
        "-inf": 0xFF800000,
        "nan-a": 0x7FC12345,
        "nan-b": 0x7FC54321,
        "-nan-a": 0xFFC12345,
        "one": 0x3F800000,
        "two": 0x40000000,
        "minus-two": 0xC0000000,
        "guard-base": 0x3E800000,
        "old-sentinel": 0xC1800000,
    }),
    "fp16": (16, torch.int16, tl.float16, {
        "+0": 0x0000,
        "-0": 0x8000,
        "+inf": 0x7C00,
        "-inf": 0xFC00,
        "nan-a": 0x7E15,
        "nan-b": 0x7EB2,
        "-nan-a": 0xFE15,
        "one": 0x3C00,
        "two": 0x4000,
        "minus-two": 0xC000,
        "guard-base": 0x3400,
        "old-sentinel": 0xCC00,
    }),
}

# Each lane is (initial, compare, replacement). For a successful CAS, the
# replacement differs in bits from the initial value so a missed update is visible.
LANES = (
    ("+0", "-0", "two"),
    ("-0", "+0", "two"),
    ("+0", "+0", "-0"),
    ("-0", "-0", "+0"),
    ("nan-a", "nan-a", "nan-b"),
    ("nan-a", "nan-b", "two"),
    ("nan-b", "nan-a", "one"),
    ("-nan-a", "-nan-a", "one"),
    ("nan-a", "-nan-a", "two"),
    ("one", "nan-a", "minus-two"),
    ("nan-b", "one", "minus-two"),
    ("+inf", "+inf", "-inf"),
    ("-inf", "-inf", "nan-a"),
    ("+inf", "-inf", "one"),
    ("two", "two", "-nan-a"),
    ("minus-two", "two", "one"),
)


def _npu_bits(values, storage_dtype):
    return torch.tensor(values, dtype=torch.int64, device="cpu").to(storage_dtype).npu()


def _assert_bits(storage, expected, width, label):
    bit_mask = (1 << width) - 1
    actual = [value & bit_mask for value in storage.cpu().tolist()]
    for index, (observed, wanted) in enumerate(zip(actual, expected)):
        assert observed == wanted, (
            f"{label}[{index}] has 0x{observed:0{width // 4}x}, expected 0x{wanted:0{width // 4}x}")


@pytest.mark.parametrize(
    ("dtype", "scope", "stride"),
    [pytest.param(dtype, scope, stride, id=name) for name, dtype, scope, stride in CASES],
)
def test_float_atomic_cas_bits(dtype, scope, stride):
    width, storage_dtype, pointer_dtype, bits = FORMATS[dtype]
    count = PROGRAMS * BLOCK
    initial, compare, replacement = zip(*(tuple(bits[name]
                                                for name in LANES[lane % len(LANES)])
                                          for lane in range(count)))
    positions = [GUARD + lane * stride + (lane // BLOCK) % stride for lane in range(count)]

    # Distinct guards and neighboring words expose writes outside the target lanes.
    words = [bits["guard-base"] + index for index in range(count * stride + 2 * GUARD)]
    expected_final = words.copy()
    for position, before, cmp, update in zip(positions, initial, compare, replacement):
        words[position] = before
        expected_final[position] = update if before == cmp else before

    old = [bits["old-sentinel"]] * (count + 2 * GUARD)
    expected_old = old.copy()
    expected_old[GUARD:GUARD + count] = initial

    # Allocate, transfer, and read back as integers. Reinterpret the pointers
    # for the kernel so signed zeros and NaN payloads survive the test harness.
    words_device = _npu_bits(words, storage_dtype)
    assert words_device.data_ptr() % 64 == 0
    compare_device = _npu_bits(compare, storage_dtype)
    replacement_device = _npu_bits(replacement, storage_dtype)
    old_device = _npu_bits(old, storage_dtype)
    _float_atomic_cas_bits[(PROGRAMS, )](
        triton.reinterpret(words_device, pointer_dtype),
        triton.reinterpret(compare_device, pointer_dtype),
        triton.reinterpret(replacement_device, pointer_dtype),
        triton.reinterpret(old_device, pointer_dtype),
        SCOPE=scope,
        STRIDE=stride,
        BLOCK=BLOCK,
        GUARD=GUARD,
    )

    _assert_bits(old_device, expected_old, width, "old")
    _assert_bits(words_device, expected_final, width, "final")
