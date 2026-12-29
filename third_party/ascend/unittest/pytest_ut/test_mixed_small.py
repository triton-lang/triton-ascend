import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.compiler.errors import MLIRCompilationError

from mixed_atomic_test_utils import xfail_nested_atomic_error


@triton.jit
def mixed_small(a, b, out, dst, old, pred, MODE: tl.constexpr):
    p = tl.program_id(0)
    i = tl.arange(0, 16)
    j = i[:, None] * 16 + i[None, :]
    y = tl.dot(tl.load(a + j), tl.load(b + j), out_dtype=tl.float32)
    tl.store(out + p * 256 + j, y)
    base = 8 + p * 8
    if MODE == 0:
        value = tl.atomic_min(dst + base, tl.full((), 5, tl.uint32))
        tl.store(old + base, value)
    elif MODE == 1:
        active = tl.load(pred + p) != 0
        value = tl.atomic_min(dst + base, tl.full((), 5, tl.uint32), active)
        tl.store(old + base, value, active)
    elif MODE == 2:
        k = tl.arange(0, 1)
        active = tl.load(pred + p + k) != 0
        value = tl.atomic_min(dst + base + k, tl.full((1, ), 5, tl.uint32), active)
        tl.store(old + base + k, value, active)
    elif MODE == 3:
        k = tl.arange(0, 8)
        active = (tl.load(pred + p + k) != 0) & (k < 1)
        value = tl.atomic_min(dst + base + k, tl.full((8, ), 5, tl.uint32), active)
        tl.store(old + base + k, value, active)
    elif MODE == 4:
        if p % 2 == 0:
            for t in range(0, 2):
                k = tl.arange(0, 8)
                value = tl.atomic_min(dst + base + k, tl.full((8, ), 5, tl.uint32))
                tl.store(old + base + k, value)
                y = tl.maximum(0.0, tl.dot(tl.load(a + j), tl.load(b + j), y))
            tl.store(out + p * 256 + j, y)
    else:
        k = tl.arange(0, 8)
        value = tl.atomic_min(dst + base + k, tl.full((8, ), 5, tl.uint32))
        tl.store(old + base + k, value)


@pytest.mark.parametrize("mode", range(6), ids=["scalar", "scalar-mask", "one", "cut", "nested", "full"])
def test_mixed_small(mode):
    n = 8
    a = torch.eye(16, dtype=torch.float16, device="cpu")
    b = torch.arange(256, dtype=torch.float32, device="cpu").reshape(16, 16).half()
    out = torch.full((n, 16, 16), -1.0, dtype=torch.float32, device="npu")
    pred = torch.arange(n + 8, device="cpu", dtype=torch.int32) % 2
    raw = torch.arange(n * 8 + 16, device="cpu", dtype=torch.int32) + 71
    raw[8:8 + n * 8:8] = torch.tensor([-3, -3, 0, 0, 3, 3, 77, 77], dtype=torch.int32, device="cpu")
    dst = raw.npu()
    old = torch.full_like(dst, -87)
    try:
        actual = mixed_small[(n, )](a.npu(), b.npu(), out, triton.reinterpret(dst, tl.uint32),
                                    triton.reinterpret(old, tl.uint32), pred.npu(), mode)
    except MLIRCompilationError as error:
        if mode == 4:
            xfail_nested_atomic_error(error, floating_point=False)
        raise
    assert actual.metadata.mix_mode == "mix"
    dot_expected = b.float().repeat(n, 1, 1)
    old_expected = torch.full_like(raw, -87)
    final = raw.clone()
    for p in range(n):
        pos = 8 + p * 8
        if mode == 4 and p % 2 == 1:
            continue
        if mode in (1, 2, 3) and not pred[p]:
            continue
        count = 8 if mode >= 4 else 1
        if mode == 4:
            dot_expected[p] *= 3
        before = raw[pos:pos + count]
        updated = torch.where((before < 0) | (before > 5), 5, before)
        old_expected[pos:pos + count] = updated if mode == 4 else before
        final[pos:pos + count] = updated
    assert torch.equal(out.cpu(), dot_expected)
    assert torch.equal(old.cpu(), old_expected)
    assert torch.equal(dst.cpu(), final)
