import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def mixed_add_cas(pa, pb, acc, dst, old, USE_CAS: tl.constexpr, CTA: tl.constexpr):
    p = tl.program_id(0)
    i = tl.arange(0, 16)
    j = i[:, None] * 16 + i[None, :]
    a = tl.load(pa + j)
    b = tl.load(pb + j)
    y = tl.dot(a, b, out_dtype=tl.float32)
    tl.store(acc + p * 256 + j, y)
    k = tl.arange(0, 16)
    off = 8 + p * 16 + k
    if CTA:
        if USE_CAS:
            result = tl.atomic_cas(dst + off, k + 50, k - 99, scope="cta")
        else:
            result = tl.atomic_add(dst + off, k - 99, scope="cta")
    else:
        if USE_CAS:
            result = tl.atomic_cas(dst + off, k + 50, k - 99, scope="gpu")
        else:
            result = tl.atomic_add(dst + off, k - 99, scope="gpu")
    tl.store(old + off, result)


@pytest.mark.parametrize("cas", [False, True])
@pytest.mark.parametrize("cta", [False, True])
def test_mixed_add_and_cas(cas, cta):
    n = 8
    a = ((torch.arange(256, device="cpu") % 13) - 6).reshape(16, 16).half()
    b = ((torch.arange(256, device="cpu") % 9) - 3).reshape(16, 16).half()
    base = torch.arange(16, device="cpu", dtype=torch.int32)
    words = base.repeat(n) + 50
    words[1::2] += 9
    guard = torch.full((8, ), -1987654, dtype=torch.int32, device="cpu")
    dst = torch.cat((guard, words, guard)).npu()
    old = torch.full_like(dst, -1876531)
    dot = torch.full((n, 16, 16), -7789.0, device="npu", dtype=torch.float32)
    built = mixed_add_cas[(n, )](a.npu(), b.npu(), dot, dst, old, cas, cta)
    assert built.metadata.mix_mode == "mix"
    spec = built.run.launch_spec
    print("launched", spec)
    if getattr(built.metadata, "bs_task_type", None) is not None:
        assert spec.mix_ratio == 1 and spec.participant_factor == 1
    torch.testing.assert_close(dot.cpu(), (a.float() @ b.float()).expand(n, 16, 16), atol=0, rtol=0)
    old_guard = torch.full_like(guard, -1876531)
    expected = torch.where(words == base.repeat(n) + 50,
                           base.repeat(n) - 99, words) if cas else words + base.repeat(n) - 99
    assert torch.equal(old.cpu(), torch.cat((old_guard, words, old_guard)))
    assert torch.equal(dst.cpu(), torch.cat((guard, expected, guard)))
