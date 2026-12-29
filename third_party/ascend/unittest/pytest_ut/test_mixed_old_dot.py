import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def mixed_old_dot(a, b, out, dst, old_out, pred):
    pid = tl.program_id(0)
    lane = tl.arange(0, 1)
    atomic_offset = 8 + pid * 8 + lane
    active = tl.load(pred + pid + lane) != 0
    zero = tl.full((1, ), 0, tl.uint32)

    if pid % 2 == 0:
        old = tl.atomic_min(dst + atomic_offset, tl.full((1, ), 6, tl.uint32), mask=active)
    else:
        old = zero

    # A masked-off atomic has no observable old value.
    old = tl.where(active, old, zero)
    tl.store(old_out + atomic_offset, old)

    i = tl.arange(0, 16)
    tile = i[:, None] * 16 + i[None, :]
    a_offset = pid * 512 + ((old & 1) * 256).to(tl.int32)
    lhs = tl.load(a + a_offset + tile)
    rhs = tl.load(b + pid * 256 + tile)
    result = tl.dot(lhs, rhs, out_dtype=tl.float32)
    tl.store(out + (pid + 1) * 256 + tile, result)


def test_mixed_old_dot():
    programs = 8
    identity = torch.eye(16, dtype=torch.float16, device="cpu")
    a = torch.stack([value * identity for value in range(1, 2 * programs + 1)])
    b = torch.arange(programs * 256, dtype=torch.float16, device="cpu").reshape(programs, 16, 16)
    out = torch.full((programs + 2, 16, 16), -1.0, dtype=torch.float32, device="npu")

    # p0 executes the atomic, p2 reaches it with a false mask, and the odd
    # programs skip the branch even though their predicates are true.
    pred = torch.tensor([1, 1, 0, 1, 1, 1, 1, 1], dtype=torch.int32, device="cpu").npu()
    raw = torch.arange(programs * 8 + 16, dtype=torch.int32, device="cpu") + 71
    raw[8] = -3  # uint32 0xFFFFFFFD selects A1, whereas the new value 6 selects A0.
    raw[8 + 4 * 8] = 4
    raw[8 + 6 * 8] = 21
    dst = raw.npu()
    old = torch.full_like(dst, -87)

    compiled = mixed_old_dot[(programs, )](
        a.npu(),
        b.npu(),
        out,
        triton.reinterpret(dst, tl.uint32),
        triton.reinterpret(old, tl.uint32),
        pred,
    )
    assert compiled.metadata.mix_mode == "mix"

    expected_dst = raw.clone()
    expected_dst[8] = 6
    expected_dst[8 + 6 * 8] = 6

    expected_old = torch.full_like(raw, -87)
    expected_old[8:8 + programs * 8:8] = torch.tensor([-3, 0, 0, 0, 4, 0, 21, 0], dtype=torch.int32, device="cpu")

    expected_out = torch.full((programs + 2, 16, 16), -1.0, dtype=torch.float32, device="cpu")
    scales = torch.tensor([2, 3, 5, 7, 9, 11, 14, 15], device="cpu")
    expected_out[1:-1] = b.float() * scales[:, None, None]

    assert torch.equal(dst.cpu(), expected_dst)
    assert torch.equal(old.cpu(), expected_old)
    assert torch.equal(out.cpu(), expected_out)
