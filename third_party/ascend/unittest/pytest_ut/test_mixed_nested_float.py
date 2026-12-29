import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.compiler.errors import MLIRCompilationError

from mixed_atomic_test_utils import xfail_nested_atomic_error

PROGRAMS = 4
LANES = 8
STEPS = 2
FRAME = (PROGRAMS + 2) * LANES
OP_CASES = (("nested-fadd", False), ("nested-fmin", True))


@triton.jit
def mixed_nested_float(
    a,
    b,
    out,
    dst,
    old,
    pred,
    LANES: tl.constexpr,
    FRAME: tl.constexpr,
    USE_MIN: tl.constexpr,
):
    pid = tl.program_id(0)
    i = tl.arange(0, 16)
    j = i[:, None] * 16 + i[None, :]
    lhs = tl.load(a + j)
    acc = tl.dot(lhs, tl.load(b + j), out_dtype=tl.float32)
    if pid % 2 == 0:
        steps = tl.load(pred)
        for step in range(steps):
            k = tl.arange(0, LANES)
            base = LANES + pid * LANES
            step_pred = pred + step * FRAME
            active = tl.load(step_pred + base + k) != 0
            if USE_MIN:
                value = tl.atomic_min(dst + base + k, 1.0, active)
            else:
                value = tl.atomic_add(dst + base + k, 1.0, active)
            tl.store(old + step * FRAME + base + k, value, active)

            rhs = tl.load(b + (step + 1) * 256 + j)
            acc = tl.maximum(0.0, tl.dot(lhs, rhs, acc, out_dtype=tl.float32))
    tl.store(out + (pid + 1) * 256 + j, acc)


@pytest.mark.parametrize(
    "use_min",
    [pytest.param(use_min, id=name) for name, use_min in OP_CASES],
)
def test_mixed_nested_float(use_min):
    a = torch.eye(16, dtype=torch.float16, device="cpu")
    b = ((torch.arange((STEPS + 1) * 256, device="cpu") % 17) - 8).reshape(STEPS + 1, 16, 16).half()
    out = torch.full((PROGRAMS + 2, 16, 16), -777.0, dtype=torch.float32, device="npu")

    # Each step changes the irregular mask, with a lane shared across both steps.
    masks = torch.tensor(
        [[1, 0, 1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 1, 0, 0, 1]],
        dtype=torch.int32,
        device="cpu",
    )
    pred = torch.ones((STEPS, FRAME), dtype=torch.int32, device="cpu")
    pred[0, 0] = STEPS
    lanes = torch.arange(LANES, device="cpu")
    for pid in range(PROGRAMS):
        pred[:, LANES + pid * LANES + lanes] = masks.roll(pid, dims=1)

    index = torch.arange(FRAME, device="cpu")
    initial = (index + 24).float()
    initial[index % 3 == 0] *= -1
    old_initial = -901.0 - torch.arange(STEPS * FRAME, dtype=torch.float32, device="cpu").reshape(STEPS, FRAME)

    expected_dst = initial.clone()
    expected_old = old_initial.clone()
    expected_dot = torch.full(out.shape, -777.0, dtype=torch.float32, device="cpu")
    dot_tiles = b.float()
    for pid in range(PROGRAMS):
        accumulated = dot_tiles[0]
        if pid % 2 == 0:
            positions = LANES + pid * LANES + lanes
            for step in range(STEPS):
                active = positions[pred[step, positions] != 0]
                before = expected_dst[active]
                expected_old[step, active] = before
                if use_min:
                    expected_dst[active] = before.clamp_max(1.0)
                else:
                    expected_dst[active] = before + 1.0
                accumulated = (accumulated + dot_tiles[step + 1]).clamp_min(0.0)
        expected_dot[pid + 1] = accumulated

    dst = initial.npu()
    old = old_initial.npu()
    try:
        compiled = mixed_nested_float[(PROGRAMS, )](
            a.npu(),
            b.npu(),
            out,
            dst,
            old,
            pred.npu(),
            LANES=LANES,
            FRAME=FRAME,
            USE_MIN=use_min,
        )
    except MLIRCompilationError as error:
        xfail_nested_atomic_error(error, floating_point=True)
        raise
    assert compiled.metadata.mix_mode == "mix"

    # Full-buffer comparisons cover masked lanes, odd programs and both guards.
    torch.testing.assert_close(old.cpu(), expected_old, rtol=0, atol=0)
    torch.testing.assert_close(dst.cpu(), expected_dst, rtol=0, atol=0)
    torch.testing.assert_close(out.cpu(), expected_dot, rtol=0, atol=0)
