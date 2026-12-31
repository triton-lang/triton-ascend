import math

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _sum_pair(a1, a2, b1, b2):
    return a1 + b1, a2 + b2


@triton.jit
def _welford_combine(mean_a, count_a, m2_a, mean_b, count_b, m2_b):
    count = count_a + count_b
    delta = mean_b - mean_a
    mean = mean_a + delta * (count_b / count)
    m2 = m2_a + m2_b + delta * delta * count_a * count_b / count
    return mean, count, m2


@triton.jit
def _pair_1d_kernel(X, O1, O2, N: tl.constexpr):
    i = tl.arange(0, N)
    x = tl.load(X + i)
    s, q = tl.reduce((x, x * x), 0, _sum_pair)
    tl.store(O1, s)
    tl.store(O2, q)


@triton.jit
def _pair_nd_kernel(X, O1, O2, SHAPE: tl.constexpr, AXIS: tl.constexpr, KEEP: tl.constexpr, TOTAL: tl.constexpr,
                    OUT_NUMEL: tl.constexpr):
    x = tl.reshape(tl.load(X + tl.arange(0, TOTAL)), SHAPE)
    s, q = tl.reduce((x, x * x), AXIS, _sum_pair, keep_dims=KEEP)
    k = tl.arange(0, OUT_NUMEL)
    tl.store(O1 + k, tl.reshape(s, (OUT_NUMEL, )))
    tl.store(O2 + k, tl.reshape(q, (OUT_NUMEL, )))


@triton.jit
def _welford_2d_kernel(X, MeanOut, M2Out, M: tl.constexpr, N: tl.constexpr, AXIS: tl.constexpr,
                       OUT_NUMEL: tl.constexpr):
    rows = tl.arange(0, M)
    cols = tl.arange(0, N)
    x = tl.load(X + rows[:, None] * N + cols[None, :])
    ones = tl.full((M, N), 1.0, dtype=tl.float32)
    zeros = tl.full((M, N), 0.0, dtype=tl.float32)
    mean, _count, m2 = tl.reduce((x, ones, zeros), AXIS, _welford_combine)
    k = tl.arange(0, OUT_NUMEL)
    tl.store(MeanOut + k, mean)
    tl.store(M2Out + k, m2)


@triton.jit
def _argmax_2d_kernel(X, IdxOut, M: tl.constexpr, N: tl.constexpr):
    rows = tl.arange(0, M)
    cols = tl.arange(0, N)
    x = tl.load(X + rows[:, None] * N + cols[None, :])
    idx = tl.argmax(x, axis=1)
    tl.store(IdxOut + rows, idx)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int32])
@pytest.mark.parametrize("n", [1, 64])
def test_two_input_1d_reduce(dtype, n):
    if dtype == torch.int32:
        x = torch.arange(1, n + 1, dtype=dtype, device="npu")
    else:
        x = torch.linspace(0.5, 2.0, n, dtype=dtype, device="npu")
    o1 = torch.empty(1, dtype=dtype, device="npu")
    o2 = torch.empty(1, dtype=dtype, device="npu")

    _pair_1d_kernel[(1, )](x, o1, o2, N=n)
    torch.npu.synchronize()

    expected_s = x.sum().to(dtype)
    expected_q = (x * x).sum().to(dtype)
    rtol = 1e-2 if dtype == torch.float16 else 1e-5
    atol = 1e-2 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(o1.cpu().squeeze(), expected_s.cpu(), rtol=rtol, atol=atol)
    torch.testing.assert_close(o2.cpu().squeeze(), expected_q.cpu(), rtol=rtol, atol=atol)


@pytest.mark.parametrize("shape,axis,keep", [
    ((1, 1), 1, False),
    ((16, 32), 1, False),
    ((16, 32), 0, False),
    ((16, 32), 1, True),
    ((32, 64), 1, False),
    ((2, 4, 8), 1, False),
    ((2, 4, 8), 2, False),
])
def test_two_input_nd_reduce(shape, axis, keep):
    total = math.prod(shape)
    out_numel = total // shape[axis]
    x = torch.linspace(-1.0, 2.0, total, dtype=torch.float32, device="npu").reshape(shape)
    o1 = torch.empty(out_numel, dtype=torch.float32, device="npu")
    o2 = torch.empty(out_numel, dtype=torch.float32, device="npu")

    _pair_nd_kernel[(1, )](x, o1, o2, SHAPE=shape, AXIS=axis, KEEP=keep, TOTAL=total, OUT_NUMEL=out_numel)
    torch.npu.synchronize()

    expected_s = x.sum(dim=axis).reshape(-1)
    expected_q = (x * x).sum(dim=axis).reshape(-1)
    torch.testing.assert_close(o1.cpu(), expected_s.cpu(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(o2.cpu(), expected_q.cpu(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("axis", [0, 1])
def test_three_input_2d_welford_reduce(axis):
    m, n = 8, 16
    out_numel = m if axis == 1 else n
    torch.manual_seed(0)
    x = torch.randn((m, n), dtype=torch.float32, device="npu")
    mean_out = torch.empty(out_numel, dtype=torch.float32, device="npu")
    m2_out = torch.empty(out_numel, dtype=torch.float32, device="npu")

    _welford_2d_kernel[(1, )](x, mean_out, m2_out, M=m, N=n, AXIS=axis, OUT_NUMEL=out_numel)
    torch.npu.synchronize()

    x_cpu = x.cpu()
    expected_mean = x_cpu.mean(dim=axis)
    expected_m2 = ((x_cpu - expected_mean.unsqueeze(axis))**2).sum(dim=axis)
    torch.testing.assert_close(mean_out.cpu(), expected_mean, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(m2_out.cpu(), expected_m2, rtol=1e-4, atol=1e-4)


def test_argmax_2d_regression():
    m, n = 16, 32
    torch.manual_seed(42)
    x = torch.randn((m, n), dtype=torch.float32, device="npu")
    idx_out = torch.empty(m, dtype=torch.int32, device="npu")

    _argmax_2d_kernel[(1, )](x, idx_out, M=m, N=n)
    torch.npu.synchronize()

    expected_idx = x.cpu().argmax(dim=1).to(torch.int32)
    torch.testing.assert_close(idx_out.cpu(), expected_idx)


if __name__ == "__main__":
    pytest.main([__file__])
