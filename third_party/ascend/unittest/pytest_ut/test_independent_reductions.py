import math

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _sum_pair(a, b, c, d):
    return a + c, b + d


@triton.jit
def _sum_product(a, b, c, d):
    return a + c, b * d


@triton.jit
def _pair_kernel(X, S, Q, SHAPE: tl.constexpr, AXIS: tl.constexpr, KEEP: tl.constexpr, PRODUCT: tl.constexpr,
                 N: tl.constexpr, M: tl.constexpr):
    x = tl.reshape(tl.load(X + tl.arange(0, N)), SHAPE)
    if PRODUCT:
        s, q = tl.reduce((x, x * x), AXIS, _sum_product, keep_dims=KEEP)
    else:
        s, q = tl.reduce((x, x * x), AXIS, _sum_pair, keep_dims=KEEP)
    k = tl.arange(0, M)
    tl.store(S + k, tl.reshape(s, (M, )))
    tl.store(Q + k, tl.reshape(q, (M, )))


@pytest.mark.parametrize("shape,axis,keep,product", [
    ((16, 16), 1, False, False),
    ((16, 16), 1, True, False),
    ((4, 8, 8), 1, False, False),
    ((4, 8, 8), 2, False, False),
    ((4, 8, 8), 2, False, True),
    ((2, 2, 4, 4), 1, False, False),
    ((2, 2, 2, 2, 4), 2, False, False),
])
def test_independent_pair(shape, axis, keep, product):
    n = math.prod(shape)
    m = n // shape[axis]
    # Keep products away from zero so a zero accumulator cannot pass.
    x = torch.linspace(0.75, 1.25, n, dtype=torch.float32).reshape(shape)
    s = torch.empty(m, device="npu", dtype=torch.float32)
    q = torch.empty_like(s)
    _pair_kernel[(1, )](x.npu(), s, q, shape, axis, keep, product, n, m)
    expected = x.square().prod(axis) if product else x.square().sum(axis)
    torch.testing.assert_close(s.cpu(), x.sum(axis).flatten(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(q.cpu(), expected.flatten(), rtol=1e-5, atol=1e-6)


@triton.jit
def _sum_five(a, b, c, d, e, f, g, h, i, j):
    return a + f, b + g, c + h, d + i, e + j


@triton.jit
def _five_kernel(X, Out):
    x = tl.reshape(tl.load(X + tl.arange(0, 256)), (16, 16))
    xx = x * x
    a, b, c, d, e = tl.reduce((x, xx, xx * x, xx * xx, xx * xx * x), 1, _sum_five)
    k = tl.arange(0, 16)
    tl.store(Out + k, a)
    tl.store(Out + 16 + k, b)
    tl.store(Out + 32 + k, c)
    tl.store(Out + 48 + k, d)
    tl.store(Out + 64 + k, e)


def test_independent_five():
    x = torch.linspace(-1, 1, 256, dtype=torch.float32).reshape(16, 16)
    out = torch.empty((5, 16), device="npu", dtype=torch.float32)
    _five_kernel[(1, )](x.npu(), out)
    expected = torch.stack([x.pow(k).sum(1) for k in range(1, 6)])
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-6)
