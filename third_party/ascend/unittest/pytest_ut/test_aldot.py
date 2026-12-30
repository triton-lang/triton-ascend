# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import torch
import torch_npu
import triton
import triton.language as tl
import pytest
import test_common
from triton.language.extra.cann import extension as al
from triton.backends.ascend.utils import is_compile_on_910_95


def zN_to_ND(t):
    if t.dim() == 2:
        return t
    return t.permute(1, 2, 0, 3).contiguous().view(t.shape[1] * t.shape[2], t.shape[0] * t.shape[3])


def ND_to_zN_A(t, b):
    M, K = t.shape
    M1, K1 = M // 16, K // b
    return t.view(M1, 16, K1, b).permute(2, 0, 1, 3).contiguous().view(K1, M1, 16, b)


def ND_to_zN_B(t, b):
    K, N = t.shape
    K1, N1 = K // 16, N // b
    return t.view(K1, 16, N1, b).permute(2, 0, 1, 3).contiguous().view(N1, K1, 16, b)


def ND_to_zN_C(t):
    M, N = t.shape
    M1, N1 = M // 16, N // 16
    return t.view(M1, 16, N1, 16).permute(2, 0, 1, 3).contiguous().view(N1, M1, 16, 16)


@triton.jit
def triton_dot_2(output_ptr, x_ptr, y_ptr, z_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, M1: tl.constexpr,
                 K1: tl.constexpr, K2: tl.constexpr, N1: tl.constexpr, a_fractal: tl.constexpr, b_fractal: tl.constexpr,
                 c_fractal: tl.constexpr, b: tl.constexpr):
    midx = tl.arange(0, M)
    kidx = tl.arange(0, K)
    nidx = tl.arange(0, N)
    x_mask = (midx[:, None] < M) & (kidx[None, :] < K)
    y_mask = (kidx[:, None] < K) & (nidx[None, :] < N)
    out_mask = (midx[:, None] < M) & (nidx[None, :] < N)
    Xidx = midx[:, None] * K + kidx[None, :]
    Yidx = kidx[:, None] * N + nidx[None, :]
    oidx = midx[:, None] * N + nidx[None, :]
    m1idx = tl.arange(0, M1)
    k1idx = tl.arange(0, K1)
    k2idx = tl.arange(0, K2)
    n1idx = tl.arange(0, N1)
    considx = tl.arange(0, 16)
    bidx = tl.arange(0, b)
    if a_fractal == "fractal":
        x_mask = (k1idx[:, None, None, None] < K1) & (m1idx[None, :, None, None] < M1) & (
            considx[None, None, :, None] < 16) & (bidx[None, None, None, :] < b)
        Xidx = k1idx[:, None, None, None] * M1 * 16 * b + \
               m1idx[None, :, None, None] * 16 * b + \
               considx[None, None, :, None] * b + \
               bidx[None, None, None, :]
    if b_fractal == "fractal":
        RB: tl.constexpr = 32 if b == 32 else 16
        k2bidx = tl.arange(0, K // RB)
        rbidx = tl.arange(0, RB)
        y_mask = (n1idx[:, None, None, None] < N1) & (k2bidx[None, :, None, None] < K // RB) & (
            rbidx[None, None, :, None] < RB) & (bidx[None, None, None, :] < b)
        Yidx = n1idx[:, None, None, None] * (K // RB) * RB * b + \
               k2bidx[None, :, None, None] * RB * b + \
               rbidx[None, None, :, None] * b + \
               bidx[None, None, None, :]
    if c_fractal == "fractal":
        n1cidx = tl.arange(0, N // 16)
        out_mask = (n1cidx[:, None, None, None] < N // 16) & (m1idx[None, :, None, None] < M1) & (
            considx[None, None, :, None] < 16) & (considx[None, None, None, :] < 16)
        oidx = n1cidx[:, None, None, None] * M1 * 16 * 16 + \
               m1idx[None, :, None, None] * 16 * 16 + \
               considx[None, None, :, None] * 16 + \
               considx[None, None, None, :]
    X = tl.load(x_ptr + Xidx, mask=x_mask, other=0.0)
    Y = tl.load(y_ptr + Yidx, mask=y_mask, other=0.0)
    Z = tl.load(z_ptr + oidx, mask=out_mask, other=0.0)
    ret = al.dot(X, Y, Z, format_a=a_fractal, format_b=b_fractal, format_c=c_fractal)
    tl.store(output_ptr + oidx, ret, mask=out_mask)


@pytest.mark.skipif(
    not is_compile_on_910_95(triton.runtime.driver.active.get_current_target().arch),
    reason="this case only support on a5",
)
def test_dot_2():
    sigtype = "float16"
    B, C, D = 16, 64, 32
    a_fractal = "fractal"
    b_fractal = "fractal"
    c_fractal = "fractal"

    bytes_per_elem = 2
    if (D * bytes_per_elem) % 32 != 0:
        pytest.skip(f"ACC constraint failed: N*bytes = {D * bytes_per_elem} must be multiple of 32")

    x0 = test_common.generate_tensor(shape=(B, C), dtype=sigtype).npu()
    x1 = test_common.generate_tensor(shape=(C, D), dtype=sigtype).npu()

    bias_dtype = 'float32'
    x2 = test_common.generate_tensor(shape=(B, D), dtype=bias_dtype).npu()

    x0_cpu = x0.to(torch.float32).cpu()
    x1_cpu = x1.to(torch.float32).cpu()
    x2_cpu = x2.to(torch.float32).cpu()
    ans = torch_npu.npu_fused_matmul(x0, x1, fused_op_type='16cast32') + x2

    b = 16
    if a_fractal == "fractal":
        x0 = ND_to_zN_A(x0, b)
    if b_fractal == "fractal":
        x1 = ND_to_zN_B(x1, b)
    if c_fractal == "fractal":
        output = torch.zeros((D // 16, B // 16, 16, 16), dtype=torch.float32).npu()
        x2 = ND_to_zN_C(x2)
    else:
        output = torch.zeros((B, D), dtype=torch.float32).npu()

    triton_dot_2[1, 1, 1](output, x0, x1, x2, B, C, D, B // 16, C // b, C // 16, D // b, a_fractal, b_fractal,
                          c_fractal, b)
    if c_fractal == "fractal":
        output = zN_to_ND(output)
    rtol, atol = (1e-2, 1e-2)
    torch.testing.assert_close(output, ans, rtol=rtol, atol=atol, equal_nan=True)
