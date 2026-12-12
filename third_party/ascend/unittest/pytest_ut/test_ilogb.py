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

import math

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.ascend.utils import is_register_based_arch
from triton.language.extra.cann import libdevice


@triton.jit
def _ilogb_kernel(X, Y, N: tl.constexpr, SHAPE: tl.constexpr):
    offsets = tl.arange(0, triton.next_power_of_2(N))
    x = tl.load(X + offsets, offsets < N, other=1.0)
    if len(SHAPE) == 2:
        x = x.reshape(SHAPE)
    y = libdevice.ilogb(x)
    tl.static_assert(y.dtype == tl.float32)
    tl.store(Y + offsets, y.reshape((triton.next_power_of_2(N), )), offsets < N)


@pytest.mark.parametrize("compile_mode", [None, "simd", "simt_only"], ids=["default", "simd", "simt"])
@pytest.mark.parametrize("shape", [(2, ), (63, ), (65, ), (4, 32)])
def test_ilogb_fp32_subnormal_exponents(compile_mode, shape):
    target = triton.runtime.driver.active.get_current_target()
    if compile_mode == "simt_only" and not is_register_based_arch(target.arch):
        pytest.skip("SIMT mode requires an Ascend 950 target")

    # Fixed IEEE encodings and hand-derived exponents catch the -126 clamp
    # without using device log2 (which may itself flush subnormal inputs).
    cases = [(0x000116C2, -133),  # FP32(1e-40), issue #3844.
             (0x00000001, -149),  # Smallest subnormal.
             (0x00000002, -148), (0x00000003, -148), (0x00000100, -141), (0x003FFFFF, -128), (0x00400000, -127),
             (0x006CE3EE, -127),  # FP32(1e-38).
             (0x007FFFFF, -127),  # Largest subnormal.
             (0x00800000, -126),  # Smallest normal.
             (0x00800001, -126), (0x3F000000, -1), (0x3F7FFFFF, -1), (0x3F800000, 0), (0x3FFFFFFF, 0), (0x40000000, 1),
             (0x7F7FFFFF, 127), (0x00000000, -(2**31)), (0x7F800000, 2**31 - 1), (0x7FC00000, -(2**31)),
             (0x7F800001, -(2**31)),  # Signaling NaN payload.
             ]
    cases += [(bits | 0x80000000, exponent) for bits, exponent in cases]
    n = math.prod(shape)
    cases = (cases * triton.cdiv(n, len(cases)))[:n]
    bits = torch.tensor([bits for bits, _ in cases], dtype=torch.int64).to(torch.int32)
    x = bits.view(torch.float32).reshape(shape).to("npu")
    expected = torch.tensor([exponent for _, exponent in cases], dtype=torch.float32).reshape(shape)
    output = torch.empty_like(x)
    options = {} if compile_mode is None else {"compile_mode": compile_mode}
    _ilogb_kernel[(1, )](x, output, N=n, SHAPE=shape, **options)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
