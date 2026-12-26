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

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.ascend.utils import AscendArchGen, arch_generation
from triton.language.extra.cann import libdevice


@triton.jit
def _ll2float_kernel(x_ptr, out_ptr, mode: tl.constexpr):
    i = tl.arange(0, 8)
    x = tl.load(x_ptr + i)
    if mode == "rn":
        y = libdevice.ll2float_rn(x)
    elif mode == "rz":
        y = libdevice.ll2float_rz(x)
    elif mode == "rd":
        y = libdevice.ll2float_rd(x)
    else:
        y = libdevice.ll2float_ru(x)
    tl.store(out_ptr + i, y)


# Issue #3881: check every lane, including the second half of an int64 tail.
@pytest.mark.skipif(arch_generation() != AscendArchGen.GEN5, reason="Requires the A5 libdevice bitcode")
@pytest.mark.parametrize("mode, value, expected", [
    ("rn", 123456789, 123456792),
    ("rz", 123456789, 123456784),
    ("rd", 123456789, 123456784),
    ("ru", 123456789, 123456792),
    ("ru", -123456789, -123456784),
])
def test_libdevice_ll2float_tail(mode, value, expected):
    x = torch.full((8, ), value, dtype=torch.int64, device="npu")
    out = torch.zeros(8, dtype=torch.float32, device="npu")
    _ll2float_kernel[(1, )](x, out, mode)
    expected = torch.full((8, ), expected, dtype=torch.float32)
    torch.testing.assert_close(out.cpu().view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
