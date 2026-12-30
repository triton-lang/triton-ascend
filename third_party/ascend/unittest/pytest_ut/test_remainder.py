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
def _remainder_kernel(x_ptr, y_ptr, out_ptr):
    i = tl.arange(0, 4)
    tl.store(out_ptr + i, libdevice.remainder(tl.load(x_ptr + i), tl.load(y_ptr + i)))


@pytest.mark.skipif(arch_generation() != AscendArchGen.GEN5, reason="Requires the A5 libdevice bitcode")
def test_libdevice_remainder_large_quotients():
    # Issue #3919: the large-quotient fix keeps torch.remainder's floor-modulo convention.
    x = torch.tensor([5.0, 1e9, 1e20, 1e38], dtype=torch.float32)
    y = torch.tensor([3.0, 3.0, 3.0, 1.0], dtype=torch.float32)
    out = torch.empty_like(x, device="npu")
    _remainder_kernel[(1, )](x.npu(), y.npu(), out)
    expected = torch.remainder(x, y)
    torch.testing.assert_close(out.cpu().view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
