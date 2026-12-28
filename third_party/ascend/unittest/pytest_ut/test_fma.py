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
def _fma_kernel(a_ptr, b_ptr, c_ptr, out_ptr, op: tl.constexpr):
    i = tl.arange(0, 1)
    a = tl.load(a_ptr + i)
    b = tl.load(b_ptr + i)
    c = tl.load(c_ptr + i)
    if op == "fma":
        result = libdevice.fma(a, b, c)
    elif op == "fma_rn":
        result = libdevice.fma_rn(a, b, c)
    elif op == "fma_rd":
        result = libdevice.fma_rd(a, b, c)
    elif op == "fma_ru":
        result = libdevice.fma_ru(a, b, c)
    else:
        result = libdevice.fma_rz(a, b, c)
    tl.store(out_ptr + i, result)


@pytest.mark.skipif(arch_generation() != AscendArchGen.GEN5, reason="Requires the A5 libdevice bitcode")
@pytest.mark.parametrize("op", ["fma", "fma_rn", "fma_rd", "fma_ru", "fma_rz"])
def test_libdevice_fma_single_rounding(op):
    # Issue #3944: (1 + 2^-23) * (1 - 2^-23) - 1 is exactly -2^-46 in every rounding mode.
    a, b, c = [torch.tensor([v], dtype=torch.float32, device="npu") for v in (1 + 2**-23, 1 - 2**-23, -1.0)]
    out = torch.empty_like(a)
    _fma_kernel[(1, )](a, b, c, out, op, compile_mode="simd", enable_mixed_cv=True, multibuffer=False, num_stages=1,
                       num_warps=4, tile_mix_cube_loop=2, tile_mix_vector_loop=2)
    expected = torch.tensor([-2**-46], dtype=torch.float32)
    torch.testing.assert_close(out.cpu().view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)
