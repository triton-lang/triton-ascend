# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Verify native and software dual-result UB loads."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_offline


@tla.jit
def split_records(X, Even, Odd, Base, DT: tl.constexpr, WIDTH: tl.constexpr, NATIVE: tl.constexpr):
    LANES: tl.constexpr = 2048 // WIDTH
    DIST: tl.constexpr = "DINTLV_B16" if WIDTH == 16 else "DINTLV_B32"
    STORE: tl.constexpr = "NORM_B16" if WIDTH == 16 else "NORM_B32"
    source = tla.alloc((2 * LANES + 32, ), DT)
    even = tla.alloc((LANES, ), DT)
    odd = tla.alloc((LANES, ), DT)
    tla.load_gm_to_ub(tla.view(X, source.shape), source)
    with tla.scope.simd():
        a, b = tla.simd.vld2(source[8], dist=DIST, off=Base, native=NATIVE)
        tla.simd.vsts(even[0], a, dist=STORE)
        tla.simd.vsts(odd[0], b, dist=STORE)
    tla.store_ub_to_gm(even, tla.view(Even, even.shape))
    tla.store_ub_to_gm(odd, tla.view(Odd, odd.shape))


TYPES = [(tl.float16, "fp16", 16), (tl.bfloat16, "bf16", 16), (tl.int16, "i16", 16), (tl.uint16, "u16", 16),
         (tl.float32, "fp32", 32), (tl.int32, "i32", 32), (tl.uint32, "u32", 32)]


@pytest.mark.parametrize("dtype, signature, width", TYPES)
@pytest.mark.parametrize("native", (False, True))
def test_ir(dtype, signature, width, native):
    module, _ = compile_offline(split_records,
                                dict(X=f"*{signature}", Even=f"*{signature}", Odd=f"*{signature}", Base="i32"),
                                dict(DT=dtype, WIDTH=width, NATIVE=native))
    text = str(module)
    assert text.count("ave.hir.vload") == (1 if native else 2)
    assert (f"<DINTLV_B{width}>" in text) == native


@pytest.mark.parametrize("dtype, width", [(torch.float16, 16), (torch.bfloat16, 16), (torch.int16, 16),
                                          (torch.float32, 32), (torch.int32, 32)])
def test_run(dtype, width):
    lanes = 2048 // width
    cpu_source = torch.arange(2 * lanes + 32, dtype=torch.int32).to(dtype)
    source = cpu_source.npu()
    even = torch.empty((lanes, ), dtype=dtype, device=source.device)
    odd = torch.empty_like(even)
    triton_dtype = {
        torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.int16: tl.int16, torch.float32: tl.float32,
        torch.int32: tl.int32
    }[dtype]
    split_records[(1, )](source, even, odd, 8, triton_dtype, width, True)
    assert torch.equal(even.cpu(), cpu_source[16:16 + 2 * lanes:2])
    assert torch.equal(odd.cpu(), cpu_source[17:16 + 2 * lanes:2])
