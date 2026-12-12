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
"""Verify software vld2 with a runtime element offset."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from triton.compiler.errors import CompilationError
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_offline


@tla.jit
def split_records(X, Even, Odd, Base):
    LANES: tl.constexpr = 64
    source = tla.alloc((2 * LANES + 32, ), tl.float32)
    even = tla.alloc((LANES, ), tl.float32)
    odd = tla.alloc((LANES, ), tl.float32)
    tla.load_gm_to_ub(tla.view(X, source.shape), source)
    with tla.scope.simd():
        a, b = tla.simd.vld2(source[8], dist="DINTLV_B32", off=Base)
        tla.simd.vsts(even[0], a)
        tla.simd.vsts(odd[0], b)
    tla.store_ub_to_gm(even, tla.view(Even, even.shape))
    tla.store_ub_to_gm(odd, tla.view(Odd, odd.shape))


def test_ir():
    sig = dict(X="*fp32", Even="*fp32", Odd="*fp32", Base="i32")
    module, _ = compile_offline(split_records, sig, {})
    text = str(module)
    assert text.count("ave.hir.vload <DINTLV_B32>") == 1
    assert "ave.hir.vdintlv" not in text


@pytest.mark.parametrize("base,message", [(25, "outside the buffer"), (-9, "outside the buffer"),
                                          (1.5, "scalar integers")])
def test_invalid_offset(base, message):
    sig = dict(X="*fp32", Even="*fp32", Odd="*fp32")
    with pytest.raises(CompilationError, match=message):
        compile_offline(split_records, sig, dict(Base=base))
