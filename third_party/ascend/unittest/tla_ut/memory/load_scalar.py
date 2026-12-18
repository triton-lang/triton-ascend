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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Scalar metadata reads from UB views."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError

from utils.tla_test_utils import compile_offline, lower_offline


@tla.jit
def scalar_lookup(X, I, Y, STATIC: tl.constexpr):
    with tla.scope.vector():
        entries = tla.alloc((8, ), tl.int32)
        tla.load_gm_to_ub(tla.view(X, (8, )), entries)
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
        if STATIC < 0:
            value = tla.load_scalar(entries, tl.load(I))
        else:
            value = tla.load_scalar(entries, (STATIC, ))
        tla.store_scalar(tla.view(Y, (1, )), value)


@pytest.mark.parametrize("index", [-1, 0, 7])
def test_scalar_lookup(index):
    signature = {"X": "*i32", "I": "*i32", "Y": "*i32"}
    module, ctx = compile_offline(scalar_lookup, signature, {"STATIC": index})
    lowered = str(lower_offline(module, ctx))
    assert any("memref.load" in line and "#hivm.address_space<ub>" in line for line in lowered.splitlines())


def test_scalar_lookup_checks_static_bounds():
    signature = {"X": "*i32", "I": "*i32", "Y": "*i32"}
    with pytest.raises(CompilationError, match="outside the source buffer"):
        compile_offline(scalar_lookup, signature, {"STATIC": 8})
