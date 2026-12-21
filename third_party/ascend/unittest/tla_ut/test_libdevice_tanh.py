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
"""Hyperbolic tangent custom-call ABI, aliasing and frontend validation."""

import re

import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError

from utils.tla_test_utils import Options, compile_offline, lower_offline


class A5Options(Options):
    arch = "Ascend950"
    num_warps = 32


@tla.jit
def hyperbolic_tangent(X, Y, PRECISION: tl.constexpr, INPLACE: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((64, ), tl.float32)
        tla.load_gm_to_ub(tla.view(X, (64, )), src)
        if INPLACE:
            dst = src
        else:
            dst = tla.alloc((64, ), tl.float32)
        if PRECISION == "default":
            tla.libdevice.tanh(src, dst)
        else:
            tla.libdevice.tanh(src, dst, high_precision=PRECISION)
        tla.store_ub_to_gm(dst, tla.view(Y, (64, )))


@pytest.mark.parametrize("precision", ["default", False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_tanh_custom_call(precision, inplace):
    module, ctx = compile_offline(hyperbolic_tangent, {"X": "*fp32", "Y": "*fp32"},
                                  {"PRECISION": precision, "INPLACE": inplace}, options=A5Options())
    lowered = lower_offline(module, ctx)
    assert lowered.verify()
    text = str(lowered)
    calls = [line for line in text.splitlines() if "hivm.hir.custom " in line]
    assert len(calls) == 1
    call = calls[0]
    symbol = "tanh_fp32" if precision is True else "fast_tanh_fp32"
    for attr in (f'symbol = "{symbol}"', 'bitcode = ""', 'arg_attrs = []',
                 '#hivm.inline_mode<always_inline>', '#hivm.vf_mode<SIMD>', '#hivm.pipe<PIPE_V>',
                 '#hivm.tcore_type<VECTOR>'):
        assert attr in call
    assert ' = hivm.hir.custom' not in call
    assert call.count('memref<64xf32') == 2
    assert "tmps(" not in call
    operands = re.search(r'ins\((%[\w]+)\s*:.*outs\((%[\w]+)\s*:', call)
    assert operands, call
    src, dst = operands.groups()
    assert (src == dst) == inplace
    store = next(line for line in text.splitlines() if "hivm.hir.store " in line)
    assert re.search(rf'ins\({re.escape(dst)}\s*:', store), store
    entry = next(line for line in text.splitlines() if 'func.func ' in line)
    assert '#hivm.func_core_type<AIV>' in entry
    assert '#hivm.vf_mode<MIX>' not in entry
    assert 'parallel_mode = "simd"' in entry


@tla.jit
def invalid_tanh(X, CASE: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((64, ), tl.float32)
        dst = tla.alloc((64, ), tl.float32)
        if CASE == "src_dtype":
            src = tla.alloc((64, ), tl.float16)
        elif CASE == "dst_dtype":
            dst = tla.alloc((64, ), tl.float16)
        elif CASE == "shape":
            dst = tla.alloc((32, ), tl.float32)
        elif CASE == "space":
            src = tla.view(X, (64, ))
        elif CASE == "src_rank":
            src = tla.alloc((8, 8), tl.float32)
        elif CASE == "dst_rank":
            dst = tla.alloc((8, 8), tl.float32)
        elif CASE == "src_offset":
            src = tla.subview(src, (1, ), (32, ))
        elif CASE == "dst_offset":
            dst = tla.subview(dst, (1, ), (32, ))
        elif CASE == "stride":
            src = tla.subview(src, (0, ), (32, ), (2, ))
        if CASE == "simd":
            with tla.scope.simd():
                tla.libdevice.tanh(src, dst)
        elif CASE == "cube":
            with tla.scope.cube():
                tla.libdevice.tanh(src, dst)
        else:
            tla.libdevice.tanh(src, dst)


@pytest.mark.parametrize("case,reason", [
    ("src_dtype", "src must be a fp32 UB buffer"),
    ("dst_dtype", "dst must be a fp32 UB buffer"),
    ("shape", "matching shapes"), ("space", "fp32 UB buffer"),
    ("src_rank", "one-dimensional"), ("dst_rank", "one-dimensional"),
    ("src_offset", "offset zero"), ("dst_offset", "offset zero"),
    ("stride", "contiguous"), ("simd", "outside a VF"), ("cube", "outside a VF"),
])
def test_tanh_rejects_invalid_buffers(case, reason):
    with pytest.raises(CompilationError, match=reason):
        compile_offline(invalid_tanh, {"X": "*fp32"}, {"CASE": case}, options=A5Options())


@pytest.mark.parametrize("precision", [0, 1, "true", None])
def test_tanh_requires_boolean_precision(precision):
    with pytest.raises(CompilationError, match="high_precision must be a bool"):
        compile_offline(hyperbolic_tangent, {"X": "*fp32", "Y": "*fp32"},
                        {"PRECISION": precision, "INPLACE": False}, options=A5Options())


@tla.jit
def round_to_even(X, Y, INPLACE: tl.constexpr, SIZE: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((SIZE, ), tl.float32)
        tla.load_gm_to_ub(tla.view(X, (SIZE, )), src)
        if INPLACE:
            dst = src
        else:
            dst = tla.alloc((SIZE, ), tl.float32)
        tla.libdevice.rint(src, dst)
        tla.store_ub_to_gm(dst, tla.view(Y, (SIZE, )))


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("size", [2048, 4096, 8192, 16384])
def test_rint_custom_call(inplace, size):
    module, ctx = compile_offline(round_to_even, {"X": "*fp32", "Y": "*fp32"},
                                  {"INPLACE": inplace, "SIZE": size}, options=A5Options())
    lowered = lower_offline(module, ctx)
    assert lowered.verify()
    calls = [line for line in str(lowered).splitlines() if "hivm.hir.custom " in line]
    assert len(calls) == 1
    call = calls[0]
    for attr in ('symbol = "rint_fp32"', 'bitcode = ""', '#hivm.vf_mode<SIMD>',
                 '#hivm.tcore_type<VECTOR>', '#hivm.pipe<PIPE_V>',
                 '#hivm.inline_mode<always_inline>'):
        assert attr in call
    assert call.count(f'memref<{size}xf32') == 2
    assert 'tmps(' not in call
    operands = re.search(r'ins\((%[\w]+)\s*:.*outs\((%[\w]+)\s*:', call)
    assert operands, call
    assert (operands[1] == operands[2]) == inplace


@tla.jit
def invalid_rint(CASE: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((64, ), tl.float32)
        dst = tla.alloc((64, ), tl.float32)
        if CASE == "dtype":
            src = tla.alloc((64, ), tl.float16)
        elif CASE == "shape":
            dst = tla.alloc((32, ), tl.float32)
        elif CASE == "offset":
            src = tla.subview(src, (1, ), (32, ))
        if CASE == "vf":
            with tla.scope.simd():
                tla.libdevice.rint(src, dst)
        else:
            tla.libdevice.rint(src, dst)


@pytest.mark.parametrize("case,reason", [
    ("dtype", "src must be a fp32 UB buffer"), ("shape", "matching shapes"),
    ("offset", "offset zero"), ("vf", "outside a VF"),
])
def test_rint_rejects_invalid_buffers(case, reason):
    with pytest.raises(CompilationError, match=reason):
        compile_offline(invalid_rint, {}, {"CASE": case}, options=A5Options())
