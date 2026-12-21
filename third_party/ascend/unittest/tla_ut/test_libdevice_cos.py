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
"""Sine/cosine custom-call ABI, execution mode and frontend validation."""

import re

import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError

from utils.tla_test_utils import Options, compile_offline, lower_offline


class A5Options(Options):
    arch = "Ascend950"


@tla.jit
def cosine(X, T, Y, Z, OP: tl.constexpr, FUSED: tl.constexpr, SHAPE: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc(SHAPE, tl.float32)
        table = tla.alloc((320, ), tl.int32)
        dst = tla.alloc(SHAPE, tl.float32)
        tla.load_gm_to_ub(tla.view(X, SHAPE), src)
        tla.load_gm_to_ub(tla.view(T, (320, )), table)
        if FUSED:
            dst_cos = tla.alloc(SHAPE, tl.float32)
            OP(src, table, dst, dst_cos)
            tla.store_ub_to_gm(dst_cos, tla.view(Z, SHAPE))
        else:
            OP(src, table, dst)
        tla.store_ub_to_gm(dst, tla.view(Y, SHAPE))


@pytest.mark.parametrize("name", ["cos", "sin", "sincos"])
@pytest.mark.parametrize("shape", [(64,), (2, 32)])
def test_cosine_custom_call(name, shape):
    fused = name == "sincos"
    module, ctx = compile_offline(cosine, {"X": "*fp32", "T": "*i32", "Y": "*fp32", "Z": "*fp32"},
                                  {"OP": getattr(tla.libdevice, name), "FUSED": fused, "SHAPE": shape}, options=A5Options())
    lowered = lower_offline(module, ctx)
    assert lowered.verify()
    text = str(lowered)
    calls = [line for line in text.splitlines() if "hivm.hir.custom " in line]
    assert len(calls) == 1
    call = calls[0]
    for attr in (f'symbol = "{name}_fp32_simt_{len(shape)}d"', 'bitcode = ""', 'arg_attrs = []',
                 '#hivm.inline_mode<always_inline>', '#hivm.vf_mode<SIMT>', '#hivm.pipe<PIPE_V>',
                 '#hivm.tcore_type<VECTOR>'):
        assert attr in call
    assert ' = hivm.hir.custom' not in call
    assert 'memref<320xi32' in call
    data_type = 'memref<' + 'x'.join(str(dim) for dim in shape) + 'xf32'
    assert call.count(data_type) == (3 if fused else 2)
    if fused:
        outputs = re.search(r'outs\((%[\w]+), (%[\w]+)\s*:', call)
        assert outputs, call
        dst_sin, dst_cos = outputs.groups()
        assert dst_sin != dst_cos
        # The kernel stores cosine first, then sine; preserve the output order
        # through both the custom builder and buffer lowering.
        stores = [line for line in text.splitlines() if "hivm.hir.store " in line]
        assert len(stores) == 2
        assert re.search(rf'ins\({re.escape(dst_cos)}\s*:', stores[0]), stores[0]
        assert re.search(rf'ins\({re.escape(dst_sin)}\s*:', stores[1]), stores[1]
    entry = next(line for line in text.splitlines() if 'func.func ' in line)
    assert '#hivm.vf_mode<MIX>' in entry
    assert '#hivm.func_core_type<AIV>' in entry
    assert 'parallel_mode = "mix_simd_simt"' in entry


@tla.jit
def invalid_cosine(X, CASE: tl.constexpr, OP: tl.constexpr, FUSED: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((64, ), tl.float32)
        table = tla.alloc((320, ), tl.int32)
        dst = tla.alloc((64, ), tl.float32)
        if CASE == "dtype":
            src = tla.alloc((64, ), tl.float16)
        elif CASE == "table":
            table = tla.alloc((64, ), tl.int32)
        elif CASE == "shape":
            dst = tla.alloc((32, ), tl.float32)
        elif CASE == "space":
            src = tla.view(X, (64, ))
        elif CASE == "rank":
            src = tla.alloc((2, 4, 8), tl.float32)
        elif CASE == "alias":
            dst = src
        elif CASE == "offset":
            src = tla.subview(src, (1, ), (32, ))
        if FUSED:
            dst_cos = tla.alloc((64, ), tl.float32)
            if CASE == "cos_dtype":
                dst_cos = tla.alloc((64, ), tl.float16)
            elif CASE == "cos_shape":
                dst_cos = tla.alloc((32, ), tl.float32)
            elif CASE == "cos_rank":
                dst_cos = tla.alloc((2, 4, 8), tl.float32)
            elif CASE == "cos_alias":
                dst_cos = dst
            elif CASE == "cos_src_alias":
                dst_cos = src
        if CASE == "simd":
            with tla.scope.simd():
                if FUSED:
                    OP(src, table, dst, dst_cos)
                else:
                    OP(src, table, dst)
        elif CASE == "cube":
            with tla.scope.cube():
                if FUSED:
                    OP(src, table, dst, dst_cos)
                else:
                    OP(src, table, dst)
        else:
            if FUSED:
                OP(src, table, dst, dst_cos)
            else:
                OP(src, table, dst)


@pytest.mark.parametrize("name", ["cos", "sin", "sincos"])
@pytest.mark.parametrize("case,reason", [
    ("dtype", "fp32 UB buffer"), ("table", "table must have shape"),
    ("shape", "matching shapes"), ("space", "fp32 UB buffer"),
    ("rank", "one- or two-dimensional"), ("alias", "must not overlap"),
    ("offset", "offset zero"), ("simd", "outside a VF"), ("cube", "outside a VF"),
])
def test_cosine_rejects_invalid_buffers(name, case, reason):
    with pytest.raises(CompilationError, match=reason):
        compile_offline(invalid_cosine, {"X": "*fp32"},
                        {"CASE": case, "OP": getattr(tla.libdevice, name), "FUSED": name == "sincos"},
                        options=A5Options())


@pytest.mark.parametrize("case,reason", [
    ("cos_dtype", "dst_cos must be a fp32 UB buffer"),
    ("cos_shape", "src and dst_cos must have matching shapes"),
    ("cos_rank", "one- or two-dimensional"),
    ("cos_alias", "dst_sin and dst_cos must not overlap"),
    ("cos_src_alias", "src and dst_cos must not overlap"),
])
def test_sincos_rejects_invalid_cosine_output(case, reason):
    with pytest.raises(CompilationError, match=reason):
        compile_offline(invalid_cosine, {"X": "*fp32"},
                        {"CASE": case, "OP": tla.libdevice.sincos, "FUSED": True}, options=A5Options())
