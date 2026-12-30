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
"""Continuous unaligned UB loads and prefix stores on Ascend 950."""
import pytest
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.language.extra import tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, lower_offline


@tla.jit
def copy_prefix(X, Y, DT: tl.constexpr, SRC: tl.constexpr, DST: tl.constexpr, COUNT: tl.constexpr, DIST: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((160, ), DT)
        dst = tla.alloc((160, ), DT)
        tla.load_gm_to_ub(tla.view(X, (160, )), src)
        tla.load_gm_to_ub(tla.view(Y, (160, )), dst)
        with tla.scope.simd():
            value = tla.simd.vlds(src[SRC], unaligned=True)
            tla.simd.vsts(dst, (DST, ), value, dist=DIST, unaligned_count=COUNT)
        tla.store_ub_to_gm(dst, tla.view(Y, (160, )))


TYPES = [("float16", "fp16", 16), ("bfloat16", "bf16", 16), ("float32", "fp32", 32)]
CASES = [(name, tag, bits, count, dst)
         for name, tag, bits in TYPES
         for count, dst in ((1, 3), (37, 3), (2048 // bits, 3), (37, 123))]


def specialization(case):
    name, tag, bits, count, dst = case
    return dict(X=f"*{tag}", Y=f"*{tag}"), dict(DT=getattr(tl, name), SRC=1, DST=dst, COUNT=count, DIST=f"NORM_B{bits}")


def check_unaligned(text):
    for op in ("ave.hir.vload <NORM>", "ave.hir.masked_store <NORM_B"):
        assert any(op in line and "ave.unaligned_ub_access" in line for line in text.splitlines())
    assert "ave.hir.vgather" not in text and "ave.hir.vscatter" not in text


@pytest.mark.parametrize("case", CASES)
def test_ir(case):
    sig, args = specialization(case)
    module, ctx = compile_offline(copy_prefix, sig, args)
    text = str(module)
    check_unaligned(text)
    assert f"arith.constant {args['COUNT']} : index" in text
    assert "ave.hir.plt " in text
    check_unaligned(str(lower_offline(module, ctx)))


@pytest.mark.parametrize("case", CASES)
def test_compile(case):
    compile_native_kernel(copy_prefix, *specialization(case))


@pytest.mark.parametrize("case", CASES)
def test_run(case):
    import torch

    name, _, bits, count, dst = case
    _, args = specialization(case)
    dtype = getattr(torch, name)
    data = torch.arange(160).to(dtype)
    data[1] = -0.0
    initial = torch.full_like(data, -7)
    out = initial.to("npu")
    copy_prefix[(1, )](data.to("npu"), out, **args)
    expected = initial.clone()
    expected[dst:dst + count] = data[1:1 + count]
    bit_dtype = torch.int16 if bits == 16 else torch.int32
    torch.testing.assert_close(out.cpu().view(bit_dtype), expected.view(bit_dtype), rtol=0, atol=0)


@pytest.mark.parametrize("override,diagnostic", [
    (dict(COUNT=0), "unaligned_count"),
    (dict(COUNT=129), "unaligned_count"),
    (dict(COUNT=True), "unaligned_count"),
    (dict(SRC=-1), "outside"),
    (dict(SRC=33), "outside"),
    (dict(DST=124), "outside"),
    (dict(DIST="NORM_B32"), "NORM_B16"),
])
def test_invalid_prefix(override, diagnostic):
    sig, args = specialization(("bfloat16", "bf16", 16, 37, 3))
    with pytest.raises(CompilationError) as error:
        compile_offline(copy_prefix, sig, {**args, **override})
    assert diagnostic in error.value.error_message


@tla.jit
def access_options(offset, MODE: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((320, ), tl.int16 if MODE == "integer" else tl.float16)
        dst = tla.alloc((320, ), tl.bfloat16 if MODE == "mismatch" else tl.float16)
        with tla.scope.simd():
            if MODE == "plain":
                tla.simd.vsts(dst[0], tla.simd.vlds(src[0]), dist="NORM_B16")
            elif MODE == "bad_flag":
                tla.simd.vlds(src[0], unaligned=1)
            else:
                value = tla.simd.vlds(src, (offset, ), dist="BRC_B16" if MODE == "broadcast" else "NORM",
                                      unaligned=True)
                if MODE == "mask":
                    mask = tla.simd.pset(16)
                    tla.simd.vsts(dst[offset], value, dist="NORM_B16", unaligned_count=37, mask=mask)
                elif MODE == "runtime_count":
                    tla.simd.vsts(dst[offset], value, dist="NORM_B16", unaligned_count=offset)
                else:
                    tla.simd.vsts(dst[offset], value, dist="NORM_B16", unaligned_count=37, mask=None)


def test_ir_offsets():
    module, _ = compile_offline(access_options, dict(offset="i32"), dict(MODE="dynamic"))
    check_unaligned(str(module))
    module, _ = compile_offline(access_options, dict(offset="u8"), dict(MODE="dynamic"))
    assert str(module).count("arith.extui") == 2
    module, _ = compile_offline(access_options, dict(offset="i32"), dict(MODE="plain"))
    assert "ave.unaligned_ub_access" not in str(module)
    assert "ave.hir.pge <ALL>" in str(module)


@pytest.mark.parametrize("mode,diagnostic", [("mask", "mutually exclusive"), ("integer", "FP16"), ("broadcast", "NORM"),
                                             ("mismatch", "matching"), ("bad_flag", "bool"),
                                             ("runtime_count", "unaligned_count")])
def test_invalid_options(mode, diagnostic):
    with pytest.raises(CompilationError) as error:
        compile_offline(access_options, dict(offset="i32"), dict(MODE=mode))
    assert diagnostic in error.value.error_message


@tla.jit
def copy_view(WIDTH: tl.constexpr, STRIDE: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((2, 80), tl.float32)
        dst = tla.alloc((2, 80), tl.float32)
        view = tla.subview(src, offsets=(0, 0), sizes=(2, WIDTH), strides=(1, STRIDE))
        with tla.scope.simd():
            value = tla.simd.vlds(view[0, 17], unaligned=True)
            tla.simd.vsts(dst[1, 43], value, unaligned_count=37)


def test_contiguous_view_bounds():
    # The last element comes from the next row, which must be adjacent.
    module, _ = compile_offline(copy_view, {}, dict(WIDTH=80, STRIDE=1))
    check_unaligned(str(module))
    for width, stride, reason in [(79, 1, "outside"), (40, 2, "stride")]:
        with pytest.raises(CompilationError, match=reason):
            compile_offline(copy_view, {}, dict(WIDTH=width, STRIDE=stride))
