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
"""Verify native vld2 offsets and alignment annotations."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from triton.compiler.errors import CompilationError
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_offline, get_stages, lower_offline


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
    assert "ave.unaligned_ub_access" in text


@pytest.mark.parametrize("base,message", [(25, "outside the buffer"), (-9, "outside the buffer"),
                                          (1.5, "scalar integers")])
def test_invalid_offset(base, message):
    sig = dict(X="*fp32", Even="*fp32", Odd="*fp32")
    with pytest.raises(CompilationError, match=message):
        compile_offline(split_records, sig, dict(Base=base))


@tla.jit
def load_view(X, O, VIEW_OFFSET: tl.constexpr, OFFSET: tl.constexpr):
    source = tla.alloc((512, ), tl.float16)
    output = tla.alloc((128, ), tl.float16)
    tla.load_gm_to_ub(tla.view(X, (512, )), source)
    view = tla.subview(source, offsets=(VIEW_OFFSET, ), sizes=(384, ))
    with tla.scope.simd():
        even, odd = tla.simd.vld2(view[OFFSET])
        tla.simd.vsts(output[0], even, dist="NORM_B16")
    tla.store_ub_to_gm(output, tla.view(O, (128, )))


@pytest.mark.parametrize("view_offset,offset", [(0, 0), (0, 1), (1, 0), (1, 15)])
def test_view_alignment(view_offset, offset):
    module, _ = compile_offline(load_view, dict(X="*fp16", O="*fp16"), dict(VIEW_OFFSET=view_offset, OFFSET=offset))
    loads = [line for line in str(module).splitlines() if "ave.hir.vload <DINTLV_B16>" in line]
    assert len(loads) == 1
    # TLA subviews expose an unknown offset, including static subviews.
    assert "ave.unaligned_ub_access" in loads[0]


@tla.jit
def load_packet(X, Packet, STEP: tl.constexpr, EXTRA: tl.constexpr, SHIFT: tl.constexpr):
    source = tla.alloc((1024, ), X.dtype.element_ty)
    tla.load_gm_to_ub(tla.view(X, source.shape), source)
    with tla.scope.simd():
        if SHIFT:
            offset = Packet << STEP
        else:
            offset = Packet * STEP
        if X.dtype.element_ty == tl.float32:
            even, odd = tla.simd.vld2(source[offset], dist="DINTLV_B32", off=EXTRA)
        else:
            even, odd = tla.simd.vld2(source[offset], off=EXTRA)


@pytest.mark.parametrize("dtype,step,extra,shift,aligned", [
    ("fp32", 128, 0, False, True),
    ("fp32", 128, 8, False, True),
    ("fp32", 128, 1, False, False),
    ("fp32", 3, 0, True, True),
    ("fp16", 16, 0, False, True),
    ("fp16", 8, 0, False, False),
    ("fp16", 3, 0, True, False),
])
def test_dynamic_packet_alignment(dtype, step, extra, shift, aligned):
    module, _ = compile_offline(load_packet, dict(X="*" + dtype, Packet="i32"),
                                dict(STEP=step, EXTRA=extra, SHIFT=shift))
    loads = [line for line in str(module).splitlines() if "ave.hir.vload <DINTLV_" in line]
    assert len(loads) == 1
    assert ("ave.unaligned_ub_access" not in loads[0]) == aligned


@tla.jit
def load_u8_packet(X, Out, Packet, ADD_OFFSET: tl.constexpr):
    with tla.scope.vector():
        source = tla.alloc((512, ), tl.float32)
        result = tla.alloc((128, ), tl.float32)
        tla.load_gm_to_ub(tla.view(X, source.shape), source)
        with tla.scope.simd():
            base = Packet.to(tl.uint8) * 16
            if ADD_OFFSET:
                even, odd = tla.simd.vld2(source[base], dist="DINTLV_B32", off=tl.full((), 128, tl.uint8))
            else:
                even, odd = tla.simd.vld2(source[base], dist="DINTLV_B32")
            tla.simd.vsts(result[0], even)
            tla.simd.vsts(result[64], odd)
        tla.store_ub_to_gm(result, tla.view(Out, result.shape))


@pytest.mark.parametrize("add_offset", [False, True])
def test_u8_packet_ir(add_offset):
    module, ctx = compile_offline(load_u8_packet, dict(X="*fp32", Out="*fp32", Packet="i32"),
                                  dict(ADD_OFFSET=add_offset))
    text = str(lower_offline(module, ctx))
    assert "ave.hir.vload <DINTLV_B32>" in text
    assert "ave.unaligned_ub_access" not in text
    assert "arith.extui" in text and "i8 to i64" in text
    if add_offset:
        assert "arith.addi" in text and "128 : i64" in text


@pytest.mark.parametrize("packet,add_offset,start", [(8, False, 128), (9, True, 272)])
def test_run_u8_packet(packet, add_offset, start):
    if not get_stages()[2]:
        pytest.skip("NPU execution not requested")
    import torch
    import torch_npu

    x = torch.arange(512, device="npu", dtype=torch.float32)
    out = torch.empty(128, device="npu", dtype=x.dtype)
    load_u8_packet[(1, )](x, out, packet, add_offset, enable_auto_bind_sub_block=False)
    expected = torch.cat((x[start:start + 128:2], x[start + 1:start + 128:2]))
    assert torch.equal(out, expected)
