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
"""Merge the first maxima of two consecutive two-row blocks across 64 columns."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import check_lowered_ir, compile_native_kernel, compile_offline, get_stages, lower_offline

CASES = [(tl.float32, "*fp32"), (tl.int32, "*i32")]


@tla.jit
def vargmax_update(X, Values, Indices, DT: tl.constexpr):
    x = tla.alloc((4, 64), DT, space="ub")
    values = tla.alloc((64, ), DT, space="ub")
    indices = tla.alloc((64, ), tl.int32, space="ub")
    tla.load_gm_to_ub(tla.view(X, (4, 64)), x)
    with tla.scope.simd():
        left, li = tla.simd.vargmax_update(tla.simd.vlds(x[0, 0]), tla.simd.vdup(0, tl.int32), tla.simd.vlds(x[1, 0]),
                                           tla.simd.vdup(1, tl.int32))
        right, ri = tla.simd.vargmax_update(tla.simd.vlds(x[2, 0]), tla.simd.vdup(2, tl.int32), tla.simd.vlds(x[3, 0]),
                                            tla.simd.vdup(3, tl.int32))
        best, pos = tla.simd.vargmax_update(left, li, right, ri)
        tla.simd.vsts(values[0], best)
        tla.simd.vsts(indices[0], pos)
    tla.store_ub_to_gm(values, tla.view(Values, (64, )))
    tla.store_ub_to_gm(indices, tla.view(Indices, (64, )))


def _signature(sig):
    return dict(X=sig, Values=sig, Indices="*i32")


@pytest.mark.parametrize("dtype,sig", CASES)
def test_ir(dtype, sig, output_dir=None):
    module, ctx = compile_offline(vargmax_update, _signature(sig), dict(DT=dtype), output_dir=output_dir)
    text = str(module)
    assert text.count("ave.hir.vsel") == 6
    if dtype == tl.float32:
        assert text.count("ave.hir.vcmp <EQ>") == 3
        assert text.count("ave.hir.vcmp <LE>") == 3
        assert text.count("ave.hir.preg.not") == 3
    else:
        assert text.count("ave.hir.vcmp <GT>") == 3
        assert "ave.hir.preg.not" not in text
    lowered = str(lower_offline(module, ctx, output_dir=output_dir))
    check_lowered_ir(lowered, loads=1, stores=2, extra=("ave.hir.vcmp", "ave.hir.vsel"))
    print("IR PASS: vargmax_update", dtype)


@pytest.mark.parametrize("dtype,sig", CASES)
def test_compile(dtype, sig):
    compile_native_kernel(vargmax_update, _signature(sig), dict(DT=dtype))


@pytest.mark.parametrize("dtype", [tl.float32, tl.int32])
def test_run(dtype):
    torch_dtype = torch.float32 if dtype == tl.float32 else torch.int32
    x = ((torch.arange(256).reshape(4, 64) * 13) % 31 - 15).to(torch_dtype)
    x[:2, 0] = 20  # Tie inside the first block.
    x[2:, 1] = 20  # Tie inside the second block.
    x[1:3, 2] = 20  # Tie across blocks.
    if dtype == tl.float32:
        x[:, 3:5] = 0.0
        x[0, 3] = -0.0
        x[2, 4] = -0.0
        x[:, 5] = -torch.inf
        x[1:3, 6] = torch.inf
        x[0, 7] = torch.inf
        x[3, 7] = torch.nan
        # Distinct NaN payloads expose a value/index mismatch across blocks.
        x.view(torch.int32)[1, 8] = 0x7fc00001
        x.view(torch.int32)[2, 8] = 0x7fc00002
    else:
        x[:, 3] = torch.iinfo(torch.int32).min
        x[3, 3] = torch.iinfo(torch.int32).max

    values = torch.empty(64, dtype=torch_dtype, device="npu")
    indices = torch.empty(64, dtype=torch.int32, device="npu")
    vargmax_update[(1, )](x.npu(), values, indices, DT=dtype)
    torch.npu.synchronize()
    first = x.argmax(dim=0)
    expected = x[first, torch.arange(64)]
    torch.testing.assert_close(indices.cpu(), first.int())
    # Compare bits to check the sign of zero and the selected NaN payload.
    torch.testing.assert_close(values.cpu().view(torch.int32), expected.view(torch.int32))
    print("VARGMAX_UPDATE OK:", dtype)


if __name__ == "__main__":
    do_ir, do_compile, do_run = get_stages()
    for dtype, sig in CASES:
        if do_ir:
            test_ir(dtype, sig)
        if do_compile:
            test_compile(dtype, sig)
        if do_run:
            test_run(dtype)
    print("ALL PASS: vargmax_update")
