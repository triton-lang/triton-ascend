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
"""Segmented register prefix minima and rightmost indices, including a padded tail."""
import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import check_lowered_ir, compile_native_kernel, compile_offline, lower_offline

pytestmark = [
    pytest.mark.parametrize("dtype, sig", [(tl.float32, "fp32"), (tl.int32, "i32")]),
    pytest.mark.parametrize("size", [1, 2, 4, 8, 16, 32, 64]),
]


@tla.jit
def vcumminloc_kernel(X, V, I, DT: tl.constexpr, SIZE: tl.constexpr, VALID: tl.constexpr):
    offset = tl.program_id(0) * 128
    x = tla.alloc((128, ), DT, space="ub")
    v = tla.alloc((128, ), DT, space="ub")
    i = tla.alloc((128, ), tl.int32, space="ub")
    values = tla.view(V, (128, ), offsets=(offset, ))
    indices = tla.view(I, (128, ), offsets=(offset, ))
    tla.load_gm_to_ub(tla.view(X, (128, ), offsets=(offset, )), x)
    tla.load_gm_to_ub(values, v)
    tla.load_gm_to_ub(indices, i)
    with tla.scope.simd():
        for off in tl.static_range(0, 128, 64):
            src = tla.simd.vlds(x[off])
            if SIZE == 64:
                val, idx = tla.simd.vcumminloc(src)
            else:
                val, idx = tla.simd.vcumminloc(src, segment_size=SIZE)
            mask = tla.simd.tail_mask(VALID - off)
            tla.simd.vsts(v[off], val, mask=mask)
            tla.simd.vsts(i[off], idx, mask=mask)
    tla.store_ub_to_gm(v, values)
    tla.store_ub_to_gm(i, indices)


def _signature(sig):
    return dict(X=f"*{sig}", V=f"*{sig}", I="*i32")


def _constants(dtype, size):
    return dict(DT=dtype, SIZE=size, VALID=101)


def test_ir(dtype, sig, size):
    module, ctx = compile_offline(vcumminloc_kernel, _signature(sig), _constants(dtype, size))
    # The final FP32 key can be eliminated once its winning index is known.
    assert ("ave.hir.vmin" in str(module)) == (size > 1)
    text = str(lower_offline(module, ctx))
    check_lowered_ir(text, loads=3, stores=2)
    assert ("ave.hir.vselr" in text) == (size > 1)
    assert "ave.hir.vgather" not in text


def test_compile(dtype, sig, size):
    compile_native_kernel(vcumminloc_kernel, _signature(sig), _constants(dtype, size))


def _inputs(dtype):
    x = torch.arange(5 * 128).reshape(5, 128).mul(37).remainder(101).sub(50).to(dtype)
    x[0].fill_(7)
    x[1, 63:66] = -100
    x[2, 63:65] = torch.tensor([-100, 100], dtype=dtype)
    x[3] = torch.arange(128, 0, -1)
    if dtype == torch.float32:
        x[4, :7] = torch.tensor([torch.inf, 1., -0., 0., -0., 1., -torch.inf])
        bits = x.view(torch.int32)
        bits[4, 8:10] = torch.tensor([0x7fc01234, 0xffc0004d], dtype=torch.int64).int()
        bits[4, 63] = 0x7fc05678
        bits[4, 65] = 0x7fc0abcd
        bits[4, 91] = 0x7f800001  # A later signaling NaN must keep its original payload.
    else:
        limits = torch.iinfo(dtype)
        x[4, :2] = limits.max
        x[4, 2:4] = limits.min
        x[4, 64] = limits.max
        x[4, 100] = limits.min
    return x


def test_run(dtype, sig, size):
    x = _inputs(torch.float32 if sig == "fp32" else torch.int32)
    values = torch.full_like(x, 17).npu()
    indices = torch.full_like(x, -1, dtype=torch.int32).npu()
    constants = _constants(dtype, size)
    vcumminloc_kernel[(x.shape[0], )](x.npu(), values, indices, **constants)
    torch.npu.synchronize()

    # Gather the original bits to check signed zeros and distinct NaN payloads.
    segments = x.reshape(-1, size)
    idx = torch.cummin(segments, dim=1).indices
    bits = segments.view(torch.int32).gather(1, idx).reshape_as(x)
    valid = constants["VALID"]
    expected_indices = idx.int().reshape_as(x)
    expected_indices[:, valid:] = -1
    bits[:, valid:] = torch.tensor(17, dtype=x.dtype).view(torch.int32)
    torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(values.cpu().view(torch.int32), bits, rtol=0, atol=0)
