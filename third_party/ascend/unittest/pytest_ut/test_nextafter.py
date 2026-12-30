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

import pytest

import triton
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice
import test_common

import torch
import torch_npu
import numpy as np


def torch_nextafter(x0, x1):
    return torch.nextafter(x0, x1)


@triton.jit
def triton_nextafter(in_ptr0, in_ptr1, out_ptr0, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    offset = tl.program_id(0) * XBLOCK
    base1 = tl.arange(0, XBLOCK_SUB)
    loops1: tl.constexpr = XBLOCK // XBLOCK_SUB
    for loop1 in range(loops1):
        x0 = offset + (loop1 * XBLOCK_SUB) + base1
        tmp0 = tl.load(in_ptr0 + (x0), None)
        tmp1 = tl.load(in_ptr1 + (x0), None)
        tmp2 = libdevice.nextafter(tmp0, tmp1)
        tl.store(out_ptr0 + (x0), tmp2, None)


@pytest.mark.parametrize('param_list', [
    ['float32', (2, 4096, 8), 2, 32768, 1024],
    ['float16', (2, 4096, 8), 2, 32768, 1024],
])
def test_nextafter(param_list):
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x0_ref = test_common.generate_tensor(shape, dtype)
    x1_ref = test_common.generate_tensor(shape, dtype)
    x0 = x0_ref.npu()
    x1 = x1_ref.npu()
    y_ref = torch_nextafter(x0_ref, x1_ref)
    y_cal = torch.zeros(shape, dtype=eval('torch.' + dtype)).npu()
    triton_nextafter[ncore, 1, 1](x0, x1, y_cal, xblock, xblock_sub)
    test_common.validate_cmp(dtype, y_cal, y_ref)


@triton.jit
def triton_nextafter_scalar_x(in_ptr1, out_ptr0, NEG_ZERO: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    y = tl.load(in_ptr1 + offs)
    out = libdevice.nextafter(-0.0 if NEG_ZERO else 0.0, y)
    tl.store(out_ptr0 + offs, out)


@triton.jit
def triton_nextafter_scalar_y(in_ptr0, out_ptr0, NEG_ZERO: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(in_ptr0 + offs)
    out = libdevice.nextafter(x, -0.0 if NEG_ZERO else 0.0)
    tl.store(out_ptr0 + offs, out)


@triton.jit
def triton_nextafter_scalar_scalar(out_ptr0):
    out = libdevice.nextafter(0.0, -0.0)
    tl.store(out_ptr0, out)


@triton.jit
def triton_nextafter_typed_scalar_y(in_ptr0, out_ptr0, y_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(in_ptr0 + offs)
    y = tl.load(y_ptr)
    out = libdevice.nextafter(x, y)
    tl.store(out_ptr0 + offs, out)


@triton.jit
def triton_nextafter_typed_scalar_x(x_ptr, in_ptr1, out_ptr0, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr)
    y = tl.load(in_ptr1 + offs)
    out = libdevice.nextafter(x, y)
    tl.store(out_ptr0 + offs, out)


@triton.jit
def triton_nextafter_fp32_fallback(in_ptr0, in_ptr1, out_ptr0, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(in_ptr0 + offs)
    y = tl.load(in_ptr1 + offs)
    out = libdevice.nextafter(x, y)
    tl.store(out_ptr0 + offs, out)


@triton.jit
def triton_nextafter_fp64_scalar(out_ptr0, x: tl.float64, y: tl.float64):
    tl.store(out_ptr0, libdevice.nextafter(x, y))


@triton.jit
def triton_nextafter_int_scalar(out_ptr0):
    tl.store(out_ptr0, libdevice.nextafter(1, 2))


def _assert_nextafter_bitwise(got, ref, int_dtype):
    ref_nan = torch.isnan(ref)
    assert torch.equal(torch.isnan(got), ref_nan), f"NaN mask mismatch: got={got}, ref={ref}"
    fin = ~ref_nan
    got_fin = got[fin]
    ref_fin = ref[fin]
    assert torch.equal(got_fin.view(int_dtype),
                       ref_fin.view(int_dtype)), (f"Bitwise mismatch: got={got_fin}, ref={ref_fin}")


def _build_special_value_tensors(dtype, int_dtype, nan_max_bits):
    finfo = torch.finfo(dtype)
    min_sub = torch.tensor([1], dtype=int_dtype).view(dtype).item()
    pairs = [
        (0.0, 1.0),
        (0.0, -1.0),
        (-0.0, 1.0),
        (-0.0, -1.0),
        (-0.0, 0.0),
        (0.0, -0.0),
        (1.0, float('nan')),
        (float('nan'), 1.0),
        (float('nan'), 1.0),  # slot 8 overwritten in-place with raw nan_max_bits (0x7fff / 0x7fffffff)
        (min_sub, 0.0),
        (-min_sub, 0.0),
        (finfo.max, float('inf')),
        (-finfo.max, float('-inf')),
        (float('inf'), 0.0),
        (float('-inf'), 0.0),
        (float('inf'), float('-inf')),
        (float('-inf'), float('inf')),
        (finfo.max, finfo.max),
        (-finfo.max, -finfo.max),
        (1.0, 1.0),
        (-1.0, -1.0),
        (min_sub, -min_sub),
        (-min_sub, min_sub),
        (1.0, 2.0),
        (-1.0, -2.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (float('inf'), float('inf')),
        (float('-inf'), float('-inf')),
        (0.0, 0.0),
        (-0.0, -0.0),
        (float('nan'), float('nan')),
    ]
    x0_ref = torch.tensor([p[0] for p in pairs], dtype=dtype)
    x0_ref.view(int_dtype)[8] = nan_max_bits
    x1_ref = torch.tensor([p[1] for p in pairs], dtype=dtype)
    return x0_ref, x1_ref


@pytest.mark.parametrize('dtype,int_dtype,nan_max_bits', [
    (torch.float16, torch.int16, 0x7fff),
    (torch.float32, torch.int32, 0x7fffffff),
])
def test_nextafter_special_values(dtype, int_dtype, nan_max_bits):
    x0_ref, x1_ref = _build_special_value_tensors(dtype, int_dtype, nan_max_bits)
    n = len(x0_ref)
    y_ref = torch.nextafter(x0_ref, x1_ref)

    y_cal = torch.empty_like(x0_ref).npu()
    triton_nextafter[1, 1, 1](x0_ref.npu(), x1_ref.npu(), y_cal, n, n, debug=True)
    _assert_nextafter_bitwise(y_cal.cpu(), y_ref, int_dtype)

    for neg_zero, scalar_val in ((False, 0.0), (True, -0.0)):
        y_scalar_x = torch.empty_like(x1_ref).npu()
        triton_nextafter_scalar_x[1, 1, 1](x1_ref.npu(), y_scalar_x, neg_zero, n, debug=True)
        _assert_nextafter_bitwise(
            y_scalar_x.cpu(),
            torch.nextafter(torch.full_like(x1_ref, scalar_val), x1_ref),
            int_dtype,
        )

        y_scalar_y = torch.empty_like(x0_ref).npu()
        triton_nextafter_scalar_y[1, 1, 1](x0_ref.npu(), y_scalar_y, neg_zero, n, debug=True)
        _assert_nextafter_bitwise(
            y_scalar_y.cpu(),
            torch.nextafter(x0_ref, torch.full_like(x0_ref, scalar_val)),
            int_dtype,
        )


def test_nextafter_fp32_fallback_path(monkeypatch):
    # Force the pure-Triton FP32 fallback path even on HMF-capable A2/A3/A5/A6 targets.
    monkeypatch.setattr(libdevice, "_is_a3_target", lambda _sem: False)
    monkeypatch.setattr(libdevice, "_is_a5_target", lambda _sem: False)
    monkeypatch.setattr(libdevice, "_is_a6_target", lambda _sem: False)
    x0_ref, x1_ref = _build_special_value_tensors(torch.float32, torch.int32, 0x7fffffff)
    y_cal = torch.empty_like(x0_ref).npu()
    triton_nextafter_fp32_fallback[1, 1, 1](x0_ref.npu(), x1_ref.npu(), y_cal, len(x0_ref), debug=True)
    _assert_nextafter_bitwise(y_cal.cpu(), torch.nextafter(x0_ref, x1_ref), torch.int32)


def test_nextafter_scalar_and_mixed_dtypes():
    # Scalar-scalar preserves negative-zero target sign bit
    out_sc = torch.empty((1, ), dtype=torch.float32).npu()
    triton_nextafter_scalar_scalar[1, 1, 1](out_sc, debug=True)
    _assert_nextafter_bitwise(
        out_sc.cpu(),
        torch.nextafter(torch.tensor([0.0], dtype=torch.float32), torch.tensor([-0.0], dtype=torch.float32)),
        torch.int32,
    )

    # Mixed fp16/fp32 tensors in both operand orders promote to fp32
    x16 = torch.tensor([0.0, -0.0, 1.0, -1.0, 2.0, -2.0, float('inf'), float('-inf')], dtype=torch.float16)
    y32 = torch.tensor([-0.0, 0.0, 2.0, -2.0, 1.0, -1.0, float('-inf'), float('inf')], dtype=torch.float32)
    for lhs, rhs in ((x16, y32), (y32, x16)):
        out_mix = torch.empty((len(x16), ), dtype=torch.float32).npu()
        triton_nextafter[1, 1, 1](lhs.npu(), rhs.npu(), out_mix, len(x16), len(x16), debug=True)
        _assert_nextafter_bitwise(out_mix.cpu(), torch.nextafter(lhs.float(), rhs.float()), torch.int32)

    # Typed rank-0 fp32 scalar paired with fp16 tensor in both orders promotes to fp32
    out_typed_y = torch.empty((len(x16), ), dtype=torch.float32).npu()
    rank0_val = torch.tensor(2.0, dtype=torch.float32)
    triton_nextafter_typed_scalar_y[1, 1, 1](x16.npu(), out_typed_y, rank0_val.npu(), len(x16), debug=True)
    _assert_nextafter_bitwise(out_typed_y.cpu(), torch.nextafter(x16.float(), rank0_val), torch.int32)

    out_typed_x = torch.empty((len(x16), ), dtype=torch.float32).npu()
    triton_nextafter_typed_scalar_x[1, 1, 1](rank0_val.npu(), x16.npu(), out_typed_x, len(x16), debug=True)
    _assert_nextafter_bitwise(out_typed_x.cpu(), torch.nextafter(rank0_val, x16.float()), torch.int32)

    # Invalid tensor dtypes are rejected at compile time with the dtype diagnostic
    for bad_dtype in (torch.int32, torch.bfloat16, torch.bool):
        bad_a = torch.zeros((16, ), dtype=bad_dtype).npu()
        bad_b = torch.ones((16, ), dtype=bad_dtype).npu()
        bad_out = torch.empty_like(bad_a)
        with pytest.raises(triton.CompilationError, match="Expected dtype"):
            triton_nextafter[1, 1, 1](bad_a, bad_b, bad_out, 16, 16)

    # Mixed bf16/fp32 tensors are also rejected before promotion in both operand orders
    bf16_t = torch.zeros((16, ), dtype=torch.bfloat16).npu()
    fp32_t = torch.ones((16, ), dtype=torch.float32).npu()
    fp32_out = torch.empty_like(fp32_t)
    for lhs, rhs in ((bf16_t, fp32_t), (fp32_t, bf16_t)):
        with pytest.raises(triton.CompilationError, match="Expected dtype"):
            triton_nextafter[1, 1, 1](lhs, rhs, fp32_out, 16, 16)

    # Typed fp64 scalars and integer scalar pairs are rejected directly by nextafter
    # (tl.load rejects fp64 before nextafter on Ascend, so pass typed fp64 scalar args).
    with pytest.raises(triton.CompilationError, match="Expected dtype"):
        triton_nextafter_fp64_scalar[1, 1, 1](out_sc, 1.0, 2.0)
    with pytest.raises(triton.CompilationError, match="Expected dtype"):
        triton_nextafter_int_scalar[1, 1, 1](out_sc)
