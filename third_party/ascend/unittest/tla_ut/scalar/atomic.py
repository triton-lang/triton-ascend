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
"""Scalar atomic IR, object and device semantics, including old values."""
import sys
from pathlib import Path

_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))

import pytest
import triton
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import compile_offline, lower_offline, matrix, check_kernel_binary

CONFIGS = [
    dict(name=f"{op}_{dtype.name}", op=op, dtype=dtype)
    for op, dtype in (("cas", tl.int32), ("xchg", tl.int32), ("add", tl.int32), ("max", tl.uint32), ("min", tl.int32),
                      ("add", tl.int64), ("max", tl.uint64), ("add", tl.float32))
]


@tla.jit
def atomic_scalar(P, Old, After, OP: tl.constexpr):
    with tla.scope.vector():
        cell = tla.view(P, (1, ))
        if OP == "cas":
            old = tla.atomic_cas(P, 3, 9)
        elif OP == "xchg":
            old = tla.atomic_xchg(P, 9)
        elif OP == "add":
            old = tla.atomic_add(P, 9)
        elif OP == "max":
            old = tla.atomic_max(P, 9)
        else:
            old = tla.atomic_min(P, 1)
        tla.store_scalar(tla.view(Old, (1, )), old)
        tla.store_scalar(tla.view(After, (1, )), tla.load_scalar(cell))


@matrix(CONFIGS)
def test_ir(case, output_dir=None):
    tag = {tl.int32: "i32", tl.uint32: "u32", tl.int64: "i64", tl.uint64: "u64", tl.float32: "fp32"}[case["dtype"]]
    signature = {name: "*" + tag for name in ("P", "Old", "After")}
    module, ctx = compile_offline(atomic_scalar, signature, dict(OP=case["op"]), output_dir=output_dir)
    text = str(lower_offline(module, ctx, output_dir=output_dir))
    assert text.count("hivm.hir.scalar_atomic_" + case["op"]) == 1
    assert "func_core_type<AIV>" in text
    if case["dtype"].is_int_unsigned():
        assert "is_unsigned = true" in text


@tla.jit
def atomic_cas_neg_zero(P, Old):
    with tla.scope.vector():
        old = tla.atomic_cas(P, -0.0, 1.0)
        tla.store_scalar(tla.view(Old, (1, )), old)


def test_ir_cas_preserves_signed_zero():
    module, ctx = compile_offline(atomic_cas_neg_zero, {"P": "*fp32", "Old": "*fp32"}, {})
    text = str(lower_offline(module, ctx))
    assert "-0.000000e+00 : f32" in text
    assert "hivm.hir.scalar_atomic_cas" in text


def _inputs(case):
    import torch
    import torch_npu  # noqa: F401
    dtype = case["dtype"]
    storage = {32: torch.int32, 64: torch.int64}[dtype.primitive_bitwidth]
    if dtype == tl.float32:
        storage = torch.float32
    tensors = [torch.full(
        (1, ), 3, dtype=storage, device="npu")] + [torch.zeros(1, dtype=storage, device="npu") for _ in range(2)]
    args = [triton.reinterpret(t, dtype) for t in tensors] if dtype.is_int_unsigned() else tensors
    return tensors, args


@matrix(CONFIGS)
def test_compile(case):
    _, args = _inputs(case)
    check_kernel_binary(atomic_scalar.warmup(*args, OP=case["op"], grid=(1, )))


@matrix(CONFIGS)
def test_run(case):
    import torch
    tensors, args = _inputs(case)
    atomic_scalar[(1, )](*args, OP=case["op"], enable_auto_bind_sub_block=False)
    torch.npu.synchronize()
    new = {"cas": 9, "xchg": 9, "add": 12, "max": 9, "min": 1}[case["op"]]
    assert tensors[0].cpu().item() == new
    assert tensors[1].cpu().item() == 3
    assert tensors[2].cpu().item() == new


@tla.jit
def _increment(cell):
    return tla.atomic_add(cell, 1)


@tla.jit
def atomic_unscoped(P, Old):
    old = _increment(tla.view(P, (1, )))
    tla.store_scalar(tla.view(Old, (1, )), old)


@tla.jit
def atomic_mix(P, Old):
    with tla.scope.cube():
        old = _increment(tla.view(P, (1, )))
        tla.store_scalar(tla.view(Old, (1, )), old)
    with tla.scope.vector():
        old = _increment(tla.view(P, (1, )))
        tla.store_scalar(tla.view(Old + 1 + tla.sub_block_id(), (1, )), old)


@pytest.mark.parametrize("kernel,mode,count", [(atomic_unscoped, "aiv", 1), (atomic_mix, "mix", 2)])
def test_ir_helper(kernel, mode, count):
    module, ctx = compile_offline(kernel, {"P": "*i32", "Old": "*i32"}, {})
    text = str(lower_offline(module, ctx))
    assert f'mix_mode = "{mode}"' in text
    assert text.count("hivm.hir.scalar_atomic_add") == count
