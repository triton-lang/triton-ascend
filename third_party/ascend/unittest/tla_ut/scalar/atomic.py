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

# Cover every operation, then the distinct width, float and unsigned paths.
CONFIGS = [
    dict(name=f"{op}_{dtype.name}", op=op, dtype=dtype)
    for op, dtype in (*((op, tl.int32) for op in ("cas", "xchg", "add", "max", "min")), ("cas", tl.int64),
                      ("cas", tl.float32), ("xchg", tl.float32), ("add", tl.int64), ("add", tl.float32),
                      ("max", tl.uint32), ("min", tl.uint64))
]


@tla.jit
def atomic_scalar(P, Old, After, OP: tl.constexpr):
    with tla.scope.vector():
        cell = tla.view(P, (1, ))
        tla.store_scalar(cell, 3, bypass_dcache=True)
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
        tla.store_scalar(tla.view(Old, (1, )), old, bypass_dcache=True)
        tla.store_scalar(tla.view(After, (1, )), tla.load_scalar(cell, bypass_dcache=True), bypass_dcache=True)


@matrix(CONFIGS)
def test_ir(case, output_dir=None):
    tag = {tl.int32: "i32", tl.uint32: "u32", tl.int64: "i64", tl.uint64: "u64", tl.float32: "fp32"}[case["dtype"]]
    signature = {name: "*" + tag for name in ("P", "Old", "After")}
    module, ctx = compile_offline(atomic_scalar, signature, dict(OP=case["op"]), output_dir=output_dir)
    text = str(lower_offline(module, ctx, output_dir=output_dir))
    assert text.count("hivm.hir.scalar_atomic_" + case["op"]) == 1
    atomic = next(line for line in text.splitlines() if "hivm.hir.scalar_atomic_" in line)
    assert "#hivm.tcore_type<VECTOR>" in atomic
    assert "memref.alloc" not in text
    assert "simt" not in text
    if case["dtype"].is_int_unsigned() and case["op"] != "cas":
        assert "is_unsigned = true" in text


def _inputs(case):
    import torch
    import torch_npu  # noqa: F401
    dtype = case["dtype"]
    storage = {32: torch.int32, 64: torch.int64}[dtype.primitive_bitwidth]
    if dtype == tl.float32:
        storage = torch.float32
    tensors = [torch.zeros(1, dtype=storage, device="npu") for _ in range(3)]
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
    atomic_scalar[(1, )](*args, OP=case["op"])
    torch.npu.synchronize()
    new = {"cas": 9, "xchg": 9, "add": 12, "max": 9, "min": 1}[case["op"]]
    assert tensors[0].cpu().item() == new
    assert tensors[1].cpu().item() == 3
    assert tensors[2].cpu().item() == new


@tla.jit
def atomic_cas_bits(P, Old, EXPECTED: tl.constexpr, DESIRED: tl.constexpr):
    with tla.scope.vector():
        expected = tla.cast(tla.cast(EXPECTED, tl.uint32), tl.float32, bitcast=True)
        desired = tla.cast(tla.cast(DESIRED, tl.uint32), tl.float32, bitcast=True)
        old = tla.atomic_cas(P, expected, desired)
        tla.store_scalar(tla.view(Old, (1, )), old, bypass_dcache=True)


@tla.jit
def atomic_unsigned_max(P, Old):
    with tla.scope.vector():
        old = tla.atomic_max(P, 1)
        tla.store_scalar(tla.view(Old, (1, )), old, bypass_dcache=True)


@tla.jit
def atomic_unscoped(P, Old):
    old = tla.atomic_add(P, 1)
    tla.store_scalar(tla.view(Old, (1, )), old, bypass_dcache=True)


def test_ir_float_cas_bits():
    module, ctx = compile_offline(atomic_cas_bits, {"P": "*fp32", "Old": "*fp32"},
                                  dict(EXPECTED=0x7FC12345, DESIRED=0x80000000))
    text = str(lower_offline(module, ctx))
    assert "hivm.hir.scalar_atomic_cas" in text


def test_ir_unscoped():
    module, ctx = compile_offline(atomic_unscoped, {"P": "*i32", "Old": "*i32"}, {})
    text = str(lower_offline(module, ctx))
    assert "func_core_type<AIV>" in text
    assert text.count("hivm.hir.scalar_atomic_add") == 1


def _require_device():
    from utils.tla_test_utils import get_stages
    if not get_stages()[2]:
        pytest.skip("requires NPU execution")


@pytest.mark.parametrize("initial,expected,desired,after", [
    (0x7FC12345, 0x7FC12345, 0x80000000, 0x80000000),
    (0, 0x80000000, 0x3F800000, 0),
])
def test_run_cas_bits(initial, expected, desired, after):
    _require_device()
    import torch
    import torch_npu  # noqa: F401
    value = torch.tensor([initial], dtype=torch.int32, device="npu")
    old = torch.empty_like(value)
    atomic_cas_bits[(1, )](value.view(torch.float32), old.view(torch.float32), EXPECTED=expected, DESIRED=desired)
    torch.npu.synchronize()
    assert value.cpu().item() & 0xFFFFFFFF == after
    assert old.cpu().item() & 0xFFFFFFFF == initial


@pytest.mark.parametrize("bits", [32, 64])
def test_run_unsigned_high_bit(bits):
    _require_device()
    import torch
    import torch_npu  # noqa: F401
    dtype = torch.int32 if bits == 32 else torch.int64
    unsigned = tl.uint32 if bits == 32 else tl.uint64
    initial = -(1 << (bits - 1)) + 3
    value = torch.tensor([initial], dtype=dtype, device="npu")
    old = torch.empty_like(value)
    atomic_unsigned_max[(1, )](triton.reinterpret(value, unsigned), triton.reinterpret(old, unsigned))
    torch.npu.synchronize()
    assert value.cpu().item() == old.cpu().item() == initial


@tla.jit
def _claim_counter(Counter):
    expected = tla.cast(0, Counter.dtype.element_ty)
    one = tla.cast(1, Counter.dtype.element_ty)
    old = tla.atomic_cas(Counter, expected, expected + one)
    retry = 0
    error = 0
    while (old != expected) & (retry < 65536):
        if old <= expected:
            error += 1
        expected = old
        old = tla.atomic_cas(Counter, expected, expected + one)
        retry += 1
    if old != expected:
        error += 1
    return old, retry, error


@tla.jit
def atomic_cas_tickets(Counter, Tickets, Retries, Errors, ITERS: tl.constexpr):
    pid = tla.program_id(0)
    with tla.scope.vector():
        retries = 0
        errors = 0
        for i in range(ITERS):
            old, retry, error = _claim_counter(Counter)
            retries += retry
            errors += error
            tla.store_scalar(tla.view(Tickets + pid * ITERS + i, (1, )), old, bypass_dcache=True)
        tla.store_scalar(tla.view(Retries + pid, (1, )), retries, bypass_dcache=True)
        tla.store_scalar(tla.view(Errors + pid, (1, )), errors, bypass_dcache=True)


@tla.jit
def atomic_cas_cv(A, B, Y, Counter, Tickets, Retries, Errors, ITERS: tl.constexpr):
    # Each MIX block has one Cube and two Vector participants. All blocks
    # share one counter; old-value SSA remains local to its execution core.
    pid = tla.program_id(0)
    product_ub = tla.alloc((8, 64), tl.float32, space="ub")
    for i in range(ITERS):
        with tla.scope.cube():
            old, retry, error = _claim_counter(Counter)
            observed = tla.load_scalar(tla.view(Counter, (1, )), bypass_dcache=True)
            if observed <= old:
                error += 1
            slot = pid * 3 * ITERS + i
            tla.store_scalar(tla.view(Tickets + slot, (1, )), old, bypass_dcache=True)
            tla.store_scalar(tla.view(Retries + slot, (1, )), retry, bypass_dcache=True)
            tla.store_scalar(tla.view(Errors + slot, (1, )), error, bypass_dcache=True)
            a_l1 = tla.alloc((2, 1, 16, 16), tl.float16, space="l1")
            b_l1 = tla.alloc((4, 2, 16, 16), tl.float16, space="l1")
            acc = tla.alloc((4, 1, 16, 16), tl.float32, space="l0c")
            tla.load_gm_to_l1(tla.view(A + (pid * ITERS + i) * 512, (16, 32)), a_l1)
            tla.load_gm_to_l1(tla.view(B + pid * 2048, (32, 64)), b_l1)
            tla.cube.mmad(a_l1, b_l1, acc, clear_accum=True)
            tla.copy_l0c_to_ub(
                acc, product_ub,
                tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT, sub_block_idx=None))
            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, 0)
        with tla.scope.vector():
            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
            with tla.scope.simd():
                bias = tla.simd.vdup(1.25, tl.float32)
                for row in tl.static_range(8):
                    values = tla.simd.vlds(product_ub[row, 0])
                    tla.simd.vsts(product_ub[row, 0], tla.simd.vadd(values, bias))
            row_offset = tla.sub_block_id() * 8
            tla.store_ub_to_gm(
                product_ub, tla.view(Y + (pid * ITERS + i) * 1024, (8, 64), strides=(64, 1), offsets=(row_offset, 0)))
            old, retry, error = _claim_counter(Counter)
            observed = tla.load_scalar(tla.view(Counter, (1, )), bypass_dcache=True)
            if observed <= old:
                error += 1
            slot = (pid * 3 + 1 + tla.sub_block_id()) * ITERS + i
            tla.store_scalar(tla.view(Tickets + slot, (1, )), old, bypass_dcache=True)
            tla.store_scalar(tla.view(Retries + slot, (1, )), retry, bypass_dcache=True)
            tla.store_scalar(tla.view(Errors + slot, (1, )), error, bypass_dcache=True)


@pytest.mark.parametrize("tag", ["i32", "i64"])
def test_ir_cas_loop(tag):
    signature = {"Counter": "*" + tag, "Tickets": "*" + tag, "Retries": "*i32", "Errors": "*i32"}
    module, ctx = compile_offline(atomic_cas_tickets, signature, dict(ITERS=128))
    text = str(lower_offline(module, ctx))
    assert "scf.while" in text
    assert text.count("hivm.hir.scalar_atomic_cas") == 2


@pytest.mark.parametrize("tag", ["i32", "i64"])
def test_ir_cas_cv(tag):
    signature = {
        "A": "*fp16", "B": "*fp16", "Y": "*fp32", "Counter": "*" + tag, "Tickets": "*" + tag, "Retries": "*i32",
        "Errors": "*i32"
    }
    module, ctx = compile_offline(atomic_cas_cv, signature, dict(ITERS=8))
    text = str(lower_offline(module, ctx))
    assert "func_core_type<MIX>" in text
    assert text.count("hivm.hir.scalar_atomic_cas") == 4
    for op in ("mmadL1", "fixpipe", "store"):
        assert "hivm.hir." + op in text


@pytest.mark.parametrize("dtype", [tl.int32, tl.int64])
def test_run_cas_loop(dtype):
    _require_device()
    import torch
    import torch_npu  # noqa: F401
    blocks, iters = 32, 128
    storage = torch.float32 if dtype == tl.float32 else (torch.int64 if dtype.primitive_bitwidth == 64 else torch.int32)
    counter = torch.zeros(1, dtype=storage, device="npu")
    tickets = torch.full((blocks * iters, ), -1, dtype=storage, device="npu")
    retries = torch.full((blocks, ), -1, dtype=torch.int32, device="npu")
    errors = torch.full_like(retries, -1)
    args = [triton.reinterpret(x, dtype) for x in (counter, tickets)] if dtype.is_int_unsigned() else [counter, tickets]
    atomic_cas_tickets[(blocks, )](*args, retries, errors, ITERS=iters)
    torch.npu.synchronize()
    assert counter.cpu().item() == blocks * iters
    assert tickets.cpu().sort().values.tolist() == list(range(blocks * iters))
    assert errors.cpu().eq(0).all()
    assert retries.cpu().sum().item() >= blocks * iters - 1


@pytest.mark.parametrize("bits", [32, 64])
def test_run_cas_cv(bits):
    _require_device()
    import torch
    import torch_npu  # noqa: F401
    blocks, iters = 8, 8
    generator = torch.Generator().manual_seed(20261202)
    a = torch.randint(-2, 3, (blocks, iters, 16, 32), generator=generator).to(torch.float16)
    b = torch.randint(-2, 3, (blocks, 32, 64), generator=generator).to(torch.float16)
    expected = a.float() @ b.float().unsqueeze(1) + 1.25
    output = torch.full(expected.shape, float("nan"), device="npu")
    count = blocks * 3 * iters
    storage = torch.int32 if bits == 32 else torch.int64
    counter = torch.zeros(1, dtype=storage, device="npu")
    tickets = torch.full((count, ), -1, dtype=storage, device="npu")
    retries = torch.full((count, ), -1, dtype=torch.int32, device="npu")
    errors = torch.full_like(retries, -1)
    atomic_cas_cv[(blocks, )](a.npu(), b.npu(), output, counter, tickets, retries, errors, ITERS=iters)
    torch.npu.synchronize()
    assert counter.cpu().item() == count
    assert tickets.cpu().sort().values.tolist() == list(range(count))
    assert errors.cpu().eq(0).all()
    assert retries.cpu().sum().item() >= count - 1
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
