# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tile SIMT Blockify with Superblocking, masked tails and scope isolation."""
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import check_kernel_binary, compile_offline, get_stages, lower_offline


@tla.jit
def blockified_tile_add_one(X, Y, N, FACTOR: tl.constexpr):
    TASKS_PER_PROGRAM: tl.constexpr = 8
    with tla.scope.simt(num_warps=1, super_block_factor=FACTOR):
        first = tl.program_id(0) * TASKS_PER_PROGRAM
        task_id = tla.simt.task_id()
        for base in range(0, TASKS_PER_PROGRAM, FACTOR):
            index = (first + base + task_id) * 32 + tl.arange(0, 32)
            mask = index < N
            value = tl.load(X + index, mask=mask, other=0.0)
            tl.store(Y + index, value + 1.0, mask=mask)


@pytest.mark.parametrize("factor", [1, 4])
def test_superblocking_ir(factor):
    module, ctx = compile_offline(blockified_tile_add_one, {"X": "*fp32", "Y": "*fp32", "N": "i32"}, {"FACTOR": factor})
    module = lower_offline(module, ctx)
    ops = []
    module.walk(ops.append)
    scope, = (op for op in ops if op.get_name() == "scope.scope")
    loop, = (op for op in ops if op.get_name() == "scf.for")
    assert loop.get_block().get_parent().id() == scope.get_region(0).id()
    text = str(module)
    if factor > 1:
        assert f'"super-block-factor" = {factor}' in text
        assert "gpu.subgroup_id" in text and "arith.andi" in text
    else:
        assert "super-block-factor" not in text and "gpu.subgroup_id" not in text


@tla.jit
def differently_grouped_scopes(X, GROUPED_FIRST: tl.constexpr):
    FIRST_FACTOR: tl.constexpr = 4 if GROUPED_FIRST else 1
    SECOND_FACTOR: tl.constexpr = 1 if GROUPED_FIRST else 4
    with tla.scope.simt(super_block_factor=FIRST_FACTOR):
        tl.store(X + tla.simt.task_id() * 32, 1.0)
    with tla.scope.simt(super_block_factor=SECOND_FACTOR):
        tl.store(X + tla.simt.task_id() * 32, 2.0)


@pytest.mark.parametrize("grouped_first", [False, True])
def test_task_id_uses_each_scope_factor(grouped_first):
    module, ctx = compile_offline(differently_grouped_scopes, {"X": "*fp32"}, {"GROUPED_FIRST": grouped_first})
    module = lower_offline(module, ctx)
    ops = []
    module.walk(ops.append)
    scopes = [op for op in ops if op.get_name() == "scope.scope"]
    assert len(scopes) == 2
    for index, scope in enumerate(scopes):
        names = [
            op.get_name()
            for op in ops
            if op.get_block() is not None and op.get_block().get_parent().id() == scope.get_region(0).id()
        ]
        grouped = (index == 0) == grouped_first
        assert ("gpu.subgroup_id" in names) == grouped
        assert ("arith.andi" in names) == grouped


@pytest.mark.skipif(not get_stages()[1], reason="target compile stage disabled")
@pytest.mark.parametrize("factor", [1, 4])
def test_compile(factor):
    import torch
    import torch_npu  # noqa: F401

    x = torch.empty(512, dtype=torch.float32, device="npu")
    y = torch.empty_like(x)
    check_kernel_binary(blockified_tile_add_one.warmup(x, y, 415, factor, grid=(2, ), num_warps=8))


@pytest.mark.skipif(not get_stages()[2], reason="device run stage disabled")
@pytest.mark.parametrize("factor", [1, 4])
def test_run(factor):
    import torch
    import torch_npu  # noqa: F401

    valid = 415  # Leave inactive tasks and a partial tile in the second program.
    source = torch.arange(512, dtype=torch.float32) + 0.25
    x = source.to("npu")
    y = torch.full_like(x, -1024.0)
    blockified_tile_add_one[(2, )](x, y, valid, factor, num_warps=8)
    torch.npu.synchronize()
    expected = torch.full_like(source, -1024.0)
    expected[:valid] = source[:valid] + 1.0
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
