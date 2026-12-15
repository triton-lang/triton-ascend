"""GM/UB loads with immutable configuration and ordinary or atomic stores."""
import sys
from pathlib import Path

# Do not let this category's copy.py shadow Python's standard library.
_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import (compile_offline, lower_offline, get_stages, check_kernel_binary, matrix)

CONFIGS = [dict(name="plain_" + dtype, dtype=dtype) for dtype in ("fp16", "fp32", "i32")]
CONFIGS += [
    dict(name="l2_cache_normal_fv", dtype="fp32", l2_cache_ctrl=tla.L2CachePolicy.NORMAL_FV, hivm_policy="EvictFirst"),
    dict(name="l2_cache_normal_lv", dtype="fp32", l2_cache_ctrl=tla.L2CachePolicy.NORMAL_LV, hivm_policy="EvictLast"),
    dict(name="l2_cache_raw_load", dtype="fp32", l2_cache_ctrl=4),
    dict(name="l2_cache_default_store", dtype="fp32", store_cache_mode=0),
    dict(name="l2_cache_raw_load_and_store", dtype="fp32", l2_cache_ctrl=4, store_cache_mode=12),
    dict(name="l2_cache_zero_add", dtype="fp32", l2_cache_ctrl=0, store_cache_mode=0, atomic=tla.AtomicKind.ADD),
    dict(name="l2_cache_max", dtype="fp32", l2_cache_ctrl=1, store_cache_mode=1, atomic=tla.AtomicKind.MAX),
    dict(name="l2_cache_min", dtype="fp32", l2_cache_ctrl=2, store_cache_mode=2, atomic=tla.AtomicKind.MIN),
    dict(name="l2_cache_load5_store4", dtype="fp32", l2_cache_ctrl=5, store_cache_mode=4),
    dict(name="l2_cache_add", dtype="fp32", l2_cache_ctrl=6, store_cache_mode=12, atomic=tla.AtomicKind.ADD),
]
DTYPES = {"fp16": (tl.float16, torch.float16), "fp32": (tl.float32, torch.float32), "i32": (tl.int32, torch.int32)}


@tla.jit
def transfer(X, Y, DTYPE: tl.constexpr, L2_CACHE_CTRL: tl.constexpr, STORE_CACHE_MODE: tl.constexpr,
             ATOMIC: tl.constexpr):
    with tla.scope.vector():
        src = tla.view(X, (2, 32))
        out = tla.view(Y, (2, 32))
        ub = tla.alloc((2, 32), DTYPE)
        # Construct in a JIT function, including constexpr fields.
        p: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=L2_CACHE_CTRL)
        tla.load_gm_to_ub(src, ub, p)
        tla.sync.barrier(tla.sync.PIPE.ALL)
        tla.store_ub_to_gm(ub, out, tla.StoreUB2GMParams(l2_cache_ctrl=STORE_CACHE_MODE, atomic_kind=ATOMIC))


def constants(case):
    return dict(DTYPE=DTYPES[case["dtype"]][0], L2_CACHE_CTRL=case.get("l2_cache_ctrl"),
                STORE_CACHE_MODE=case.get("store_cache_mode"), ATOMIC=case.get("atomic"))


@matrix(CONFIGS)
def test_ir(case, output_dir=None):
    sig = {"X": "*" + case["dtype"], "Y": "*" + case["dtype"]}
    mod, ctx = compile_offline(transfer, sig, constants(case), output_dir=output_dir)
    text = str(lower_offline(mod, ctx, output_dir=output_dir))
    loads = [line for line in text.splitlines() if "hivm.hir.load " in line]
    stores = [line for line in text.splitlines() if "hivm.hir.store " in line]
    assert len(loads) == len(stores) == 1
    assert "#hivm.tcore_type<VECTOR>" in text
    assert 'hacc.mode = "tla"' in text
    # Pin existing public members and their meanings independently of enum values.
    mode = case.get("l2_cache_ctrl")
    if type(mode) is not int:
        policy = case.get("hivm_policy", "EvictFirst")
        assert f"eviction_policy = <{policy}>" in loads[0]
    else:
        assert f"l2_cache_mode = {mode} : i32" in loads[0]
        assert "eviction_policy" not in loads[0]
    store_mode = case.get("store_cache_mode")
    if store_mode is None:
        assert "l2_cache_mode" not in stores[0]
    else:
        assert f"l2_cache_mode = {store_mode} : i32" in stores[0]
    if "atomic" in case:
        assert f"atomic = <{case['atomic'].value}>" in stores[0]
    print("IR PASS:", case["name"])


def launch(case, compile_only=False):
    if type(case.get("l2_cache_ctrl")) is int or "store_cache_mode" in case:
        import pytest
        from triton.backends.ascend.compiler import _is_a5_target_arch
        from triton.runtime import driver

        if not _is_a5_target_arch(driver.active.get_current_target().arch):
            pytest.skip("Raw DMA cache modes require Ascend950")
    dtype = DTYPES[case["dtype"]][1]
    x_cpu = (torch.arange(64).reshape(2, 32) - 31).to(dtype)
    y_cpu = torch.full_like(x_cpu, 2)
    y = y_cpu.npu()
    x = x_cpu.npu()
    if compile_only:
        return transfer.warmup(x, y, grid=(1, ), **constants(case))
    transfer[(1, )](x, y, **constants(case))
    torch.npu.synchronize()
    if "atomic" in case:
        op = {tla.AtomicKind.ADD: torch.add, tla.AtomicKind.MAX: torch.maximum, tla.AtomicKind.MIN: torch.minimum}
        return y.cpu(), op[case["atomic"]](y_cpu, x_cpu)
    return y.cpu(), x_cpu


@matrix(CONFIGS)
def test_compile(case):
    check_kernel_binary(launch(case, True))


@matrix(CONFIGS)
def test_run(case):
    actual, expected = launch(case)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print("ACCURACY PASS:", case["name"])


def main():
    do_ir, do_compile, do_run = get_stages()
    for case in CONFIGS:
        if do_ir:
            test_ir(case)
        if do_compile:
            test_compile(case)
        if do_run:
            test_run(case)


if __name__ == "__main__":
    main()
