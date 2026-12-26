"""Independent read/write L2 policies: IR, target compilation and NPU accuracy."""
import sys
from pathlib import Path

# Do not let this category's copy.py shadow Python's standard library.
_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))
import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import (compile_offline, lower_offline, get_stages, check_kernel_binary, matrix)

CONFIGS = [dict(name="plain_" + dtype, dtype=dtype) for dtype in ("fp16", "fp32", "i32")]
CONFIGS += [
    dict(name="l2_cache_normal_fv", dtype="fp32", l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_FV, mode=0),
    dict(name="l2_cache_normal_lv", dtype="fp32", l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_LV, mode=1),
    dict(name="l2_cache_normal_persistent", dtype="fp32", l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_PERSISTENT,
         mode=2),
    dict(name="l2_cache_notalloc_keep", dtype="fp32", l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_KEEP, mode=4),
    dict(name="l2_cache_notalloc_clean", dtype="fp32", l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_CLEAN, mode=5,
         store_policy=tla.StoreL2CachePolicy.NOTALLOC_CLEAN, store_mode=4),
    dict(name="l2_cache_notalloc_drop", dtype="fp32", l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_DROP, mode=6),
]
CONFIGS += [
    dict(name="store_" + policy.name.lower(), dtype="fp32", store_policy=policy, store_mode=mode)
    for policy, mode in ((tla.StoreL2CachePolicy.NORMAL_FV, 0), (tla.StoreL2CachePolicy.NORMAL_LV,
                                                                 1), (tla.StoreL2CachePolicy.NORMAL_PERSISTENT, 2),
                         (tla.StoreL2CachePolicy.NOTALLOC_CLEAN, 4), (tla.StoreL2CachePolicy.WT_SHARE_FIRST_VICTIM, 12))
]
CONFIGS += [
    dict(name="store_rank1", dtype="fp32", shape=(64, ), physical=(64, ), strides=(1, ),
         store_policy=tla.StoreL2CachePolicy.NOTALLOC_CLEAN, store_mode=4),
    dict(name="store_rank2_strided", dtype="fp32", shape=(4, 32), physical=(4, 64), strides=(64, 1),
         store_policy=tla.StoreL2CachePolicy.NOTALLOC_CLEAN, store_mode=4),
    dict(name="store_rank3_strided", dtype="fp32", shape=(2, 4, 32), physical=(2, 4, 64), strides=(384, 64, 1),
         store_policy=tla.StoreL2CachePolicy.NOTALLOC_CLEAN, store_mode=4),
    dict(name="store_rank4_strided", dtype="fp32", shape=(2, 2, 4, 32), physical=(2, 2, 4, 64),
         strides=(1024, 384, 64, 1), store_policy=tla.StoreL2CachePolicy.NOTALLOC_CLEAN, store_mode=4),
]
CONFIGS += [
    dict(name="store_clean_" + dtype, dtype=dtype, store_policy=tla.StoreL2CachePolicy.NOTALLOC_CLEAN, store_mode=4)
    for dtype in ("fp16", "i32")
]
CONFIGS += [
    dict(name="atomic_add_wt_share_first_victim", dtype="fp32", atomic=True,
         store_policy=tla.StoreL2CachePolicy.WT_SHARE_FIRST_VICTIM, store_mode=12)
]
CONFIGS += [
    dict(name="raw_load_store", dtype="fp32", raw_load=4, mode=4, raw_store=12, store_mode=12),
    dict(name="store_atomic_add", dtype="fp32", raw_load=6, mode=6, raw_store=12, store_mode=12,
         store_atomic=tla.AtomicKind.ADD),
    dict(name="store_atomic_max", dtype="fp32", raw_store=1, store_mode=1, store_atomic=tla.AtomicKind.MAX),
    dict(name="store_atomic_min", dtype="fp32", raw_store=2, store_mode=2, store_atomic=tla.AtomicKind.MIN),
]
DTYPES = {"fp16": (tl.float16, torch.float16), "fp32": (tl.float32, torch.float32), "i32": (tl.int32, torch.int32)}


@tla.jit
def transfer(X, Y, DTYPE: tl.constexpr, L2_CACHE_CTRL: tl.constexpr, STORE_POLICY: tl.constexpr, SHAPE: tl.constexpr,
             PHYSICAL: tl.constexpr, STRIDES: tl.constexpr, ATOMIC: tl.constexpr, RAW_LOAD: tl.constexpr,
             RAW_STORE: tl.constexpr, STORE_ATOMIC: tl.constexpr):
    with tla.scope.vector():
        src = tla.view(X, SHAPE, strides=STRIDES)
        out = tla.view(Y, SHAPE, strides=STRIDES)
        storage = tla.alloc(PHYSICAL, DTYPE)
        ub = tla.subview(storage, offsets=(0, ) * len(SHAPE), sizes=SHAPE)
        # Construct in a JIT function, including constexpr fields.
        p: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=L2_CACHE_CTRL, l2_cache_mode=RAW_LOAD)
        tla.load_gm_to_ub(src, ub, p)
        if ATOMIC:
            tla.sync.barrier(tla.sync.PIPE.ALL)
            tla.set_atomic(tla.AtomicKind.ADD, DTYPE)
        if STORE_ATOMIC is not None:
            tla.sync.barrier(tla.sync.PIPE.ALL)
        if STORE_POLICY is None and RAW_STORE is None and STORE_ATOMIC is None:
            tla.store_ub_to_gm(ub, out)
        else:
            sp: tl.constexpr = tla.StoreUB2GMParams(l2_cache_ctrl=STORE_POLICY, l2_cache_mode=RAW_STORE,
                                                    atomic_kind=STORE_ATOMIC)
            tla.store_ub_to_gm(ub, out, sp)
        if ATOMIC:
            tla.sync.barrier(tla.sync.PIPE.ALL)
            tla.set_atomic(tla.AtomicKind.NONE, DTYPE)


def constants(case):
    shape = case.get("shape", (2, 32))
    return dict(DTYPE=DTYPES[case["dtype"]][0], L2_CACHE_CTRL=case.get("l2_cache_ctrl"),
                STORE_POLICY=case.get("store_policy"), SHAPE=shape, PHYSICAL=case.get("physical", shape),
                STRIDES=case.get("strides", (32, 1)), ATOMIC=case.get("atomic", False), RAW_LOAD=case.get("raw_load"),
                RAW_STORE=case.get("raw_store"), STORE_ATOMIC=case.get("store_atomic"))


@matrix(CONFIGS)
def test_ir(case, output_dir=None):
    sig = {"X": "*" + case["dtype"], "Y": "*" + case["dtype"]}
    mod, ctx = compile_offline(transfer, sig, constants(case), output_dir=output_dir)
    text = str(lower_offline(mod, ctx, output_dir=output_dir))
    assert text.count("hivm.hir.load ") == 1 and text.count("hivm.hir.store ") == 1
    assert "#hivm.tcore_type<VECTOR>" in text
    assert 'hacc.mode = "tla"' in text
    # Default None selects NORMAL_FV (0); the explicit members use the
    # AscendC cache-mode values directly.
    mode = case.get("mode", 0)
    load = next(line for line in text.splitlines() if "hivm.hir.load " in line)
    store = next(line for line in text.splitlines() if "hivm.hir.store " in line)
    assert f"l2_cache_mode = {mode} : i32" in load
    if "store_mode" in case:
        assert f"l2_cache_mode = {case['store_mode']} : i32" in store
    else:
        assert "l2_cache_mode" not in store
    if "store_atomic" in case:
        assert f"atomic = <{case['store_atomic'].value}>" in store
    assert "eviction_policy" not in text
    print("IR PASS:", case["name"])


@pytest.mark.parametrize("read,write,message", [
    (tla.StoreL2CachePolicy.NORMAL_LV, None, "tla.LoadL2CachePolicy"),
    (None, tla.LoadL2CachePolicy.NORMAL_LV, "tla.StoreL2CachePolicy"),
    (0, None, "tla.LoadL2CachePolicy"),
    (None, 4, "tla.StoreL2CachePolicy"),
    (None, True, "tla.StoreL2CachePolicy"),
])
def test_policy_direction(read, write, message):
    case = dict(dtype="fp32", l2_cache_ctrl=read, store_policy=write)
    with pytest.raises(Exception, match=message):
        compile_offline(transfer, {"X": "*fp32", "Y": "*fp32"}, constants(case))


@pytest.mark.parametrize("case", [
    dict(l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_FV, raw_load=0),
    dict(store_policy=tla.StoreL2CachePolicy.NORMAL_FV, raw_store=0),
])
def test_conflicting_cache_controls(case):
    with pytest.raises(Exception, match="l2_cache_ctrl and l2_cache_mode are mutually exclusive"):
        compile_offline(transfer, {"X": "*fp32", "Y": "*fp32"}, constants(dict(dtype="fp32", **case)))


def launch(case, compile_only=False):
    if "raw_load" in case or "raw_store" in case:
        from triton.backends.ascend.compiler import _is_a5_target_arch
        from triton.runtime import driver

        if not _is_a5_target_arch(driver.active.get_current_target().arch):
            pytest.skip("Raw DMA cache modes require Ascend950")
    dtype = DTYPES[case["dtype"]][1]
    cfg = constants(case)
    shape, strides = cfg["SHAPE"], cfg["STRIDES"]
    size = sum((dim - 1) * stride for dim, stride in zip(shape, strides)) + 1
    x_cpu = (torch.arange(size) - 31).to(dtype)
    expected = torch.full((size, ), 2, dtype=dtype)
    src = x_cpu.as_strided(shape, strides)
    dst = expected.as_strided(shape, strides)
    if "store_atomic" in case:
        op = {tla.AtomicKind.ADD: torch.add, tla.AtomicKind.MAX: torch.maximum, tla.AtomicKind.MIN: torch.minimum}
        dst.copy_(op[case["store_atomic"]](dst, src))
    else:
        dst.copy_(src + (2 if case.get("atomic") else 0))
    y = torch.full((size, ), 2, dtype=dtype, device="npu")
    x = x_cpu.npu()
    if compile_only:
        return transfer.warmup(x, y, grid=(1, ), **constants(case))
    transfer[(1, )](x, y, **constants(case))
    torch.npu.synchronize()
    return y.cpu(), expected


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
