"""Compare the physical L1 bytes produced from ND and caller-packed NZ."""
import re
import sys
from pathlib import Path

# Do not let this category's copy.py shadow Python's standard library.
_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))
from tempfile import TemporaryDirectory

import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import (compile_offline, lower_offline, get_stages, check_kernel_binary, matrix)

PLAIN = tla.LoadGM2L1Mode.NORMAL_DMA
CONFIGS = [
    dict(name="nd2nz_default", params=None),
    dict(name="nd2nz_default_params", params=tla.LoadGM2L1Params()),
    dict(name="nd2nz_explicit_mode", params=tla.LoadGM2L1Params(mode=tla.LoadGM2L1Mode.ENABLE_ND2NZ)),
    dict(name="cache_none", params=tla.LoadGM2L1Params(l2_cache_ctrl=None)),
    dict(name="packed_nz", params=tla.LoadGM2L1Params(mode=PLAIN)),
    *(dict(name=f"packed_nz_cache_{mode}", params=tla.LoadGM2L1Params(mode=PLAIN, l2_cache_ctrl=mode))
      for mode in range(5)),
    *(dict(name=f"cache_{mode}", params=tla.LoadGM2L1Params(l2_cache_ctrl=mode)) for mode in range(5)),
]


@tla.jit
def roundtrip(X, Y, P: tl.constexpr, PACKED: tl.constexpr):
    out = tla.alloc((128, 16), tl.float16)
    with tla.scope.cube():
        if PACKED:
            # Exercise nonzero, 32-byte-aligned source and destination offsets.
            src = tla.view(X + 16, (4, 2, 16, 16))
            storage = tla.alloc((5, 2, 16, 16), tl.float16, space="l1")
            l1 = tla.subview(storage, (1, 0, 0, 0), (4, 2, 16, 16))
        else:
            src = tla.view(X, (32, 64))
            l1 = tla.alloc((4, 2, 16, 16), tl.float16, space="l1")
        tla.load_gm_to_l1(src, l1, P)
        # A single N block makes L12UB traverse the physical storage in order.
        tla.copy_l1_to_ub(tla.reshape(l1, (1, 8, 16, 16)), out)
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, 0)
    with tla.scope.vector():
        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
        # L12UB writes the first AIV's UB; the second AIV must not overwrite GM.
        if tla.sub_block_id() == 0:
            tla.store_ub_to_gm(out, tla.view(Y, (128, 16)))


def constants(case):
    params = case["params"]
    return {"P": params, "PACKED": params is not None and params.mode is PLAIN}


@matrix(CONFIGS)
def test_ir(case, output_dir=None):
    mod, ctx = compile_offline(
        roundtrip,
        {"X": "*fp16", "Y": "*fp16"},
        constants(case),
        output_dir=output_dir,
    )
    text = str(lower_offline(mod, ctx, output_dir=output_dir))
    packed = constants(case)["PACKED"]
    assert text.count("hivm.hir.nd2nz ") == (0 if packed else 1)
    assert text.count("hivm.hir.load ") == (1 if packed else 0)
    for op in ("l12ub", "store"):
        assert text.count("hivm.hir." + op + " ") == 1
    if packed:
        load = next(line for line in text.splitlines() if "hivm.hir.load " in line)
        assert load.count("2048xf16") == 2 and "#hivm.address_space<cbuf>" in load
    else:
        nd2nz = next(line for line in text.splitlines() if "hivm.hir.nd2nz " in line)
        assert "dst_continuous" in nd2nz and "enable_nd2nz" not in nd2nz and " mode =" not in nd2nz
    assert text.count("hivm.hir.sync_block_set") == 1
    assert text.count("hivm.hir.sync_block_wait") == 1
    assert "hivm.hir.get_sub_block_idx" in text
    cache = case["params"].l2_cache_ctrl if case["params"] is not None else None
    if cache is None:
        assert "l2_cache_mode" not in text
    else:
        assert f"l2_cache_mode = {cache} : i32" in text
    print("IR PASS:", case["name"])


@pytest.mark.parametrize("kwargs,message", [
    ({"mode": "enable_nd2nz"}, "mode must be a compile-time LoadGM2L1Mode"),
    ({"mode": True}, "mode must be a compile-time LoadGM2L1Mode"),
    ({"mode": None}, "mode must be a compile-time LoadGM2L1Mode"),
    ({"l2_cache_ctrl": True}, "l2_cache_ctrl must be a compile-time integer or None"),
    ({"l2_cache_ctrl": 1.0}, "l2_cache_ctrl must be a compile-time integer or None"),
    ({"l2_cache_ctrl": "4"}, "l2_cache_ctrl must be a compile-time integer or None"),
    ({"l2_cache_ctrl": -1}, "l2_cache_ctrl must be between 0 and 4"),
    ({"l2_cache_ctrl": 5}, "l2_cache_ctrl must be between 0 and 4"),
])
def test_invalid_params(kwargs, message):
    params = tla.LoadGM2L1Params(**kwargs)
    with pytest.raises(Exception, match=message):
        compile_offline(
            roundtrip,
            {"X": "*fp16", "Y": "*fp16"},
            {"P": params, "PACKED": params.mode is PLAIN},
        )


@tla.jit
def load_views(src, dst, P: tl.constexpr):
    with tla.scope.cube():
        tla.load_gm_to_l1(src, dst, P)


@pytest.mark.parametrize("dtype,c0,source_offset", [
    (tl.float16, 16, 16),
    (tl.bfloat16, 16, 16),
    (tl.float32, 8, 8),
])
def test_packed_views(dtype, c0, source_offset):
    shape = (64 // c0, 2, 16, c0)
    sig = dict(
        src=tla.buffer_type(shape, dtype, "gm", offset=source_offset),
        dst=tla.buffer_type(shape, dtype, "l1", offset=16 * c0),
    )
    mod, ctx = compile_offline(load_views, sig, {"P": tla.LoadGM2L1Params(mode=PLAIN)})
    load = next(line for line in str(lower_offline(mod, ctx)).splitlines() if "hivm.hir.load " in line)
    assert f"offset: {source_offset}>" in load and f"offset: {16 * c0}>" in load


def launch(case, temps=None):
    from triton.backends.ascend.compiler import _is_a5_target_arch
    from triton.runtime import driver

    target = driver.active.get_current_target()
    assert _is_a5_target_arch(target.arch), f"Unsupported target for this test: {target}"
    # Every integer in [0, 2047] is exactly representable in fp16.
    nd = torch.arange(2048).half().reshape(32, 64)
    expected = nd.reshape(2, 16, 4, 16).permute(2, 0, 1, 3).contiguous()
    args = constants(case)
    source = (torch.cat((nd.new_full((16, ), -1), expected.flatten())) if args["PACKED"] else nd)
    x, y = source.npu(), torch.full_like(expected, float("nan"), device="npu")
    if temps is not None:
        return roundtrip.warmup(x, y, grid=(1, ), npuir_extra_options=(f"--save-temps={temps}", ), **args)
    roundtrip[(1, )](x, y, **args)
    torch.npu.synchronize()
    return y.cpu(), expected


@matrix(CONFIGS)
def test_compile(case):
    with TemporaryDirectory() as temps:
        kernel = launch(case, temps)
        check_kernel_binary(kernel)
        assert kernel.metadata.enable_tla_mode  # bishengir-compile --enable-tla-mode=true
        lowered = (Path(temps) / "module.hivm.opt.mlir").read_text()
        packed = constants(case)["PACKED"]
        assert ("call @load_gm_to_cbuf_1d_half(" in lowered) == packed
        assert ("call @nd2nz_half(" in lowered) != packed
        callee = "load_gm_to_cbuf_1d_half" if packed else "nd2nz_half"
        cache = case["params"].l2_cache_ctrl if case["params"] else None
        expected = 0 if cache is None else cache
        calls = list(re.finditer(rf"call @{callee}\(([^)]*)\)", lowered))
        assert calls, f"missing call to {callee}"
        for call in calls:
            cache_value = call.group(1).rsplit(",", 1)[-1].strip()
            before_call = lowered[:call.start()].rsplit("func.func ", 1)[-1]
            definition = re.search(rf"(?m)^[ \t]*{re.escape(cache_value)}[ \t]*=[ \t]*(.+)$", before_call)
            assert definition, f"missing definition of {cache_value} for {callee}"
            rhs = definition.group(1).strip()
            assert re.match(
                rf"(?:arith\.constant {expected} : i32|llvm\.mlir\.constant\({expected} : i32\) : i32)\b",
                rhs,
            ), f"{callee} expected cache={expected}, got {cache_value} = {rhs}"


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
