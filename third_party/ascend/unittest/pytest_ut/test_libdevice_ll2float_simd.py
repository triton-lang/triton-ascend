# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import pytest
import torch
import torch_npu  # noqa: F401

import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


def _ref_ll2float_bits(val: int, mode: str) -> int:
    if val == 0:
        return 0
    neg = val < 0
    u = -val
    if not neg:
        u = val
    msb = u.bit_length() - 1
    if msb <= 23:
        sig = u << (23 - msb)
        inc = 0
    else:
        k = msb - 23
        sig = u >> k
        rem = u & ((1 << k) - 1)
        half = 1 << (k - 1)
        if mode == "rz":
            inc = 0
        elif mode == "ru":
            inc = 1 if (not neg and rem > 0) else 0
        elif mode == "rd":
            inc = 1 if (neg and rem > 0) else 0
        else:
            inc = 1 if (rem > half or (rem == half and (sig & 1) == 1)) else 0
    raw = ((msb + 126) << 23) + sig + inc
    return ((0x80000000 if neg else 0) | raw) & 0xFFFFFFFF


@triton.jit
def _ll2float_all_modes(X, RN, RZ, RD, RU, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets, mask, other=0)
    tl.store(RN + offsets, libdevice.ll2float_rn(x), mask)
    tl.store(RZ + offsets, libdevice.ll2float_rz(x), mask)
    tl.store(RD + offsets, libdevice.ll2float_rd(x), mask)
    tl.store(RU + offsets, libdevice.ll2float_ru(x), mask)


@triton.jit
def _ll2float_2d(X, Z, M: tl.constexpr, N: tl.constexpr):
    r = tl.arange(0, M)[:, None]
    c = tl.arange(0, N)[None, :]
    idx = r * N + c
    tl.store(Z + idx, libdevice.ll2float_rn(tl.load(X + idx)))


def test_libdevice_ll2float_vector_lanes_a5():
    target = triton.runtime.driver.active.get_current_target()
    if not str(target.arch).startswith(("Ascend910_95", "Ascend950")):
        pytest.skip("A5-only regression")

    samples = [
        0, 1, -1, 123456789, -123456789, 16777215, 16777216, 16777217, -16777217, 16777219,
        -16777219, 33554431, -33554431, (1 << 50) + (1 << 26), (1 << 50) + (1 << 26) + 1, -((1 << 50) + (1 << 26) + 1),
        (1 << 63) - 1, -(1 << 63)
    ]
    for length, block in ((2, 2), (5, 8), (8, 8), (17, 32), (len(samples), 32)):
        vals = [samples[i % len(samples)] for i in range(length)]
        x = torch.tensor(vals, dtype=torch.int64, device="npu")
        outs = {m: torch.empty(length, dtype=torch.float32, device="npu") for m in ("rn", "rz", "rd", "ru")}
        _ll2float_all_modes[(1, )](x, outs["rn"], outs["rz"], outs["rd"], outs["ru"], length, block,
                                   compile_mode="simd")
        for mode, out in outs.items():
            got = [v & 0xFFFFFFFF for v in out.cpu().view(torch.int32).tolist()]
            exp = [_ref_ll2float_bits(v, mode) for v in vals]
            assert got == exp, f"mode={mode} length={length}: got={got} exp={exp}"

    x2d = torch.tensor(samples[:8], dtype=torch.int64, device="npu").reshape(2, 4)
    out2d = torch.empty((2, 4), dtype=torch.float32, device="npu")
    _ll2float_2d[(1, )](x2d, out2d, 2, 4, compile_mode="simd")
    got2d = [v & 0xFFFFFFFF for v in out2d.cpu().reshape(-1).view(torch.int32).tolist()]
    exp2d = [_ref_ll2float_bits(v, "rn") for v in samples[:8]]
    assert got2d == exp2d
