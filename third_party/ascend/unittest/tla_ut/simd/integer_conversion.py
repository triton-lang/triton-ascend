"""Integer vcvt and double-register vunpack, including the unused output lanes."""
import pytest
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import compile_native_kernel, compile_offline, lower_offline


@tla.jit
def convert(X, M, O, ST: tl.constexpr, DT: tl.constexpr, S: tl.constexpr, D: tl.constexpr, DIST: tl.constexpr,
            WIDEN: tl.constexpr, SIGNED: tl.constexpr, PART: tl.constexpr, PP: tl.constexpr):
    MT: tl.constexpr = tl.int16 if S == 128 else tl.int32
    x = tla.alloc((S, ), ST, space="ub")
    m = tla.alloc((S, ), MT, space="ub")
    out = tla.alloc((2, D), DT, space="ub")
    tla.load_gm_to_ub(tla.view(X, (S, )), x)
    tla.load_gm_to_ub(tla.view(M, (S, )), m)
    with tla.scope.simd():
        src = tla.simd.vlds(x[0])
        mask = tla.simd.vcmps(tla.simd.vlds(m[0]), 0, op=tla.simd.CMP.NE)
        if WIDEN:
            a = tla.simd.vunpack(src, DT, signed=SIGNED)
            b = tla.simd.vunpack(src, DT, mask, signed=SIGNED)
        else:
            a = tla.simd.vcvt(src, DT, mask, part=PART, pp=PP)
            b = tla.simd.vcvt(src, DT, mask, sat=False, part=PART, pp=PP)
        tla.simd.vsts(out[0, 0], a, dist=DIST)
        tla.simd.vsts(out[1, 0], b, dist=DIST)
    tla.store_ub_to_gm(out, tla.view(O, (2, D)))


# For widening the sign-extension flag is independent of the dtype.
WIDEN = [(32, 64, signed, dst_signed, 0) for signed in (True, False) for dst_signed in (True, False)]
NARROW = [(sb, db, signed, dst_signed, sel)
          for sb, db, count in ((16, 8, 2), (32, 8, 4), (32, 16, 2), (64, 32, 1))
          for signed in (True, False)
          for dst_signed in (True, False)
          for sel in range(count)]
CASES = WIDEN + NARROW


def specialization(case):
    sb, db, signed, dst_signed, sel = case
    src_signed = dst_signed if db == 64 else signed
    src = ("int" if src_signed else "uint") + str(sb)
    dst = ("int" if dst_signed else "uint") + str(db)
    sig = dict(X="*" + src[0] + str(sb), M="*i16" if sb == 16 else "*i32", O="*" + dst[0] + str(db))
    quarter = sb == 32 and db == 8
    args = dict(ST=getattr(tl, src), DT=getattr(tl, dst), S=max(64, 2048 // sb), D=max(64, 2048 // db),
                DIST=f"NORM_B{db}", WIDEN=db == 64, SIGNED=signed,
                PART="part_odd" if sel and not quarter else "part_even", PP=f"pp{sel}" if quarter else "pp0")
    return sig, args


@pytest.mark.parametrize("case", CASES)
def test_ir(case):
    sb, db, signed, dst_signed, sel = case
    sig, args = specialization(case)
    module, ctx = compile_offline(convert, sig, args)
    text = str(lower_offline(module, ctx))
    if db == 64:
        assert ("ave.hir.vextsi" if signed else "ave.hir.vextui") in text
        assert "vector<64xi64>" in text
        return
    ops = [line for line in text.splitlines() if "ave.hir.vtrunci " in line]
    assert len(ops) == 2
    uni = ("si" if signed else "ui") + "2" + ("si" if dst_signed else "ui")
    selector = args["PP"] if sb == 32 and db == 8 else args["PART"]
    for op in ops:
        mode = uni[:3] + "ui" if db == 16 and ", false," in op else uni
        assert f"<{mode}>" in op and f"<{selector}>" in op
        assert f"vector<{args['S']}xi{sb}>, vector<{args['D']}xi{db}>, vector<{args['S']}xi1>" in op
    assert sum(", true," in op for op in ops) == 1


@pytest.mark.parametrize("case", CASES)
def test_compile(case):
    compile_native_kernel(convert, *specialization(case))


@pytest.mark.parametrize("case", CASES)
def test_run(case):
    sb, db, signed, dst_signed, sel = case
    _, args = specialization(case)
    n, d = args["S"], args["D"]
    st, dt = getattr(torch, str(args["ST"])), getattr(torch, str(args["DT"]))
    lo, hi = torch.iinfo(dt).min, torch.iinfo(dt).max
    values = [torch.iinfo(st).min, torch.iinfo(st).max, -129, -128, -1, 0, 1, 126, 127, 128, 255, 256, 0x12345678]
    if db < sb:
        values += [lo - 1, lo, hi, hi + 1]
    raw = [values[i % len(values)] % (1 << sb) for i in range(n)]
    x = torch.tensor(raw, dtype=getattr(torch, f"uint{sb}")).view(st)
    # signed=True interprets the high input bit as a sign, even on uint32.
    widened = [v - (1 << sb) if signed and v >= 1 << (sb - 1) else v for v in raw]
    out = torch.empty((2, d), dtype=dt, device="npu")
    lanes = torch.arange(n)
    for mask in (lanes >= 0, lanes % 3 == 1, lanes < 0):
        convert[(1, )](x.npu(), mask.to(torch.int16 if sb == 16 else torch.int32).npu(), out, **args)
        expected = [[0] * d, [0] * d]
        for i, value in enumerate(widened):
            j = i * (d // n) + sel
            wrapped = (value - lo) % (1 << db) + lo
            if db == 64:
                expected[0][j] = wrapped
            elif mask[i]:
                expected[0][j] = min(hi, max(lo, value))
            if mask[i]:
                expected[1][j] = wrapped
        assert out.cpu().tolist() == expected
