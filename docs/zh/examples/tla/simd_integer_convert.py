import triton.language as tl
import triton.language.extra.tla as tla


@tla.jit
def simd_integer_convert(out):
    # out 指向 256 个 uint8 元素。
    buf = tla.alloc((256, ), tl.uint8, space="ub")
    with tla.scope.simd():
        lane = tla.simd.vci(-1)
        wide = tla.simd.vunpack(lane, tl.int64, signed=True)
        value = tla.simd.vcvt(wide, tl.int32, sat=False)
        # 每组四个字节的第二个位置保留低八位，首组为 [0, 255, 0, 0]。
        byte = tla.simd.vcvt(value, tl.uint8, sat=False, pp="pp1")
        tla.simd.vsts(buf[0], byte, dist="NORM_B8")
    tla.store_ub_to_gm(buf, tla.view(out, (256, )))
