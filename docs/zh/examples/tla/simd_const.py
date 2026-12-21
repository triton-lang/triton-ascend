import triton.language as tl
import triton.language.extra.tla as tla


@tla.jit
def simd_const_example(out):
    # out 指向 128 个 float16 元素。
    buf = tla.alloc((128, ), tl.float16, space="ub")
    with tla.scope.simd():
        # vci 默认从 base 递增，reverse=True 将整段序列翻转。
        descending = tla.simd.vci(0.5, dtype=tl.float16, reverse=True)
        zero = tla.simd.vdup(0.0, tl.float16)
        # 前 32 个元素为 127.5 到 96.5，后 96 个元素为零。
        prefix = tla.simd.pset(16, "VL32")
        selected = tla.simd.vsel(prefix, descending, zero)
        tla.simd.vsts(buf[0], selected, dist="NORM_B16")
    tla.store_ub_to_gm(buf, tla.view(out, (128, )))
