import triton.language as tl
import triton.language.extra.tla as tla


@tla.jit
def simd_vmod(x, y, out):
    a = tla.alloc((64, ), tl.int64, space="ub")
    b = tla.alloc((64, ), tl.int64, space="ub")
    result = tla.alloc((64, ), tl.int64, space="ub")
    tla.load_gm_to_ub(tla.view(x, (64, )), a)
    tla.load_gm_to_ub(tla.view(y, (64, )), b)
    with tla.scope.simd():
        # 64 个 int64 元素使用两个寄存器，VL8 只计算前 8 个余数。
        mask = tla.simd.pset(32, "VL8")
        r = tla.simd.vmod(tla.simd.vlds(a[0]), tla.simd.vlds(b[0]), mask=mask)
        tla.simd.vsts(result[0], r, dist="NORM_B64")
    tla.store_ub_to_gm(result, tla.view(out, (64, )))
