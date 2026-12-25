"""Ascend 950 TLA 的一维 UB 非对齐连续读与前缀写示例。

X 和 Y 为相同类型的独立 160 元素缓冲区，支持 FP16、BF16 或 FP32。
例如 move_prefix[(1,)](x, y, tl.bfloat16, 37, 1, 3)。
要求 1 <= COUNT <= VL，SRC + VL <= 160，DST + COUNT <= 160，起点非负。
VL 在 FP32 下为 64，在 FP16 和 BF16 下为 128。位置均按元素计。
"""
import triton.language as tl
from triton.language.extra import tla


@tla.jit
def move_prefix(X, Y, DTYPE: tl.constexpr, COUNT: tl.constexpr, SRC: tl.constexpr, DST: tl.constexpr):
    with tla.scope.vector():
        src = tla.alloc((160, ), DTYPE)
        dst = tla.alloc((160, ), DTYPE)
        tla.load_gm_to_ub(tla.view(X, (160, )), src)
        # 先读回 Y，使写入范围以外的元素保留原值。
        tla.load_gm_to_ub(tla.view(Y, (160, )), dst)
        with tla.scope.simd():
            values = tla.simd.vlds(src[SRC], unaligned=True)
            dist: tl.constexpr = "NORM_B32" if DTYPE == tl.float32 else "NORM_B16"
            tla.simd.vsts(dst[DST], values, dist=dist, unaligned_count=COUNT)
            # 若在本 VF 内继续读 dst，先执行 tla.simd.membar("VST_VLD")。
        tla.store_ub_to_gm(dst, tla.view(Y, (160, )))
