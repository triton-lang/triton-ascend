import triton.language as tl
import triton.language.extra.tla as tla


@tla.jit
def indexed_scans(x, idx, sums, products):
    # x、sums、products 各有 8 个 float32 元素，idx 有 8 个 int32 元素。
    with tla.scope.vector():
        src = tla.alloc((8, ), tl.float32)
        indices = tla.alloc((8, ), tl.int32)
        values = tla.alloc((8, ), tl.float32)
        result = tla.alloc((8, ), tl.float32)
        tla.load_gm_to_ub(tla.view(x, (8, )), src)
        tla.load_gm_to_ub(tla.view(idx, (8, )), indices)
        tla.fill(values, 1.0)
        tla.vgather(src, indices, values)
        tla.vcumsum(values, result)
        tla.store_ub_to_gm(result, tla.view(sums, (8, )))
        tla.vcumprod(values, result, reverse=True)
        tla.store_ub_to_gm(result, tla.view(products, (8, )))
