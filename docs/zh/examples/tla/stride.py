import triton.language as tl
import triton.language.extra.tla as tla


@tla.jit
def stride_example(x, y, z, n: tl.int32):
    # x、z 各有 16 个 float32 元素，y 有 8 个。n 为非负有效元素数。
    with tla.scope.vector():
        tile = tla.alloc((8, ), tl.float32)
        # n = 3 时，y 得到 [x[1], x[3], x[5], -7, -7, -7, -7, -7]。
        tla.stride_load(tla.view(x, (16, )), tile, 1, -7, (2, ), (n, ))
        tla.store_ub_to_gm(tile, tla.view(y, (8, )))
        # n = 3 时，只更新 z[0]、z[2]、z[4]。
        tla.stride_store(tile, tla.view(z, (16, )), 0, (2, ), (n, ))
