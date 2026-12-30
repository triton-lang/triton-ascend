import triton
import triton.language as tl


# python -m triton.tools.compile vector_add.py -n vector_add \
#     --target=npu:Ascend950PR_9579:0 -s 'u64,u64,u64,i32,i32,256' \
#     --emit obj -o vector_add.o
@triton.jit
def vector_add(X, Y, Z, N, tile_id, BLOCK: tl.constexpr):
    offsets = tile_id * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X.to(tl.pointer_type(tl.float32)) + offsets, offsets < N, 0)
    y = tl.load(Y.to(tl.pointer_type(tl.float32)) + offsets, offsets < N, 0)
    tl.store(Z.to(tl.pointer_type(tl.float32)) + offsets, x + y, offsets < N)
