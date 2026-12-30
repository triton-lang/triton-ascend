# Cube compute and cross-core synchronization

The layout and transfer constraints below apply to Ascend 950 (RegBase).

(tla-cube-matrix-multiply)=

## `tla.cube.mmad`

`tla.cube.mmad(a, b, acc, transpose_a=False, transpose_b=False, clear_accum=False, *, real_m=None, real_k=None, real_n=None)`

Multiplies matrices in a Cube scope, updates `acc` in place, and returns `None`. A physical NZ shape `(d0, d1, d2, d3)` represents logical shape `(d1 * d2, d0 * d3)`. The logical K dimensions must match after transposition.

**IR**. `hivm.hir.mmadL1`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `a` | `tla.buffer` | L1. Logical 2-D or physical 4-D NZ. Same dtype as `b` (float16, bfloat16, float32, or int8), with logical shape `(M, K)` after transposition. | Required |
| `b` | `tla.buffer` | L1, in the same dtype range as `a`. Logical 2-D or physical 4-D NZ, with logical shape `(K, N)` after transposition. An L1 `tla.subview` of the B matrix is not supported as `b`. | Required |
| `acc` | `tla.buffer` | L0C. Shape `(real_m, real_n)`. Use float32 for floating-point inputs and int32 for int8 inputs. | Required |
| `transpose_a` | Compile-time bool | When true, transpose `a` in the logical matrix indices. | `False` |
| `transpose_b` | Compile-time bool | When true, transpose `b` in the logical matrix indices. | `False` |
| `clear_accum` | Compile-time bool | `True` starts from zero. `False` accumulates into an initialized `acc`. | `False` |
| `real_m` | Compile-time integer or `None` | Extent of M. A positive multiple of 16 within the corresponding tile extent. `None` uses the full extent. | `None` |
| `real_k` | Compile-time integer or `None` | Extent of K. A positive multiple of 16 within the corresponding tile extent. `None` uses the full extent. | `None` |
| `real_n` | Compile-time integer or `None` | Extent of N. A positive multiple of 16 within the corresponding tile extent. `None` uses the full extent. | `None` |

```python
with tla.scope.cube():
    tla.cube.mmad(left_l1, right_l1, accumulator_l0c, clear_accum=True)
```

## tla.copy_l0c_to_ub

`tla.copy_l0c_to_ub(src, dst, params=None)`

Transfers the L0C accumulator through Fixpipe to AIV UB in a Cube scope and returns `None`. For the ordinary floating-point subset, `src` is an initialized 4-D FP32 NZ buffer. `NZ2NZ` requires contiguous tiles with shape `(N//16, M//16, 16, 16)` and strides `(M//16*256, 256, 16, 1)`. `dst` is a direct UB allocation or a contiguous zero-offset reshape of it. This route excludes subviews, dynamic offsets, and extra row pitch.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.buffer` | Initialized 4-D FP32 L0C NZ accumulator. For `NZ2NZ`, the blocks must be contiguous. | Required |
| `dst` | `tla.buffer` | FP32, FP16, or BF16 UB. Use a direct allocation or contiguous zero-offset reshape. Subviews, dynamic offsets, and extra pitch fall outside this route. | Required |
| `params` | Compile-time `tla.FixpipeL0C2UBParams` or `None` | `None` uses the defaults below. | `None` |
| `params.dma_mode` | `tla.FixpipeDMAMode` | `NZ2ND` writes row-major, `NZ2DN` writes transposed, and `NZ2NZ` preserves tiling. Match the destination layout. | `NZ2NZ` |
| `params.pre_quant` | `tla.FixpipePreQuantMode` | `NO_QUANT` writes FP32, `F322F16` writes FP16, and `F322BF16` writes BF16. | `NO_QUANT` |
| `params.pre_relu` | `tla.FixpipePreReluMode` | `NO_RELU` preserves values. `NORMAL_RELU` clamps negative values to zero. | `NO_RELU` |
| `params.dual_dst_mode` | `tla.FixpipeDualDstMode` | `NO_DUAL` selects one UB. `ROW_SPLIT` and `COLUMN_SPLIT` each select two outputs and require `NZ2ND`. | `NO_DUAL` |
| `params.sub_block_idx` | `tla.FixpipeSubBlock` or `None` | `SUB_BLOCK_0` or `SUB_BLOCK_1` for one destination. Explicit `None` for a split. | `SUB_BLOCK_0` |

For the layouts and destination selections below, the spec allows all combinations of the three conversions and two activation modes in the table.

`params=None` uses the defaults above. `M` and `N` are positive multiples of 16 up to 65520. `NZ2NZ` also requires the destination row-block span `M_dst*C_dst <= 65535` elements. With `C_dst=16`, the largest `M_dst` is 4080. Keep the source and destination accesses within their allocations and available memory capacity.

| Transfer mode | Destination | Shape per UB |
| --- | --- | --- |
| `NZ2ND` | Single target | `(M, N)` |
| `NZ2DN` | Single target | `(N, M)` |
| `NZ2NZ` | Single target | Compatible 4-D tiled layout |
| `NZ2ND` | `ROW_SPLIT` | `(M//2, N)`, with `M` evenly divisible |
| `NZ2ND` | `COLUMN_SPLIT` | `(M, N//2)`, with `N` a multiple of 32 |

In the example below, `product_ub` is a row-major FP32 UB buffer for the product. After waiting on the producer flag, only AIV sub-block 0 consumes it. For a split, each AIV consumes its own rows or columns after synchronization.

```python
with tla.scope.cube():
    fixpipe_params: tla.constexpr = tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND)
    tla.copy_l0c_to_ub(accumulator_l0c, product_ub, fixpipe_params)
    tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, 0)
with tla.scope.vector():
    tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
    if tla.sub_block_id() == 0:
        tla.store_ub_to_gm(product_ub, tla.view(output_ptr, (ROWS, COLS)))
```

## tla.sync.block_set_flag

`tla.sync.block_set_flag(mode, pipe, flagid)`

Signals a logical flag or updates a physical counter and returns `None`. `pipe` selects the producer pipeline that completes the write. The Vector-to-Cube example below shows both ends of the handoff.

**IR**. `hivm.hir.sync_block_set`, `hivm.hir.sync_intra_block_set`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `mode` | Compile-time `tla.sync.MODE` | `INTER`, `SUBBLOCK`, and `BLOCK` address logical scopes. `INTRA` addresses one physical counter. | Required |
| `pipe` | Compile-time `tla.sync.PIPE` | Vector: `S`, `V`, `MTE2`, `MTE3`. Cube: `S`, `M`, `MTE1`, `MTE2`, `MTE3`, `F`. | Required |
| `flagid` | Integer or runtime integer scalar | `0..15`, or `0..31` for `INTRA` on Cube. Booleans are excluded. Runtime IDs are converted to int64 and must be in range. | Required |

## tla.sync.block_wait_flag

`tla.sync.block_wait_flag(mode, pipe, flagid)`

Waits for the matching flag or counter and returns `None`. `pipe` selects the consumer pipeline. Match the producer protocol for `mode` and `flagid`. Call both APIs outside the SIMD VF. `INTRA` on Cube addresses a single counter.

**IR**. `hivm.hir.sync_block_wait`, `hivm.hir.sync_intra_block_wait`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `mode` | Compile-time `tla.sync.MODE` | `INTER`, `SUBBLOCK`, and `BLOCK` address logical scopes. `INTRA` addresses one physical counter. | Required |
| `pipe` | Compile-time `tla.sync.PIPE` | Vector: `S`, `V`, `MTE2`, `MTE3`. Cube: `S`, `M`, `MTE1`, `MTE2`, `MTE3`, `F`. | Required |
| `flagid` | Integer or runtime integer scalar | `0..15`, or `0..31` for `INTRA` on Cube. Booleans are excluded. Runtime IDs are converted to int64 and must be in range. | Required |

For a Vector-to-Cube handoff, only AIV sub-block 0 copies the UB tile into shared L1. Participants signal or wait according to the block synchronization protocol.

```python
with tla.scope.vector():
    if tla.sub_block_id() == 0:
        tla.copy_ub_to_l1(left_ub, left_l1)
    tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, 0)
with tla.scope.cube():
    tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
    tla.cube.mmad(left_l1, right_l1, accumulator_l0c, clear_accum=True)
```
