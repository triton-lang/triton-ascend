# Cube compute and cross-core synchronization

The layout and transfer constraints below apply to Ascend 950 (RegBase).

## tla.cube.mmad

`tla.cube.mmad(a, b, acc, transpose_a=False, transpose_b=False, clear_accum=False, unit_flag_ctrl=None, *, unit_flag_group_id=None, real_m=None, real_k=None, real_n=None)`

Multiplies matrices in a Cube scope, updates `acc` in place, and returns `None`.

| Argument | Type and constraints |
| --- | --- |
| `a`, `b` | Same-dtype L1 buffers with logical shapes `(M, K)` and `(K, N)` after transposition. Each can use a logical 2-D or physical 4-D NZ shape. A shape `(d0, d1, d2, d3)` represents `(d1*d2, d0*d3)`. Ordinary inputs include float16, bfloat16, float32, and int8. |
| `acc` | L0C accumulator with the exact logical output shape `(real_m, real_n)`. Ordinary floating-point inputs accumulate to float32 and int8 inputs to int32. |
| `transpose_a`, `transpose_b` | Compile-time booleans, both defaulting to `False`. Transposition exchanges the corresponding logical axes for the multiplication. |
| `clear_accum` | Compile-time boolean. `True` writes the product. `False` (default) adds it to an initialized accumulator. |
| `real_m`, `real_k`, `real_n` | Explicit values must be positive multiples of 16 within the corresponding tile dimension. The default `None` uses the full extent. |
| `unit_flag_ctrl`, `unit_flag_group_id` | Compile-time UnitFlag settings. `None` omits the attribute. Values 0, 2, and 3 of `tla.UnitFlagMode` disable flags, enable without update, and enable with update, respectively. The signed 64-bit group ID must match the Fixpipe protocol. Launch with `unit_flag=False` to disable automatic inference when configuring the protocol manually. |

```python
with tla.scope.cube():
    tla.cube.mmad(a_l1, b_l1, acc_l0c, clear_accum=True)
```

## tla.copy_l0c_to_ub

`tla.copy_l0c_to_ub(src, dst, params=None)`

Transfers the L0C accumulator through Fixpipe to AIV UB in a Cube scope and returns `None`. For the ordinary floating-point subset, `src` is an initialized 4-D FP32 NZ buffer. `NZ2NZ` requires contiguous tiles with shape `(N//16, M//16, 16, 16)` and strides `(M//16*256, 256, 16, 1)`. `dst` is a direct UB allocation or a contiguous zero-offset reshape of it. This route excludes subviews, dynamic offsets, and extra row pitch.

| `tla.FixpipeL0C2UBParams` field | Default | Ordinary floating-point subset |
| --- | --- | --- |
| `dma_mode` | `FixpipeDMAMode.NZ2NZ` | `NZ2ND` writes a row-major matrix, `NZ2DN` writes a transposed matrix, and `NZ2NZ` preserves tiling. |
| `pre_quant` | `FixpipePreQuantMode.NO_QUANT` | `NO_QUANT` outputs float32, `F322F16` outputs float16, and `F322BF16` outputs bfloat16. |
| `pre_relu` | `FixpipePreReluMode.NO_RELU` | `NO_RELU` preserves values and `NORMAL_RELU` sets negative values to zero. |
| `dual_dst_mode` | `FixpipeDualDstMode.NO_DUAL` | `ROW_SPLIT` and `COLUMN_SPLIT` split the rows or columns across two AIVs. Both require `NZ2ND`. |
| `sub_block_idx` | `FixpipeSubBlock.SUB_BLOCK_0` | Select `SUB_BLOCK_0` or `SUB_BLOCK_1` for a single target. Pass `None` explicitly for a split. |
| `quant_scale` | `None` | Keep the default for the ordinary floating-point subset. |
| `unit_flag_ctrl`, `unit_flag_group_id` | `None` | See `tla.cube.mmad` for manual UnitFlag configuration. The backend determines hardware limits. |

`params=None` uses the defaults above. `M` and `N` are positive multiples of 16 up to 65520. `NZ2NZ` also requires the destination row-block span `M_dst*C_dst <= 65535` elements. With `C_dst=16`, the largest `M_dst` is 4080. Keep the source and destination accesses within their allocations and available memory capacity.

| Transfer mode | Destination | Shape per UB |
| --- | --- | --- |
| `NZ2ND` | Single target | `(M, N)` |
| `NZ2DN` | Single target | `(N, M)` |
| `NZ2NZ` | Single target | Compatible 4-D tiled layout |
| `NZ2ND` | `ROW_SPLIT` | `(M//2, N)`, with `M` evenly divisible |
| `NZ2ND` | `COLUMN_SPLIT` | `(M, N//2)`, with `N` a multiple of 32 |

In the example below, `out_ub` is a row-major FP32 UB buffer for the product. After waiting on the producer flag, only AIV sub-block 0 consumes it.

```python
with tla.scope.cube():
    config: tla.constexpr = tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND)
    tla.copy_l0c_to_ub(acc_l0c, out_ub, config)
    tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, 0)
with tla.scope.vector():
    tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
    if tla.sub_block_id() == 0:
        tla.store_ub_to_gm(out_ub, tla.view(Y, (M, N)))
```

## tla.sync.block_set_flag

`tla.sync.block_set_flag(mode, pipe, flagid)`

Signals a logical flag or updates a physical counter and returns `None`. `pipe` selects the producer pipeline that completes the write. See the common argument table and the Vector-to-Cube example below.

## tla.sync.block_wait_flag

`tla.sync.block_wait_flag(mode, pipe, flagid)`

Waits for the matching flag or counter and returns `None`. `pipe` selects the consumer pipeline. Match the producer protocol for `mode` and `flagid`. Call both APIs outside the SIMD VF.

| Argument | Type and constraints |
| --- | --- |
| `mode` | Compile-time `tla.sync.MODE`. `INTER` synchronizes between blocks, `SUBBLOCK` between sub-blocks, and `BLOCK` within a logical block. `INTRA` addresses one physical counter. Cube `INTRA` does not automatically access `flagid + 16`. |
| `pipe` | Compile-time `tla.sync.PIPE`. Vector accepts `S`, `V`, `MTE2`, and `MTE3`. Cube accepts `S`, `M`, `MTE1`, `MTE2`, `MTE3`, and `F`. |
| `flagid` | Compile-time integer or runtime integer scalar, excluding booleans. The range is `0..15`, or `0..31` for Cube `INTRA`. Runtime values are converted to int64 and the caller must keep them in range. |

For a Vector-to-Cube handoff, only AIV sub-block 0 copies the UB tile into shared L1. Participants signal or wait according to the block synchronization protocol.

```python
with tla.scope.vector():
    if tla.sub_block_id() == 0:
        tla.copy_ub_to_l1(src_ub, a_l1)
    tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, 0)
with tla.scope.cube():
    tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
    tla.cube.mmad(a_l1, b_l1, acc_l0c, clear_accum=True)
```
