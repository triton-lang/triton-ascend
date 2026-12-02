# Cube 计算与核间同步

以下布局与搬运约束面向 Ascend 950（RegBase）。

## tla.cube.mmad

`tla.cube.mmad(a, b, acc, transpose_a=False, transpose_b=False, clear_accum=False, unit_flag_ctrl=None, *, unit_flag_group_id=None, real_m=None, real_k=None, real_n=None)`

在 Cube 域计算矩阵乘加，就地更新 `acc` 并返回 `None`。

| 参数 | 类型和限制 |
| --- | --- |
| `a`、`b` | 同 dtype 的 L1 缓冲区，转置后逻辑形状为 `(M, K)`、`(K, N)`。操作数可分别使用逻辑二维或物理四维 NZ 形状，四维形状 `(d0, d1, d2, d3)` 对应逻辑 `(d1*d2, d0*d3)`。常规支持 float16、bfloat16、float32 和 int8。 |
| `acc` | L0C 累加器，逻辑形状与实际输出 `(real_m, real_n)` 严格一致。常规浮点输入累加到 float32，int8 累加到 int32。 |
| `transpose_a`、`transpose_b` | 编译期布尔值，默认 `False`。在乘法中交换对应操作数的逻辑轴。 |
| `clear_accum` | 编译期布尔值。`True` 写入矩阵积，`False`（默认）累加到已有结果，要求累加器已初始化。 |
| `real_m`、`real_k`、`real_n` | 显式传入时须为 16 的正整数倍且不超过对应 tile 维度。默认 `None`，使用对应全长。 |
| `unit_flag_ctrl`、`unit_flag_group_id` | 编译期 UnitFlag 设置。`None` 省略对应属性。`tla.UnitFlagMode` 的值 0、2、3 分别表示禁用、启用但不更新、启用并更新。组 ID 为有符号 64 位整数，须与对应 Fixpipe 协议匹配。手动配置时以 `unit_flag=False` 启动以关闭自动推断。 |

```python
with tla.scope.cube():
    tla.cube.mmad(a_l1, b_l1, acc_l0c, clear_accum=True)
```

## tla.copy_l0c_to_ub

`tla.copy_l0c_to_ub(src, dst, params=None)`

在 Cube 域通过 Fixpipe 将 L0C 累加结果写入 AIV 的 UB，返回 `None`。常规浮点子集要求 `src` 为已初始化的四维 FP32 NZ 缓冲区。`NZ2NZ` 时源须为连续分块，形状 `(N//16, M//16, 16, 16)` 的步长为 `(M//16*256, 256, 16, 1)`。`dst` 为直接分配的 UB 缓冲区或其连续、零偏移的 reshape。带额外行间距或动态偏移的视图及 subview 不在此路径支持范围。

| `tla.FixpipeL0C2UBParams` 字段 | 默认值 | 常规浮点子集 |
| --- | --- | --- |
| `dma_mode` | `FixpipeDMAMode.NZ2NZ` | `NZ2ND` 写出行主序矩阵，`NZ2DN` 写出转置矩阵，`NZ2NZ` 保持分块。 |
| `pre_quant` | `FixpipePreQuantMode.NO_QUANT` | `NO_QUANT` 输出 float32，`F322F16` 输出 float16，`F322BF16` 输出 bfloat16。 |
| `pre_relu` | `FixpipePreReluMode.NO_RELU` | `NO_RELU` 保持数值，`NORMAL_RELU` 将负值置零。 |
| `dual_dst_mode` | `FixpipeDualDstMode.NO_DUAL` | `ROW_SPLIT` 和 `COLUMN_SPLIT` 分别按行、列在两个 AIV 间切分，仅适用于 `NZ2ND`。 |
| `sub_block_idx` | `FixpipeSubBlock.SUB_BLOCK_0` | 单目标可以选 `SUB_BLOCK_0` 或 `SUB_BLOCK_1`，双目标须显式传 `None`。 |
| `quant_scale` | `None` | 常规浮点子集保持默认值。 |
| `unit_flag_ctrl`、`unit_flag_group_id` | `None` | 手动 UnitFlag 场景参照 `tla.cube.mmad`，设备范围由后端决定。 |

`params=None` 使用上述默认配置。`M` 和 `N` 为不超过 65520 的 16 的正整数倍。`NZ2NZ` 还要求目标行块跨度 `M_dst*C_dst <= 65535` 个元素，`C_dst=16` 时 `M_dst` 最大为 4080。源、目的访问范围须符合实际分配和可用容量。

| 搬运模式 | 目的选择 | 每个 UB 的形状 |
| --- | --- | --- |
| `NZ2ND` | 单目标 | `(M, N)` |
| `NZ2DN` | 单目标 | `(N, M)` |
| `NZ2NZ` | 单目标 | 与源相容的四维分块 |
| `NZ2ND` | `ROW_SPLIT` | `(M//2, N)`，`M` 须能均分 |
| `NZ2ND` | `COLUMN_SPLIT` | `(M, N//2)`，`N` 须为 32 的倍数 |

例如在 Cube 域用行主序 FP32 UB `out_ub` 接收积矩阵。AIV 等待生产者标志后，只有子块 0 消费数据。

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

由生产者发出逻辑同步标志或更新物理计数器，返回 `None`。`pipe` 选择完成生产操作的流水线。参数取值见下表，调用方式见 Vector→Cube 示例。

## tla.sync.block_wait_flag

`tla.sync.block_wait_flag(mode, pipe, flagid)`

等待匹配标志或计数器，返回 `None`。`pipe` 选择消费端流水线，`mode` 和 `flagid` 须与生产端协议一致。两者均在 SIMD VF 外调用。

| 参数 | 类型和限制 |
| --- | --- |
| `mode` | 编译期 `tla.sync.MODE`。`INTER` 表示块间同步，`SUBBLOCK` 表示子块间同步，`BLOCK` 表示块内逻辑同步，`INTRA` 仅访问一个物理计数器。Cube 的 `INTRA` 不会自动访问 `flagid + 16`。 |
| `pipe` | 编译期 `tla.sync.PIPE`。Vector 可选 `S`、`V`、`MTE2`、`MTE3`。Cube 可选 `S`、`M`、`MTE1`、`MTE2`、`MTE3`、`F`。 |
| `flagid` | 编译期整数或运行期整数标量，拒绝布尔值。通常为 `0..15`，Cube 的 `INTRA` 可用 `0..31`。运行期值转换为 int64，其范围由调用者保证。 |

Vector→Cube 示例。只有 AIV 子块 0 将布局相容的 UB tile 写入共享 L1，各参与者按块同步协议发送或等待标志。

```python
with tla.scope.vector():
    if tla.sub_block_id() == 0:
        tla.copy_ub_to_l1(src_ub, a_l1)
    tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, 0)
with tla.scope.cube():
    tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
    tla.cube.mmad(a_l1, b_l1, acc_l0c, clear_accum=True)
```
