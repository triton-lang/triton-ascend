# Cube 计算与核间同步

以下布局与搬运约束适用于 Ascend 950（RegBase）。

(tla-cube-matrix-multiply)=

## `tla.cube.mmad`

签名：`tla.cube.mmad(a, b, acc, transpose_a=False, transpose_b=False, clear_accum=False, *, real_m=None, real_k=None, real_n=None)`

在 Cube 执行域计算矩阵乘加，原地更新 `acc`，返回 `None`。转置后，`a` 和 `b` 的逻辑形状分别为 `(M, K)` 和 `(K, N)`。物理 NZ 形状 `(d0, d1, d2, d3)` 对应逻辑形状 `(d1 * d2, d0 * d3)`。

编译表示：`hivm.hir.mmadL1`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `a` | 第一个操作数 | tla.buffer | 地址空间：L1<br />数据类型：已确认 float16 / bfloat16 / float32 / int8 的常规签名，详见其他约束 | a/b 元素类型相同，转置后的 K 相等。浮点输入累加到 float32，常规 int8 输入累加到 int32。 采用逻辑 2D 或物理 4D NZ。 | 必填 |
| `b` | 第二个操作数 | tla.buffer | 地址空间：L1<br />数据类型：已确认 float16 / bfloat16 / float32 / int8 的常规签名，详见其他约束 | a/b 元素类型相同，转置后的 K 相等。浮点输入累加到 float32，常规 int8 输入累加到 int32。 采用逻辑 2D 或物理 4D NZ。 | 必填 |
| `acc` | 累加器 | tla.buffer | 地址空间：L0C<br />数据类型：<br />B8：不支持<br />B16：不支持<br />B32：int32 / float32<br />B64：不支持 | 逻辑形状须等于 (real_m, real_n)。`clear_accum=False` 时读取已有累加值。 | 必填 |
| `transpose_a` | 是否在乘法的逻辑索引中转置 A | 编译期 bool | False / True | 转置后须满足逻辑形状。 | False |
| `transpose_b` | 是否在乘法的逻辑索引中转置 B | 编译期 bool | False / True | 转置后须满足逻辑形状。 | False |
| `clear_accum` | 是否从零开始计算 | 编译期 bool | False / True | 为 True 时从零开始，False 累加到已有值。 | False |
| `real_m` | 实际计算的 M 维长度 | 编译期 int 或 None | None 或 16 的正整数倍，不超过对应 tile 维度 | None 使用全长。 | None |
| `real_k` | 实际使用的 K 维长度 | 编译期 int 或 None | None 或 16 的正整数倍，不超过对应 tile 维度 | None 使用全长。 | None |
| `real_n` | 实际计算的 N 维长度 | 编译期 int 或 None | None 或 16 的正整数倍，不超过对应 tile 维度 | None 使用全长。 | None |

### `tla.cube.mmad` 调用示例

左、右矩阵块位于 L1，例如使用 float16 输入和 float32 L0C 累加器。

```python
@tla.jit
def matmul_kernel(left_l1, right_l1, accumulator_l0c):
    with tla.scope.cube():
        tla.cube.mmad(left_l1, right_l1, accumulator_l0c, clear_accum=True)
```

## tla.copy_l0c_to_ub

签名：`tla.copy_l0c_to_ub(src, dst, params=None)`

在 Cube 执行域通过 Fixpipe 将 L0C 累加结果写入指定 AIV 子块的 UB。配置可选择数据重排、类型转换及激活。调用返回 `None`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 累加结果 | tla.buffer | L0C；float32 | 四维分块，已初始化；NZ2NZ 时必须连续：以 B=16 为累加块宽，stride=(shape[1]*B*B,B*B,B,1)，不允许额外块间距。 | 必填 |
| `dst` | 目的 | tla.buffer | UB；float32 / float16 / bfloat16 | 仅直接分配或连续、零偏移的 reshape；不支持 subview、动态偏移或额外行间距；满足对齐也不放宽此限制。 | 必填 |
| `params` | 搬运配置 | tla.FixpipeL0C2UBParams / None | 下列配置字段 | None 使用下列字段的默认值。 | None |
| `params.dma_mode` | 目的布局 | tla.FixpipeDMAMode | NZ2ND：输出行顺序矩阵；NZ2DN：输出转置矩阵；NZ2NZ：保持分块存储 | 须与 dst 匹配；NZ2NZ 要求目的行块跨度 M_dst*C_dst≤65535 个元素，默认块宽 C_dst=16 时 M_dst≤4080。 | NZ2NZ |
| `params.pre_quant` | 类型转换 | tla.FixpipePreQuantMode | NO_QUANT：不转换；F322F16：float32 转 float16；F322BF16：float32 转 bfloat16 | 源为 float32；目的类型与转换模式对应，组合限制见下表。 | NO_QUANT |
| `params.pre_relu` | 激活 | tla.FixpipePreReluMode | NO_RELU：不激活；NORMAL_RELU：负值置零 | 与所选目的模式及类型转换的组合见下表。 | NO_RELU |
| `params.dual_dst_mode` | AIV 目的切分 | tla.FixpipeDualDstMode | NO_DUAL：完整写入单个 UB；ROW_SPLIT：两个 UB 各接收一半行；COLUMN_SPLIT：各接收一半列 | ROW_SPLIT 要求 M 可均分；COLUMN_SPLIT 要求 N 为 32 的倍数；与 dma_mode、sub_block_idx 的互斥见组合表。 | NO_DUAL |
| `params.sub_block_idx` | 单目标子块 | tla.FixpipeSubBlock / None | SUB_BLOCK_0：第一个 AIV 子块；SUB_BLOCK_1：第二个 AIV 子块；None：不单独选择 | 双目标必须显式设为 None，不能保留默认值。 | SUB_BLOCK_0 |

### `tla.copy_l0c_to_ub` 约束

- 长度：常规子集的 M、N 均为 16 的正整数倍且不超过 65520。

### 组合限制（Ascend950，常规浮点子集）

- 以下常规子集中，`pre_quant` 与目的元素类型必须一一对应：`NO_QUANT→FP32`、`F322F16→FP16`、`F322BF16→BF16`。以下组合均允许 `pre_relu=NO_RELU` 或 `NORMAL_RELU`。

| dma_mode | pre_quant | dual_dst_mode | sub_block_idx | 每个目的 UB 的形状 |
| --- | --- | --- | --- | --- |
| NZ2ND | NO_QUANT / F322F16 / F322BF16 | NO_DUAL | SUB_BLOCK_0 或 SUB_BLOCK_1 | 2D (M,N) |
| NZ2NZ | NO_QUANT / F322F16 / F322BF16 | NO_DUAL | SUB_BLOCK_0 或 SUB_BLOCK_1 | 与源相容的四维分块 |
| NZ2DN | NO_QUANT / F322F16 / F322BF16 | NO_DUAL | SUB_BLOCK_0 或 SUB_BLOCK_1 | 2D (N,M) |
| NZ2ND | NO_QUANT / F322F16 / F322BF16 | ROW_SPLIT | 必须显式 None | 2D (M/2,N) |
| NZ2ND | NO_QUANT / F322F16 / F322BF16 | COLUMN_SPLIT | 必须显式 None | 2D (M,N/2) |

- 容量：源、目的访问范围不得超出实际分配及各自可用容量。

- AIC 完成写入后必须建立跨核依赖，再由对应 AIV 子块读取。单目标仅由指定子块消费；双目标分别消费对应行分块或列分块。

### `tla.copy_l0c_to_ub` 调用示例

例如在 Cube 域用行主序 FP32 UB `product_ub` 接收积矩阵。AIV 等待生产者标志后，只有子块 0 消费数据。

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

签名：`tla.sync.block_set_flag(mode, pipe, flagid)`

生产端在指定流水线上发送逻辑同步标志，或更新物理计数器。调用返回 `None`，应放在 SIMD 向量函数外。

编译表示：`hivm.hir.sync_block_set / hivm.hir.sync_intra_block_set`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `mode` | 选择操作模式 | 编译期 tla.sync.MODE | INTER / SUBBLOCK / BLOCK / INTRA | 前三项为逻辑域，INTRA 只操作单个物理计数器。 | 必填 |
| `pipe` | 同步关联的流水线 | 编译期 tla.sync.PIPE | S / V / M / MTE1 / MTE2 / MTE3 / F | Vector：S / V / MTE2 / MTE3。Cube：S / M / MTE1 / MTE2 / MTE3 / F。 | 必填 |
| `flagid` | 同步标志编号 | int / 标量整数 tl.tensor | 0 至 15。INTRA 在 Cube 上可到 31。 | 运行时整数转换为 int64，由调用者保证范围；bool 不合法。 | 必填 |

### `tla.sync.block_set_flag` 调用示例

Vector 写入 L1 后发出标志，Cube 等待同一个标志后读取。

```python
@tla.jit
def matmul_with_handoff_kernel(left_ub, left_l1, accumulator_l0c, right_l1):
    with tla.scope.vector():
        if tla.sub_block_id() == 0:
            tla.copy_ub_to_l1(left_ub, left_l1)
        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, 0)
    with tla.scope.cube():
        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, 0)
        tla.cube.mmad(left_l1, right_l1, accumulator_l0c, clear_accum=True)
```

## tla.sync.block_wait_flag

签名：`tla.sync.block_wait_flag(mode, pipe, flagid)`

消费端在指定流水线上等待匹配的标志或计数器，随后才能使用生产端的数据。`mode` 和 `flagid` 须与生产端匹配。调用返回 `None`，应放在 SIMD 向量函数外。

编译表示：`hivm.hir.sync_block_wait / hivm.hir.sync_intra_block_wait`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `mode` | 选择操作模式 | 编译期 tla.sync.MODE | INTER / SUBBLOCK / BLOCK / INTRA | 前三项为逻辑域，INTRA 只操作单个物理计数器。 | 必填 |
| `pipe` | 同步关联的流水线 | 编译期 tla.sync.PIPE | S / V / M / MTE1 / MTE2 / MTE3 / F | Vector：S / V / MTE2 / MTE3。Cube：S / M / MTE1 / MTE2 / MTE3 / F。 | 必填 |
| `flagid` | 同步标志编号 | int / 标量整数 tl.tensor | 0 至 15。INTRA 在 Cube 上可到 31。 | 运行时整数转换为 int64，由调用者保证范围；bool 不合法。 | 必填 |

### `tla.sync.block_wait_flag` 调用示例

使用 `block_set_flag` 小节中的同一个 Vector→Cube 交接示例。
