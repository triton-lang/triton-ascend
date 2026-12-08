# SIMD 计算与类型转换

在 `tla.scope.simd()` 内调用这些接口。类型、lane 数和谓词行为以各接口的参数表为准。

## `tla.simd.vadd`

签名：`tla.simd.vadd(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的 `tla.vector`。两输入逐 lane 相加。

编译表示：`ave.hir.vadd`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src0` 相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vadd` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vadd_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        sum_values = tla.simd.vadd(left_values, right_values)
```

### `tla.simd.vadd` 当前实现

本版本的 `MERGING` 使用零值合并，非活跃 lane 不保留旧目标值。

表内的 64 位类型是规格范围，具体 dtype 与掩码、模式的组合仍需在目标设备验证。

## `tla.simd.vsub`

签名：`tla.simd.vsub(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的 `tla.vector`。逐 lane 计算 `lhs - rhs`。

编译表示：`ave.hir.vsub`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `lhs` | 左操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 B64 仅支持 int64。 | 必填 |
| `rhs` | 右操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 B64 仅支持 int64。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `lhs` 相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vsub` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vsub_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        differences = tla.simd.vsub(left_values, right_values)
```

### `tla.simd.vsub` 当前实现

本版本的 `MERGING` 使用零值合并，非活跃 lane 不保留旧目标值。

表内的 64 位类型是规格范围，具体 dtype 与掩码、模式的组合仍需在目标设备验证。

## `tla.simd.vmul`

签名：`tla.simd.vmul(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的 `tla.vector`。两输入逐 lane 相乘。

编译表示：`ave.hir.vmul`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `lhs` | 左操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 B64 仅支持 int64。 | 必填 |
| `rhs` | 右操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 B64 仅支持 int64。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `lhs` 相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vmul` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vmul_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        products = tla.simd.vmul(left_values, right_values)
```

### `tla.simd.vmul` 当前实现

本版本的 `MERGING` 使用零值合并，非活跃 lane 不保留旧目标值。

表内的 64 位类型是规格范围，具体 dtype 与掩码、模式的组合仍需在目标设备验证。

## `tla.simd.vmula`

签名：`tla.simd.vmula(acc, src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的 `tla.vector`。逐 lane 计算 `acc + src0 * src1`。

编译表示：`ave.hir.vmula / ave.hir.vsel`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `acc` | 累加器 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 参与计算的向量需同 dtype（含符号性）、同 lane 数；不一致抛 ValueError，不隐式转换或广播。 | 必填 |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 参与计算的向量需同 dtype（含符号性）、同 lane 数；不一致抛 ValueError，不隐式转换或广播。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 参与计算的向量需同 dtype（含符号性）、同 lane 数；不一致抛 ValueError，不隐式转换或广播。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `acc` 相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，由 `acc` 提供。 | MODE.ZEROING |

### `tla.simd.vmula` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vmula_kernel(accumulator_ub, left_ub, right_ub):
    with tla.scope.simd():
        accumulator = tla.simd.vlds(accumulator_ub[0])
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        accumulated_values = tla.simd.vmula(accumulator, left_values, right_values)
```

本版本由 `acc` 提供非活跃位置的旧值。

## `tla.simd.vdiv`

签名：`tla.simd.vdiv(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

返回：与输入同型的 `tla.vector`。逐 lane 计算 `src0 / src1`。

编译表示：`ave.hir.vdiv / ave.hir.vdivfhp / ave.hir.vsel`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src0` 相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |
| `precision` | 精度和 FTZ 方式 | 编译期 tla.simd.PRECISION 枚举或 None | None / PRECISION.FTZ_TRUE / PRECISION.EXACT / `PRECISION.VDIV_0ULP_FTZ_TRUE` | 仅接受上述枚举成员或 None。None 与 FTZ_TRUE 使用默认路径；EXACT / `VDIV_0ULP_FTZ_TRUE` 仅支持 float32。 | None |

### `tla.simd.vdiv` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。 示例使用非零的除数。

```python
@tla.jit
def vdiv_kernel(numerator_ub, denominator_ub):
    with tla.scope.simd():
        numerators = tla.simd.vlds(numerator_ub[0])
        denominators = tla.simd.vlds(denominator_ub[0])
        quotients = tla.simd.vdiv(numerators, denominators, precision=tla.simd.PRECISION.FTZ_TRUE)
```

### `tla.simd.vdiv` 当前实现

本版本的 `MERGING` 使用零值合并，非活跃 lane 不保留旧目标值。

## `tla.simd.vmax`

签名：`tla.simd.vmax(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的 `tla.vector`。逐 lane 取较大值。

编译表示：`ave.hir.vmax / ave.hir.vumax`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src0` 相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vmax` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vmax_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        max_values = tla.simd.vmax(left_values, right_values)
```

### `tla.simd.vmax` 当前实现

本版本的 `MERGING` 使用零值合并，非活跃 lane 不保留旧目标值。

## `tla.simd.vexp`

签名：`tla.simd.vexp(src, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

返回：与源同型的 `tla.vector`，活跃 lane 为自然指数 `exp(src)`。

编译表示：`ave.hir.vexp`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：不支持<br />B16：float16<br />B32：float32<br />B64：不支持 | 每个向量最多包含：B16 128 个元素、B32 64 个元素。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src` 相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |
| `precision` | 精度和 FTZ 方式 | 编译期 tla.simd.PRECISION 枚举或 None | None / PRECISION.FTZ_TRUE | 仅接受上述枚举成员或 None，均使用目标 SFU；不支持保留非规格化数的精度路径。 | None |

### `tla.simd.vexp` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vexp_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        exp_values = tla.simd.vexp(input_values, precision=tla.simd.PRECISION.FTZ_TRUE)
```

### `tla.simd.vexp` 当前实现

本版本的 `MERGING` 使用零值合并，非活跃 lane 不保留旧目标值。

## `tla.simd.vdup`

签名：`tla.simd.vdup(scalar, dtype, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：将 `scalar` 广播至满寄存器所得的 `tla.vector`。

规格中的 `vdups` 对应本次发布清单的 `vdup`。

编译表示：`ave.hir.broadcast`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `scalar` | 广播给各 lane 的标量操作数 | int / float / 标量 tl.tensor | 数据类型：<br />B8：float8e4nv（E4M3FN） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 标量常量按向量 dtype 构造，运行时标量需符合当前转换路径。必须为 Python 数值或 rank-0 tl.tensor；按 dtype 构造，整数必须落在该 dtype 的取值范围内，类型不可转换或超出范围直接报错。 | 必填 |
| `dtype` | 元素类型 | 编译期 tl.dtype | 数据类型：<br />B8：float8e4nv（E4M3FN） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 用对应元素类型将标量扩成满寄存器。其它 dtype 直接报错。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与返回向量相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vdup` 调用示例

```python
@tla.jit
def vdup_kernel():
    with tla.scope.simd():
        ones = tla.simd.vdup(1.0, tl.float32)
```

### `tla.simd.vdup` 当前实现

本版本的 `MERGING` 使用零值合并，非活跃 lane 不保留旧目标值。

## `tla.simd.vdupv`

签名：`tla.simd.vdupv(src, mask=None, pos=tla.simd.POS.LOWEST, mode=tla.simd.MODE.ZEROING)`

返回：将 `src` 的首个或末个 lane 广播到整个寄存器所得的同型 `tla.vector`。

编译表示：`ave.hir.vector_broadcast`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：float8e4nv（E4M3FN） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src` 相同 | None 生成全真 mask。 | None |
| `pos` | 选择广播的源 lane | 编译期 tla.simd.POS 枚举 | POS.LOWEST / POS.HIGHEST | 仅接受 POS 枚举成员。选择原向量的第一个或最后一个 lane。 | POS.LOWEST |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vdupv` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vdupv_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        broadcast_values = tla.simd.vdupv(input_values, pos=tla.simd.POS.LOWEST)
```

### `tla.simd.vdupv` 当前实现

本版本的 `MERGING` 使用零值合并，非活跃 lane 不保留旧目标值。

## `tla.simd.vcadd`

签名：`tla.simd.vcadd(src, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与 src 同 dtype、同 lane 数的向量；第 0 个元素为求和结果，其余位置填 0。

编译表示：`ave.hir.reduction`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待求和的数据 | tla.vector | 数据类型：<br />B32：int32 / float32<br />lane 数：64 | 本节仅确认 int32 / float32；其他类型的支持范围待确认。 | 必填 |
| `mask` | 选择参与计算的元素 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：64 | None 表示全部启用。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING | 仅支持 ZEROING：未写入位置填 0。MERGING 传入会报错。 | MODE.ZEROING |

对 mask 为真的所有源元素求和，结果放在第 0 个 lane，其余位置填 0。返回类型不扩宽；浮点结果遵循目标归约顺序，不保证与逐元素顺序累加逐位一致。

Ascend960 / A6 的设备支持范围待确认。

### `tla.simd.vcadd` 调用示例

x_ub 为连续 64 个 float32 元素；只使用 result 的第 0 个 lane。

```python
@tla.jit
def vcadd_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        lane_sum = tla.simd.vcadd(input_values)
```

## `tla.simd.vcmax`

签名：`tla.simd.vcmax(src, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与源同型的 `tla.vector`，最大值放在 lane 0。

编译表示：`ave.hir.reduction`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 规约结果放在 lane 0，其余 lane 不应当作规约结果使用。每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src` 相同 | None 生成全真 mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。第 0 个元素始终写入归约结果。 | MODE.ZEROING |

### `tla.simd.vcmax` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vcmax_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        lane_max = tla.simd.vcmax(input_values)
```

### `tla.simd.vcmax` 当前实现

本版本的 `mode` 只接受 `MODE.ZEROING`。

## `tla.simd.vcmp`

签名：`tla.simd.vcmp(src0, src1, mask=None, op=tla.simd.CMP.EQ)`

返回：谓词向量。

编译表示：`ave.hir.vcmp`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同 dtype、同 lane 数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256 个元素、B16 128 个元素、B32 64 个元素、B64 64 个元素。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src0` 相同 | None 表示全部参与；mask 为 false 的位置返回 false。 | None |
| `op` | 比较关系 | 编译期 tla.simd.CMP 枚举 | CMP.EQ / CMP.NE / CMP.GT / CMP.GE / CMP.LT / CMP.LE / CMP.UGT / CMP.UGE / CMP.ULT / CMP.ULE | 仅接受 CMP 枚举成员。GT / GE / LT / LE 按输入 dtype 比较；UGT / UGE / ULT / ULE 按无符号位模式比较，只接受整数。 | CMP.EQ |

例如当 `op=CMP.GT` 时，输入 `[4, 1, 4, 1]` 和 `[2, 2, 2, 2]`，掩码为 `[true, true, false, false]`，比较结果为 `[true, false, false, false]`。此处只示意前 4 个 lane。

### `tla.simd.vcmp` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vcmp_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        equal_mask = tla.simd.vcmp(left_values, right_values)
```

## `tla.simd.vsel`

签名：`tla.simd.vsel(mask, true_val, false_val)`

返回：与两个值向量同型的 `tla.vector`。`mask` 为 true 的 lane 取 `true_val`，其余 lane 取 `false_val`。

编译表示：`ave.hir.vsel`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector | 数据类型：<br />B1：int1<br />元素个数：与 `true_val` 相同 | — | 必填 |
| `true_val` | mask 为 true 时选取的向量 | tla.vector | 数据类型：<br />B1：int1<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 参与计算的向量需同 dtype（含符号性）、同 lane 数；不一致抛 ValueError，不隐式转换或广播。 B64 向量最多包含 64 个元素。 | 必填 |
| `false_val` | mask 为 false 时选取的向量 | tla.vector | 数据类型：<br />B1：int1<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 参与计算的向量需同 dtype（含符号性）、同 lane 数；不一致抛 ValueError，不隐式转换或广播。 B64 向量最多包含 64 个元素。 | 必填 |

### `tla.simd.vsel` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vsel_kernel(true_ub, false_ub):
    with tla.scope.simd():
        true_values = tla.simd.vlds(true_ub[0])
        false_values = tla.simd.vlds(false_ub[0])
        selected_values = tla.simd.vsel(tla.simd.pset(32, dist=tla.simd.PAT.VL32), true_values, false_values)
```

## `tla.simd.vdintlv`

签名：`tla.simd.vdintlv(src1, src2)`

返回：两个解交错后的向量。

编译表示：`ave.hir.vdintlv`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src1` | 第一个输入向量 | tla.vector | 数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 两个输入同 dtype（含符号性）、同 lane 数；不一致抛 ValueError，不隐式转换。两个结果均与输入同型。 | 必填 |
| `src2` | 第二个输入向量 | tla.vector | 数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 两个输入同 dtype（含符号性）、同 lane 数；不一致抛 ValueError，不隐式转换。两个结果均与输入同型。 | 必填 |

先拼接两个输入，再分别取偶数和奇数位置。

例如拼接 `[a0, a1, a2, a3]` 和 `[b0, b1, b2, b3]` 后，偶数结果为 `[a0, a2, b0, b2]`，奇数结果为 `[a1, a3, b1, b3]`。此处只示意元素排列。

### `tla.simd.vdintlv` 调用示例

输入为各含 64 个 float32 元素的连续 UB 缓冲区。

```python
@tla.jit
def vdintlv_kernel(first_ub, second_ub):
    with tla.scope.simd():
        first_values = tla.simd.vlds(first_ub[0])
        second_values = tla.simd.vlds(second_ub[0])
        even_values, odd_values = tla.simd.vdintlv(first_values, second_values)
```

## `tla.simd.vcvt`

签名：`tla.simd.vcvt(src, target_dtype, mask=None, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.EVEN, mode=tla.simd.MODE.ZEROING)`

返回：转换后的 tla.vector；8 位、16 位、32 位结果分别包含 256、128、64 个元素。

编译表示：`ave.hir.vtruncf / ave.hir.vextf / ave.hir.vsitofp / ave.hir.vuitofp / ave.hir.vfptosi / ave.hir.vfptoui（按源、目标类型选择其一）`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / float16 / bfloat16<br />B32：int32 / float32<br />B64：不支持 | 使用满寄存器；源、目标类型须符合下表。 | 必填 |
| `target_dtype` | 目标元素类型 | 编译期 tl.dtype | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / float16 / bfloat16<br />B32：int32 / float32<br />B64：不支持 | 不接受字符串；不支持整数之间的转换。 | 必填 |
| `mask` | 选择参与转换的源元素 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src` 相同 | None 表示全部参与；类型或元素个数不符时报错。 | None |
| `round` | 舍入方式 | 编译期 tla.simd.ROUND 枚举 | 按源、目标类型查阅 {ref}`round 支持表 <tla-conversion-round>` | 各模式含义见 {ref}`round 语义表 <tla-conversion-round-modes>`；ROUND.O 仅适用于本表的 float32 → float16。 | ROUND.R |
| `sat` | 是否启用饱和转换 | 编译期 bool | False / True | True 将超出范围的有限值限制在目标类型范围内；仅对下表标注 sat 的转换生效。 | True |
| `part` | 选择偶数或奇数位置 | 编译期 tla.simd.PART 枚举 | PART.EVEN / PART.ODD | 仅对下表标注 part 的转换生效。 | PART.EVEN |
| `mode` | 未写入位置的处理方式 | 编译期 tla.simd.MODE 枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填 0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

下表列出发布范围内的类型对。未生效的参数保持默认值。

| 源类型 | 目标类型 | 生效参数 |
| --- | --- | --- |
| float16 / bfloat16 | float32 | part |
| float32 | float16 | round、sat、part |
| float32 | bfloat16 | round、sat、part |
| int8 / uint8 | float16 | part |
| int16 | float16 | round |
| int16 | float32 | part |
| int32 | float32 | round |
| float16 | int8 / uint8 | round、sat、part |
| float16 | int16 | round、sat |
| float16 | int32 | round、part |
| bfloat16 | int32 | round、sat、part |
| float32 | int16 | round、sat、part |
| float32 | int32 | round、sat |

(tla-conversion-round)=
**round 支持表**

下表依据 Ascend 950 ISA 第 13.1、13.2、13.4 节，覆盖上表的 16 个具体类型对。R / A / F / C / Z / O 分别表示对应的 `ROUND` 成员，含义见 {ref}`round 语义表 <tla-conversion-round-modes>`。✓ 表示该转换支持此舍入模式，✗ 表示不支持；— 表示指令不使用 `#rnd`，调用时保持默认 `ROUND.R`，不执行额外舍入。目标与版本差异见[SIMD-023](https://github.com/patchliu/tla-spec/blob/842a14b79462253dc5eea0af8b55176c60787960/tracking/simd.md#simd-023)。

| 源类型 | 目标类型 | R | A | F | C | Z | O |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| float16 | float32 | — | — | — | — | — | — |
| bfloat16 | float32 | — | — | — | — | — | — |
| float32 | float16 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| float32 | bfloat16 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| int8 | float16 | — | — | — | — | — | — |
| uint8 | float16 | — | — | — | — | — | — |
| int16 | float16 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| int16 | float32 | — | — | — | — | — | — |
| int32 | float32 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| float16 | int8 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| float16 | uint8 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| float16 | int16 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| float16 | int32 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| bfloat16 | int32 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| float32 | int16 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| float32 | int32 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |

例如 `float32 → int32`、`float16 → int16` 只支持 R / A / F / C / Z，传入 `ROUND.O` 属于不支持的组合；`float32 → float16` 支持 O。非法组合的前置诊断进度见[SIMD-023](https://github.com/patchliu/tla-spec/blob/842a14b79462253dc5eea0af8b55176c60787960/tracking/simd.md#simd-023)。

(tla-conversion-round-modes)=
**round 语义表**

| TLA 枚举 | ISA `#rnd` | 舍入语义 |
| --- | --- | --- |
| ROUND.R | `#r` / `000` | 舍入到最近的可表示值；恰好居中时选最低有效位为 0 的值（ties to even）。 |
| ROUND.A | `#a` / `001` | 舍入到最近的可表示值；恰好居中时选远离零的值（ties away from zero）。 |
| ROUND.F | `#f` / `010` | 向负无穷方向舍入（floor）。 |
| ROUND.C | `#c` / `011` | 向正无穷方向舍入（ceil）。 |
| ROUND.Z | `#z` / `100` | 向零方向截断（truncation）。 |
| ROUND.O | `#o` / `101` | `Von Neumann round-to-odd`：精确可表示的值保持；发生精度损失时，向零截断后将保留尾数的最低有效位置 1。 |

O 的“奇”指保留尾数的最低有效位为 1，不是“取最近值，中点取奇”。例如 `float32 → float16` 时，`1 + 2^-12` 在 O 模式下得到 `1 + 2^-10`，在 R 模式下得到 `1`；精确可表示的 `1` 在两种模式下都保持 `1`。舍入模式 `#rnd=#o` 与槽位选择 `#part=#o`（`PART.ODD`）是两个不同参数。

uint8 ↔ float16 的元素位置仍待确认；FP8、64 位转换暂不列入支持范围，见[SIMD-023](https://github.com/patchliu/tla-spec/blob/842a14b79462253dc5eea0af8b55176c60787960/tracking/simd.md#simd-023)。

float16 → float32 时，EVEN / ODD 分别读取源的偶数 / 奇数位置；float32 → float16 时，分别写入结果的偶数 / 奇数位置。mask 对应源元素，未写入的结果位置按 mode 处理。

浮点转整数先舍入，再按 sat 决定是否饱和；sat=False 不保证溢出回绕。浮点特殊值按目标指令处理，整数转浮点和浮点缩窄可能丢失精度。

### `tla.simd.vcvt` 调用示例

a_ub 为连续 64 个 int32 元素；本例使用默认 ROUND.R。

```python
@tla.jit
def vcvt_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        float32_values = tla.simd.vcvt(input_values, tl.float32, round=tla.simd.ROUND.R)
```

### `tla.simd.vcvt` 当前实现

本版本的 `mode` 只接受 `MODE.ZEROING`。类型对和舍入组合按规格表选用，前端诊断和设备验证进度见[SIMD-023](https://github.com/patchliu/tla-spec/blob/842a14b79462253dc5eea0af8b55176c60787960/tracking/simd.md#simd-023)。
