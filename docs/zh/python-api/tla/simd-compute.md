# SIMD计算与类型转换

在`tla.scope.simd()`内调用这些接口。类型、lane数和谓词行为以各接口的参数表为准。

## `tla.simd.vadd`

签名：`tla.simd.vadd(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的`tla.vector`。两输入逐lane相加。

编译表示：`ave.hir.vadd`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src0`相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vadd`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vadd_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        sum_values = tla.simd.vadd(left_values, right_values)
```

### `tla.simd.vadd`当前实现

本版本的`MERGING`使用零值合并，非活跃lane不保留旧目标值。

表内的64位类型是规格范围，具体dtype与掩码、模式的组合仍需在目标设备验证。

## `tla.simd.vsub`

签名：`tla.simd.vsub(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的`tla.vector`。逐lane计算`lhs - rhs`。

编译表示：`ave.hir.vsub`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `lhs` | 左操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 B64仅支持int64。 | 必填 |
| `rhs` | 右操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 B64仅支持int64。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`lhs`相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vsub`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vsub_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        differences = tla.simd.vsub(left_values, right_values)
```

### `tla.simd.vsub`当前实现

本版本的`MERGING`使用零值合并，非活跃lane不保留旧目标值。

表内的64位类型是规格范围，具体dtype与掩码、模式的组合仍需在目标设备验证。

## `tla.simd.vmul`

签名：`tla.simd.vmul(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的`tla.vector`。两输入逐lane相乘。

编译表示：`ave.hir.vmul`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `lhs` | 左操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 B64仅支持int64。 | 必填 |
| `rhs` | 右操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 B64仅支持int64。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`lhs`相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vmul`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vmul_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        products = tla.simd.vmul(left_values, right_values)
```

### `tla.simd.vmul`当前实现

本版本的`MERGING`使用零值合并，非活跃lane不保留旧目标值。

表内的64位类型是规格范围，具体dtype与掩码、模式的组合仍需在目标设备验证。

## `tla.simd.vmula`

签名：`tla.simd.vmula(acc, src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的`tla.vector`。逐lane计算`acc + src0 * src1`。

编译表示：`ave.hir.vmula / ave.hir.vsel`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `acc` | 累加器 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 参与计算的向量需同dtype（含符号性）、同lane数；不一致抛ValueError，不隐式转换或广播。 | 必填 |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 参与计算的向量需同dtype（含符号性）、同lane数；不一致抛ValueError，不隐式转换或广播。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 参与计算的向量需同dtype（含符号性）、同lane数；不一致抛ValueError，不隐式转换或广播。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`acc`相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，由`acc`提供。 | MODE.ZEROING |

### `tla.simd.vmula`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vmula_kernel(accumulator_ub, left_ub, right_ub):
    with tla.scope.simd():
        accumulator = tla.simd.vlds(accumulator_ub[0])
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        accumulated_values = tla.simd.vmula(accumulator, left_values, right_values)
```

本版本由`acc`提供非活跃位置的旧值。

## `tla.simd.vdiv`

签名：`tla.simd.vdiv(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

返回：与输入同型的`tla.vector`。逐lane计算`src0 / src1`。

编译表示：`ave.hir.vdiv / ave.hir.vdivfhp / ave.hir.vsel`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：不支持<br />B16：int16 / uint16 / float16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src0`相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |
| `precision` | 精度和FTZ方式 | 编译期tla.simd.PRECISION枚举或None | None / PRECISION.FTZ_TRUE / PRECISION.EXACT / `PRECISION.VDIV_0ULP_FTZ_TRUE` | 仅接受上述枚举成员或None。None与FTZ_TRUE使用默认路径；EXACT / `VDIV_0ULP_FTZ_TRUE`仅支持float32。 | None |

### `tla.simd.vdiv`调用示例

输入为各含64个float32元素的连续UB缓冲区。 示例使用非零的除数。

```python
@tla.jit
def vdiv_kernel(numerator_ub, denominator_ub):
    with tla.scope.simd():
        numerators = tla.simd.vlds(numerator_ub[0])
        denominators = tla.simd.vlds(denominator_ub[0])
        quotients = tla.simd.vdiv(numerators, denominators, precision=tla.simd.PRECISION.FTZ_TRUE)
```

### `tla.simd.vdiv`当前实现

本版本的`MERGING`使用零值合并，非活跃lane不保留旧目标值。

## `tla.simd.vmax`

签名：`tla.simd.vmax(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与输入同型的`tla.vector`。逐lane取较大值。

编译表示：`ave.hir.vmax / ave.hir.vumax`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src0`相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vmax`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vmax_kernel(left_ub, right_ub):
    with tla.scope.simd():
        left_values = tla.simd.vlds(left_ub[0])
        right_values = tla.simd.vlds(right_ub[0])
        max_values = tla.simd.vmax(left_values, right_values)
```

### `tla.simd.vmax`当前实现

本版本的`MERGING`使用零值合并，非活跃lane不保留旧目标值。

## `tla.simd.vexp`

签名：`tla.simd.vexp(src, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

返回：与源同型的`tla.vector`，活跃lane为自然指数`exp(src)`。

编译表示：`ave.hir.vexp`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：不支持<br />B16：float16<br />B32：float32<br />B64：不支持 | 每个向量最多包含：B16 128个元素、B32 64个元素。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src`相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |
| `precision` | 精度和FTZ方式 | 编译期tla.simd.PRECISION枚举或None | None / PRECISION.FTZ_TRUE | 仅接受上述枚举成员或None，均使用目标SFU；不支持保留非规格化数的精度路径。 | None |

### `tla.simd.vexp`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vexp_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        exp_values = tla.simd.vexp(input_values, precision=tla.simd.PRECISION.FTZ_TRUE)
```

### `tla.simd.vexp`当前实现

本版本的`MERGING`使用零值合并，非活跃lane不保留旧目标值。

## `tla.simd.vdup`

签名：`tla.simd.vdup(scalar, dtype, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：将`scalar`广播至满寄存器所得的`tla.vector`。

编译表示：`ave.hir.broadcast`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `scalar` | 广播给各lane的标量操作数 | int / float / 标量tl.tensor | 数据类型：<br />B8：float8e4nv（E4M3FN） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 标量常量按向量dtype构造，运行时标量需符合当前转换路径。必须为Python数值或rank-0 tl.tensor；按dtype构造，整数必须落在该dtype的取值范围内，类型不可转换或超出范围直接报错。 | 必填 |
| `dtype` | 元素类型 | 编译期tl.dtype | 数据类型：<br />B8：float8e4nv（E4M3FN） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 用对应元素类型将标量扩成满寄存器。其它dtype直接报错。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与返回向量相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vdup`调用示例

```python
@tla.jit
def vdup_kernel():
    with tla.scope.simd():
        ones = tla.simd.vdup(1.0, tl.float32)
```

### `tla.simd.vdup`当前实现

本版本的`MERGING`使用零值合并，非活跃lane不保留旧目标值。

## `tla.simd.vdupv`

签名：`tla.simd.vdupv(src, mask=None, pos=tla.simd.POS.LOWEST, mode=tla.simd.MODE.ZEROING)`

返回：将`src`的首个或末个lane广播到整个寄存器所得的同型`tla.vector`。

编译表示：`ave.hir.vector_broadcast`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：float8e4nv（E4M3FN） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src`相同 | None生成全真mask。 | None |
| `pos` | 选择广播的源lane | 编译期tla.simd.POS枚举 | POS.LOWEST / POS.HIGHEST | 仅接受POS枚举成员。选择原向量的第一个或最后一个lane。 | POS.LOWEST |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

### `tla.simd.vdupv`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vdupv_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        broadcast_values = tla.simd.vdupv(input_values, pos=tla.simd.POS.LOWEST)
```

### `tla.simd.vdupv`当前实现

本版本的`MERGING`使用零值合并，非活跃lane不保留旧目标值。

## `tla.simd.vcadd`

签名：`tla.simd.vcadd(src, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与src同dtype、同lane数的向量；第0个元素为求和结果，其余位置填0。

编译表示：`ave.hir.reduction`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待求和的数据 | tla.vector | 数据类型：<br />B32：int32 / float32<br />lane数：64 | 本节仅确认int32 / float32；其他类型的支持范围待确认。 | 必填 |
| `mask` | 选择参与计算的元素 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：64 | None表示全部启用。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING | 仅支持ZEROING：未写入位置填0。MERGING传入会报错。 | MODE.ZEROING |

对mask为真的所有源元素求和，结果放在第0个lane，其余位置填0。返回类型不扩宽；浮点结果遵循目标归约顺序，不保证与逐元素顺序累加逐位一致。

Ascend960 / A6的设备支持范围待确认。

### `tla.simd.vcadd`调用示例

x_ub为连续64个float32元素；只使用result的第0个lane。

```python
@tla.jit
def vcadd_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        lane_sum = tla.simd.vcadd(input_values)
```

## `tla.simd.vcmax`

签名：`tla.simd.vcmax(src, mask=None, mode=tla.simd.MODE.ZEROING)`

返回：与源同型的`tla.vector`，最大值放在lane 0。

编译表示：`ave.hir.reduction`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 规约结果放在lane 0，其余lane不应当作规约结果使用。每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src`相同 | None生成全真mask。 | None |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。第0个元素始终写入归约结果。 | MODE.ZEROING |

### `tla.simd.vcmax`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vcmax_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        lane_max = tla.simd.vcmax(input_values)
```

### `tla.simd.vcmax`当前实现

本版本的`mode`只接受`MODE.ZEROING`。

## `tla.simd.vcmp`

签名：`tla.simd.vcmp(src0, src1, mask=None, op=tla.simd.CMP.EQ)`

返回：谓词向量。

编译表示：`ave.hir.vcmp`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src0` | 第一个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `src1` | 第二个源操作数 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 两操作数必须同dtype、同lane数，不一致直接报错，不做隐式转换或广播；每个向量最多包含：B8 256个元素、B16 128个元素、B32 64个元素、B64 64个元素。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src0`相同 | None表示全部参与；mask为false的位置返回false。 | None |
| `op` | 比较关系 | 编译期tla.simd.CMP枚举 | CMP.EQ / CMP.NE / CMP.GT / CMP.GE / CMP.LT / CMP.LE / CMP.UGT / CMP.UGE / CMP.ULT / CMP.ULE | 仅接受CMP枚举成员。GT / GE / LT / LE按输入dtype比较；UGT / UGE / ULT / ULE按无符号位模式比较，只接受整数。 | CMP.EQ |

例如当`op=CMP.GT`时，输入`[4, 1, 4, 1]`和`[2, 2, 2, 2]`，掩码为`[true, true, false, false]`，比较结果为`[true, false, false, false]`。此处只示意前4个lane。

### `tla.simd.vcmp`调用示例

输入为各含64个float32元素的连续UB缓冲区。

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

返回：与两个值向量同型的`tla.vector`。`mask`为true的lane取`true_val`，其余lane取`false_val`。

编译表示：`ave.hir.vsel`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `mask` | 控制各lane是否启用的谓词 | tla.vector | 数据类型：<br />B1：int1<br />元素个数：与`true_val`相同 | — | 必填 |
| `true_val` | mask为true时选取的向量 | tla.vector | 数据类型：<br />B1：int1<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 参与计算的向量需同dtype（含符号性）、同lane数；不一致抛ValueError，不隐式转换或广播。 B64向量最多包含64个元素。 | 必填 |
| `false_val` | mask为false时选取的向量 | tla.vector | 数据类型：<br />B1：int1<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 参与计算的向量需同dtype（含符号性）、同lane数；不一致抛ValueError，不隐式转换或广播。 B64向量最多包含64个元素。 | 必填 |

### `tla.simd.vsel`调用示例

输入为各含64个float32元素的连续UB缓冲区。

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
| `src1` | 第一个输入向量 | tla.vector | 数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 两个输入同dtype（含符号性）、同lane数；不一致抛ValueError，不隐式转换。两个结果均与输入同型。 | 必填 |
| `src2` | 第二个输入向量 | tla.vector | 数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | 两个输入同dtype（含符号性）、同lane数；不一致抛ValueError，不隐式转换。两个结果均与输入同型。 | 必填 |

先拼接两个输入，再分别取偶数和奇数位置。

例如拼接`[a0, a1, a2, a3]`和`[b0, b1, b2, b3]`后，偶数结果为`[a0, a2, b0, b2]`，奇数结果为`[a1, a3, b1, b3]`。此处只示意元素排列。

### `tla.simd.vdintlv`调用示例

输入为各含64个float32元素的连续UB缓冲区。

```python
@tla.jit
def vdintlv_kernel(first_ub, second_ub):
    with tla.scope.simd():
        first_values = tla.simd.vlds(first_ub[0])
        second_values = tla.simd.vlds(second_ub[0])
        even_values, odd_values = tla.simd.vdintlv(first_values, second_values)
```

## `tla.simd.vtrc`

`tla.simd.vtrc(src, mask=None, mode=tla.simd.MODE.ZEROING)`

将每个有效元素舍入到最近的整数值，中点取偶数。例如，`2.5` 和 `3.5` 分别得到 `2.0` 和 `4.0`。返回值保持 FP32 类型，避免经过 INT32 时发生溢出。

编译生成采用 `rint` 舍入模式的 `ave.hir.vtrc`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源寄存器 | tla.vector | float32 | 满寄存器，64 个元素 | 必填 |
| `mask` | 谓词掩码 | tla.vector 或 None | 64 个 int1 元素 | 与源寄存器元素数相同 | 全部有效 |
| `mode` | 掩码模式 | tla.simd.MODE | `ZEROING`、`MERGING` | 两种模式下无效位置均为零 | `ZEROING` |

Gcd 的浮点分支可以用舍入后的商计算中心余数。下例假设输入整数可由 FP32 精确表示，并且有效位置的除数均非零。

```python
with tla.scope.simd():
    a = tla.simd.vlds(dividend[0])
    b = tla.simd.vlds(divisor[0])
    q = tla.simd.vtrc(tla.simd.vdiv(a, b))
    r = tla.simd.vabs(tla.simd.vsub(a, tla.simd.vmul(q, b)))
    tla.simd.vsts(remainder[0], r)
```

## `tla.simd.vcvt`

签名：`tla.simd.vcvt(src, target_dtype, mask=None, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.EVEN, mode=tla.simd.MODE.ZEROING)`

返回：转换后的tla.vector；8位、16位、32位结果分别包含256、128、64个元素。

编译表示：`ave.hir.vtruncf / ave.hir.vextf / ave.hir.vsitofp / ave.hir.vuitofp / ave.hir.vfptosi / ave.hir.vfptoui（按源、目标类型选择其一）`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / float16 / bfloat16<br />B32：int32 / float32<br />B64：不支持 | 使用满寄存器；源、目标类型须符合下表。 | 必填 |
| `target_dtype` | 目标元素类型 | 编译期tl.dtype | 数据类型：<br />B8：int8 / uint8<br />B16：int16 / float16 / bfloat16<br />B32：int32 / float32<br />B64：不支持 | 不接受字符串；不支持整数之间的转换。 | 必填 |
| `mask` | 选择参与转换的源元素 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src`相同 | None表示全部参与；类型或元素个数不符时报错。 | None |
| `round` | 舍入方式 | 编译期tla.simd.ROUND枚举 | 按源、目标类型查阅 {ref}`round支持表 <tla-conversion-round>` | 各模式含义见 {ref}`round语义表 <tla-conversion-round-modes>`；ROUND.O仅适用于本表的float32 → float16。 | ROUND.R |
| `sat` | 是否启用饱和转换 | 编译期bool | False / True | True将超出范围的有限值限制在目标类型范围内；仅对下表标注sat的转换生效。 | True |
| `part` | 选择偶数或奇数位置 | 编译期tla.simd.PART枚举 | PART.EVEN / PART.ODD | 仅对下表标注part的转换生效。 | PART.EVEN |
| `mode` | 未写入位置的处理方式 | 编译期tla.simd.MODE枚举 | MODE.ZEROING / MODE.MERGING | ZEROING：未写入位置填0；MERGING：保留目标向量对应位置的原值，目标须已初始化。 | MODE.ZEROING |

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
**round支持表**

下表依据Ascend 950 ISA第13.1、13.2、13.4节，覆盖上表的16个具体类型对。R / A / F / C / Z / O分别表示对应的`ROUND`成员，含义见 {ref}`round语义表 <tla-conversion-round-modes>`。✓ 表示该转换支持此舍入模式，✗ 表示不支持；— 表示指令不使用`#rnd`，调用时保持默认`ROUND.R`，不执行额外舍入。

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

例如`float32 → int32`、`float16 → int16`只支持R / A / F / C / Z，传入`ROUND.O`属于不支持的组合；`float32 → float16`支持O。

(tla-conversion-round-modes)=
**round语义表**

| TLA枚举 | ISA `#rnd` | 舍入语义 |
| --- | --- | --- |
| ROUND.R | `#r` / `000` | 舍入到最近的可表示值；恰好居中时选最低有效位为0的值（ties to even）。 |
| ROUND.A | `#a` / `001` | 舍入到最近的可表示值；恰好居中时选远离零的值（ties away from zero）。 |
| ROUND.F | `#f` / `010` | 向负无穷方向舍入（floor）。 |
| ROUND.C | `#c` / `011` | 向正无穷方向舍入（ceil）。 |
| ROUND.Z | `#z` / `100` | 向零方向截断（truncation）。 |
| ROUND.O | `#o` / `101` | `Von Neumann round-to-odd`：精确可表示的值保持；发生精度损失时，向零截断后将保留尾数的最低有效位置1。 |

O的“奇”指保留尾数的最低有效位为1，不是“取最近值，中点取奇”。例如`float32 → float16`时，`1 + 2^-12`在O模式下得到`1 + 2^-10`，在R模式下得到`1`；精确可表示的`1`在两种模式下都保持`1`。舍入模式`#rnd=#o`与槽位选择`#part=#o`（`PART.ODD`）是两个不同参数。

uint8 ↔ float16的元素位置仍待确认；FP8、64位转换暂不列入支持范围。

float16 → float32时，EVEN / ODD分别读取源的偶数 / 奇数位置；float32 → float16时，分别写入结果的偶数 / 奇数位置。mask对应源元素，未写入的结果位置按mode处理。

浮点转整数先舍入，再按sat决定是否饱和；sat=False不保证溢出回绕。浮点特殊值按目标指令处理，整数转浮点和浮点缩窄可能丢失精度。

### `tla.simd.vcvt`调用示例

a_ub为连续64个int32元素；本例使用默认ROUND.R。

```python
@tla.jit
def vcvt_kernel(input_ub):
    with tla.scope.simd():
        input_values = tla.simd.vlds(input_ub[0])
        float32_values = tla.simd.vcvt(input_values, tl.float32, round=tla.simd.ROUND.R)
```

### `tla.simd.vcvt`当前实现

本版本的`mode`只接受`MODE.ZEROING`。支持的类型对和舍入组合见上表。
