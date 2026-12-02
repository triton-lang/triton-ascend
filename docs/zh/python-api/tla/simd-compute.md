# SIMD 计算与类型转换

这些操作在 `tla.scope.simd()` 内使用。输入寄存器须匹配对应接口的 dtype 和 lane 数。多向量运算要求数据操作数类型完全一致，包括整数的符号性。各接口返回新的寄存器值。可选 `mask` 为与相应输入同 lane 数的 int1 谓词，缺省全真。`MODE.ZEROING` 为默认模式，逐元素结果的非活跃位置填 0。`MODE.MERGING` 对非活跃位置的处理取决于具体操作。

以下表格的 dtype 针对 Ascend 950（RegBase）常规路径。示例中的 `a`、`b` 和 `acc` 指通过 `vlds` 得到的同型寄存器。

## tla.simd.vadd

`tla.simd.vadd(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

逐 lane 计算 `src0 + src1`，返回同型向量。常规类型为 int8/16/32、uint8/16/32、float16、bfloat16、float32。`MERGING` 的非活跃位置也填 0。例如 `result = tla.simd.vadd(a, b)`。

## tla.simd.vsub

`tla.simd.vsub(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

用 `lhs` 逐 lane 减去 `rhs`，返回同型向量。支持 int8/16/32、uint8/16/32、float16、bfloat16、float32，整数结果按位宽回绕。`MERGING` 的非活跃位置也填 0。例如 `result = tla.simd.vsub(a, b)`。

## tla.simd.vmul

`tla.simd.vmul(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

逐 lane 相乘，返回同型向量。支持 int8/16/32、uint8/16/32、float16、bfloat16、float32，整数结果按位宽回绕。`MERGING` 的非活跃位置也填 0。例如 `result = tla.simd.vmul(a, b)`。

## tla.simd.vmula

`tla.simd.vmula(acc, src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

逐 lane 计算 `acc + src0 * src1`，返回同型向量。常规类型为 int16、uint16、int32、uint32、float16、bfloat16、float32。`MERGING` 从 `acc` 取非活跃位置的值。例如 `result = tla.simd.vmula(acc, a, b, mask=mask, mode=tla.simd.MODE.MERGING)`。

## tla.simd.vdiv

`tla.simd.vdiv(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

用 `src0` 逐 lane 除以 `src1`，返回同型向量。支持 float16、float32、int16/32/64、uint16/32/64。两种谓词模式的非活跃位置均填 0。整数计算应使用非零除数，并避开有符号最小值除以 −1。

| `precision` | 路径 |
| --- | --- |
| `None`、`tla.simd.PRECISION.FTZ_TRUE` | 常规路径，浮点使用硬件指令。FTZ 表示将次正规数按零处理。 |
| `tla.simd.PRECISION.EXACT`、`tla.simd.PRECISION.VDIV_0ULP_FTZ_TRUE` | 高精度 0 ULP FTZ 路径，仅支持 float32。 |

例如 `result = tla.simd.vdiv(a, b, precision=tla.simd.PRECISION.EXACT)`，其中 `a` 和 `b` 为 float32 寄存器。

## tla.simd.vmax

`tla.simd.vmax(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

逐 lane 取较大值，返回同型向量。支持 int8/16/32/64、uint8/16/32/64、float16、bfloat16、float32。无符号整数按无符号值比较。`MERGING` 的非活跃位置也填 0。例如 `result = tla.simd.vmax(a, b)`。

## tla.simd.vexp

`tla.simd.vexp(src, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

计算每个活跃 lane 的自然指数 `exp(src)`，返回同型向量。支持 float16、float32。`precision` 接受 `None` 或 `tla.simd.PRECISION.FTZ_TRUE`，两者均使用硬件 SFU。`MERGING` 的非活跃位置也填 0。例如 `result = tla.simd.vexp(a)`。

## tla.simd.vdup

`tla.simd.vdup(scalar, dtype, mask=None, mode=tla.simd.MODE.ZEROING)`

将 `scalar` 广播到满寄存器，返回指定 `dtype` 的向量。标量可为编译期数值或 rank-0 Triton 标量，整数常量须在目标类型的范围内。`dtype` 可为编译期 Triton dtype 或有效类型名。支持 int8/16/32、uint8/16/32、float8e4nv、float16、bfloat16、float32。`mask` 与输出寄存器同 lane 数，`MERGING` 的非活跃位置也填 0。例如 `ones = tla.simd.vdup(1.0, tl.float32)`。

## tla.simd.vdupv

`tla.simd.vdupv(src, mask=None, pos=tla.simd.POS.LOWEST, mode=tla.simd.MODE.ZEROING)`

广播 `src` 的一个 lane，返回同型向量。`pos` 取 `POS.LOWEST`（lane 0，默认）或 `POS.HIGHEST`（最后一个 lane）。支持 `vdup` 的数据类型及 int64、uint64。`mask` 控制输出 lane，`MERGING` 的非活跃位置也填 0。例如 `result = tla.simd.vdupv(a, pos=tla.simd.POS.HIGHEST)`。

## tla.simd.vcadd

`tla.simd.vcadd(src, mask=None, mode=tla.simd.MODE.ZEROING)`

对所有活跃 lane 求和，将结果放入返回向量的 lane 0，其余位置置零。输出保留源 dtype 和 lane 数。当前已确认 64-lane 的 int32、float32，`mode` 仅支持 `ZEROING`。浮点加法遵循硬件归约顺序。例如 `summed = tla.simd.vcadd(a)`，可用 `vsts(..., dist="ONEPT_B32")` 只写 lane 0。

## tla.simd.vcmax

`tla.simd.vcmax(src, mask=None, mode=tla.simd.MODE.ZEROING)`

从活跃 lane 中求最大值，将结果放入返回向量的 lane 0，输出保留源 dtype 和 lane 数。只读 lane 0 作为归约结果。支持 int8/16/32、uint8/16/32、float16、bfloat16、float32，`mode` 仅支持 `ZEROING`。例如 `largest = tla.simd.vcmax(a, mask=mask)`。

## tla.simd.vcmp

`tla.simd.vcmp(src0, src1, mask=None, op=tla.simd.CMP.EQ)`

逐 lane 比较两个同型向量，返回同 lane 数的 int1 谓词。`mask` 为 false 的位置返回 false。支持 int8/16/32/64、uint8/16/32/64、float16、bfloat16、float32。`op` 可用 `CMP.EQ`、`NE`、`GT`、`GE`、`LT`、`LE`。有序比较按输入符号性执行，显式 `UGT`、`UGE`、`ULT`、`ULE` 仅用于整数并按无符号值比较。例如 `greater = tla.simd.vcmp(a, b, op=tla.simd.CMP.GT)`。

## tla.simd.vsel

`tla.simd.vsel(mask, true_val, false_val)`

按必填的同 lane 数 int1 `mask` 选值。true 取 `true_val`，false 取 `false_val`。两个值向量须同型，返回值与其同型。支持 int1 及 {doc}`simd-memory` 的数据向量类型。例如 `result = tla.simd.vsel(greater, a, b)`。

## tla.simd.vdintlv

`tla.simd.vdintlv(src1, src2)`

将两个同型寄存器逻辑拼接，再分别取偶数和奇数位置，返回 `(even, odd)`。两个结果各自与输入同型。支持 int8/16/32、uint8/16/32、float8e4nv、float8e5、float16、bfloat16、float32。例如 `even, odd = tla.simd.vdintlv(a, b)`，若将输入的开头记为 `[a0, a1, a2, a3, ...]` 和 `[b0, b1, b2, b3, ...]`，则偶数结果依次包含 `a0, a2, ... , b0, b2, ...`，奇数结果依次包含 `a1, a3, ... , b1, b3, ...`。

## tla.simd.vcvt

`tla.simd.vcvt(src, target_dtype, mask=None, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.EVEN, mode=tla.simd.MODE.ZEROING)`

按元素转换 `src`，返回 `target_dtype` 对应的满寄存器。目标类型使用编译期 Triton dtype。8、16、32 位输出分别有 256、128、64 个 lane。`mask` 与**源**向量同 lane 数。`mode` 仅支持 `ZEROING`，未写入的输出位置填 0。

`part` 选择宽度变化涉及的偶数槽位或奇数槽位。float16→float32 时，读取源 lane `2*i` 或 `2*i+1`。float32→float16 时，将源 lane `i` 写入结果 lane `2*i` 或 `2*i+1`。`sat` 选择饱和转换，具体作用取决于类型对。对浮点转整数，先舍入，再按 `sat` 处理目标范围，`sat=False` 不保证溢出回绕。

| 源 dtype | 目标 dtype | 生效参数 | 支持的舍入 |
| --- | --- | --- | --- |
| float16、bfloat16 | float32 | `part` | 使用默认值 |
| float32 | float16 | `round`、`sat`、`part` | R、A、F、C、Z、O |
| float32 | bfloat16 | `round`、`sat`、`part` | R、A、F、C、Z |
| int8、uint8 | float16 | `part` | 使用默认值 |
| int16 | float16 | `round` | R、A、F、C、Z |
| int16 | float32 | `part` | 使用默认值 |
| int32 | float32 | `round` | R、A、F、C、Z |
| float16 | int8、uint8 | `round`、`sat`、`part` | R、A、F、C、Z |
| float16 | int16 | `round`、`sat` | R、A、F、C、Z |
| float16 | int32 | `round`、`part` | R、A、F、C、Z |
| bfloat16 | int32 | `round`、`sat`、`part` | R、A、F、C、Z |
| float32 | int16 | `round`、`sat`、`part` | R、A、F、C、Z |
| float32 | int32 | `round`、`sat` | R、A、F、C、Z |

表中未生效的参数保持默认值。uint8 与 float16 互转的具体 lane 排布需按目标确认。FP8、64 位及整数到整数转换不在此表范围。

| `tla.simd.ROUND` | 舍入行为 |
| --- | --- |
| `R` | 最近值，中点取偶 |
| `A` | 最近值，中点远离零 |
| `F` | 向负无穷 |
| `C` | 向正无穷 |
| `Z` | 向零截断 |
| `O` | 可精确表示的值保持。否则向零截断并将保留尾数的最低位置 1。 |

`ROUND.O` 选择舍入规则，`PART.ODD` 选择元素槽位。例如将 float32 转换结果写入 FP16 寄存器的奇数 lane，可以使用 `result = tla.simd.vcvt(a, tl.float16, part=tla.simd.PART.ODD)`。
