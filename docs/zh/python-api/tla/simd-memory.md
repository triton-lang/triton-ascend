# SIMD 访存与谓词

在 `tla.scope.simd()` 内调用这些接口。常规满寄存器为 2048 位，64 位数据向量按对应接口的 lane 数描述。

## `tla.simd.vlds`

签名：`tla.simd.vlds(ptr, offsets=None, *, dist=tla.simd.LOAD_DIST.NORM, elem=None)`

返回：tla.vector。8 / 16 / 32 / 64 位元素分别返回 256 / 128 / 64 / 64 个元素。

编译表示：`ave.hir.vload`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `ptr` | 读取的起始地址 | tla.buffer / buffer_access | 地址空间：UB<br />数据类型：<br />B8：int8 / uint8 / float8e4nv（E4M3FN） / float8e5（E5M2）<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 从起点按连续内存读取，不按 buffer 的逻辑行边界截断；读取范围不得越界。 | 必填 |
| `offsets` | 各维度的起始下标 | 整数常量或整数标量的序列，或 None | 个数与 buffer 秩相同，单位为元素 | 使用 buf[i, ...] 时省略；直接传 buffer 时必填。 | None |
| `dist` | 加载分布 | 编译期 tla.simd.LOAD_DIST 枚举 | LOAD_DIST.NORM / LOAD_DIST.BRC_B8 / LOAD_DIST.BRC_B16 / LOAD_DIST.BRC_B32 / LOAD_DIST.BRC_B64 | NORM 连续加载；BRC 读取起点的一个元素并广播，后缀须与元素位宽一致。 | LOAD_DIST.NORM |
| `elem` | 返回向量的元素类型 | 编译期 tl.dtype 或 None | 与 ptr dtype 相同 | None 使用 buffer dtype；本接口不做数值转换。 | None |

NORM 读取一个完整向量，起点按 32 字节对齐；BRC 只读取一个元素，起点按元素大小对齐。不接收 mask，不更新地址。

### `tla.simd.vlds` 调用示例

`input_ub` 为连续 64 个 float32 元素，起点按 32 字节对齐。

```python
@tla.jit
def load_register_kernel(input_ub):
    with tla.scope.simd():
        values = tla.simd.vlds(input_ub[0])
```

显式传入 `elem` 时须与缓冲区 dtype 一致。64 位满寄存器的读取范围仍需按目标设备验证。

## `tla.simd.vsts`

签名：`tla.simd.vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None)`

返回：None。

编译表示：`ave.hir.masked_store`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `ptr` | 缓冲区或索引得到的地址 | tla.buffer / buffer_access | 地址空间：UB<br />数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 与待写入向量同 dtype；写入范围不得越界。 | 必填 |
| `offsets_or_val` | 省略 val 时是待写入值，提供 val 时是显式偏移 | 整数序列 / tla.vector | 偏移按元素计<br />数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 偏移元数匹配地址秩。省略 val 时第二个参数是写值。 | 必填 |
| `val` | 待写入向量 | tla.vector / None | 数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 使用显式 offsets 时必填；使用 buf[...] 时将写值作为第二个参数。 | None |
| `dist` | 指令的分布模式 | 编译期 tla.simd.STORE_DIST 枚举或 None | None（STORE_DIST.NORM_B32） / STORE_DIST.NORM_B8 / STORE_DIST.NORM_B16 / STORE_DIST.NORM_B32 / STORE_DIST.NORM_B64 / `STORE_DIST.ONEPT_B8` / `STORE_DIST.ONEPT_B16` / `STORE_DIST.ONEPT_B32` / `STORE_DIST.ONEPT_B64` | 位宽后缀须与 val dtype 一致。None 固定为 NORM_B32，不按 dtype 推断。 | None |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与待写入向量相同 | NORM：true 写入、false 保留目标内存；None 表示全写。`ONEPT` 仅使用 None。 | None |

| 分布 | 写入内容 | 地址要求 |
| --- | --- | --- |
| STORE_DIST.NORM_B8 / NORM_B16 / NORM_B32 / NORM_B64 | 从起点依次写入 val 的元素，由 mask 控制 | 起点按 32 字节对齐，目标须容纳完整向量 |
| STORE_DIST.ONEPT_B8 / ONEPT_B16 / ONEPT_B32 / ONEPT_B64 | 只写 val[0]，分别写入 1 / 2 / 4 / 8 字节 | 起点按元素大小对齐 |

两种调用形式为 `vsts(buf[i, ...], values)` 与 `vsts(buf, [i, ...], values)`，偏移单位均为元素。

### `tla.simd.vsts` 调用示例

两个 UB 缓冲区均为 64 个 float32 元素。

```python
@tla.jit
def store_register_kernel(input_ub, output_ub):
    with tla.scope.simd():
        values = tla.simd.vlds(input_ub[0])
        tla.simd.vsts(output_ub[0], values, dist="NORM_B32")
```

### `tla.simd.vsts` 当前实现

本版本以表中的同名编译期字符串传递 `dist`，例如 `"NORM_B32"`。64 位满寄存器的写入范围仍需按目标设备验证。

## `tla.simd.vsstb`

签名：`tla.simd.vsstb(src, dst, stride, mask=None, update=False)`

返回：None。

编译表示：`ave.hir.store_with_stride`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | dst 为二维 UB 地址。dtype 与 src 相同，步长以元素计，32 字节为块。 | 必填 |
| `dst` | 目标缓冲区 | tla.buffer / buffer_access | 地址空间：UB<br />数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | dst 为二维 UB 地址。dtype 与 src 相同，步长以元素计，32 字节为块。 | 必填 |
| `stride` | 相邻传输块的步长 | 编译期 int | 正整数，换算成 32 字节块后在 1 至 65535 内 | 原值按元素计，必须为每块元素数的整数倍。 | 必填 |
| `mask` | 控制各 lane 是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与 `src` 相同 | None 生成全真 mask。 | None |
| `update` | 请求将存储地址写回 | 编译期 bool | False | True 抛 NotImplementedError。 | False |

### `tla.simd.vsstb` 调用示例

源为 FP16 向量；目的缓冲区为二维 UB，stride=16 表示以 32 字节为一块。

```python
@tla.jit
def store_strided_blocks_kernel(input_ub, output_ub):
    with tla.scope.simd():
        values = tla.simd.vlds(input_ub[0])
        tla.simd.vsstb(values, output_ub[0, 0], 16)
```

## `tla.simd.pset`

签名：`tla.simd.pset(elem_width, dist=tla.simd.PAT.ALL)`

返回：谓词向量。

编译表示：`ave.hir.pge`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `elem_width` | 数据元素位宽 | 编译期 int | 8 / 16 / 32 / 64 | 输出 int1 谓词。elem_width 为 8、16、32、64 时，分别输出 256、128、64、32 个元素。 | 必填 |
| `dist` | 谓词生成图样 | 编译期 tla.simd.PAT 枚举 | PAT.ALL / PAT.VL1 / PAT.VL2 / PAT.VL3 / PAT.VL4 / PAT.VL8 / PAT.VL16 / PAT.VL32 / PAT.VL64 / PAT.VL128 / PAT.M3 / PAT.M4 / PAT.H / PAT.Q / `PAT.ALLF` | 仅接受 PAT 枚举成员；图样须与谓词宽度匹配。 | PAT.ALL |

`PAT.ALL` 全部为 true；`PAT.ALLF` 全部为 false；`PAT.VL1`～`PAT.VL128` 中，数字表示置 true 的前缀长度，不得超过谓词长度。`PAT.H`、`PAT.Q` 分别将前一半、前四分之一置 true，其余为 false。

`pset(64)` 只有 32 个谓词元素，不能直接作为 64 元素数据向量的 mask。需要 64 个全真谓词时使用 `pset(32, dist=tla.simd.PAT.ALL)`。

### `tla.simd.pset` 调用示例

```python
@tla.jit
def create_full_mask_kernel():
    with tla.scope.simd():
        active_mask = tla.simd.pset(32, dist=tla.simd.PAT.ALL)
```

本版本通过 `tla.simd.PAT` 的同名常量成员指定图样。
