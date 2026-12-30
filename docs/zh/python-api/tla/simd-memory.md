# SIMD访存与谓词

在`tla.scope.simd()`内调用这些接口。常规满寄存器为2048位，64位数据向量按对应接口的lane数描述。

## `tla.simd.vlds`

签名：`tla.simd.vlds(ptr, offsets=None, *, dist=tla.simd.LOAD_DIST.NORM, elem=None)`

返回：tla.vector。8 / 16 / 32 / 64位元素分别返回256 / 128 / 64 / 64个元素。

编译表示：`ave.hir.vload`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `ptr` | 读取的起始地址 | tla.buffer / buffer_access | 地址空间：UB<br />数据类型：<br />B8：int8 / uint8 / float8e4nv（E4M3FN） / float8e5（E5M2）<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 从起点按连续内存读取，不按buffer的逻辑行边界截断；读取范围不得越界。 | 必填 |
| `offsets` | 各维度的起始下标 | 整数常量或整数标量的序列，或None | 个数与buffer秩相同，单位为元素 | 使用buf[i, ...]时省略；直接传buffer时必填。 | None |
| `dist` | 加载分布 | 编译期tla.simd.LOAD_DIST枚举 | LOAD_DIST.NORM / LOAD_DIST.BRC_B8 / LOAD_DIST.BRC_B16 / LOAD_DIST.BRC_B32 / LOAD_DIST.BRC_B64 | NORM连续加载；BRC读取起点的一个元素并广播，后缀须与元素位宽一致。 | LOAD_DIST.NORM |
| `elem` | 返回向量的元素类型 | 编译期tl.dtype或None | 与ptr dtype相同 | None使用buffer dtype；本接口不做数值转换。 | None |

NORM读取一个完整向量，起点按32字节对齐；BRC只读取一个元素，起点按元素大小对齐。不接收mask，不更新地址。

### `tla.simd.vlds`调用示例

`input_ub`为连续64个float32元素，起点按32字节对齐。

```python
@tla.jit
def load_register_kernel(input_ub):
    with tla.scope.simd():
        values = tla.simd.vlds(input_ub[0])
```

显式传入`elem`时须与缓冲区dtype一致。64位满寄存器的读取范围仍需按目标设备验证。

## `tla.simd.vsts`

签名：`tla.simd.vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None)`

返回：None。

编译表示：`ave.hir.masked_store`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `ptr` | 缓冲区或索引得到的地址 | tla.buffer / buffer_access | 地址空间：UB<br />数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 与待写入向量同dtype；写入范围不得越界。 | 必填 |
| `offsets_or_val` | 省略val时是待写入值，提供val时是显式偏移 | 整数序列 / tla.vector | 偏移按元素计<br />数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 偏移元数匹配地址秩。省略val时第二个参数是写值。 | 必填 |
| `val` | 待写入向量 | tla.vector / None | 数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 | 使用显式offsets时必填；使用buf[...]时将写值作为第二个参数。 | None |
| `dist` | 指令的分布模式 | 编译期tla.simd.STORE_DIST枚举或None | None（STORE_DIST.NORM_B32） / STORE_DIST.NORM_B8 / STORE_DIST.NORM_B16 / STORE_DIST.NORM_B32 / STORE_DIST.NORM_B64 / `STORE_DIST.ONEPT_B8` / `STORE_DIST.ONEPT_B16` / `STORE_DIST.ONEPT_B32` / `STORE_DIST.ONEPT_B64` | 位宽后缀须与val dtype一致。None固定为NORM_B32，不按dtype推断。 | None |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与待写入向量相同 | NORM：true写入、false保留目标内存；None表示全写。`ONEPT`仅使用None。 | None |

| 分布 | 写入内容 | 地址要求 |
| --- | --- | --- |
| STORE_DIST.NORM_B8 / NORM_B16 / NORM_B32 / NORM_B64 | 从起点依次写入val的元素，由mask控制 | 起点按32字节对齐，目标须容纳完整向量 |
| STORE_DIST.ONEPT_B8 / ONEPT_B16 / ONEPT_B32 / ONEPT_B64 | 只写val[0]，分别写入1 / 2 / 4 / 8字节 | 起点按元素大小对齐 |

两种调用形式为`vsts(buf[i, ...], values)`与`vsts(buf, [i, ...], values)`，偏移单位均为元素。

### `tla.simd.vsts`调用示例

两个UB缓冲区均为64个float32元素。

```python
@tla.jit
def store_register_kernel(input_ub, output_ub):
    with tla.scope.simd():
        values = tla.simd.vlds(input_ub[0])
        tla.simd.vsts(output_ub[0], values, dist="NORM_B32")
```

### `tla.simd.vsts`当前实现

本版本以表中的同名编译期字符串传递`dist`，例如`"NORM_B32"`。64位满寄存器的写入范围仍需按目标设备验证。

## `tla.simd.vsstb`

签名：`tla.simd.vsstb(src, dst, stride, mask=None, update=False)`

返回：None。

编译表示：`ave.hir.store_with_stride`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.vector | 数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | dst为二维UB地址。dtype与src相同，步长以元素计，32字节为块。 | 必填 |
| `dst` | 目标缓冲区 | tla.buffer / buffer_access | 地址空间：UB<br />数据类型：<br />B8：float8e4nv（E4M3FN） / float8e5（E5M2） / int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：不支持 | dst为二维UB地址。dtype与src相同，步长以元素计，32字节为块。 | 必填 |
| `stride` | 相邻传输块的步长 | 编译期int | 正整数，换算成32字节块后在1至65535内 | 原值按元素计，必须为每块元素数的整数倍。 | 必填 |
| `mask` | 控制各lane是否启用的谓词 | tla.vector / None | 数据类型：<br />B1：int1<br />元素个数：与`src`相同 | None生成全真mask。 | None |
| `update` | 请求将存储地址写回 | 编译期bool | False | True抛NotImplementedError。 | False |

### `tla.simd.vsstb`调用示例

源为FP16向量；目的缓冲区为二维UB，stride=16表示以32字节为一块。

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
| `elem_width` | 数据元素位宽 | 编译期int | 8 / 16 / 32 / 64 | 输出int1谓词。elem_width为8、16、32、64时，分别输出256、128、64、32个元素。 | 必填 |
| `dist` | 谓词生成图样 | 编译期tla.simd.PAT枚举 | PAT.ALL / PAT.VL1 / PAT.VL2 / PAT.VL3 / PAT.VL4 / PAT.VL8 / PAT.VL16 / PAT.VL32 / PAT.VL64 / PAT.VL128 / PAT.M3 / PAT.M4 / PAT.H / PAT.Q / `PAT.ALLF` | 仅接受PAT枚举成员；图样须与谓词宽度匹配。 | PAT.ALL |

`PAT.ALL`全部为true；`PAT.ALLF`全部为false；`PAT.VL1`～`PAT.VL128`中，数字表示置true的前缀长度，不得超过谓词长度。`PAT.H`、`PAT.Q`分别将前一半、前四分之一置true，其余为false。

`pset(64)`只有32个谓词元素，不能直接作为64元素数据向量的mask。需要64个全真谓词时使用`pset(32, dist=tla.simd.PAT.ALL)`。

### `tla.simd.pset`调用示例

```python
@tla.jit
def create_full_mask_kernel():
    with tla.scope.simd():
        active_mask = tla.simd.pset(32, dist=tla.simd.PAT.ALL)
```

本版本通过`tla.simd.PAT`的同名常量成员指定图样。
