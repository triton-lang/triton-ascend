# SIMD 访存与谓词

在 `tla.scope.simd()` 内使用以下操作。常规满寄存器的 8、16、32 位元素分别有 256、128、64 个 lane。支持 64 位整数的操作使用 64 个 lane（4096 位）。地址形式 `buf[i, ...]` 指定元素起点，直接传入缓冲区时用与秩一致的元素下标序列。连续访存从该起点计算实际地址，调用者须保证访问范围。

| 位宽 | 访存常见 dtype |
| --- | --- |
| 8 位 | int8、uint8、float8e4nv（E4M3FN）、float8e5（E5M2） |
| 16 位 | int16、uint16、float16、bfloat16 |
| 32 位 | int32、uint32、float32 |
| 64 位 | int64、uint64 |

## tla.simd.vlds

`tla.simd.vlds(ptr, offsets=None, *, dist=tla.simd.LOAD_DIST.NORM, elem=None)`

返回一个满寄存器 `tla.vector`。`ptr` 为 UB 缓冲区或 `buf[i, ...]`，用后一种写法时省略 `offsets`。`elem` 为结果元素 dtype，缺省继承缓冲区 dtype。下表列出本参考覆盖的分布，`B8`、`B16`、`B32`、`B64` 的后缀须与元素位宽相符。

| `dist` | 读取方式 | 起点对齐 |
| --- | --- | --- |
| `LOAD_DIST.NORM`（默认） | 连续读取一个满寄存器，可跨逻辑行边界 | 32 字节 |
| `LOAD_DIST.BRC_B8` / `BRC_B16` / `BRC_B32` / `BRC_B64` | 读取一个元素并广播到整个寄存器 | 元素字节数 |

`vlds` 无 mask，因此使用 `NORM` 时应为尾部预留完整的读取空间。调用示例 `values = tla.simd.vlds(ub[0])` 从连续的 64 元素 float32 UB 读取一整个寄存器。

## tla.simd.vsts

`tla.simd.vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None)`

将 `tla.vector` 写入同 dtype 的 UB，返回 `None`。可以调用 `vsts(buf[i, ...], values)`，也可以调用 `vsts(buf, [i, ...], values)`。本版本使用编译期字符串选择下面的分布。`dist=None` 固定使用 `"NORM_B32"`，其他位宽需显式选择。

| `dist` | 写入行为 | 起点对齐 |
| --- | --- | --- |
| `"NORM_B8"` / `"NORM_B16"` / `"NORM_B32"` / `"NORM_B64"` | 连续写入，目标须容纳整个向量。`mask` 为同 lane 数的 int1 谓词，true 位置写入，false 位置保留原内存值。`None` 表示全部写入。 | 32 字节 |
| `"ONEPT_B8"` / `"ONEPT_B16"` / `"ONEPT_B32"` / `"ONEPT_B64"` | 只写 lane 0，`mask` 保持 `None`。 | 元素字节数 |

例如 `tla.simd.vsts(out_ub[0], values, dist="NORM_B16")` 写回一个 FP16 向量。

## tla.simd.vsstb

`tla.simd.vsstb(src, dst, stride, mask=None, update=False)`

把 `src` 分成 32 字节块写入同 dtype 的二维 UB `dst`，返回 `None`。`dst` 可以是整个二维缓冲区（从 `[0, 0]` 开始）或 `buf[row, col]`。支持表中的 8、16、32 位类型。块 `k` 从起点后 `k * stride` 个元素处开始。`stride` 是编译期正整数，须为 `32 // sizeof(dtype)` 的整数倍，换算成块后为 `1..65535`。`mask` 为同 lane 数的 int1 谓词，缺省全写。`update` 仅支持编译期 `False`。

例如 `tla.simd.vsstb(values, out_ub[0, 0], 16)` 将 FP16 向量按 32 字节块连续写入。

## tla.simd.pset

`tla.simd.pset(elem_width, dist=tla.simd.PAT.ALL)`

返回 int1 谓词向量。`elem_width` 须为编译期 `8`、`16`、`32` 或 `64`，结果分别有 256、128、64、32 个 lane。`dist` 从 `tla.simd.PAT` 选择图样。

| 图样 | 启用位置 |
| --- | --- |
| `ALL`、`ALLF` | 全真、全假 |
| `VL1`、`VL2`、`VL3`、`VL4`、`VL8`、`VL16`、`VL32`、`VL64`、`VL128` | 启用指定数量的前缀 lane，长度不得超过谓词宽度 |
| `H`、`Q` | 前一半、前四分之一 |
| `M3`、`M4` | 目标指令的周期图样。例如 64-lane 谓词的 `M4` 启用 `0、4、8、…、60`。 |

例如 `tla.simd.pset(32, tla.simd.PAT.VL32)` 生成 64 个 lane 的谓词，前 32 个为 true。为 64-lane 的 int64 或 uint64 向量构造谓词时，使用 `pset(32, ...)` 以匹配 lane 数。
