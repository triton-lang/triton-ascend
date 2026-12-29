# 内存与数据搬运

以下DMA约束适用于Ascend 950（RegBase）。形状、步长和偏移均以元素计。

## tla.alloc

签名：`tla.alloc(shape, dtype, space=None)`

返回：tla.buffer。

分配由`space`指定地址空间。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `shape` | 逻辑形状 | tuple[int, ...] / list[int] | 非空正整数组 | 按元素计。 | 必填 |
| `dtype` | 元素类型 | 编译期tl.dtype | 可物化为memref元素的整数或浮点dtype | 分配类型须同时满足该空间的内存规划和后续操作的dtype约束。 | 必填 |
| `space` | 指定地址空间 | 编译期tla.AddressSpace / str / None | 地址空间：UB / L1 / L0C（已确认分配路径） | 省略或传None时为UB。GM通过内核指针和`tla.view`提供。当前规格覆盖UB、L1、L0C的分配。 | None |

### `tla.alloc`调用示例

```python
@tla.jit
def allocate_ub_kernel():
    with tla.scope.vector():
        tile_ub = tla.alloc((16, 16), tl.float16, space='ub')
```

(tla-view)=

## tla.view

签名：`tla.view(src, shape, strides=None, offsets=None)`

返回：tla.buffer。

视图固定为GM，不提供地址空间参数。`src`须为GM kernel指针，偏移按有符号64位元素索引计算，保留指针来源，并允许运行时标量参与指针地址计算。指针源的访问范围由调用者保证。不接受tla.buffer源，已有缓冲区的切片使用 {ref}`tla.subview <tla-subview>`，改秩使用 {ref}`tla.reshape <tla-reshape>`。

仅支持静态形状与静态步长：`shape`和`strides`须为编译期正整数；`offsets`可为编译期整数或运行时整数标量。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | 标量Triton指针 | GM kernel指针；元素须为整字节宽的整数或浮点 | 指针源继承指针元素类型。 | 必填 |
| `shape` | 逻辑形状 | tuple[int, ...] / list[int] | 非空正整数组 | 各维须为编译期正整数，按元素计。 | 必填 |
| `strides` | 各轴步长 | tuple[int, ...] / list[int] / None | 非空正整数组 / None | 各轴须为编译期正整数。与结果秩相同。省略时使用row-major。 | None |
| `offsets` | 基于源地址的元素偏移 | 编译期整数或整数标量tl.tensor组成的tuple / None | 按元素计的整数偏移 / None | 维数须匹配结果秩，相对于指针。 | None |

### `tla.view`调用示例

```python
@tla.jit
def load_matrix_tile_kernel(input_ptr, output_ub):
    input_tile = tla.view(input_ptr, (16, 16), offsets=(0, 0))
    tla.load_gm_to_ub(input_tile, output_ub)
```

(tla-subview)=

## tla.subview

签名：`tla.subview(src, offsets, sizes, strides=None)`

返回：tla.buffer。

编译表示：`memref.subview`。

支持GM与片上空间：`src`须为tla.buffer，结果继承源空间，不改变地址空间。标量指针不能直接传入；GM缓冲区须先经 {ref}`tla.view <tla-view>`从kernel指针建立。

仅支持静态形状与静态步长：`sizes`和`strides`须为编译期正整数；`offsets`可为编译期整数或运行时整数标量。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.buffer | 地址空间：GM / UB / L1 / L0C；数据类型继承源缓冲区 | 同秩切片，结果与源共享存储，并保留源地址空间。 | 必填 |
| `offsets` | 相对于源视图的各轴逻辑元素偏移 | 编译期整数或整数标量tl.tensor组成的tuple | 按元素计的整数偏移 | 维数须匹配。静态子视图越界拒绝，动态偏移由调用者保证。 | 必填 |
| `sizes` | 各轴要截取的元素个数 | tuple[int, ...] / list[int] | 非空正整数组 | 各维须为编译期正整数，按元素计。 | 必填 |
| `strides` | 各轴步长 | tuple[int, ...] / list[int] / None | 非空正整数组 / None | 各轴步长须为编译期正整数。与对应视图秩相同。省略时各轴相对步长为1。结果stride为源stride与相对步长的乘积。 | None |

### `tla.subview`调用示例

`input_ub`为至少16×16个元素的二维缓冲区，目的视图与子视图类型一致。

```python
@tla.jit
def store_subview_kernel(input_ub, output_ptr):
    tile_ub = tla.subview(input_ub, (0, 0), (16, 16))
    tla.store_ub_to_gm(tile_ub, tla.view(output_ptr, (16, 16)))
```

(tla-reshape)=

## tla.reshape

签名：`tla.reshape(src, shape)`

返回：tla.buffer。

仅支持静态形状：`src`的shape与strides须在编译期已知，`shape`各维须为编译期正整数；不支持运行时计算的形状。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源数据 | tla.buffer | 地址空间及数据类型继承源缓冲区 | 源的静态strides必须等于其形状对应的row-major strides。允许非零或动态offset，结果继承offset。 | 必填 |
| `shape` | 逻辑形状 | tuple[int, ...] / list[int] | 非空正整数组 | 各维须为编译期正整数，reshape后元素总数相同。 | 必填 |

### `tla.reshape`调用示例

`input_ub`为连续的16×16 UB缓冲区。

```python
@tla.jit
def store_flattened_tile_kernel(input_ub, output_ptr):
    flat_ub = tla.reshape(input_ub, (256,))
    tla.store_ub_to_gm(flat_ub, tla.view(output_ptr, (256,)))
```

## tla.load_scalar

签名：`tla.load_scalar(buf, *, bypass_dcache=True)`

返回：从`buf`读取的单个标量，dtype与`buf.dtype`一致。

编译表示：`memref.load`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `buf` | 源缓冲区 | tla.buffer | 地址空间：GM / UB<br />数据类型：<br />B8：int8 / uint8<br />B16：int16 / uint16 / float16 / bfloat16<br />B32：int32 / uint32 / float32<br />B64：int64 / uint64 / float64 | 单元素Buffer，各维尺寸须在编译期为1。 | 必填 |
| `bypass_dcache` | 是否主动请求绕过Scalar DCache | 编译期bool | `True` / `False` | 仅限关键字参数。A5上的GM标量读取在`True`时请求绕过缓存，在`False`时使用缓存。UB沿用普通标量访存，忽略此参数。 | `True` |

在SIMD VF外调用。用 {ref}`tla.view <tla-view>`从GM指针构造视图，或用 {ref}`tla.subview <tla-subview>`从已有Buffer选取一个元素。偏移可为运行时整数，调用者须保证访问在范围内。跨核或跨流水交接时，调用者须保证写入已完成且数据可见。

### `tla.load_scalar`调用示例

```python
@tla.jit
def load_scalar_kernel(input_ptr, element_index):
    with tla.scope.vector():
        element_value = tla.load_scalar(tla.view(input_ptr, (1,), offsets=(element_index,)))
```

在 ScatterBlockUpdate 中，先把 128 个 INT32 索引搬入 UB 缓冲区 `ids`。等待读入完成后，在 SIMD 作用域外选取偏移 64 处的单元素视图，得到目标行号。

```python
tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
row = tla.load_scalar(tla.subview(ids, (64,), (1,)))
```

(tla-load-gm-to-ub)=

## tla.load_gm_to_ub

签名：`tla.load_gm_to_ub(src, dst, params=None)`

返回：None。

编译表示：`hivm.hir.load`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待搬运的源缓冲区 | tla.buffer | 地址空间：GM<br />数据类型：与dst相同（不含`float64`） | 源地址需要按照对应数据类型所占字节数对齐，与dst的rank、逻辑shape相同。 | 必填 |
| `dst` | 接收数据的目标缓冲区 | tla.buffer | 地址空间：UB<br />数据类型：与src相同 | 目的地址需要32字节对齐。 | 必填 |
| `params` | L2缓存配置 | tla.LoadGM2UBParams或None | None / tla.LoadGM2UBParams实例 | None等价于默认配置。 | None |
| `params.l2_cache_ctrl` | GM→UB的L2缓存策略 | tla.LoadL2CachePolicy | `NORMAL_FV`表示普通模式优先淘汰<br />`NORMAL_LV`表示普通模式、优先保留 | 无 | `None`（使用`NORMAL_FV`） |

本接口在`tla.scope.vector()`内、向量函数区域外调用。

硬件可能在UB中写入补齐字节。

GM↔UB搬运须按UB端视图的布局预留空间。

- 一维数据连续或二维各行紧密相接时，从UB视图起始地址算起，可用空间至少为有效数据总字节数按32字节向上对齐后的大小。补齐空间位于整块末尾；
- 二维每行连续且行间留有空隙时，补齐空间位于各行末尾。UB行距须为32字节的整数倍，且能容纳一行有效数据。每行均按该行距分配空间，包括最后一行。

将仅覆盖有效数据的视图作为`dst`。逐行预留时，用`tla.subview`取各行的有效区域。

### `tla.load_gm_to_ub`调用示例

前提：`input_ptr`指向连续的60个float32元素。UB每行分配32个元素，前30个为有效数据，末尾8字节留给补齐。

```python
@tla.jit
def load_padded_tile_kernel(input_ptr):
    with tla.scope.vector():
        padded_ub = tla.alloc((2, 32), tl.float32)
        valid_ub = tla.subview(padded_ub, offsets=(0, 0), sizes=(2, 30))
        load_params: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_LV)
        tla.load_gm_to_ub(tla.view(input_ptr, (2, 30)), valid_ub, load_params)
```

每次读取都可以单独选择策略。Exp 只读一次的输入可用 `NOTALLOC_KEEP`（读模式 4），不分配新缓存行，保留已有行。SwiGlu 的两半输入可用 `NOTALLOC_CLEAN`（读模式 5），不分配新缓存行，将已有行标为干净。两种读策略均不改变输出的写回策略。

```python
keep: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_KEEP)
stream: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_CLEAN)
tla.load_gm_to_ub(exp_input, exp_tile, keep)
tla.load_gm_to_ub(gate_input, gate_tile, stream)
tla.load_gm_to_ub(value_input, value_tile, stream)
```

## tla.store_ub_to_gm

签名：`tla.store_ub_to_gm(src, dst)`

返回：None。将`src`中的数据写入`dst`，原地更新目标缓冲区。

编译表示：`hivm.hir.store`。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 待搬运的源缓冲区 | tla.buffer | 地址空间：UB<br />数据类型：与dst相同（不含`float64`） | 有效起始地址须按32字节对齐。 | 必填 |
| `dst` | 接收数据的目的缓冲区 | tla.buffer | 地址空间：GM<br />数据类型：与src相同 | 有效起始地址须按元素字节数对齐，秩和逻辑形状须与src相同。 | 必填 |

本接口在`tla.scope.vector()`内、向量函数区域外调用。

以`src`的起始地址和布局为准，按 {ref}`UB容量和行距规则 <tla-load-gm-to-ub>`预留空间。

### `tla.store_ub_to_gm`调用示例

前提：`input_ptr`、`output_ptr`均指向连续的64个float32元素，使用`(2, 32)`布局。

```python
@tla.jit
def copy_via_ub_kernel(input_ptr, output_ptr):
    with tla.scope.vector():
        tile_ub = tla.alloc((2, 32), tl.float32)
        tla.load_gm_to_ub(tla.view(input_ptr, (2, 32)), tile_ub)
        tla.store_ub_to_gm(tile_ub, tla.view(output_ptr, (2, 32)))
```

## tla.load_gm_to_l1

签名：`tla.load_gm_to_l1(src, dst, params=None)`

返回：None。将GM中的矩阵装载到L1，供后续矩阵运算使用。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源矩阵 | tla.buffer | GM；float16 / bfloat16 / float32 | 二维矩阵，末维连续；行间距不小于列数，访问范围不得越界。float32的有效起始地址（含视图偏移）、行间距及每行搬运宽度均须按32B对齐，即行间距和每行元素数为8的整数倍。 | 必填 |
| `dst` | 目标矩阵 | tla.buffer | L1；与src类型相同 | 连续分块存放；以`C = 32 / sizeof(dtype)`计，逻辑`(M,N)`对应形状`(N/C,M/16,16,C)`；float32的有效起始地址（含视图偏移）须按32B对齐。 | 必填 |
| `params` | 搬运配置 | tla.LoadGM2L1Params / None | 下列字段 | None使用默认配置。 | None |
| `params.l2_cache_ctrl` | MTE2缓存模式 | 编译期int或None | 目标支持的原生模式，包括`0`至`4` | `None`省略属性，后端使用mode `0`；显式模式原样传递。 | None |
| `params.mode` | 搬运模式 | tla.LoadGM2L1Mode | `ENABLE_ND2NZ` | 当前仅支持ND→NZ。 | `ENABLE_ND2NZ` |

### `tla.load_gm_to_l1`约束

- 长度：M为16的正整数倍，N为C的正整数倍；M、N均不超过65535个元素。因此M最大为65520；N最大为`floor(65535/C) × C`；
- 分块：基本块为`(16,C)`；例如float16的C=16，float32的C=8。类型不同时不能直接沿用相同的分块形状；
- 容量：目标总字节数`M × N × sizeof(dtype)`不得超过实际分配及可用L1空间；维度上限不代表最大矩阵可整体放入L1；
- 地址：源偏移、行间距与目标分块须描述同一逻辑矩阵，访问不得越界；
- 转换：当前唯一支持的搬运模式为ND→NZ。不改变元素类型，不提供反向转换、其他重排格式或非对齐尾块填充；
- 同步：装载完成后才能由矩阵运算读取；复用L1缓冲区前须保证先前消费者完成。

### `tla.load_gm_to_l1`调用示例

```python
@tla.jit
def load_matrix_to_l1_kernel(input_gm, matrix_l1):
    with tla.scope.cube():
        tla.load_gm_to_l1(input_gm, matrix_l1)
```

## tla.copy_ub_to_l1

签名：`tla.copy_ub_to_l1(src, dst)`

返回：None。将源缓冲区中的元素复制到目标缓冲区，不改变元素值或顺序。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `src` | 源缓冲区 | tla.buffer | UB；float16 / bfloat16 / float32 | 末维连续；有效起始地址、每行字节数及行间距按32B对齐。带行间距的二维搬运中，行间距不小于每行元素数，且不超过`floor(65535 / A) × A`个元素，其中`A = 32 / sizeof(dtype)`。 | 必填 |
| `dst` | 目标缓冲区 | tla.buffer | L1；类型与src相同 | 形状与src相容；有效起始地址、每行字节数及行间距按32B对齐。带行间距的二维搬运中，行间距限制同src。 | 必填 |

### `tla.copy_ub_to_l1`约束

- 地址：有效起始地址包含视图偏移；源、目的访问范围均不得超出各自分配；
- 长度：每行元素数须为`32 / sizeof(dtype)`的整数倍，例如float16为16、float32为8；带行间距的二维搬运，行数不超过8189；
- 步长：源、目的行间距须为`32 / sizeof(dtype)`的整数倍，且不小于每行元素数；
- 容量：含行间距的源、目的访问跨度分别不得超过实际可用UB、L1空间；不能仅按有效元素总数判断；
- 同步：多个AIV写共享L1时，目的范围不得重叠；AIV写入后供AIC读取前须建立跨核同步；
- 填充：不提供`pad_mode`、`pad_value`，不自动补齐非对齐数据。

### `tla.copy_ub_to_l1`调用示例

```python
@tla.jit
def copy_tile_to_l1_kernel(input_ub, output_l1):
    with tla.scope.vector():
        tla.copy_ub_to_l1(input_ub, output_l1)
```
