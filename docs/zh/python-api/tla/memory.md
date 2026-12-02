# 内存与数据搬运

以下 DMA 约束适用于 Ascend 950（RegBase）。缓冲区形状、步长和偏移均以元素计，涉及地址对齐或容量时再转换为字节。

## tla.alloc

`tla.alloc(shape, dtype, space=None)`

分配连续、行主序的片上缓冲区，返回 `tla.buffer`。`shape` 为非空的编译期正整数 tuple 或 list。`dtype` 为编译期 Triton dtype，具体可用类型由目标地址空间和后续操作决定。`space` 接受编译期 `tla.AddressSpace` 或对应字符串，缺省为 UB。本参考覆盖 UB、L1 和 L0C 的分配。读取前先初始化内容，L1 和 L0C 在 Cube 域内分配。GM 由主机提供，并通过 `tla.view` 包装。

例如 `tile = tla.alloc((16, 16), tl.float16, space="ub")`。

## tla.view

`tla.view(src, shape, strides=None, offsets=None)`

将标量 GM 指针 `src` 包装为 `tla.buffer`，继承指针的整字节整数或浮点元素类型。`shape` 为编译期正整数序列。`strides` 与结果同秩，各项为编译期正整数，缺省为行主序。`offsets` 与结果同秩，各项可为编译期整数或运行时整数标量，缺省为全零。有效地址按 `sum(offsets[i] * strides[i])` 个元素偏移计算。调用者负责保证访问范围在实际分配内。

例如 `tla.view(X, (16, 32), strides=(64, 1), offsets=(row, 0))` 创建带行间距的矩阵 tile。

## tla.subview

`tla.subview(src, offsets, sizes, strides=None)`

对 GM 或片上 `tla.buffer` 创建同秩切片，返回共享源存储、地址空间及 dtype 的 `tla.buffer`。`sizes` 为各维元素数，`strides` 为相对步长，两者均为编译期正整数序列，缺省相对步长为 1。结果各维步长为源步长与相对步长的乘积。`offsets` 为各维起点，接受编译期整数或运行时整数标量。静态越界会被拒绝，动态偏移的边界由调用者保证。

例如 `tile = tla.subview(ub, (0, 0), (2, 30))` 可从 `(2, 32)` 分配中取各行有效的 30 个元素。

## tla.reshape

`tla.reshape(src, shape)`

返回与源 `tla.buffer` 共享存储且继承 dtype、地址空间及偏移的新缓冲区视图。源须有静态形状和连续行主序步长。`shape` 为编译期正整数序列，元素总数须保持相等。源偏移可非零或为运行时值。

例如 `flat = tla.reshape(tile, (256,))` 将连续的 `(16, 16)` 缓冲区展平。

## tla.load_scalar

`tla.load_scalar(buf)`

从 GM 或 UB 的单元素 `tla.buffer` 读取一个同 dtype 的 Triton 标量。缓冲区各维大小均须在编译期为 1。支持 int8/16/32/64、uint8/16/32/64、float16、bfloat16、float32 和 float64。在 SIMD VF 外调用，动态偏移由调用者保证合法。

例如 `value = tla.load_scalar(tla.view(X, (1,), offsets=(index,)))`。

## tla.load_gm_to_ub

`tla.load_gm_to_ub(src, dst, params=None)`

在 Vector 域的 SIMD VF 外将 `src`（GM）搬到 `dst`（UB），更新目标并返回 `None`。两者为同秩、同逻辑形状、同 dtype 的 `tla.buffer`，该搬运不支持 float64。GM 有效地址按元素字节数对齐，UB 有效地址按 32 字节对齐。`params` 为编译期 `tla.LoadGM2UBParams` 或 `None`。其中 `l2_cache_ctrl` 缺省为 `None`，等同 `tla.L2CachePolicy.NORMAL_FV`（优先淘汰），也可选 `NORMAL_LV`（优先保留）。

GM↔UB 搬运按 UB 布局预留补齐空间。连续一维或紧密相接的二维数据，从视图起始地址起至少分配将有效字节总数向上对齐到 32 字节的空间。二维带行间距时，UB 每行连续，行距须是 32 字节的整数倍并能容纳一行，最后一行也要预留完整行距。GM→UB 可能写入补齐字节。

```python
with tla.scope.vector():
    ub = tla.alloc((2, 32), tl.float32)
    valid = tla.subview(ub, (0, 0), (2, 30))
    cache: tla.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.L2CachePolicy.NORMAL_LV)
    tla.load_gm_to_ub(tla.view(X, (2, 30)), valid, cache)
```

`X` 指向连续的 60 个 float32。UB 每行末尾预留 8 字节。

## tla.store_ub_to_gm

`tla.store_ub_to_gm(src, dst)`

在 Vector 域的 SIMD VF 外将 `src`（UB）写回 `dst`（GM），返回 `None`。两者为同秩、同逻辑形状、同 dtype 的 `tla.buffer`，该搬运不支持 float64。UB 起始地址按 32 字节对齐，GM 起始地址按元素字节数对齐。按 `load_gm_to_ub` 的 UB 容量和行距规则预留空间。

例如 `tla.store_ub_to_gm(valid, tla.view(Y, (2, 30)))` 将上例中的有效元素写入连续的 GM 输出。

## tla.load_gm_to_l1

`tla.load_gm_to_l1(src, dst, params=None)`

在 Cube 域将 GM 的二维 ND 矩阵转换为 L1 的 NZ 布局，写入 `dst` 并返回 `None`。

| 参数 | 类型和限制 |
| --- | --- |
| `src` | GM 缓冲区，逻辑形状 `(M, N)`，末维连续，行距至少为 `N`。元素类型为 float16、bfloat16 或 float32。float32 有效地址、行距及每行搬运宽度须按 32 字节对齐。 |
| `dst` | 与源同 dtype 的连续 L1 缓冲区。物理形状为 `(N // C, M // 16, 16, C)`，`C = 32 // sizeof(dtype)`。float32 的有效地址须按 32 字节对齐。 |
| `params` | 编译期 `tla.LoadGM2L1Params` 或 `None`。`mode` 为 `tla.LoadGM2L1Mode.ENABLE_ND2NZ`，也是默认值。`l2_cache_ctrl` 接受 `0..4`，缺省 `None` 由后端使用模式 0。 |

`M`、`N` 均须为正且不超过 65535，分别为 16 和 `C` 的整数倍。搬运覆盖完整块，访问范围和总字节数须符合实际分配及可用 L1 容量。复用 L1 空间前须保证前一个消费者完成。

```python
with tla.scope.cube():
    tile = tla.alloc((2, 1, 16, 16), tl.float16, space="l1")
    tla.load_gm_to_l1(tla.view(X, (16, 32)), tile)
```

## tla.copy_ub_to_l1

`tla.copy_ub_to_l1(src, dst)`

在 Vector 域将 `src`（UB）原样复制到 `dst`（L1），更新目标并返回 `None`。两者为同 dtype、物理布局相容、末维连续的 `tla.buffer`。dtype 为 float16、bfloat16 或 float32。源和目的的起始地址（含视图偏移）、行宽和行距均按 32 字节对齐。此路径保持现有元素顺序，也不会为非对齐数据自动补齐。

设 `A = 32 // sizeof(dtype)`。对带行间距的二维搬运，行数最多 8189，行距至少为每行元素数，且最多为 `(65535 // A) * A` 个元素。访问跨度须计入行间距。多个 AIV 写共享 L1 时，写入范围必须互不重叠，并在 AIC 读取前同步。

例如在 `with tla.scope.vector():` 内调用 `tla.copy_ub_to_l1(src_ub, dst_l1)`。完整交接见 {doc}`cube`。
