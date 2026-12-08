# 编程模型与执行域

完整内核及主机启动方式见 {doc}`../../programming_guide/tla`。

## tla.jit

签名：`tla.jit(fn=None, **kwargs)`

返回：装饰后的 TLA JIT 函数。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `fn` | 要装饰的 Python 函数 | Python callable 或 None | 可编译的 Python 函数 / None | 允许 @tla.jit 或 @tla.jit(...)。 | None |
| `**kwargs` | 传给 `TLAJITFunction` 的 JIT 选项 | 标识符到值的关键字参数 | `TLAJITFunction` 继承的 JIT 选项 | 例如 `debug`、`noinline`。非法选项沿用 Triton JIT 检查。 | 可省略 |

### `tla.jit` 调用示例

```python
@tla.jit
def copy_tile_kernel(input_ptr, output_ptr):
    with tla.scope.vector():
        tile_ub = tla.alloc((64,), tl.float32)
        tla.load_gm_to_ub(tla.view(input_ptr, (64,)), tile_ub)
        tla.store_ub_to_gm(tile_ub, tla.view(output_ptr, (64,)))
```

## tla.constexpr

签名：`tla.constexpr(value)`

返回：用于表示编译期值的类型，可用于内核参数标注。

`tla.constexpr` 与 `tl.constexpr` 是同一编译期值类型。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `value` | 编译期值 | Python 对象 | 具体范围由使用该值的表达式决定 | 不作为设备运行时 SSA 参数。 | 必填 |

### `tla.constexpr` 调用示例

```python
@tla.jit
def allocate_tile_kernel(TILE_SIZE: tla.constexpr):
    tile_ub = tla.alloc((TILE_SIZE,), tl.float32)
```

## tla.program_id

签名：`tla.program_id(axis)`

返回：指定轴的程序实例编号，为 int32 标量 tl.tensor。

复用 `tl.program_id` 的轴语义。返回编号从 0 开始。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `axis` | launch 网格轴 | 编译期 int | 0 / 1 / 2 | TLA adapter 映射到对应 grid 参数。 | 必填 |

### `tla.program_id` 调用示例

```python
@tla.jit
def read_program_id_kernel():
    block_id = tla.program_id(0)
```

(tla-sub-block-id)=

## tla.sub_block_id

签名：`tla.sub_block_id()`

返回：当前 AIV 子块在所属 Cube 块内的索引，为 int64 标量 tl.tensor。

该接口读取当前 AIV 子块的编号，不接收参数，也不产生副作用。

约束：返回值为非负整数，从 0 开始，上界由运行时的 AIV 与 Cube 子块绑定关系决定，每个 Cube 块绑定两个 AIV 子块时取 0 或 1。同一子块内重复调用返回相同的值。结果可直接参与整数比较和地址计算，也可作为 tla.view、tla.subview 的偏移。TLA 不提供子块总数查询，调用方不得假定固定的子块数量。仓库现有用例均在 Vector 执行域内调用，Cube 执行域的取值未纳入当前规格。

### `tla.sub_block_id` 调用示例

前提：`product_ub` 为 16×32 fp16 的 UB 缓冲区，`output_ptr` 为同形状的 GM fp16 指针。本例的 Fixpipe 配置只写入子块 0 的 UB，因此只让子块 0 回写 GM。

```python
@tla.jit
def store_sub_block_output_kernel(product_ub, output_ptr):
    with tla.scope.vector():
        if tla.sub_block_id() == 0:
            tla.store_ub_to_gm(product_ub, tla.view(output_ptr, (16, 32)))
```

## tla.range

签名：`tla.range(arg1, arg2=None, step=None)`

返回：用于 `for` 语句的运行期循环迭代器，每轮迭代给出一个整数标量归纳变量。

与 `tl.range` 为同一对象。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `arg1` | 起始值，单参数时为结束值 | int / tla.constexpr | 编译期整数 | 只传一个参数时等价于 `tla.range(0, arg1)`。 | 必填 |
| `arg2` | 结束值（不含） | 同 `arg1` | 编译期整数 | — | None |
| `step` | 步长 | int / tla.constexpr | 非零编译期整数，可为负 | — | 1 |

约束：

- 上下界和步长必须为编译期整数。
- 循环保留到目标 IR，不展开。

### `tla.range` 调用示例

`input_ptr` 至少包含 9 个元素。

```python
@tla.jit
def load_strided_elements_kernel(input_ptr):
    for element_index in tla.range(1, 9, 2):
        element_value = tla.load_scalar(tla.view(input_ptr, (1,), offsets=(element_index,)))
```

## tla.static_range

签名：`tla.static_range(arg1, arg2=None, step=None)`

返回：用于 `for` 语句的编译期迭代器，每轮迭代的归纳变量为编译期整数。

与 `tl.static_range` 为同一对象。

| 参数名 | 参数含义 | 参数类型 | 合法参数范围 | 其他约束 | 默认值 |
| --- | --- | --- | --- | --- | --- |
| `arg1` | 起始值，单参数时为结束值 | int / tla.constexpr | 编译期整数 | 只传一个参数时等价于 `tla.static_range(0, arg1)`。 | 必填 |
| `arg2` | 结束值（不含） | int / tla.constexpr | 编译期整数 | — | None |
| `step` | 步长 | int / tla.constexpr | 非零编译期整数，可为负 | — | 1 |

约束：

- 三个参数都必须是编译期整数，传入运行时值会在前端断言失败。
- 循环在前端完全展开，IR 中不保留循环，迭代次数不宜过大。

### `tla.static_range` 调用示例

`input_ptr` 至少包含 5 个元素。

```python
@tla.jit
def load_unrolled_elements_kernel(input_ptr):
    for element_index in tla.static_range(4, 0, -2):
        element_value = tla.load_scalar(tla.view(input_ptr, (1,), offsets=(element_index,)))
```

## tla.scope.vector

签名：`tla.scope.vector()`

返回：无独立返回值。通过 with 声明内核区域。

将区域标记为 Vector 核模式，可在其内部声明 SIMD 区域。

### `tla.scope.vector` 调用示例

```python
@tla.jit
def load_vector_tile_kernel(input_ptr, tile_ub):
    with tla.scope.vector():
        tla.load_gm_to_ub(tla.view(input_ptr, (64,)), tile_ub)
```

## tla.scope.simd

签名：`tla.scope.simd()`

返回：无独立返回值。通过 with 声明内核区域。

将区域标记为 AIV SIMD 向量函数，供后端提取为独立的向量函数。本参考列出的 SIMD 访存和计算接口均在 `with tla.scope.simd():` 区域内调用；仅处于 `tla.scope.vector()` 区域不满足此要求。

### `tla.scope.simd` 调用示例

两个 UB 缓冲区均为连续 64 个 float32 元素。

```python
@tla.jit
def copy_simd_register_kernel(input_ub, output_ub):
    with tla.scope.simd():
        values = tla.simd.vlds(input_ub[0])
        tla.simd.vsts(output_ub[0], values, dist="NORM_B32")
```

## tla.scope.cube

签名：`tla.scope.cube()`

返回：无独立返回值。通过 with 声明内核区域。

将区域标记为 Cube 核模式。区域之间的跨核数据交接需要显式同步。

### `tla.scope.cube` 调用示例

```python
@tla.jit
def matmul_kernel(left_l1, right_l1, accumulator_l0c):
    with tla.scope.cube():
        tla.cube.mmad(left_l1, right_l1, accumulator_l0c, clear_accum=True)
```
