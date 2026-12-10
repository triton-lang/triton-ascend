# Triton Ascend max_autotune使用指南

本文档介绍Triton Ascend max_autotune装饰器的使用方法，包括其与`@triton.autotune`的区别、不同kernel_type调优参数的选取、笛卡尔积展开逻辑及使用注意事项，适用于已熟悉Triton Ascend自动调优机制、希望减少手工枚举配置的用户。

## 文档定位

本文面向已经熟悉Triton Ascend自动调优机制的用户，介绍`max_autotune`装饰器的高级用法：

- `max_autotune`与标准`@triton.autotune`的区别与联系；
- 如何利用笛卡尔积展开机制批量生成候选配置；
- 不同`kernel_type`支持的调优参数及其适用场景；
- 何时选择`max_autotune`而非手写配置列表。

## 快速上手

`max_autotune`是`@triton.autotune`的扩展版装饰器，它允许在自动调优前将每个基础配置与额外的调优参数进行笛卡尔积展开，从而大幅减少用户需要手工枚举的配置数量。

### 1. 基本用法

```python
import triton
import triton.language as tl
from triton.backends.ascend.runtime import max_autotune


@max_autotune(
    configs=[
        triton.Config(kwargs={'BLOCK_M': 128, 'BLOCK_N': 128}, num_stages=2),
        triton.Config(kwargs={'BLOCK_M': 64, 'BLOCK_N': 256}, num_stages=2),
    ],
    key=["M", "N"],
    kernel_type="mixcv",
    # Supply each additional tuning parameter as a list.
    enable_hivm_auto_cv_balance=[True, False],
    tile_mix_vector_loop=[2, 4],
)
@triton.jit
def kernel(
    a_ptr,
    b_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr
):
    ...
```

上述配置展开后的等效配置数量为：

- 基础配置：2个；
- 用户提供的调优参数：`enable_hivm_auto_cv_balance`（2种）、`tile_mix_vector_loop`（2种）；
- 使用默认值的参数：`set_workspace_multibuffer`（2种）、`tile_mix_cube_loop`（2种）、其他参数各1种。

总配置数量：`2 × 2 × 2 × 2 × 2 = 32`个配置。

> 注：`kernel_type="mixcv"`支持的参数较多，未显式提供的参数会使用默认值参与展开。如果希望某个参数不参与展开，可在基础`Config`的`kwargs`中固定其值。
>
> 注意：在上例中，如果基础配置省略`num_stages`，`triton.Config`会使用默认值`3`，超出`max_autotune`允许的范围。可以像上例一样设置`num_stages=2`，也可以在装饰器中传入`num_stages=[1, 2]`覆盖基础配置。

### 2. `max_autotune`与`@triton.autotune`的关系

`max_autotune`本质上是先调用`get_max_configs`对基础配置进行展开，然后将展开后的配置列表传递给标准的`@triton.autotune`。因此：

- `max_autotune`会把`key`、`prune_configs_by`、`reset_to_zero`等共用参数传给`@triton.autotune`；
- `max_autotune`通过`kernel_type`和`**tuning_params`展开候选配置。对于混合Cube/Vector算子，`max_autotune`使用`kernel_type="mixcv"`。在`@triton.autotune`中显式指定同类算子的自动分块提示时，使用`hints={"kernel_type": "mix"}`；
- 最终仍然是`@triton.autotune`完成benchmark、选优和缓存。

### 3. 必须导入Ascend backend扩展

与使用`configs=[]`自动生成候选分块参数一样，`max_autotune`需要Ascend backend扩展支持。`max_autotune`需要从Ascend backend模块单独导入：

```python
from triton.backends.ascend.runtime import max_autotune
```

## Kernel类型与支持的参数

`max_autotune`通过`kernel_type`参数区分不同类型的算子，每种类型支持不同的调优参数集合。

### 参数支持矩阵

| 参数 | cube | mixcv | vector | 默认值 | 有效值 | 说明 |
|------|:----:|:---:|:------:|--------|--------|------|
| `num_stages` | ✅ | ✅ | ✅ | `[2]` | `[1, 2]` | 自动多缓冲开关（1关闭，2开启） |
| `multibuffer_mode` | ✅ | ✅ | ✅ | 未设置 | 字典列表，如`[{"gm": 4, "l1": 2, "l0c": 1, "ub": 2}]` | 分别指定各存储层级的缓冲区数量。调优此参数时，基础`Config`设置`num_stages=None`，装饰器中省略`num_stages`。 |
| `unit_flag` | ✅ | ✅ | ❌ | `[False]` | 布尔列表 | Cube搬出相关同步优化项 |
| `limit_auto_multi_buffer_of_local_buffer` | ✅ | ✅ | ❌ | `["no-l0c"]` | `["no-limit", "no-l0c"]` | 配置local buffer自动multi-buffer的scope |
| `limit_auto_multi_buffer_only_for_local_buffer` | ❌ | ✅ | ❌ | `[False]` | 布尔列表 | 限制自动multi-buffer只作用于local buffer |
| `set_workspace_multibuffer` | ❌ | ✅ | ❌ | `[2, 4]` | `[2, 4]` | 配置Workspace multi-buffer档位 |
| `enable_hivm_auto_cv_balance` | ❌ | ✅ | ❌ | `[True]` | 布尔列表 | 启用或禁用自动CV balance |
| `tile_mix_vector_loop` | ❌ | ✅ | ❌ | `[2, 4]` | `[2, 4, 8]` | 配置Vector loop的切分份数 |
| `tile_mix_cube_loop` | ❌ | ✅ | ❌ | `[2, 4]` | `[2, 4, 8]` | 配置Cube loop的切分份数 |
| `enable_ubuf_saving` | ❌ | ✅ | ✅ | `[True]` | 布尔列表 | 是否启用ubuf节省 |

> 注：表中✅表示支持，❌表示不支持。

### Kernel类型说明

- **cube**：纯cube（矩阵乘法类）算子，支持`num_stages`、`multibuffer_mode`、`unit_flag`和`limit_auto_multi_buffer_of_local_buffer`；
- **vector**：纯向量算子，支持`num_stages`、`multibuffer_mode`和`enable_ubuf_saving`；
- **mixcv**：混合cube+vector算子（默认类型），支持最完整的调优参数集合。

## 参数值优先级与展开逻辑

### 参数值优先级

调优参数的值按以下优先级确定：

1. **tuning_params参数**（最高优先级）：通过`**tuning_params`传递的候选值列表；
2. **基础配置中的值**：如果基础`Config`的`kwargs`中已存在该参数，则固定为该值（转换为单元素列表）；
3. **默认值**（最低优先级）：从内部默认值表获取。

### 展开示例

假设有以下配置：

```python
@max_autotune(
    configs=[triton.Config(kwargs={'BLOCK_M': 128}, num_stages=2)],
    key=["M", "N"],
    kernel_type="vector",
    num_stages=[1, 2],
)
@triton.jit
def kernel(...):
    ...
```

展开过程：

1. 本例使用`kernel_type="vector"`支持的`num_stages`和`enable_ubuf_saving`；
2. `num_stages`在`tuning_params`中提供`[1, 2]`，优先级最高；
3. `enable_ubuf_saving`未提供，使用默认值`[True]`；
4. 笛卡尔积展开后得到2个配置。

展开结果等效于：

```python
configs=[
    triton.Config(kwargs={'BLOCK_M': 128, 'enable_ubuf_saving': True}, num_stages=1),
    triton.Config(kwargs={'BLOCK_M': 128, 'enable_ubuf_saving': True}, num_stages=2),
]
```

### 基础配置中的固定参数

如果希望某个调优参数不参与展开，可以在基础配置中直接固定：

```python
@max_autotune(
    configs=[
        triton.Config(kwargs={'BLOCK_M': 128, 'enable_ubuf_saving': False}),
    ],
    key=["M", "N"],
    kernel_type="vector",
    num_stages=[1, 2],
    # The base config fixes enable_ubuf_saving at False, overriding the default [True].
)
@triton.jit
def kernel(...):
    ...
```

## 使用注意事项

### 1. 不支持的参数会被忽略

如果通过`tuning_params`传递了当前`kernel_type`不支持的参数，会产生警告并忽略该参数：

```python
# The vector kernel type does not support tile_mix_vector_loop.
@max_autotune(
    configs=[...],
    key=["M"],
    kernel_type="vector",
    tile_mix_vector_loop=[2, 4],  # This parameter is ignored with a warning.
)
@triton.jit
def kernel(...):
    ...
```

### 2. 参数值必须是列表

`tuning_params`中的每个值必须是列表或元组，且不能为空：

```python
# Valid list of candidate values
enable_hivm_auto_cv_balance=[True, False]

# Invalid scalar value
enable_hivm_auto_cv_balance=True  # Validation fails.
```

### 3. 配置数量增长

展开后的配置数量等于：
基础配置数量 × Π（每个`tuning_params`中的列表长度）

例如，2个基础配置 × 3个参数（列表长度分别为2、3、2）= 24个展开配置。

过多的配置会增加首次调优时间，建议根据实际需要合理控制参数空间。

### 4. 与`configs=[]`的区别

`max_autotune`与`@triton.autotune(configs=[], ...)`是两种不同的自动调优策略：

| 特性 | `max_autotune` | `@triton.autotune(configs=[])` |
|------|----------------|--------------------------------|
| Tiling参数生成 | 需要用户在基础配置中指定 | Ascend backend自动生成 |
| 编译参数调优 | 支持通过`tuning_params`展开 | 通过`hints`参数传入 |
| 适用场景 | 明确知道Tiling参数空间，需要调优编译参数 | 希望Tiling参数也自动生成 |

## 进阶用法

### 1. 结合多个调优参数

对于混合类型算子（`kernel_type="mixcv"`），可以同时调优多个参数：

```python
@max_autotune(
    configs=[
        triton.Config(kwargs={'BLOCK_M': 64, 'BLOCK_N': 64}),
        triton.Config(kwargs={'BLOCK_M': 128, 'BLOCK_N': 128}),
    ],
    key=["M", "N", "K"],
    kernel_type="mixcv",
    num_stages=[1, 2],
    enable_hivm_auto_cv_balance=[True, False],
    tile_mix_vector_loop=[2, 4, 8],
    tile_mix_cube_loop=[2, 4],
)
@triton.jit
def mixed_kernel(...):
    ...
```

展开后配置数量计算：

- 基础配置：2个
- 用户提供的参数：`num_stages`（2）、`enable_hivm_auto_cv_balance`（2）、`tile_mix_vector_loop`（3）、`tile_mix_cube_loop`（2）
- 使用默认值的参数：`set_workspace_multibuffer`（默认`[2, 4]` → 2）、其他参数各1

总配置数量：`2 × 2 × 2 × 2 × 3 × 2 = 96`个配置。

### 2. 针对cube类型算子的调优

cube类型算子（如纯矩阵乘法）支持的参数较少：

```python
@max_autotune(
    configs=[
        triton.Config(kwargs={'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32}),
    ],
    key=["M", "N", "K"],
    kernel_type="cube",
    num_stages=[1, 2],
    unit_flag=[True, False],
    limit_auto_multi_buffer_of_local_buffer=["no-limit", "no-l0c"],
)
@triton.jit
def matmul_kernel(...):
    ...
```

### 3. 针对向量算子的调优

向量算子支持最少的调优参数：

```python
@max_autotune(
    configs=[
        triton.Config(kwargs={'BLOCK_SIZE': 1024}),
        triton.Config(kwargs={'BLOCK_SIZE': 2048}),
    ],
    key=["N"],
    kernel_type="vector",
    num_stages=[1, 2],
    enable_ubuf_saving=[True, False],
)
@triton.jit
def vector_kernel(...):
    ...
```

## 小结

`max_autotune`是Triton Ascend提供的高级自动调优工具，适合以下场景：

1. 已知Tiling参数空间，希望减少手工枚举配置的工作量；
2. 需要联合调优多个Ascend编译参数（如`num_stages`、`enable_hivm_auto_cv_balance`等）；
3. 希望通过笛卡尔积方式批量生成候选配置。

`max_autotune`的核心价值在于：用少量基础配置 + 调优参数空间描述，自动展开出完整的候选配置集合，兼顾了灵活性与便利性。
