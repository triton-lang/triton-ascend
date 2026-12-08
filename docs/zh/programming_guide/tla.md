# TLA 亲和编程指南

TLA（Triton Language for Ascend）是 Triton Ascend 面向昇腾 NPU 的硬件亲和编程接口。内核开发者可以显式选择 Vector 或 Cube 执行域、分配片上缓冲区、安排数据搬运，并指定两个核之间的数据依赖。它适用于需要控制片上布局、SIMD 寄存器运算或 Vector/Cube 数据交接的算子。本指南中的硬件约束以 Ascend 950（RegBase）为例。

本指南发布的接口详细见 {doc}`../python-api/tla`。

```python
import triton.language as tl
from triton.language.extra import tla
```

用 `@tla.jit` 声明内核，在主机上使用 `kernel[grid](...)` 启动。内核可以复用 Triton 的标量数据类型，以及 `tla.constexpr`、`tla.program_id` 和循环迭代器。与以 Triton 张量描述块计算的编程方式相比，TLA 内核通过显式缓冲区和搬运接口表达数据放置，通过 SIMD 寄存器接口表达逐 lane 运算。

## 数据与执行域

| 对象或区域 | 作用 |
| --- | --- |
| `tla.buffer` | 带 dtype、地址空间、形状、元素步长和偏移的内存视图。`tla.view` 包装 GM 指针，`tla.alloc` 分配 UB、L1 或 L0C 缓冲区。`subview` 和 `reshape` 产生共享存储的视图。 |
| `tla.vector` | 带 dtype 和 lane 数的一维 SIMD 寄存器值。`vlds` 从 UB 地址加载，`vsts` 将结果写回 UB。单个常规寄存器为 2048 位，因此可容纳 64 个 float32 元素。 |
| `with tla.scope.vector():` | 标记 Vector 核（AIV）区域，承载 GM↔UB 搬运、标量控制流及嵌套的 SIMD 区域。 |
| `with tla.scope.simd():` | 标记 AIV 的 SIMD 向量函数（VF）。通过 `buf[i, ...]` 为 `vlds` 和 `vsts` 提供 UB 地址，寄存器值可用于 `vadd` 等运算。 |
| `with tla.scope.cube():` | 标记 Cube 核（AIC）区域，承载 GM→L1 搬运、矩阵乘加及 Fixpipe 写出。 |

## 数据流与同步

GM 是设备全局内存，UB（Unified Buffer）是 Vector 核使用的片上缓冲区。L1 存放 Cube 的输入 tile，L0C 存放矩阵乘加的累加结果。

```text
Vector  GM → UB → SIMD 寄存器 → UB → GM
Cube    GM (ND) → L1 (NZ) → 矩阵乘加 → L0C (NZ)
                                       ↓ Fixpipe
                             指定 AIV 子块的 UB → SIMD 或 GM
```

ND 表示常规二维矩阵布局，NZ 表示按块排列的物理布局。`load_gm_to_l1` 执行 ND→NZ，`copy_l0c_to_ub` 的 `NZ2ND` 模式把累加结果转换回行主序。反向交接可用 `copy_ub_to_l1`，源和目的需要预先具有相容布局。

执行域负责选择核类型。跨核交接时，在生产者完成搬运的流水线上调用 `block_set_flag`，在消费者使用缓冲区前匹配 `block_wait_flag`。Fixpipe 选择单个 AIV 时，Vector 区域可通过 `sub_block_id` 识别持有数据的子块。{doc}`../python-api/tla/cube`

## 示例：按块向量加法

此内核为每个程序实例处理连续的 64 个 float32 元素。输入长度固定为 1024，16 个程序实例覆盖全部数据。每块正好占一个 SIMD 寄存器和 256 字节 UB 空间（每个缓冲区），因此可以执行完整寄存器加载与写回。

```python
import torch
import torch_npu
import triton.language as tl
from triton.language.extra import tla


@tla.jit
def add_kernel(left_ptr, right_ptr, output_ptr, BLOCK_SIZE: tla.constexpr):
    block_offset = tla.program_id(0) * BLOCK_SIZE
    with tla.scope.vector():
        left_ub = tla.alloc((BLOCK_SIZE,), tl.float32)
        right_ub = tla.alloc((BLOCK_SIZE,), tl.float32)
        sum_ub = tla.alloc((BLOCK_SIZE,), tl.float32)
        tla.load_gm_to_ub(tla.view(left_ptr, (BLOCK_SIZE,), offsets=(block_offset,)), left_ub)
        tla.load_gm_to_ub(tla.view(right_ptr, (BLOCK_SIZE,), offsets=(block_offset,)), right_ub)
        with tla.scope.simd():
            left_values = tla.simd.vlds(left_ub[0])
            right_values = tla.simd.vlds(right_ub[0])
            sum_values = tla.simd.vadd(left_values, right_values)
            tla.simd.vsts(sum_ub[0], sum_values)
        tla.store_ub_to_gm(sum_ub, tla.view(output_ptr, (BLOCK_SIZE,), offsets=(block_offset,)))


left_input = torch.randn(1024, dtype=torch.float32, device="npu")
right_input = torch.randn_like(left_input)
output = torch.empty_like(left_input)
add_kernel[(16,)](left_input, right_input, output, BLOCK_SIZE=64)
torch.testing.assert_close(output, left_input + right_input)
```

形状、数据类型、对齐要求、掩码与同步配置见 {doc}`../python-api/tla`。
