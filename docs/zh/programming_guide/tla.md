# TLA亲和编程指南

TLA（Triton Language for Ascend）是Triton Ascend面向昇腾NPU的硬件亲和编程接口。内核开发者可以显式选择Vector或Cube执行域、分配片上缓冲区、安排数据搬运，并指定两个核之间的数据依赖。它适用于需要控制片上布局、SIMD寄存器运算或Vector/Cube数据交接的算子。本指南中的硬件约束以Ascend 950（RegBase）为例。

本指南发布的接口详细见 {doc}`../python-api/tla`。

```python
import triton.language as tl
from triton.language.extra import tla
```

用`@tla.jit`声明内核，在主机上使用`kernel[grid](...)`启动。内核可以复用Triton的标量数据类型，以及`tla.constexpr`、`tla.program_id`和循环迭代器。与以Triton张量描述块计算的编程方式相比，TLA内核通过显式缓冲区和搬运接口表达数据放置，通过SIMD寄存器接口表达逐lane运算。

## 数据与执行域

| 对象或区域 | 作用 |
| --- | --- |
| `tla.buffer` | 带dtype、地址空间、形状、元素步长和偏移的内存视图。`tla.view`包装GM指针，`tla.alloc`分配UB、L1或L0C缓冲区。`subview`和`reshape`产生共享存储的视图。 |
| `tla.vector` | 带dtype和lane数的一维SIMD寄存器值。`vlds`从UB地址加载，`vsts`将结果写回UB。单个常规寄存器为2048位，因此可容纳64个float32元素。 |
| `with tla.scope.vector():` | 标记Vector核（AIV）区域，承载GM↔UB搬运、标量控制流及嵌套的SIMD区域。 |
| `with tla.scope.simd():` | 标记AIV的SIMD向量函数（VF）。通过`buf[i, ...]`为`vlds`和`vsts`提供UB地址，寄存器值可用于`vadd`等运算。 |
| `with tla.scope.cube():` | 标记Cube核（AIC）区域，承载GM→L1搬运、矩阵乘加及Fixpipe写出。 |

## 数据流与同步

GM是设备全局内存，UB（Unified Buffer）是Vector核使用的片上缓冲区。L1存放Cube的输入tile，L0C存放矩阵乘加的累加结果。

```text
Vector  GM → UB → SIMD 寄存器 → UB → GM
Cube    GM (ND) → L1 (NZ) → 矩阵乘加 → L0C (NZ)
                                       ↓ Fixpipe
                             指定 AIV 子块的 UB → SIMD 或 GM
```

ND表示常规二维矩阵布局，NZ表示按块排列的物理布局。`load_gm_to_l1`执行ND→NZ，`copy_l0c_to_ub`的`NZ2ND`模式把累加结果转换回行主序。反向交接可用`copy_ub_to_l1`，源和目的需要预先具有相容布局。

执行域负责选择核类型。跨核交接时，在生产者完成搬运的流水线上调用`block_set_flag`，在消费者使用缓冲区前匹配`block_wait_flag`。Fixpipe选择单个AIV时，Vector区域可通过`sub_block_id`识别持有数据的子块。{doc}`../python-api/tla/cube`

## 示例：按块向量加法

此内核为每个程序实例处理连续的64个float32元素。输入长度固定为1024，16个程序实例覆盖全部数据。每块正好占一个SIMD寄存器和256字节UB空间（每个缓冲区），因此可以执行完整寄存器加载与写回。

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
