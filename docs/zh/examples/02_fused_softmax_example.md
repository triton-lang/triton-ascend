# 融合Softmax（Fused Softmax）

本示例将逐行 Softmax 的最大值与求和规约（沿列合并为每行一个值）、取指数和归一化合成一次内核调用，减少中间结果在全局内存中的往返。下面先用 PyTorch 写出参考实现，再比较融合内核的输出。

## 原生PyTorch逐行进行Softmax计算

```python
import torch
import torch_npu

import triton
import triton.language as tl

def naive_softmax(x):
    """
    Subtract the maximum to avoid overflow. This shift leaves softmax unchanged.
    """
    # Read M*N elements and write M elements.
    x_max = x.max(dim=1)[0]
    # Read M*N + M elements and write M*N elements.
    z = x - x_max[:, None]
    # Read M*N elements and write M*N elements.
    numerator = torch.exp(z)
    # Read M*N elements and write M elements.
    denominator = numerator.sum(dim=1)
    # Read M*N + M elements and write M*N elements.
    ret = numerator / denominator[:, None]
    # Total: read 5*M*N + 2*M elements and write 3*M*N + 2*M elements.
    return ret
```

## 内核融合的目的

当在PyTorch中以原生方式实现时，计算`y=naive_softmax(x)`需要从DRAM中读取5MN+2M个元素，并写回3MN+2M个元素。显然这是非常低效的；我们更希望使用一个自定义的“融合”内核，它只需读取一次x，并在芯片上完成所有必要的计算。
这样一来只需读取和写回2MN个元素，因此我们可以期望理论上的加速比大约为4倍（即 (8MN+4M)/2MN）。

`torch.jit.script`旨在自动执行这种“内核融合”，但它仍然远未达到理想状态。

## 计算内核

softmax内核工作原理如下：每个内核程序实例（program）以程序数量为步长加载输入矩阵X的一组行数据，执行归一化处理后，将结果写入输出矩阵Y。
注意：Triton的一个重要限制是每个块必须包含2的幂个元素，因此，如果我们要处理任意可能的输入形状，需要在内部“填充”每一行，并确保内存操作正确性。

```python
@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    # Input and output are row-major matrices. Both row strides are measured in elements.
    # BLOCK_SIZE covers a full row. Fill unused lanes with negative infinity so they do not affect the reductions.
    # First row assigned to this program.
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step):
        # The row stride is the number of elements to advance to the next row.
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # Choose a power-of-two block large enough
        # to hold the entire row.
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, masking any lanes beyond n_cols.
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # Subtract the maximum for numerical stability.
        row_minus_max = row - tl.max(row, axis=0)
        # Triton's exponential is fast and approximate.
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write the result back to DRAM.
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)
```

可创建一个辅助函数，该函数能够将内核及其元参数加入执行队列，以处理任意给定的输入张量。

```python
kernels = {}

def softmax(x):
    n_rows, n_cols = x.shape

    # Use the smallest power of two that can hold all columns of x.
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    # Allocate the output tensor.
    y = torch.empty_like(x)

    # Cache the kernel and program count by BLOCK_SIZE to avoid recompiling for the same block size.
    kernel, num_programs = kernels.get(BLOCK_SIZE, (None, 0))
    if kernel is None:
        num_programs = 32  # Start with 32 programs and limit the launch to the number of rows.
        kernel = softmax_kernel
        kernels[BLOCK_SIZE] = (kernel, num_programs)

    num_programs = min(num_programs, n_rows)

    kernel[(num_programs, 1, 1)](
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE
    )
    return y
```

## 单元测试

需要在一个具有不规则行和列数的矩阵上测试处理好的内核，此举可以验证Padding机制是否起作用。

```python
torch.manual_seed(0)    # Set the random seed for reproducible inputs.
x = torch.randn(1823, 781, device='npu')
y_triton = softmax(x)
y_torch = torch.softmax(x, axis=1)
assert torch.allclose(y_triton, y_torch), (y_triton, y_torch)
print(y_triton)
print(y_torch)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(y_triton-y_torch))}')
```

## 输出结果

```output
tensor([[0.0002, 0.0017, 0.0009,  ..., 0.0009, 0.0013, 0.0073],
        [0.0001, 0.0004, 0.0006,  ..., 0.0006, 0.0004, 0.0003],
        [0.0007, 0.0002, 0.0006,  ..., 0.0011, 0.0004, 0.0039],
        ...,
        [0.0021, 0.0002, 0.0015,  ..., 0.0012, 0.0014, 0.0022],
        [0.0003, 0.0002, 0.0007,  ..., 0.0005, 0.0006, 0.0007],
        [0.0034, 0.0014, 0.0005,  ..., 0.0007, 0.0016, 0.0028]],
       device='npu:0')
tensor([[0.0002, 0.0017, 0.0009,  ..., 0.0009, 0.0013, 0.0073],
        [0.0001, 0.0004, 0.0006,  ..., 0.0006, 0.0004, 0.0003],
        [0.0007, 0.0002, 0.0006,  ..., 0.0011, 0.0004, 0.0039],
        ...,
        [0.0021, 0.0002, 0.0015,  ..., 0.0012, 0.0014, 0.0022],
        [0.0003, 0.0002, 0.0007,  ..., 0.0005, 0.0006, 0.0007],
        [0.0034, 0.0014, 0.0005,  ..., 0.0007, 0.0016, 0.0028]],
       device='npu:0')
The maximum difference between torch and triton is 1.4901161193847656e-08
```

"The maximum difference between torch and triton is 1.4901161193847656e-08" 表示Triton和PyTorch的输出结果非常接近，肉眼不可区分。
