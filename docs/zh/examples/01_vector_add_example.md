# 向量相加（Vector Addition）

本文档介绍使用Triton实现向量相加的完整流程，涵盖计算内核编写、辅助函数封装与结果验证，适用于需要了解Triton基本编程模式的开发者。
在此过程中，你会学习到：

- Triton的基本编程模式。
- 用于定义Triton内核的`triton.jit`装饰器（decorator）。

## 定义计算内核

```python
import torch
import torch_npu

import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr,  # Pointer to the first input vector.
               y_ptr,  # Pointer to the second input vector.
               output_ptr,  # Pointer to the output vector.
               n_elements,  # Number of elements in each vector.
               BLOCK_SIZE: tl.constexpr,  # Number of elements per program; must be a power of two.
               # constexpr makes BLOCK_SIZE a compile-time constant.
               ):
    # Each program computes a different block of the vector.
    pid = tl.program_id(axis=0)  # The launch grid is one-dimensional, so use axis 0.
    # Compute the input offsets for this program.
    # For 256 elements and a block size of 64, the four programs cover [0:64], [64:128], [128:192], and [192:256].
    # offsets contains element indices relative to the start of the vector.
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # Mask out elements past the end of the vector.
    mask = offsets < n_elements
    # Load x and y from DRAM, masking any unused lanes in the final block.
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    # Write x + y back to DRAM.
    tl.store(output_ptr + offsets, output, mask=mask)
```

创建一个辅助函数用于：

- 生成z张量；
- 设置启动网格和块大小，然后调用上述内核。

```python
def add(x: torch.Tensor, y: torch.Tensor):
    # Allocate the output tensor before launching the kernel.
    z = torch.empty_like(x)
    n_elements = z.numel()
    # The launch grid specifies the number of kernel instances.
    # It can be a tuple of integers or a callable that maps the kernel metadata to a tuple.
    # Use a one-dimensional grid with one program per block.
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    # NOTE:
    #  - Each torch.Tensor is implicitly converted to a pointer to its first element.
    #  - Index the triton.jit function with the launch grid to obtain a callable NPU kernel.
    #  - Pass the meta-parameters as keyword arguments.
    add_kernel[grid](x, y, z, n_elements, BLOCK_SIZE=1024)
    # Return the output tensor z.
    return z
```

## 运行与验证

使用上述函数计算两个 `torch.tensor` 对象的逐元素和，并测试其正确性：

```python
torch.manual_seed(0)
size = 98432  # Choose a length that is not a multiple of the block size to exercise the tail mask.
x = torch.rand(size, device='npu')
y = torch.rand(size, device='npu')
output_torch = x + y
output_triton = add(x, y)
print(output_torch)
print(output_triton)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')
```

## 输出结果

```output
tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
```

"The maximum difference between torch and triton is 0.0" 表示Triton和PyTorch的输出结果一致。
