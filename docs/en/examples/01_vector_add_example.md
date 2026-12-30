# Vector Addition

In this section, you will use Triton to write a simple vector addition program.
In this process, you will learn:

- The basic programming model of Triton.
- The `triton.jit` decorator used to define Triton kernels.

## Compute Kernel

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

Create a helper function to:

- Generate the z tensor;
- Enqueue the above kernel with the appropriate grid/block sizes.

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

## Run and Verify

Use the above function to compute the element-wise sum of two `torch.Tensor` objects and test its correctness:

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

## Output

```output
tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
```

"The maximum difference between torch and triton is 0.0" indicates that the output results of Triton and PyTorch are the same.
