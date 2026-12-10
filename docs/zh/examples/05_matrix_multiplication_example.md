# 矩阵乘法（Matrix Multiplication）

本文档介绍使用Triton实现带偏置项矩阵乘法的内核，涵盖内核代码、测试辅助函数、参数化测试用例及运行输出结果，适用于在昇腾NPU上进行Triton算子开发的用户。

## 计算内核

以下Triton内核实现了一个带偏置项的矩阵乘法（Matrix Multiplication with Bias）：
计算公式为：

$$ \mathrm{output}[i, j] = \sum_{k} x[i, k] \cdot y[k, j] + z[i, j] $$

其中：

- `x` 的形状为 `(A, B)`
- `y` 的形状为 `(B, C)`
- `z`（偏置项）的形状为 `(A, C)`
- 输出 `output` 的形状为 `(A, C)`

该内核假设一个内核程序实例负责整个输出矩阵的计算，适用于小规模矩阵（A、B、C较小且能被当前block完全覆盖）。

```python
import pytest
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def triton_dot_2_Bias(
    output_ptr,   # Pointer to the output tensor of shape (A, C).
    x_ptr,        # Pointer to x of shape (A, B).
    y_ptr,        # Pointer to y of shape (B, C).
    z_ptr,        # Pointer to the bias tensor z of shape (A, C).
    A: tl.constexpr,  # Number of rows in x and the output.
    B: tl.constexpr,  # Shared dimension: columns of x and rows of y.
    C: tl.constexpr   # Number of columns in y and the output.
):
    # Create index vectors for the three matrix dimensions.
    bidx = tl.arange(0, A)  # Row indices from 0 to A - 1.
    cidx = tl.arange(0, B)  # Shared indices from 0 to B - 1.
    didx = tl.arange(0, C)  # Column indices from 0 to C - 1.

    # Compute flat offsets into x.
    Xidx = bidx[:, None] * B + cidx[None, :]  # Broadcast indices to an (A, B) grid.

    # Compute flat offsets into y.
    Yidx = cidx[:, None] * C + didx[None, :]  # Index grid of shape (B, C).

    # Compute flat offsets into the bias and output.
    Zidx = bidx[:, None] * C + didx[None, :]  # Index grid of shape (A, C).

    # Load the inputs from global memory.
    X = tl.load(x_ptr + Xidx)  # Load the (A, B) tile.
    Y = tl.load(y_ptr + Yidx)  # Load the (B, C) tile.
    Z = tl.load(z_ptr + Zidx)  # Load the (A, C) bias.

    # Multiply the matrices and add the bias.
    ret = tl.dot(X, Y) + Z  # Contract the shared dimension B to produce an (A, C) result.

    # Store the result in global memory.
    oidx = bidx[:, None] * C + didx[None, :]  # The output uses the same offsets as Zidx.
    tl.store(output_ptr + oidx, ret)
```

## 工具方法

以下辅助函数用于支持Triton内核的测试与验证，包括PyTorch参考实现、数据类型映射、随机张量生成及结果校验。

```python
def torch_dot_Bias(x0, x1, bias):
    """Compute the PyTorch reference for matrix multiplication with bias."""
    res = torch.matmul(x0, x1) + bias
    return res

def get_torch_typename(dtype):
    """Map a dtype name to its torch.dtype."""
    if dtype == 'float32':
        tyname = torch.float32
    elif dtype == 'int32':
        tyname = torch.int32
    elif dtype == 'int64':
        tyname = torch.int64
    elif dtype == 'float16':
        tyname = torch.float16
    elif dtype == 'int16':
        tyname = torch.int16
    elif dtype == 'int8':
        tyname = torch.int8
    elif dtype == 'bool':
        tyname = torch.bool
    elif dtype == 'bfloat16':
        tyname = torch.bfloat16
    else:
        raise ValueError('Invalid parameter \"dtype\" is found : {}'.format(dtype))
    return tyname

def generate_tensor(shape, dtype):
    """Generate random values for the requested shape and dtype."""
    if dtype == 'float32' or dtype == 'float16' or dtype == 'bfloat16':
        return torch.randn(size=shape, dtype=eval('torch.' + dtype))
    elif dtype == 'int32' or dtype == 'int64' or dtype == 'int16':
        return torch.randint(low=0, high=2000, size=shape, dtype=eval('torch.' + dtype))
    elif dtype == 'int8':
        return torch.randint(low=0, high=127, size=shape, dtype=eval('torch.' + dtype))
    elif dtype == 'bool':
        return torch.randint(low=0, high=2, size=shape).bool()
    else:
        raise ValueError('Invalid parameter \"dtype\" is found : {}'.format(dtype))

def validate_cmp(dtype, y_cal, y_ref):
    """Compare the NPU result with the PyTorch reference using dtype-specific tolerances or exact equality."""
    y_cal=y_cal.npu()
    y_ref=y_ref.npu()
    if dtype == 'float16':
        torch.testing.assert_close(y_ref, y_cal,  rtol=1e-03, atol=1e-03, equal_nan=True)
    elif dtype == 'bfloat16':
        torch.testing.assert_close(y_ref.to(torch.float32), y_cal.to(torch.float32),  rtol=1e-03, atol=1e-03, equal_nan=True)
    elif dtype == 'float32':
        torch.testing.assert_close(y_ref, y_cal,  rtol=1e-04, atol=1e-04, equal_nan=True)
    elif dtype == 'int32' or dtype == 'int64' or dtype == 'int16' or dtype == 'int8':
        assert torch.equal(y_cal, y_ref)
    elif dtype == 'bool':
        assert torch.equal(y_cal, y_ref)
    else:
        raise ValueError('Invalid parameter \"dtype\" is found : {}'.format(dtype))
```

## 参数化测试

使用 `pytest` 对 `triton_dot_2_Bias` 内核进行参数化功能验证。

```python
# Tensor shapes for each (A, B, C) case: x (A, B), y (B, C), bias and output (A, C).
testlist = [
    (16, 16, 16),
]

# This example tests float16.
typelist = ['float16',]

@pytest.mark.parametrize('A, B, C', testlist)
@pytest.mark.parametrize('sigtype', typelist)
def test_dot_2_Bias(sigtype, A, B, C):
    """Test the triton_dot_2_Bias kernel end to end."""
    dtype = get_torch_typename(sigtype)

    # Create the inputs and move them to the NPU.
    x0 = generate_tensor(shape=(A, B), dtype=sigtype).npu()
    x1 = generate_tensor(shape=(B, C), dtype=sigtype).npu()

    # Use a float32 bias for floating-point inputs and an int32 bias for integer inputs.
    if 'int' in sigtype:
        bias = generate_tensor(shape=(A, C), dtype='int32').npu()
        # Compute the integer reference in float32, then cast back to the target dtype.
        ans = torch_dot_Bias(x0.to(torch.float32), x1.to(torch.float32), bias.to(torch.float32)).to(dtype)
    else:
        bias = generate_tensor(shape=(A, C), dtype='float32').npu()
        ans = torch_dot_Bias(x0, x1, bias).to(dtype)

    # Initialize the output tensor.
    output = torch.zeros((A, C), dtype=dtype).npu()

    # Launch one Triton program with a (1, 1, 1) grid.
    triton_dot_2_Bias[1, 1, 1](output, x0, x1, bias, A, B, C, debug=True)

    # Compare the output with the reference.
    validate_cmp(sigtype, output, ans)
    print(f"Test matmul with dtype={sigtype}, shape=({A},{B},{C}) PASSED!")


if __name__ == "__main__":
    # Run a single test case for debugging.
    test_dot_2_Bias("float16", 16, 16, 16)
```

## 输出结果

```output
Test matmul with dtype=float16, shape=(16,16,16) PASSED!
```

上面的输出日志表明Triton和PyTorch上的输出结果在float16容差（rtol=1e-3、atol=1e-3）范围内一致。
