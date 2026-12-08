# 精度比对（Accuracy Comparison）

本文档使用Triton编写一个精度比对程序，演示Triton计算结果与PyTorch参考结果的比对方式。

## 比对语义

示例使用同一个向量加法kernel，按输出dtype选择比对策略：

- `float16` / `bfloat16`：使用 `torch.testing.assert_close`，`rtol=1e-3`、`atol=1e-3`；`bfloat16` 先转 `float32` 再比较；
- `float32`：`rtol=1e-4`、`atol=1e-4`；
- `int8/16/32/64`：要求完全相等（`torch.equal`）；
- `bool`：在CPU上用 `torch.equal` 比较，避免设备间布尔表示差异。

kernel使用单block，`XS` 是 `tl.constexpr`，运行时按输入元素个数特化；`grid=[1, 1, 1]` 仅用于演示kernel本身，实际大shape应按 `BLOCK_SIZE` 分核。

## 完整示例

以下代码可直接运行：

```python
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def add_kernel(out_ptr, in_ptr0, in_ptr1, XS: tl.constexpr):
    idx = tl.arange(0, triton.next_power_of_2(XS))
    mask = idx < XS
    x0 = tl.load(in_ptr0 + idx, mask=mask)
    x1 = tl.load(in_ptr1 + idx, mask=mask)
    tl.store(out_ptr + idx, x0 + x1, mask=mask)


def accuracy_comparison(y_cal, y_ref):
    """Compare the computed result with the reference.

    Args:
        y_cal (torch.Tensor): Required output tensor from the Triton kernel.
        y_ref (torch.Tensor): Required reference tensor with the same shape and dtype as y_cal.

    Floating-point values use dtype-specific tolerances. For bfloat16, both
    tensors are converted to float32 for comparison. Integers and booleans
    must match exactly.
    """
    assert y_cal.shape == y_ref.shape
    assert y_cal.dtype == y_ref.dtype, f"dtype mismatch: {y_cal.dtype} vs {y_ref.dtype}"
    dtype = y_cal.dtype

    if dtype == torch.float16:
        torch.testing.assert_close(y_cal, y_ref, rtol=1e-3, atol=1e-3, equal_nan=True)
    elif dtype == torch.bfloat16:
        torch.testing.assert_close(
            y_cal.to(torch.float32),
            y_ref.to(torch.float32),
            rtol=1e-3,
            atol=1e-3,
            equal_nan=True,
        )
    elif dtype == torch.float32:
        torch.testing.assert_close(y_cal, y_ref, rtol=1e-4, atol=1e-4, equal_nan=True)
    elif dtype in (torch.int64, torch.int32, torch.int16, torch.int8):
        assert torch.equal(y_cal, y_ref), f"Integer tensors are not equal for dtype {dtype}"
    elif dtype == torch.bool:
        assert torch.equal(y_cal.cpu(), y_ref.cpu()), "Boolean tensors are not equal"
    else:
        raise ValueError(f"Invalid or unsupported tensor dtype: {dtype}")


def test_add(x0, x1):
    out = torch.empty_like(x0)
    add_kernel[1, 1, 1](out, x0, x1, XS=x0.numel())
    accuracy_comparison(out, x0 + x1)
    print(f"== dtype:{out.dtype} == The accuracy comparison between triton_cal and torch_ref was successful.")


if __name__ == "__main__":
    n = 1024
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int32):
        if dtype.is_floating_point:
            x0 = torch.randn(n, device="npu", dtype=dtype)
            x1 = torch.randn(n, device="npu", dtype=dtype)
        else:
            x0 = torch.randint(-100, 100, (n,), device="npu", dtype=dtype)
            x1 = torch.randint(-100, 100, (n,), device="npu", dtype=dtype)
        test_add(x0, x1)
```

运行成功时，每种dtype都会打印一行成功信息；若精度超出容差，`torch.testing.assert_close` 会直接抛出异常并给出最大误差位置。
