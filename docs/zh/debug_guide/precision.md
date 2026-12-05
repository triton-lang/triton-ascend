# 精度对比与误差分析

本文档介绍如何在昇腾NPU上进行Triton算子的精度对比与误差分析，包括对比方法、评判标准及注意事项。

## 1. 精度对比流程

### 基本步骤

1. **获取参考结果**（Golden）：使用等价的 PyTorch 算子在CPU/GPU/NPU上计算结果或者相同Triton算子在CPU/GPU上的计算结果。

2. **获取Triton结果**：在昇腾NPU上运行Triton kernel得到计算结果。

3. **对比判断**：使用`torch.testing.assert_close`判断是否满足精度要求

### 精度对比函数

```python
import torch


def compare_precision(cal, ref, rtol=1e-3, atol=1e-3):
    """
    Compare precision based on the tensor dtype.

    Args:
        cal: computed result
        ref: reference result
        rtol: relative tolerance
        atol: absolute tolerance

    Raises:
        AssertionError: if the precision requirement is not met
    """
    assert cal.dtype == ref.dtype, f"dtype mismatch: {cal.dtype} vs {ref.dtype}"
    tensor_dtype = cal.dtype

    if tensor_dtype == torch.float16:
        torch.testing.assert_close(cal, ref, rtol=rtol, atol=atol, equal_nan=True)

    elif tensor_dtype == torch.bfloat16:
        torch.testing.assert_close(cal, ref, rtol=5e-3, atol=5e-3, equal_nan=True)

    elif tensor_dtype == torch.float32:
        torch.testing.assert_close(cal, ref, rtol=1e-5, atol=1e-5, equal_nan=True)

    elif tensor_dtype in [torch.int64, torch.int32, torch.int16, torch.int8]:
        assert torch.equal(cal, ref), f"Integer tensors are not equal for dtype {tensor_dtype}"

    elif tensor_dtype == torch.bool:
        assert torch.equal(cal, ref), "Boolean tensors are not equal"

    else:
        raise ValueError(f"Unsupported tensor dtype: {tensor_dtype}")

    print(f"dtype: {tensor_dtype} — Precision check passed.")
```

### 示例：向量加法（Vector Add）

> 注：示例中调用了 `compare_precision`，需按“先定义、后调用”的顺序拼接代码：先定义 `compare_precision`，再定义并调用 `test_vector_add`。

```python
import torch
import torch_npu
import triton
import triton.language as tl


def test_vector_add(n, dtype):
    # 1. Prepare the inputs.
    x = torch.randn(n, dtype=dtype, device="cpu")
    y = torch.randn(n, dtype=dtype, device="cpu")

    # 2. Compute the reference result with PyTorch on the CPU.
    torch_ref = x + y

    # 3. Triton kernel
    @triton.jit
    def add_kernel(in0_ptr, in1_ptr, out_ptr, n: tl.constexpr):
        idx = tl.arange(0, n)
        a = tl.load(in0_ptr + idx)
        b = tl.load(in1_ptr + idx)
        tl.store(out_ptr + idx, a + b)

    def triton_func(x, y):
        x_dev = x.npu()
        y_dev = y.npu()
        out = torch.empty_like(x_dev)
        add_kernel[(1,)](x_dev, y_dev, out, n=x.numel())
        return out

    triton_cal = triton_func(x, y)

    # 4. Compare the results using compare_precision from section 2.
    compare_precision(triton_cal.cpu(), torch_ref)

# 5. Run the test.
test_vector_add(16, torch.float16)
```

## 2. 精度判定标准

### 判定规则

`torch.testing.assert_close` 通过时正常返回，差异超出容差时抛出 `AssertionError`。`torch.equal` 返回布尔值，须检查返回值。

* `torch.testing.assert_close`：如果张量在指定的容差范围内近似相等，则通过（不抛出异常）；否则不通过（抛出AssertionError）。

* `torch.equal`：当两个张量形状相同且对应元素的值相等时返回 `True`。此函数不区分 dtype，需要验证 dtype 时应另行检查。

`torch.testing.assert_close` 的内部逻辑：

```text
|cal - ref| <= atol + rtol * |ref|
```

即：绝对误差 `|cal - ref|` 需要满足由相对误差容限和绝对误差容限相加共同构成的动态误差边界。

### 按数据类型推荐容限

| 数据类型 | rtol | atol | 说明 |
|---|---|---|---|
| `float32` | 1e-5 | 1e-5 | 严格 |
| `float16` | 1e-3 | 1e-3 | 精度较低，适当放宽 |
| `bfloat16` | 5e-3 | 5e-3 | 精度较低，适当放宽 |
| `int8/16/32/64` | — | — | 必须完全一致（`torch.equal`） |
| `bool` | — | — | 必须完全一致（`torch.equal`） |

## 3. 注意事项

### NaN / Inf处理

`equal_nan=True` 将NaN视为相等。若需要严格检测NaN差异，设为 `False`。

### 整数类型

整数和布尔类型不允许任何误差，需严格一致。在跨设备比对时，务必确保数据已移至同一设备（如CPU），以避免底层表示差异带来的误判。
