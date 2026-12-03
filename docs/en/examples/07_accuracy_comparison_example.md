# Accuracy Comparison

This document uses Triton to build an accuracy comparison program and shows how to compare Triton results with PyTorch references.

## Comparison Semantics

The example uses one vector-add kernel and selects the comparison strategy by output dtype:

- `float16` / `bfloat16`: compare with `torch.testing.assert_close` using `rtol=1e-3` and `atol=1e-3`; convert `bfloat16` to `float32` first;
- `float32`: `rtol=1e-4` and `atol=1e-4`;
- `int8/16/32/64`: require exact equality (`torch.equal`);
- `bool`: compare on the CPU with `torch.equal` to avoid device-specific boolean representations.

The kernel uses a single block, and `XS` is a `tl.constexpr` specialized to the number of input elements at runtime. `grid=[1, 1, 1]` only demonstrates the kernel itself; a real large-shape kernel should tile by `BLOCK_SIZE`.

## Complete Example

The following code is directly runnable:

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
    """Select an accuracy comparison strategy by output dtype."""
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

On success, each dtype prints one success line. If the error exceeds the tolerance, `torch.testing.assert_close` raises immediately and reports the location of the maximum error.
