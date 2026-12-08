# max_autotune Usage Example

`max_autotune` is an enhanced autotuning decorator provided by Triton Ascend, designed to simplify code writing for multi-parameter tuning. Unlike the community version `autotune` which requires users to manually enumerate all `triton.Config` combinations, `max_autotune` allows users to provide only a few base configurations (such as the number of elements processed per program), and automatically includes related compiler options (such as `num_stages`, `enable_hivm_auto_cv_balance`, etc.) in the optimal combination search space. Users can also explicitly control the search range through parameter lists. Import this decorator from `triton.backends.ascend.runtime`. See the [supported tuning parameters by operator type](../max_autotune_guide.md) for the allowed values and defaults.

**Applicable Scenarios**: `cube`, `mixcv`, and `vector` operators on Ascend NPU, especially suitable for scenarios requiring simultaneous adjustment of multiple hardware-related parameters.

## Basic Usage Example

The following example demonstrates using `max_autotune` to autotune a simple vector addition kernel. Compared to the community version `autotune`, `max_autotune` also automatically includes different compiler options in the tuning space, without requiring users to manually specify them.

```python
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend.runtime import max_autotune

def test_max_autotune_default_expansion():

    # The base Config specifies the block size. The decorator expands the other tuning parameters.
    # On Ascend, num_stages=1 disables automatic multibuffering and 2 enables it. max_autotune accepts only these two values.
    base_configs = [
        triton.Config({'BLOCK_SIZE': 128}, num_stages=2),
        triton.Config({'BLOCK_SIZE': 256}, num_stages=2),
    ]

    @max_autotune(
        configs=base_configs,
        key=["numel"],
        kernel_type="vector",          # Kernel type: cube, mixcv, or vector. The default is mixcv.
    )
    @triton.jit
    def triton_calc_kernel(
        out_ptr0, in_ptr0, in_ptr1, numel,
        BLOCK_SIZE: tl.constexpr, REPEATS: tl.constexpr
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = idx < numel

        # Simulate a compute workload.
        for i in range(REPEATS):
            tmp0 = tl.load(in_ptr0 + idx, mask=mask, other=0.0)
            tmp1 = tl.load(in_ptr1 + idx, mask=mask, other=0.0)
            tmp2 = tl.math.exp(tmp0) + tmp1 + i
            tl.store(out_ptr0 + idx, tmp2, mask=mask)

    # Wrap the kernel launch in a helper function.
    def triton_calc_func(x0, x1):
        n = x0.numel()
        y0 = torch.empty_like(x0)
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        triton_calc_kernel[grid](y0, x0, x1, n, REPEATS=repeats)
        return y0

    # Compare against the PyTorch reference.
    def torch_calc_func(x0, x1):
        return torch.exp(x0) + x1 + (repeats - 1)

    repeats = 10000  # The last iteration writes i = repeats - 1.
    DEV = "npu"
    DTYPE = torch.float32
    N = 192 * 1024
    x0 = torch.randn((N,), dtype=DTYPE, device=DEV)
    x1 = torch.randn((N,), dtype=DTYPE, device=DEV)
    torch_ref = torch_calc_func(x0, x1)
    triton_cal = triton_calc_func(x0, x1)
    torch.testing.assert_close(triton_cal, torch_ref)
    print(f"best config: {triton_calc_kernel.best_config}")

if __name__ == "__main__":
    test_max_autotune_default_expansion()
    print("success: test_max_autotune_default_expansion")
```

> Tuning results depend on the chip model, input shape, and dtype. A different environment or shape triggers a new search, so do not treat one configuration as universally optimal.

## Advanced Usage Example

Users can explicitly specify the compiler options to be tuned and their value lists by passing parameters such as `num_stages` directly to the decorator; unspecified parameters will use built-in default values. The following example demonstrates how to perform combined search on multiple parameters.

```python
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend.runtime import max_autotune

def test_max_autotune_explicit_tuning():

    # The base Config specifies the block size. The decorator expands the other tuning parameters.
    base_configs = [
        triton.Config({'BLOCK_SIZE': 128}, num_stages=2),
        triton.Config({'BLOCK_SIZE': 256}, num_stages=2),
    ]

    @max_autotune(
        configs=base_configs,          # List of base configurations.
        key=["numel"],                 # Retune when numel changes.
        kernel_type="vector",          # Kernel type: cube, mixcv, or vector. The default is mixcv.
        # Optional tuning values. Omitted parameters use their built-in defaults.
        num_stages=[1, 2],
        enable_ubuf_saving=[True, False]
    )
    @triton.jit
    def triton_calc_kernel(
        out_ptr0, in_ptr0, in_ptr1, numel,
        BLOCK_SIZE: tl.constexpr, REPEATS: tl.constexpr
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = idx < numel

        for i in range(REPEATS):
            tmp0 = tl.load(in_ptr0 + idx, mask=mask, other=0.0)
            tmp1 = tl.load(in_ptr1 + idx, mask=mask, other=0.0)
            tmp2 = tl.math.exp(tmp0) + tmp1 + i
            tl.store(out_ptr0 + idx, tmp2, mask=mask)

    def triton_calc_func(x0, x1):
        n = x0.numel()
        y0 = torch.empty_like(x0)
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        triton_calc_kernel[grid](y0, x0, x1, n, REPEATS=repeats)
        return y0

    def torch_calc_func(x0, x1):
        return torch.exp(x0) + x1 + (repeats - 1)

    repeats = 10000  # The last iteration writes i = repeats - 1.
    DEV = "npu"
    DTYPE = torch.float32
    N = 192 * 1024
    x0 = torch.randn((N,), dtype=DTYPE, device=DEV)
    x1 = torch.randn((N,), dtype=DTYPE, device=DEV)
    torch_ref = torch_calc_func(x0, x1)
    triton_cal = triton_calc_func(x0, x1)
    torch.testing.assert_close(triton_cal, torch_ref)
    print(f"best config: {triton_calc_kernel.best_config}")

if __name__ == "__main__":
    test_max_autotune_explicit_tuning()
    print("success: test_max_autotune_explicit_tuning")
```
