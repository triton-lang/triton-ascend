# Autotune

Triton Ascend can benchmark configurations that you supply as `triton.Config` objects or generate candidates from the kernel. For guidance on choosing a mode, see the [Triton Ascend Autotune Guide](../autotune_guide.md).

Save each Python block below as a separate `.py` file and run it in an NPU environment with Triton Ascend and `torch_npu` installed.

## Community Autotune Usage Example

This kernel computes `exp(x) + y`. The decorator compares four configurations that vary the block size `XS` and the compiler option `multibuffer` for the same input length. The grid uses the `XS` of each configuration to determine how many programs to launch. For the manual configuration interface, see [triton.autotune](https://triton-lang.org/main/python-api/generated/triton.autotune.html).

```python
import torch
import torch_npu
import triton
import triton.language as tl
import triton.backends.ascend.runtime
from triton.backends.ascend.testing import do_bench_npu


@triton.autotune(
    configs=[
        triton.Config({"XS": 128, "multibuffer": True}),
        triton.Config({"XS": 1024, "multibuffer": True}),
        triton.Config({"XS": 1024, "multibuffer": False}),
        triton.Config({"XS": 8192, "multibuffer": True}),
    ],
    key=["numel"],
)
@triton.jit
def triton_calc_kernel(out_ptr, x_ptr, y_ptr, numel, XS: tl.constexpr):
    offsets = tl.program_id(0) * XS + tl.arange(0, XS)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, tl.exp(x) + y, mask=mask)


if __name__ == "__main__":
    x = torch.rand(192 * 1024, device="npu", dtype=torch.float32)
    y = torch.rand_like(x)
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["XS"]),)

    def launch():
        triton_calc_kernel[grid](out, x, y, n)

    launch()
    torch.testing.assert_close(out, torch.exp(x) + y)
    latency_ms = do_bench_npu(launch)
    print(f"device={torch.npu.get_device_name(x.device)}, shape={tuple(x.shape)}, dtype={x.dtype}")
    print(f"best_config={triton_calc_kernel.best_config}")
    print(f"mean kernel latency={latency_ms:.4f} ms")
```

The first call to `launch()` selects a configuration for the input. After the correctness check, `do_bench_npu(launch)` reuses that configuration and measures the mean device execution time in milliseconds across repeated kernel launches. The output includes the chip model, shape, and dtype. Changing any of them can change both the selected configuration and the measured latency. Set `TRITON_PRINT_AUTOTUNING=1` before running the script to see the timings collected while comparing candidates.

For example, one run on an Ascend910B4 produced the following output.

```text
device=Ascend910B4, shape=(196608,), dtype=torch.float32
best_config=XS: 8192, multibuffer: True, num_warps: 4, num_ctas: 1, num_stages: 3, maxnreg: None
mean kernel latency=0.0025 ms
```

## Advanced Autotune Usage Example

Import `triton.backends.ascend.runtime` and place `@triton.autotune` directly above `@triton.jit`. With this setup, `configs=[]` enables automatic candidate generation on Ascend. A nonempty `configs` list limits the search to your configurations by default. Set `hints={"auto_gen_config": True}` to include generated candidates as well. The names in `key` identify arguments used to cache the selection.

### Specifying the split axis

Vector addition has one axis. The `axes` entry in `hints` maps `x` to the vector length `n_elements`, and `split_params` identifies `BLOCK_SIZE` as the number of elements per program. When supplying axis metadata, include `split_params`, `tiling_params`, `low_dim_axes`, and `reduction_axes` together. This kernel has no inner tiling loop or reduction, so the corresponding fields are `{}` and `[]`.

```python
import torch
import torch_npu
import triton
import triton.language as tl
import triton.backends.ascend.runtime
from triton.backends.ascend.testing import do_bench_npu


@triton.autotune(
    configs=[],
    key=["n_elements"],
    hints={
        "axes": {"x": "n_elements"},
        "split_params": {"x": "BLOCK_SIZE"},
        "tiling_params": {},
        "low_dim_axes": ["x"],
        "reduction_axes": [],
    },
)
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


if __name__ == "__main__":
    x = torch.rand(98432, device="npu", dtype=torch.float32)
    y = torch.rand_like(x)
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    def launch():
        add_kernel[grid](x, y, out, n)

    launch()
    torch.testing.assert_close(out, x + y)
    latency_ms = do_bench_npu(launch)
    print(f"device={torch.npu.get_device_name(x.device)}, shape={tuple(x.shape)}, dtype={x.dtype}")
    print(f"best_config={add_kernel.best_config}")
    print(f"mean kernel latency={latency_ms:.4f} ms")
```

### Automatic Parameter Parsing

This two-dimensional kernel adds one to every element. The caller explicitly supplies `BLOCK_SIZE=128` to cover 127 columns. It omits the row parameters `XBLOCK` and `XBLOCK_SUB`, both declared as `tl.constexpr` without defaults. The Ascend autotuner generates candidate values from how the kernel divides work among programs and iterates over rows. The printed `best_config` shows the selected values for both parameters.

```python
import torch
import torch_npu
import triton
import triton.language as tl
import triton.backends.ascend.runtime
from triton.backends.ascend.testing import do_bench_npu


@triton.autotune(configs=[], key=["n_rows", "n_cols"])
@triton.jit
def add_one_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    row_start = tl.program_id(0) * XBLOCK
    for row_idx in tl.range(0, XBLOCK, XBLOCK_SUB):
        rows = row_start + row_idx + tl.arange(0, XBLOCK_SUB)[:, None]
        cols = tl.arange(0, BLOCK_SIZE)[None, :]
        row_mask = rows < min(row_start + XBLOCK, n_rows)
        col_mask = cols < n_cols
        mask = row_mask & col_mask
        offsets = rows * n_cols + cols
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        tl.store(out_ptr + offsets, x + 1.0, mask=mask)


if __name__ == "__main__":
    x = torch.rand((1025, 127), device="npu", dtype=torch.float32)
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    grid = lambda meta: (triton.cdiv(n_rows, meta["XBLOCK"]),)

    def launch():
        add_one_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=block_size)

    launch()
    torch.testing.assert_close(out, x + 1.0)
    latency_ms = do_bench_npu(launch)
    print(f"device={torch.npu.get_device_name(x.device)}, shape={tuple(x.shape)}, dtype={x.dtype}")
    print(f"best_config={add_one_kernel.best_config}")
    print(f"mean kernel latency={latency_ms:.4f} ms")
```

Omitting these arguments relies on the Ascend autotune decorator and on the backend recognizing their roles and generating configurations. A caller launching this kernel with only `@triton.jit` must supply both required `tl.constexpr` arguments. An ordinary Python wrapper that references an undefined `XBLOCK` or `XBLOCK_SUB` raises `NameError`. The grid in the example reads the current candidate from `meta["XBLOCK"]`.

#### Split Axis Parameter Parsing

In `row_start = tl.program_id(0) * XBLOCK`, adjacent programs start `XBLOCK` rows apart. The row mask compares the row index with `min(row_start + XBLOCK, n_rows)`. This associates the split parameter with the row count in `key` and limits writes in the final tile.

#### Tiling Axis Parameter Parsing

Within each program, `tl.range(0, XBLOCK, XBLOCK_SUB)` advances by `XBLOCK_SUB` rows and `tl.arange(0, XBLOCK_SUB)` generates the row indices for one tile. These uses identify `XBLOCK_SUB` as the row tiling parameter. The column parameter `BLOCK_SIZE` also appears in `tl.arange`, but the caller fixes its value at launch.

#### Low-Dimensional Axis Parameter Parsing

The `[:, None]` on the row indices adds a column dimension. The `[None, :]` on the column indices adds a row dimension. After broadcasting, columns vary along the contiguous, innermost dimension. The comparison `cols < n_cols` associates this axis with the column count.

#### Parameter Pointer Parsing

The kernel reads from `tl.load(x_ptr + offsets, ...)` and writes with `tl.store(out_ptr + offsets, ...)`. The parser identifies `x_ptr` and `out_ptr` from these addresses. The address can also be assigned to a local variable before passing it to `tl.load` or `tl.store`.

For more Vector, Cube, and fused CV kernels, see the [autotune examples](https://github.com/triton-lang/triton-ascend/tree/main/third_party/ascend/unittest/autotune_ut).

## More Functions

### Automatically Generating the Profiling Result of the Optimal Configuration

To save profiling data for the selected configuration, add `auto_prof_dir="./profile_result"` to the existing `@triton.autotune` argument list in the first example. Run the script again. Once the tuner benchmarks the candidates, it writes profiling data for the selected configuration to that directory.

To measure device execution time **while comparing candidates**, set `TRITON_BENCH_METHOD=npu` before running the script. This can help with short kernels and increases tuning time. See the [do_bench_npu guide](../debug_guide/do_bench_npu_guide.md).
