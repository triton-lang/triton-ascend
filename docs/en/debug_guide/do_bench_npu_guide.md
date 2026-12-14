# Triton Ascend `do_bench_npu` Guide

## Document Scope

This guide is intended for users who already know how to write Triton kernels and already understand the basic concepts of community `triton.testing.do_bench`. It focuses on the recommended Triton Ascend usage for performance benchmarking on NPU:

- the recommended `do_bench_npu` usage on Triton Ascend;
- what "pure Device-side execution time" means on the Ascend backend;
- when to use the default `mspti` path, and when you should fall back to the `torch_npu.profiler` path.

## Recommended Usage

On Triton Ascend, the recommended usage is to import and use `do_bench_npu` when you need to build an operator performance baseline or measure the pure device time of a kernel:

```python
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend.testing import do_bench_npu


@triton.jit
def copy_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x, mask=mask)


if __name__ == "__main__":
    x = torch.randn(128 * 1024 + 1, device="npu")
    out = torch.full_like(x, float("nan"))
    block_size = 256
    grid = (triton.cdiv(x.numel(), block_size),)

    def fn():
        copy_kernel[grid](x, out, x.numel(), BLOCK_SIZE=block_size)

    fn()
    torch.testing.assert_close(out, x)
    ms = do_bench_npu(fn)
    print(f"Mean copy kernel time: {ms:.4f} ms")
```

The example uses a 1D grid to copy the whole input to the output, validates the result, and prints the mean device time per copy in milliseconds.

This means:

- `fn` has the same semantics as in community `do_bench` and represents the callable function to be benchmarked;
- `do_bench_npu` on Triton Ascend uses NPU profiling tools to measure device execution time without including host launch overhead.

## Parameter Reference

The complete parameter list of `do_bench_npu` is as follows (based on source code `third_party/ascend/backend/testing.py`):

| Parameter | Type | Default | Description |
|:---|:---|:---|:---|
| `funcs` | Callable or List[Callable] | (required) | The callable function or list of functions to benchmark. When a list is passed, a list of corresponding times is returned. |
| `warmup` | int | 5 | Warmup iterations. The number of times `fn` is run before actual timing, used to stabilize performance. |
| `active` | int | 30 | Active iterations to record for timing. The final result is the average over these iterations. |
| `clear_l2_cache` | bool | False | Whether to clear the L2 cache before each `fn` execution. Defaults to `False` (warm cache); set to `True` (cold cache) to measure worst-case performance or align cache policy with upstream `triton.testing.do_bench()`. |
| `prof_dir` | str | None | Directory to save profiler results. When set to non-None, forces fallback to the `torch_npu.profiler` path. |
| `keep_res` | bool | False | Whether to keep the raw profiler output files (e.g., CSVs). When set to True, forces fallback to the `torch_npu.profiler` path. |
| `target_kernel_name` | str | None | Specifies the NPU kernel name to measure. When set to non-None, only the execution time of that kernel is measured, and the `torch_npu.profiler` path is forced. |

## Prerequisites

### 1. Understand the difference between Host-side and Device-side timing

In NPU performance benchmarking, understanding the difference between Host-side and Device-side timing is crucial:

- **Host side (CPU side)**: The side where Python code runs and kernel launches are issued. Host-side timing includes kernel launch overhead, Python call overhead, driver-layer overhead, and other overheads unrelated to the kernel computation itself.
- **Device side (NPU hardware side)**: The side where the kernel actually executes computation on the NPU hardware. Device-side timing measures only the pure execution time of the kernel on the hardware, excluding Host-side launch and dispatch overhead.

The community `triton.testing.do_bench` uses `Event` to measure, and the recorded start and end times will include Host-side launch overhead.

`do_bench_npu` leverages NPU profiling tools (the `mspti` package or `torch_npu.profiler`), guaranteeing that the returned time is strictly the Device-side kernel execution times.

**Why this matters**: For kernels with very short execution times, Host-side launch overhead may far exceed the kernel's own execution time. In such cases, Host-side timing is dominated by overhead, making it difficult to accurately compare the real performance differences between kernels. Using Device-side timing eliminates this interference, yielding measurements that reflect the kernel's true computational efficiency.

### 2. Environment requirements for the fast path (`mspti`)

To achieve a runtime speed comparable to community `do_bench`, `do_bench_npu` attempts to use the lightweight `mspti` library by default. To enable this:

- The `mspti` package must be importable.
- If the CANN version is earlier than 9.1.0, `libmspti.so` must be set in the `LD_PRELOAD` environment variable. If not, the system will print a warning guiding you to set it.
  - `libmspti.so` setting method:

    ```bash
    source ${install_path}/set_env.sh
    export LD_PRELOAD=${ASCEND_HOME_PATH}/lib64/libmspti.so
    ```

    Here, `${install_path}` is the CANN installation path, for example, `/usr/local/Ascend/cann`.
- If `mspti` is unavailable, `do_bench_npu` will print a warning and automatically fall back to the `torch_npu.profiler` path, which is slower but functionally complete.

## Practical Notes

### 1. Passing a single function vs. multiple functions

You can pass either a single callable or a list of callables:

```python
# Single function: returns a float
time_ms = do_bench_npu(fn_A)

# Multiple functions: returns a list of floats
times_ms = do_bench_npu([fn_A, fn_B, fn_C])
```

Constraint:

- When a single function is passed in, `do_bench_npu` measures the total time of all instructions in `fn`, including non kernel instructions. Therefore, do not include instructions that do not require measurement in the passed `fn`, or use the `target_kernel_name` parameter.
- When a list of functions is passed in, `do_bench_npu` can accurately return the per-function Device-side time only if each function contains exactly one kernel. If a function contains multiple kernels (including non kernel instructions), `do_bench_npu` can not correctly attribute which kernel belongs to which function. Avoid testing lists of complex functions.

### 2. Clearing the L2 Cache (Warm vs. Cold Cache Policy)

`do_bench_npu` and upstream `triton.testing.do_bench` differ in their **default L2 cache clearing behavior**:

- **Upstream `triton.testing.do_bench()`**: Unconditionally calls `runtime.driver.active.clear_cache(cache)` before every measured iteration, reflecting **cold-cache** performance by default.
- **Triton Ascend `do_bench_npu()`**: Defaults to `clear_l2_cache=False`, meaning the L2 cache is not flushed between iterations and measurements reflect **warm-cache** performance. You must explicitly pass `clear_l2_cache=True` to execute a dummy buffer read before each `fn` call (`do_bench_npu` automatically filters out the time spent on this cache-clearing operation).

Both modes are useful depending on the benchmarking goal:

| Mode | Configuration | Cache State | Recommended Scenarios |
|:---|:---|:---|:---|
| Warm cache (default) | `clear_l2_cache=False` | L2 cache retained | Evaluating steady-state latency when inputs/weights stay hot in L2 (e.g., frequently reused weights or small cache-resident tensors). |
| Cold cache | `clear_l2_cache=True` | L2 flushed before each run | Measuring worst-case / HBM-bound memory performance, simulating cold-start scenarios, and establishing fair baselines unaffected by cache residency. |

> **Comparability Note**: For memory-bound operators on small tensors that fit partially or entirely in the L2 cache, warm-cache latency can be noticeably lower than cold-cache latency (the exact gap depends on the operator type, tensor size, hardware, and cache hit behavior).
>
> - When comparing `do_bench_npu()` against upstream `triton.testing.do_bench()`, explicitly pass `clear_l2_cache=True` so both use a cold-cache policy (while also noting that `do_bench_npu()` measures pure Device-side time whereas `do_bench()` uses Event-based timing that includes Host-side launch overhead).
> - When comparing different implementations of the same operator, keep `clear_l2_cache` consistent across runs and avoid comparing warm-cache measurements directly against cold-cache measurements.

The example below compares warm-cache and cold-cache measurements on both a small L2-resident tensor and a large HBM-bound tensor:

```python
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend.testing import do_bench_npu


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def main():
    for label, n_elements in [
        ("small (L2-resident)", 64 * 1024),
        ("large (HBM-bound)", 16 * 1024 * 1024),
    ]:
        x = torch.randn(n_elements, device="npu", dtype=torch.float16)
        y = torch.randn(n_elements, device="npu", dtype=torch.float16)
        out = torch.empty_like(x)
        grid = (triton.cdiv(n_elements, 1024),)

        def fn():
            add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)

        warm_ms = do_bench_npu(fn, clear_l2_cache=False)
        cold_ms = do_bench_npu(fn, clear_l2_cache=True)
        print(
            f"{label}: warm={warm_ms:.4f} ms, cold={cold_ms:.4f} ms, "
            f"cold/warm={cold_ms / warm_ms:.2f}x"
        )


if __name__ == "__main__":
    main()
```

### 3. Benchmarking a specific kernel by name

If your `fn` contains multiple kernels, but you only want to measure the execution time of a specific one, use the `target_kernel_name` parameter:

```python
ms = do_bench_npu(fn, target_kernel_name="triton_matmul_kernel")
```

When `target_kernel_name` is specified, do_bench_npu forces the fallback to the `torch_npu.profiler` path. The profiler will parse the detailed CSV and strictly filter for the exact kernel name.
If the number of captured kernels does not match the expected `(warmup + active)` iterations, it will raise a `ProfilerResultMismatchError` to ensure data integrity.

### 4. Keeping raw profiler results

If you are debugging a performance anomaly and need to inspect the raw profiler output files (such as `task_time*.csv` or `kernel_details.csv`), use:

```python
ms = do_bench_npu(fn, prof_dir="./my_prof_results", keep_res=True)
```

Setting either `prof_dir` or `keep_res=True` will force the `torch_npu.profiler` path, as `mspti` does not write to these CSV files.

### 5. Set warmup and active times

Can autonomously input preheating and actual running times:

```python
ms = do_bench_npu(fn, warmup=1, active=1)
```

`warmup` represents the number of times fn is run before actual timing, used for preheating. `active` represents the actual number of runs of fn, and the final result is the average of these active iterations.

## Scope and Behavior of the Timing Collection

The core extensions of `do_bench_npu` over community `do_bench` are focused on accuracy and hardware affinity.

### 1. Pure Device-side time collection

The collection mechanism focuses on on-chip execution time. This capability does not record Host-side overhead or launch latency. It guarantees that the returned time is strictly the sum of the Device-side kernel execution times.

### 2. Automatic filtering of cache-clearing operations

When `clear_l2_cache=True` is used, the profiler will automatically recognize and filter out the dummy kernels (e.g., operations whose names contain `ReduceSum` or `zero`) used for cache clearing, ensuring they do not pollute the final timing calculation.

### 3. Time collection with multiple kernels in a single function

In real NPU execution, a single Triton kernel launch might be fragmented into multiple hardware tasks by the underlying scheduler. `do_bench_npu` automatically detects if the actual number of captured rows (tasks) is a multiple of the expected iterations. If so, it calculates the multiplier and averages the time correctly, returning the accurate total time for the logical function.

## Advanced Usage: Integrating with Triton Autotune

Triton Ascend’s Autotune extension supports switching the performance-collection method used during autotune benchmark. By setting the environment variable `TRITON_BENCH_METHOD="npu"`, the Autotune mechanism will internally call `do_bench_npu` to evaluate candidate configurations.

```bash
export TRITON_BENCH_METHOD="npu"
```

This is highly recommended for short-running kernels where Host-side launch latency would otherwise dominate the community `do_bench` measurement, leading to the selection of configuration is not optimal on the device side.

## Summary

The key extension of `do_bench_npu` over community `do_bench` is the transition from event-based timing to profiler-based timing. For most users, the recommended usage is:

- call `do_bench_npu(fn)` to get the pure Device-side execution time;
- use `target_kernel_name` if you need to isolate a specific kernel in a complex function;
- enable `clear_l2_cache=True` if you need stable worst-case performance baselines or want to align L2 cache clearing behavior with upstream `triton.testing.do_bench()`;
- ensure `mspti` is installed to maintain runtime parity with community `do_bench`.
