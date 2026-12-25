# Triton Ascend Operator Debugging and Profiling

Overview: This document introduces debugging methods and performance profiling techniques for Triton Ascend operators, helping developers identify and resolve issues during operator development.

## Document Organization

- [Debugging Guide](./debugging.md) — Methods for debugging Triton Ascend operators
- [Performance Analysis](./profiling.md) — Collecting performance data with msprof and locating bottlenecks
- [Performance Tuning Guide](../programming_guide/performance.md) — Choosing core, tiling, pipeline, and memory optimizations based on profiling results
- [Precision Analysis](./precision.md) — Analyzing and resolving operator precision issues
- [Proton User Guide](./proton_guide.md) — Measuring kernel execution time on the NPU and execution cycles within a kernel
- [msDebug User Guide](./triton_msdebug_user_guide.md) — Debugging Triton kernels with msDebug
- [do_bench_npu Guide](./do_bench_npu_guide.md) — Measuring device execution time on the NPU
- [UB Overflow Troubleshooting Guide](./ub_overflow.md) — Diagnosing and reducing UB memory use
- [Warmup User Guide](./warmup_guide.md) — How to compile plain JIT and autotune kernels ahead of execution

```{toctree}
:maxdepth: 3
:hidden:

debugging.md
profiling.md
../programming_guide/performance.md
precision.md
proton_guide.md
triton_msdebug_user_guide.md
ub_overflow.md
do_bench_npu_guide.md
warmup_guide.md
```
