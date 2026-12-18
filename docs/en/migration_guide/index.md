# Triton Ascend Operator Migration

Overview: This document introduces migrating GPU Triton operators to the Ascend NPU platform, including architecture difference analysis and specific migration steps.

## Document Organization

- [Architecture Differences](./architecture_difference.md) — Architecture differences between GPU and NPU platforms
- [GPU Triton Operator Migration](./migrate_from_gpu.md) — Detailed migration steps and FAQ
- [NPU High-Performance Programming Guide](./performance_guidelines.md) — Grid mapping, instruction parallelism, and data type optimization during migration
- [Performance Tuning Guide](../programming_guide/performance.md) — Post-migration performance tuning and bottleneck analysis

```{toctree}
:maxdepth: 3
:hidden:

architecture_difference.md
migrate_from_gpu.md
performance_guidelines.md

```
