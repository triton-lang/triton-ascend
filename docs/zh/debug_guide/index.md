# Triton Ascend算子调试与调优

概述：本文档介绍Triton Ascend算子的调试方法、性能调优技术和Warmup预热方法，帮助开发者定位和解决算子开发过程中的问题。

## 文档组织

- [调试指南](./debugging.md) — Triton Ascend算子调试方法
- [性能分析](./profiling.md) — 使用msprof等工具采集性能数据并定位瓶颈
- [性能调优指南](../programming_guide/performance.md) — 基于性能分析结果选择分核、Tiling、流水和访存优化
- [精度分析](./precision.md) — 算子精度问题分析与解决
- [Proton使用指南](./proton_guide.md) — 测量NPU Kernel的执行时间和核内区间的执行周期
- [msDebug使用指南](./triton_msdebug_user_guide.md) — 使用msDebug调试Triton Kernel
- [UB溢出问题排查指南](./ub_overflow.md) — 根据分块和临时张量排查缓冲区占用
- [do_bench_npu使用指南](./do_bench_npu_guide.md) — 在昇腾NPU上测量Kernel的纯Device侧执行时间
- [Warmup使用指南](./warmup_guide.md) — 在服务启动或CI阶段提前编译普通JIT和Autotune算子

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
