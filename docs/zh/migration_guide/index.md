# Triton Ascend算子迁移

概述：本文档介绍将GPU Triton算子迁移到昇腾NPU平台的相关内容，包括架构差异分析和具体迁移步骤。

## 文档组织

- [架构差异分析](./architecture_difference.md) — GPU与NPU平台的架构差异
- [GPU Triton算子迁移](./migrate_from_gpu.md) — 详细的迁移步骤和常见问题
- [NPU 高性能编程指南](./performance_guidelines.md) — 迁移时的分核、指令并行和数据类型优化
- [性能调优指南](../programming_guide/performance.md) — 迁移后的性能调优与瓶颈分析

```{toctree}
:maxdepth: 3
:hidden:

architecture_difference.md
migrate_from_gpu.md
performance_guidelines.md

```
