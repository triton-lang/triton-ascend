tla
===

TLA（Triton Language for Ascend）提供面向昇腾 NPU 的亲和编程接口。
本参考逐项说明当前版本提供的接口，包括公开签名、参数与返回值、
使用约束和调用示例。目标硬件约束以各页的说明为准。

初次使用请阅读 :doc:`../programming_guide/tla`，其中介绍了执行域、内存层次、
数据流和完整的向量加法示例。

接口范围和硬件约束以 `TLA 接口规格 <https://github.com/patchliu/tla-spec/tree/842a14b79462253dc5eea0af8b55176c60787960/spec>`_ 为参考。各章节会注明本版本与规格不同的调用方式和行为，以及尚待验证的硬件组合。

Cube 执行域中的 :ref:`tla.cube.mmad <tla-cube-matrix-multiply>` 以两个 L1 矩阵为输入，
将乘加结果写入 L0C 累加器。Vector 执行域中的
:ref:`tla.sub_block_id <tla-sub-block-id>` 返回当前 AIV 子块在所属 Cube 块内从 0 开始的索引。

.. toctree::
   :maxdepth: 2

   编程模型与执行域 <tla/programming>
   内存与数据搬运 <tla/memory>
   Cube 计算与核间同步 <tla/cube>
   SIMD 访存与谓词 <tla/simd-memory>
   SIMD 计算与类型转换 <tla/simd-compute>
