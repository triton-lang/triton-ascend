tla
===

本参考覆盖本次发布的 41 个 TLA 亲和接口。每个接口都提供公开签名、参数与返回值、
使用约束和调用示例。目标硬件约束以各页的说明为准。

初次使用请阅读 :doc:`../programming_guide/tla`，其中介绍了执行域、内存层次、
数据流和完整的向量加法示例。

接口范围和硬件约束以 `TLA 接口规格 <https://github.com/patchliu/tla-spec/tree/842a14b79462253dc5eea0af8b55176c60787960/spec>`_ 为参考。各章节会注明本版本与规格不同的调用方式和行为，以及尚待验证的硬件组合。

.. toctree::
   :maxdepth: 2

   编程模型与执行域 <tla/programming>
   内存与数据搬运 <tla/memory>
   Cube 计算与核间同步 <tla/cube>
   SIMD 访存与谓词 <tla/simd-memory>
   SIMD 计算与类型转换 <tla/simd-compute>
