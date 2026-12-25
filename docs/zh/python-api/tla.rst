tla
===

TLA（Triton Language for Ascend）提供面向昇腾NPU的亲和编程接口。
本参考逐项说明当前版本提供的接口，包括公开签名、参数与返回值、
使用约束和调用示例。目标硬件约束以各页的说明为准。

初次使用请阅读 :doc:`../programming_guide/tla`，其中介绍了执行域、内存层次、
数据流和完整的向量加法示例。

Cube执行域中的 :ref:`tla.cube.mmad <tla-cube-matrix-multiply>` 以两个L1矩阵为输入，
将乘加结果写入L0C累加器。Vector执行域中的
:ref:`tla.sub_block_id <tla-sub-block-id>` 返回当前AIV子块在所属Cube块内从0开始的索引。

.. toctree::
   :maxdepth: 2
   :hidden:

   编程模型与执行域 <tla/programming>
   内存与数据搬运 <tla/memory>
   Cube计算与核间同步 <tla/cube>
   SIMD访存与谓词 <tla/simd-memory>
   SIMD计算与类型转换 <tla/simd-compute>

* :doc:`编程模型与执行域 <tla/programming>`

  * :ref:`tla.jit`
  * :ref:`tla.constexpr`
  * :ref:`tla.program_id`
  * :ref:`tla.sub_block_id`
  * :ref:`tla.range`
  * :ref:`tla.static_range`
  * :ref:`tla.scope.vector`
  * :ref:`tla.scope.simd`
  * :ref:`tla.scope.cube`

* :doc:`内存与数据搬运 <tla/memory>`

  * :ref:`tla.alloc`
  * :ref:`tla.view`
  * :ref:`tla.subview`
  * :ref:`tla.reshape`
  * :ref:`tla.load_scalar`
  * :ref:`tla.load_gm_to_ub`
  * :ref:`tla.store_ub_to_gm`
  * :ref:`tla.load_gm_to_l1`
  * :ref:`tla.copy_ub_to_l1`

* :doc:`Cube计算与核间同步 <tla/cube>`

  * :ref:`\`tla.cube.mmad\``
  * :ref:`tla.copy_l0c_to_ub`
  * :ref:`tla.sync.block_set_flag`
  * :ref:`tla.sync.block_wait_flag`

* :doc:`SIMD访存与谓词 <tla/simd-memory>`

  * :ref:`\`tla.simd.vlds\``
  * :ref:`\`tla.simd.vsts\``
  * :ref:`\`tla.simd.vsstb\``
  * :ref:`\`tla.simd.pset\``

* :doc:`SIMD计算与类型转换 <tla/simd-compute>`

  * :ref:`\`tla.simd.vadd\``
  * :ref:`\`tla.simd.vsub\``
  * :ref:`\`tla.simd.vmul\``
  * :ref:`\`tla.simd.vmula\``
  * :ref:`\`tla.simd.vdiv\``
  * :ref:`\`tla.simd.vmax\``
  * :ref:`\`tla.simd.vexp\``
  * :ref:`\`tla.simd.vdup\``
  * :ref:`\`tla.simd.vdupv\``
  * :ref:`\`tla.simd.vcadd\``
  * :ref:`\`tla.simd.vcmax\``
  * :ref:`\`tla.simd.vcmp\``
  * :ref:`\`tla.simd.vsel\``
  * :ref:`\`tla.simd.vdintlv\``
  * :ref:`\`tla.simd.vcvt\``
