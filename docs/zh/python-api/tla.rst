:orphan:

tla
===

``tla`` （Triton Language for Ascend）提供面向昇腾 NPU 的亲和编程接口。
使用这些接口时，按如下方式导入命名空间：

.. code-block:: python

    from triton.language.extra import tla

本页仅列出当前版本正式发布的接口。接口仍处于实验阶段；支持的数据类型、
形状、地址空间、对齐要求和目标芯片约束，以各接口页面中的说明为准。

.. currentmodule:: triton.language.extra.tla

内存分配与视图
--------------

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    alloc
    view
    subview
    reshape
    load_scalar

数据搬运
--------

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    load_gm_to_ub
    store_ub_to_gm
    load_gm_to_l1
    copy_ub_to_l1
    copy_l0c_to_ub

执行域与 Cube 计算
------------------

``tla.scope.vector`` 用于 Vector Core 上的非 SIMD 操作，
``tla.scope.simd`` 用于 SIMD 向量函数区域，``tla.scope.cube`` 用于 Cube Core 区域。

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    scope.vector
    scope.simd
    scope.cube
    cube.mmad

SIMD 计算
---------

下列接口应在 ``tla.scope.simd()`` 区域内使用。谓词模式、向量长度、数据类型和
掩码要求以对应接口页面为准。

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    simd.pset
    simd.vlds
    simd.vsts
    simd.vsstb
    simd.vadd
    simd.vsub
    simd.vmul
    simd.vmula
    simd.vdiv
    simd.vmax
    simd.vexp
    simd.vdup
    simd.vdupv
    simd.vcadd
    simd.vcmax
    simd.vcmp
    simd.vcvt
    simd.vdintlv
    simd.vsel

同步
----

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    sync.block_set_flag
    sync.block_wait_flag

编程模型与编译
--------------

``tla.constexpr`` 、 ``tla.program_id`` 、 ``tla.range`` 和 ``tla.static_range``
复用 Triton 的对应语义；``tla.jit`` 使用 TLA 前端编译 Kernel。

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    constexpr
    program_id
    sub_block_id
    range
    static_range
    jit
