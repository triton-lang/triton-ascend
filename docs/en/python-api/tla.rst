:orphan:

tla
===

``tla`` (Triton Language for Ascend) provides Ascend NPU-oriented programming
interfaces. Import the namespace as follows:

.. code-block:: python

    from triton.language.extra import tla

This page lists only the APIs released in the current version. These APIs are
still experimental. See each API page for supported data types, shapes, address
spaces, alignment requirements, and target restrictions.

.. currentmodule:: triton.language.extra.tla

Memory Allocation and Views
---------------------------

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    alloc
    view
    subview
    reshape
    load_scalar

Data Movement
-------------

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    load_gm_to_ub
    store_ub_to_gm
    load_gm_to_l1
    copy_ub_to_l1
    copy_l0c_to_ub

Execution Scopes and Cube Compute
---------------------------------

Use ``tla.scope.vector`` for non-SIMD Vector Core operations,
``tla.scope.simd`` for SIMD vector-function regions, and ``tla.scope.cube``
for Cube Core regions.

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    scope.vector
    scope.simd
    scope.cube
    cube.mmad

SIMD Compute
------------

Use the following APIs inside a ``tla.scope.simd()`` region. See the
individual API pages for predicate modes, vector lengths, data types, and mask
requirements.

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

Synchronization
---------------

.. autosummary::
    :toctree: generated
    :template: tla/function.rst
    :nosignatures:

    sync.block_set_flag
    sync.block_wait_flag

Programming Model and Compilation
---------------------------------

``tla.constexpr``, ``tla.program_id``, ``tla.range``, and
``tla.static_range`` reuse the corresponding Triton semantics. ``tla.jit``
compiles a kernel with the TLA frontend.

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
