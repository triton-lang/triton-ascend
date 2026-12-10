tla
===

TLA (Triton Language for Ascend) provides hardware-affine programming APIs
for Ascend NPUs. This reference describes the APIs available in this version,
including their public signatures, parameters, return values, constraints,
and examples. See each page for target-specific restrictions.

Start with :doc:`../programming_guide/tla` for the execution model, memory
hierarchy, data flow, and a complete vector addition example.

In the Cube scope, :ref:`tla.cube.mmad <tla-cube-matrix-multiply>` takes two L1 matrices
and writes the multiply-accumulate result to the L0C accumulator. In the
Vector scope, :ref:`tla.sub_block_id <tla-sub-block-id>` returns the zero-based
index of the current AIV sub-block within its associated Cube block.

.. toctree::
   :maxdepth: 2
   :hidden:

   Programming model and execution scopes <tla/programming>
   Memory and data movement <tla/memory>
   Cube compute and cross-core synchronization <tla/cube>
   SIMD memory and predicates <tla/simd-memory>
   SIMD compute and conversion <tla/simd-compute>

* :doc:`Programming model and execution scopes <tla/programming>`

  * :ref:`tla.jit`
  * :ref:`tla.constexpr`
  * :ref:`tla.program_id`
  * :ref:`tla.sub_block_id`
  * :ref:`tla.range`
  * :ref:`tla.static_range`
  * :ref:`tla.scope.vector`
  * :ref:`tla.scope.simd`
  * :ref:`tla.scope.cube`

* :doc:`Memory and data movement <tla/memory>`

  * :ref:`tla.alloc`
  * :ref:`tla.view`
  * :ref:`tla.subview`
  * :ref:`tla.reshape`
  * :ref:`tla.load_scalar`
  * :ref:`tla.load_gm_to_ub`
  * :ref:`tla.store_ub_to_gm`
  * :ref:`tla.load_gm_to_l1`
  * :ref:`tla.copy_ub_to_l1`

* :doc:`Cube compute and cross-core synchronization <tla/cube>`

  * :ref:`\`tla.cube.mmad\``
  * :ref:`tla.copy_l0c_to_ub`
  * :ref:`tla.sync.block_set_flag`
  * :ref:`tla.sync.block_wait_flag`

* :doc:`SIMD memory and predicates <tla/simd-memory>`

  * :ref:`\`tla.simd.vlds\``
  * :ref:`\`tla.simd.vsts\``
  * :ref:`\`tla.simd.vsstb\``
  * :ref:`\`tla.simd.pset\``

* :doc:`SIMD compute and conversion <tla/simd-compute>`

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
