tla
===

TLA (Triton Language for Ascend) provides hardware-affine programming APIs
for Ascend NPUs. This reference describes the APIs available in this version,
including their public signatures, parameters, return values, constraints,
and examples. See each page for target-specific restrictions.

Start with :doc:`../programming_guide/tla` for the execution model, memory
hierarchy, data flow, and a complete vector addition example.

The scope and hardware constraints are based on the `TLA specification <https://github.com/patchliu/tla-spec/tree/5f98d09046c1081fdb129f9ecf25b8488d9e5408/spec>`_. Individual sections identify where this release differs from the spec and which hardware combinations still need verification.

In the Cube scope, :ref:`tla.cube.mmad <tla-cube-matrix-multiply>` takes two L1 matrices
and writes the multiply-accumulate result to the L0C accumulator. In the
Vector scope, :ref:`tla.sub_block_id <tla-sub-block-id>` returns the zero-based
index of the current AIV sub-block within its associated Cube block.

.. toctree::
   :maxdepth: 2

   Programming model and execution scopes <tla/programming>
   Memory and data movement <tla/memory>
   Cube compute and cross-core synchronization <tla/cube>
   SIMD memory and predicates <tla/simd-memory>
   SIMD compute and conversion <tla/simd-compute>
