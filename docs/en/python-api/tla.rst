tla
===

This reference covers the 41 TLA APIs in this release. Each entry includes
its public signature, parameters, return value, constraints, and an example.
See each page for target-specific restrictions.

Start with :doc:`../programming_guide/tla` for the execution model, memory
hierarchy, data flow, and a complete vector addition example.

The scope and hardware constraints are based on the `TLA specification <https://github.com/patchliu/tla-spec/tree/842a14b79462253dc5eea0af8b55176c60787960/spec>`_. Individual sections identify where this release differs from the spec and which hardware combinations still need verification.

.. toctree::
   :maxdepth: 2

   Programming model and execution scopes <tla/programming>
   Memory and data movement <tla/memory>
   Cube compute and cross-core synchronization <tla/cube>
   SIMD memory and predicates <tla/simd-memory>
   SIMD compute and conversion <tla/simd-compute>
