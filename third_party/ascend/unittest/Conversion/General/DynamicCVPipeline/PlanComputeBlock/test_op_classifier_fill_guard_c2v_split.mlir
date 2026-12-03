// RUN: triton-opt --op-classifier %s | FileCheck %s

// Regression test for `OpClassifierPass` (GEN-1571):
//   A boundary-masked load lowers to
//     %alloc = memref.alloc()
//     scf.if %rare { linalg.fill ... outs(%alloc) }   // zero-pad guard
//     memref.copy %src, %subview(%alloc)
//     %t = bufferization.to_tensor %alloc
//   When %t feeds both a CUBE consumer (linalg.matmul) and a VECTOR consumer
//   (arith.addf), the buffer chain is CUBE_AND_VECTOR and handleCubeAndVector
//   splits it so each core computes into its own buffer copy. The result-less
//   guard (and its fill) stays CUBE_ONLY: the guard never appears on a value
//   def chain and the fill is not the buffer's last writer (the copy is), so
//   VECTOR propagation never reached it. The VECTOR-side buffer copy was
//   therefore never zero-filled and its out-of-bounds region read
//   uninitialized memory (GEN-1571: 2D float32 unaligned shape (31, 63),
//   mismatch=2/31).
//
//   The fix clones the guard for the VECTOR side: the cloned fill writes the
//   VECTOR buffer clone and is stamped VECTOR_ONLY, while the condition is
//   shared (not cloned). The scope-splitting pass (SeparateCVScope) later
//   keeps one guard per scope and forwards the condition into each scope, so
//   each core zero-pads its buffer under the same %rare condition. No change
//   to the split itself.
//
//   End-to-end companion: test_op_classifier_fill_guard_scope_split.mlir
//   drives the repaired IR through SeparateCVScope and checks that the cloned
//   guard (and the shared condition) survive the scope split.

module {
  // CHECK-LABEL: func.func @fill_guard_duplicated_for_vector_side
  func.func @fill_guard_duplicated_for_vector_side(
      %src: memref<16x16xf32>,
      %rhs: tensor<16x16xf32>,
      %rare: i1) -> (tensor<16x16xf32>, tensor<16x16xf32>) {

    // The buffer chain is split into a CUBE copy and a VECTOR copy.
    // CHECK: [[VALLOC:%[A-Za-z0-9_]+]] = memref.alloc() {ssbuffer.core_type = "VECTOR"} : memref<16x16xf32>
    // CHECK: [[CALLOC:%[A-Za-z0-9_]+]] = memref.alloc() {ssbuffer.core_type = "CUBE"} : memref<16x16xf32>
    // The guard is cloned for the VECTOR side: the clone (inserted before the
    // original guard) holds a VECTOR fill writing the VECTOR buffer, and the
    // original guard keeps filling the CUBE-side buffer. Both share %rare...
    // CHECK: scf.if
    // CHECK: linalg.fill {ssbuffer.core_type = "VECTOR"} ins({{.*}} : f32) outs([[VALLOC]] : memref<16x16xf32>)
    // CHECK: scf.if
    // CHECK: linalg.fill {ssbuffer.core_type = "CUBE"} ins({{.*}} : f32) outs([[CALLOC]] : memref<16x16xf32>)
    // Only these two guards exist: one per side.
    // CHECK-NOT: scf.if
    // Each side copies GM into its own buffer and exposes it as a tensor.
    // CHECK: memref.copy {{.*}} {ssbuffer.core_type = "VECTOR"}
    // CHECK: memref.copy {{.*}} {ssbuffer.core_type = "CUBE"}
    // CHECK: [[VT:%[A-Za-z0-9_]+]] = bufferization.to_tensor [[VALLOC]] restrict writable {ssbuffer.core_type = "VECTOR"}
    // CHECK: [[CT:%[A-Za-z0-9_]+]] = bufferization.to_tensor [[CALLOC]] restrict writable {ssbuffer.core_type = "CUBE"}
    // The CUBE matmul reads the CUBE copy, the VECTOR addf reads the zeroed
    // VECTOR copy.
    // CHECK: linalg.matmul {{.*}}{ssbuffer.core_type = "CUBE"} ins([[CT]], {{.*}}
    // CHECK: arith.addf [[VT]], [[VT]] {ssbuffer.core_type = "VECTOR"}
    // Negative guard: no CUBE_AND_VECTOR residue is left behind.
    // CHECK-NOT: ssbuffer.core_type = "CUBE_AND_VECTOR"

    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %zero = arith.constant 0.0 : f32
    %alloc = memref.alloc() : memref<16x16xf32>
    scf.if %rare {
      linalg.fill ins(%zero : f32) outs(%alloc : memref<16x16xf32>)
    }
    %src_view = memref.subview %src[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    %dst_view = memref.subview %alloc[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    memref.copy %src_view, %dst_view
      : memref<?x?xf32, strided<[16, 1], offset: ?>> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    %t = bufferization.to_tensor %alloc restrict writable
      : memref<16x16xf32> to tensor<16x16xf32>
    %out = tensor.empty() : tensor<16x16xf32>
    %init = linalg.fill ins(%zero : f32) outs(%out : tensor<16x16xf32>) -> tensor<16x16xf32>
    %mm = linalg.matmul ins(%t, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %acc = arith.addf %t, %t : tensor<16x16xf32>
    return %mm, %acc : tensor<16x16xf32>, tensor<16x16xf32>
  }

  // Negative shape: a guard holding TWO fills is not the single-fill bug
  // pattern and must NOT be repaired. It keeps its CUBE_ONLY mark, no
  // VECTOR-side fill is emitted, and the VECTOR-side buffer stays unguarded
  // (conservative by design: only the exact single-fill shape is repaired).
  // CHECK-LABEL: func.func @multi_fill_guard_not_upgraded
  func.func @multi_fill_guard_not_upgraded(
      %src: memref<16x16xf32>,
      %rhs: tensor<16x16xf32>,
      %rare: i1) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
    // The buffer chain is still split into a CUBE copy and a VECTOR copy...
    // CHECK: [[MVALLOC:%[A-Za-z0-9_]+]] = memref.alloc() {ssbuffer.core_type = "VECTOR"} : memref<16x16xf32>
    // CHECK: [[MCALLOC:%[A-Za-z0-9_]+]] = memref.alloc() {ssbuffer.core_type = "CUBE"} : memref<16x16xf32>
    // ...but only ONE guard remains: it keeps the CUBE mark and both of its
    // fills still write the CUBE-side buffer.
    // CHECK: scf.if
    // CHECK: linalg.fill {ssbuffer.core_type = "CUBE"} ins({{.*}} : f32) outs([[MCALLOC]] : memref<16x16xf32>)
    // CHECK: linalg.fill {ssbuffer.core_type = "CUBE"} ins({{.*}} : f32) outs([[MCALLOC]] : memref<16x16xf32>)
    // No VECTOR-side fill is emitted for this richer shape.
    // CHECK-NOT: linalg.fill {ssbuffer.core_type = "VECTOR"}

    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %zero = arith.constant 0.0 : f32
    %alloc = memref.alloc() : memref<16x16xf32>
    scf.if %rare {
      linalg.fill ins(%zero : f32) outs(%alloc : memref<16x16xf32>)
      linalg.fill ins(%zero : f32) outs(%alloc : memref<16x16xf32>)
    }
    %src_view = memref.subview %src[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    %dst_view = memref.subview %alloc[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    memref.copy %src_view, %dst_view
      : memref<?x?xf32, strided<[16, 1], offset: ?>> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    %t = bufferization.to_tensor %alloc restrict writable
      : memref<16x16xf32> to tensor<16x16xf32>
    %out = tensor.empty() : tensor<16x16xf32>
    %init = linalg.fill ins(%zero : f32) outs(%out : tensor<16x16xf32>) -> tensor<16x16xf32>
    %mm = linalg.matmul ins(%t, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %acc = arith.addf %t, %t : tensor<16x16xf32>
    return %mm, %acc : tensor<16x16xf32>, tensor<16x16xf32>
  }

  // Negative shape: the guard's fill writes a subview, not the buffer root.
  // Such guards are classified VECTOR (their fill follows the VECTOR clone of
  // the subview), so `repairSplitFillGuards` never applies and no extra
  // direct-memref VECTOR fill is synthesized. Only the split happens.
  // CHECK-LABEL: func.func @subview_outs_guard_not_upgraded
  func.func @subview_outs_guard_not_upgraded(
      %src: memref<16x16xf32>,
      %rhs: tensor<16x16xf32>,
      %rare: i1) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
    // The buffer chain is still split into a CUBE copy and a VECTOR copy...
    // CHECK: [[SVALLOC:%[A-Za-z0-9_]+]] = memref.alloc() {ssbuffer.core_type = "VECTOR"} : memref<16x16xf32>
    // CHECK: [[SCALLOC:%[A-Za-z0-9_]+]] = memref.alloc() {ssbuffer.core_type = "CUBE"} : memref<16x16xf32>
    // ...and the original guard fill keeps writing the VECTOR subview.
    // CHECK: [[SVVIEW:%[A-Za-z0-9_]+]] = memref.subview [[SVALLOC]]
    // No unguarded direct-memref VECTOR fill is emitted before the guard.
    // CHECK-NOT: linalg.fill {ssbuffer.core_type = "VECTOR"} ins({{.*}} : f32) outs({{.*}} : memref<16x16xf32>)
    // CHECK: scf.if
    // CHECK: linalg.fill {ssbuffer.core_type = "VECTOR"} ins({{.*}} : f32) outs([[SVVIEW]] : memref<?x?xf32
    // CHECK: memref.copy {{.*}} {ssbuffer.core_type = "VECTOR"}
    // CHECK: memref.copy {{.*}} {ssbuffer.core_type = "CUBE"}
    // CHECK: bufferization.to_tensor [[SVALLOC]] restrict writable {ssbuffer.core_type = "VECTOR"}
    // CHECK: bufferization.to_tensor [[SCALLOC]] restrict writable {ssbuffer.core_type = "CUBE"}
    // Negative guard: no CUBE_AND_VECTOR residue is left behind.
    // CHECK-NOT: ssbuffer.core_type = "CUBE_AND_VECTOR"

    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %zero = arith.constant 0.0 : f32
    %alloc = memref.alloc() : memref<16x16xf32>
    %alloc_v = memref.subview %alloc[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    scf.if %rare {
      linalg.fill ins(%zero : f32) outs(%alloc_v : memref<?x?xf32, strided<[16, 1], offset: ?>>)
    }
    %src_view = memref.subview %src[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    %dst_view = memref.subview %alloc[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    memref.copy %src_view, %dst_view
      : memref<?x?xf32, strided<[16, 1], offset: ?>> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    %t = bufferization.to_tensor %alloc restrict writable
      : memref<16x16xf32> to tensor<16x16xf32>
    %out = tensor.empty() : tensor<16x16xf32>
    %init = linalg.fill ins(%zero : f32) outs(%out : tensor<16x16xf32>) -> tensor<16x16xf32>
    %mm = linalg.matmul ins(%t, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %acc = arith.addf %t, %t : tensor<16x16xf32>
    return %mm, %acc : tensor<16x16xf32>, tensor<16x16xf32>
  }

  // Negative shape: the guard's single fill reads a non-constant scalar. Such
  // guards keep their CUBE_ONLY classification but are conservatively skipped
  // by the repair (reusing a non-constant scalar could break dominance or leak
  // a CUBE-side value into the VECTOR pipe), so no VECTOR fill is emitted and
  // the VECTOR-side buffer stays unguarded.
  // CHECK-LABEL: func.func @non_constant_fill_guard_not_upgraded
  func.func @non_constant_fill_guard_not_upgraded(
      %src: memref<16x16xf32>,
      %rhs: tensor<16x16xf32>,
      %rare: i1) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
    // Split still happens: a VECTOR copy and a CUBE copy.
    // CHECK: [[NVALLOC:%[A-Za-z0-9_]+]] = memref.alloc() {ssbuffer.core_type = "VECTOR"} : memref<16x16xf32>
    // CHECK: [[NCALLOC:%[A-Za-z0-9_]+]] = memref.alloc() {ssbuffer.core_type = "CUBE"} : memref<16x16xf32>
    // No unguarded direct-memref VECTOR fill is synthesized before the guard.
    // CHECK-NOT: linalg.fill {ssbuffer.core_type = "VECTOR"} ins({{.*}} : f32) outs({{.*}} : memref<16x16xf32>)
    // The guard keeps a single CUBE fill with its non-constant input.
    // CHECK: scf.if
    // CHECK: linalg.fill {ssbuffer.core_type = "CUBE"} ins({{.*}} : f32) outs([[NCALLOC]] : memref<16x16xf32>)
    // CHECK: memref.copy {{.*}} {ssbuffer.core_type = "VECTOR"}
    // CHECK: memref.copy {{.*}} {ssbuffer.core_type = "CUBE"}
    // CHECK: [[NT:%[A-Za-z0-9_]+]] = bufferization.to_tensor [[NVALLOC]] restrict writable {ssbuffer.core_type = "VECTOR"}
    // CHECK: [[NCT:%[A-Za-z0-9_]+]] = bufferization.to_tensor [[NCALLOC]] restrict writable {ssbuffer.core_type = "CUBE"}
    // CHECK: linalg.matmul {{.*}}{ssbuffer.core_type = "CUBE"} ins([[NCT]], {{.*}}
    // CHECK: arith.addf [[NT]], [[NT]] {ssbuffer.core_type = "VECTOR"}
    // CHECK-NOT: ssbuffer.core_type = "CUBE_AND_VECTOR"

    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %zero = arith.constant 0.0 : f32
    %v = memref.load %src[%c0, %c0] : memref<16x16xf32>
    %alloc = memref.alloc() : memref<16x16xf32>
    scf.if %rare {
      linalg.fill ins(%v : f32) outs(%alloc : memref<16x16xf32>)
    }
    %src_view = memref.subview %src[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    %dst_view = memref.subview %alloc[%c0, %c0] [%c16, %c16] [1, 1]
      : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    memref.copy %src_view, %dst_view
      : memref<?x?xf32, strided<[16, 1], offset: ?>> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    %t = bufferization.to_tensor %alloc restrict writable
      : memref<16x16xf32> to tensor<16x16xf32>
    %out = tensor.empty() : tensor<16x16xf32>
    %init = linalg.fill ins(%zero : f32) outs(%out : tensor<16x16xf32>) -> tensor<16x16xf32>
    %mm = linalg.matmul ins(%t, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %acc = arith.addf %t, %t : tensor<16x16xf32>
    return %mm, %acc : tensor<16x16xf32>, tensor<16x16xf32>
  }
}
