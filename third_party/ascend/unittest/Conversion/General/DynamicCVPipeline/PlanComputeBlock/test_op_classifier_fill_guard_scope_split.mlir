// RUN: triton-opt %s --op-classifier --separate-cv-scope | FileCheck %s

// End-to-end companion to test_op_classifier_fill_guard_c2v_split.mlir
// (GEN-1571). That test stops right after OpClassifierPass; this one drives
// the repaired IR through the scope-splitting pass (SeparateCVScope) and
// checks that the cloned guard actually survives the split.
//
//   OpClassifier Step 7.5 clones the single-fill zero-pad guard for the
//   VECTOR side: the cloned fill writes the VECTOR buffer clone and is
//   stamped VECTOR_ONLY, while the condition %rare is shared (not cloned).
//   SeparateCVScope then moves the whole body into a VECTOR and a CUBE
//   scope, prunes each scope by core_type and erases the guard shell that
//   is left with no content (isNormalizedDeadShell). Each scope therefore
//   has to end up with exactly one guard, both gated by the same %rare:
//     * VECTOR scope: cloned guard -> linalg.fill on the VECTOR buffer,
//       which is the buffer the VECTOR consumer (arith.addf) reads;
//     * CUBE scope:  original guard -> linalg.fill on the CUBE buffer,
//       which is the buffer the CUBE consumer (linalg.matmul) reads.
//   Before the fix the VECTOR scope had no guard at all, i.e. the VECTOR
//   buffer copy was never zero-filled.

module {
  // CHECK-LABEL: func.func @fill_guard_survives_scope_split
  // CHECK-SAME: (%{{[^:]+}}: memref<16x16xf32>,
  // CHECK-SAME: %[[RHS:[A-Za-z0-9_]+]]: tensor<16x16xf32>,
  // CHECK-SAME: %[[RARE:[A-Za-z0-9_]+]]: i1,
  func.func @fill_guard_survives_scope_split(
      %src: memref<16x16xf32>,
      %rhs: tensor<16x16xf32>,
      %rare: i1,
      %out_mm: memref<f32>,
      %out_acc: memref<f32>) {

    // --- VECTOR scope (created first) --------------------------------------
    // CHECK: scope.scope : () -> () {
    // The cloned guard is kept and still gated by the shared %rare...
    // CHECK: scf.if %[[RARE]] {
    // CHECK-NEXT: linalg.fill ins({{.*}} : f32) outs([[VALLOC:%[A-Za-z0-9_]+]] : memref<16x16xf32>)
    // CHECK-NEXT: }
    // ...and its fill writes the VECTOR-side buffer that the VECTOR consumer
    // (arith.addf) reads through bufferization.to_tensor.
    // CHECK: [[VTO:%[A-Za-z0-9_]+]] = bufferization.to_tensor [[VALLOC]] restrict writable
    // CHECK: arith.addf [[VTO]], [[VTO]] : tensor<16x16xf32>
    // The CUBE-side guard shell was pruned: no second scf.if survives in the
    // VECTOR scope.
    // CHECK-NOT: scf.if
    // CHECK: scope.return
    // CHECK: } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    //
    // --- CUBE scope --------------------------------------------------------
    // CHECK: scope.scope : () -> () {
    // The original guard is kept, again under the same %rare...
    // CHECK: scf.if %[[RARE]] {
    // CHECK-NEXT: linalg.fill ins({{.*}} : f32) outs([[CALLOC:%[A-Za-z0-9_]+]] : memref<16x16xf32>)
    // CHECK-NEXT: }
    // ...and its fill writes the CUBE-side buffer read by linalg.matmul.
    // CHECK: [[CTO:%[A-Za-z0-9_]+]] = bufferization.to_tensor [[CALLOC]] restrict writable
    // CHECK: linalg.matmul ins([[CTO]], %[[RHS]] : tensor<16x16xf32>, tensor<16x16xf32>)
    // The VECTOR-side clone was pruned: no second scf.if survives in the CUBE
    // scope either.
    // CHECK-NOT: scf.if
    // CHECK: scope.return
    // CHECK: } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<CUBE>}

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
    %e0 = tensor.extract %mm[%c0, %c0] : tensor<16x16xf32>
    %e1 = tensor.extract %acc[%c0, %c0] : tensor<16x16xf32>
    memref.store %e0, %out_mm[] : memref<f32>
    memref.store %e1, %out_acc[] : memref<f32>
    return
  }
}
