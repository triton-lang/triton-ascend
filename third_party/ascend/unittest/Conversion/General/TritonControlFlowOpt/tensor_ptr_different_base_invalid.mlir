// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers %s -verify-each | FileCheck %s --check-prefix=CFO
// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers --triton-memory-access %s -verify-each | FileCheck %s --check-prefix=MEMORY --implicit-check-not='!tt.ptr' --implicit-check-not=tt.load
// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' %s -verify-each | FileCheck %s --check-prefix=MEMORY --implicit-check-not='!tt.ptr' --implicit-check-not=tt.load
// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers --triton-memory-access --triton-to-linalg %s -verify-each | FileCheck %s --check-prefix=LINALG --implicit-check-not='!tt.ptr' --implicit-check-not=unrealized_conversion_cast --implicit-check-not=PointerDescriptorBoundary --implicit-check-not=PointerDescriptorRebuild --implicit-check-not=PointerDescriptorOffsetForm

module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @if_tensor_ptr_different_base(
      %base0: !tt.ptr<f32>, %base1: !tt.ptr<f32>,
      %output: !tt.ptr<f32>, %cond: i1) {
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %off1 = tt.splat %c1_i32 : i32 -> tensor<4xi32>
    %off2 = tt.splat %c2_i32 : i32 -> tensor<4xi32>
    %selected = scf.if %cond -> (tensor<4x!tt.ptr<f32>>) {
      %splat0 = tt.splat %base0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %then_ptr = tt.addptr %splat0, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %then_ptr : tensor<4x!tt.ptr<f32>>
    } else {
      %splat1 = tt.splat %base1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %else_ptr = tt.addptr %splat1, %off2 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %else_ptr : tensor<4x!tt.ptr<f32>>
    }
    // Ownership must survive an ordinary addptr after the descriptor rebuild.
    %post_addptr = tt.addptr %selected, %off1 : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %value = tt.load %post_addptr : tensor<4x!tt.ptr<f32>>
    %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %output_splat = tt.splat %output : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %output_ptr = tt.addptr %output_splat, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %output_ptr, %value : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}

// CFO-LABEL: tt.func public @if_tensor_ptr_different_base
// CFO-DAG:   %[[BASE0:.*]] = tt.ptr_to_int %arg0 : !tt.ptr<f32> -> i64
// CFO-DAG:   %[[BASE1:.*]] = tt.ptr_to_int %arg1 : !tt.ptr<f32> -> i64
// CFO:       %[[SELECTED:.*]]:2 = scf.if %{{.*}} -> (i64, index) {
// CFO:         scf.yield %[[BASE0]], %{{.*}} : i64, index
// CFO:       } else {
// CFO:         scf.yield %[[BASE1]], %{{.*}} : i64, index
// CFO:       }
// CFO:       %[[PTR:.*]] = tt.int_to_ptr %[[SELECTED]]#0
// CFO:       arith.index_cast %[[SELECTED]]#1 : index to i64
// CFO:       tt.addptr
// CFO:       tt.load
// CFO:       tt.store

// MEMORY-LABEL: tt.func public @if_tensor_ptr_different_base(
// MEMORY-DAG: %[[ONE:.*]] = arith.constant 1 : index
// MEMORY-DAG: %[[TWO:.*]] = arith.constant 2 : index
// MEMORY-DAG: %[[RAW0:.*]] = memref.extract_aligned_pointer_as_index %arg0
// MEMORY-DAG: %[[B0:.*]] = arith.index_cast %[[RAW0]] : index to i64
// MEMORY-DAG: %[[RAW1:.*]] = memref.extract_aligned_pointer_as_index %arg1
// MEMORY-DAG: %[[B1:.*]] = arith.index_cast %[[RAW1]] : index to i64
// MEMORY: %[[BASE:.*]] = arith.select %arg3, %[[B0]], %[[B1]] : i64
// MEMORY: %[[OFF:.*]] = arith.select %arg3, %[[ONE]], %[[TWO]] : index
// MEMORY: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[BASE]])
// MEMORY: %[[V:.*]] = memref.load
// MEMORY: %[[T:.*]] = tt.splat %[[V]] : f32 -> tensor<4xf32>
// MEMORY: bufferization.materialize_in_destination %[[T]]
// MEMORY: tt.return

// LINALG-LABEL: func.func @if_tensor_ptr_different_base(
// LINALG: arith.select {{.*}} : i64
// LINALG: arith.select {{.*}} : index
// LINALG: hivm.hir.pointer_cast
// LINALG: %[[V:.*]] = memref.load
// LINALG: %[[T:.*]] = linalg.fill ins(%[[V]] : f32) outs({{.*}} : tensor<4xf32>) -> tensor<4xf32>
// LINALG: bufferization.materialize_in_destination %[[T]]
// LINALG: return
