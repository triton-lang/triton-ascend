// RUN: triton-opt --triton-memory-access --split-input-file %s | FileCheck %s

module {
  tt.func public @test_promote_pointer_iter(%base_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> !tt.ptr<f32> {
    %c1_i32 = arith.constant 1 : i32
    %c0_f32 = arith.constant 0.000000e+00 : f32
    %true_mask = arith.constant 1 : i1
    %c0_index = arith.constant 0 : index
    %c10_index = arith.constant 10 : index
    %c1_index = arith.constant 1 : index
    %final_ptr = scf.for %iv = %c0_index to %c10_index step %c1_index iter_args(%ptr = %base_ptr) -> (!tt.ptr<f32>) {
      %data = tt.load %ptr, %true_mask, %c0_f32 : !tt.ptr<f32>
      %new_ptr = tt.addptr %ptr, %c1_i32 : !tt.ptr<f32>, i32
      scf.yield %new_ptr : !tt.ptr<f32>
    }
    tt.return %final_ptr : !tt.ptr<f32>
  }
}

// CHECK-LABEL: tt.func public @test_promote_pointer_iter(
// CHECK-SAME: %[[BASE:[^:]+]]: memref<?xf32>
// CHECK-SAME: -> memref<?xf32>
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i64
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[START:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[END:.*]] = arith.constant 10 : index
// CHECK-DAG: %[[STEP:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[BYTES:.*]] = arith.constant 4 : index
// CHECK: %[[FINAL:.*]] = scf.for {{.*}} = %[[START]] to %[[END]] step %[[STEP]] iter_args(%[[OFF:[^ ]+]] = %[[ZERO]]) -> (i64)
// CHECK: %[[NEXT:.*]] = arith.addi %[[OFF]], %[[ONE]] : i64
// CHECK: scf.yield %[[NEXT]] : i64
// CHECK-DAG: %[[IDX:.*]] = arith.index_cast %[[FINAL]] : i64 to index
// CHECK-DAG: %[[ADDR:.*]] = memref.extract_aligned_pointer_as_index %[[BASE]]
// CHECK: %[[DELTA:.*]] = arith.muli %[[IDX]], %[[BYTES]] : index
// CHECK: %[[ADDRESS:.*]] = arith.addi %[[ADDR]], %[[DELTA]] : index
// CHECK: %[[I64:.*]] = arith.index_cast %[[ADDRESS]] : index to i64
// CHECK: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[I64]])
// CHECK: tt.return %[[PTR]] : memref<?xf32>


// -----


module {
  tt.func public @test_promote_pointer_iter_advance(%base_ptr: !tt.ptr<f16>) -> !tt.ptr<tensor<32xf16>>{
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c1_i32 = arith.constant 1 : i32
    %c0_index = arith.constant 0 : index
    %c10_index = arith.constant 10 : index
    %c1_index = arith.constant 1 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<32xf16>
    %ptr0 = tt.make_tensor_ptr %base_ptr, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
    %final_ptr = scf.for %iv = %c0_index to %c10_index step %c1_index iter_args(%ptr = %ptr0) -> !tt.ptr<tensor<32xf16>> {
      %data = tt.load %ptr : !tt.ptr<tensor<32xf16>>
      %new_ptr = tt.advance %ptr, [%c1_i32] : !tt.ptr<tensor<32xf16>>
      scf.yield %new_ptr : !tt.ptr<tensor<32xf16>>
    }
    tt.return %final_ptr : !tt.ptr<tensor<32xf16>>
  }
}

// CHECK-LABEL: tt.func public @test_promote_pointer_iter_advance(
// CHECK-SAME: %[[BASE:[^:]+]]: memref<?xf16>
// CHECK-SAME: -> memref<32xf16, strided<[?], offset: ?>>
// CHECK: %[[FINAL:.*]] = scf.for {{.*}} iter_args(%[[OFF:[^ ]+]] = {{.*}})
// CHECK: %[[NEXT:.*]] = arith.addi %[[OFF]],
// CHECK: scf.yield %[[NEXT]]
// CHECK: %[[IDX:.*]] = arith.index_cast %[[FINAL]]
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [%[[IDX]]], sizes: [32], strides: [1]
// CHECK: %[[PTR:.*]] = memref.cast %[[VIEW]] : {{.*}} to memref<32xf16, strided<[?], offset: ?>>
// CHECK: tt.return %[[PTR]] : memref<32xf16, strided<[?], offset: ?>>

// -----

// A descriptor received from the caller already carries its displacement
// and physical strides. Returning it must preserve that exact descriptor.
// CHECK-LABEL: tt.func @forward_block_pointer(
// CHECK-SAME: %[[ARG:[^:]+]]: memref<32xf16, strided<[?], offset: ?>>
// CHECK-SAME: -> memref<32xf16, strided<[?], offset: ?>>
// CHECK: tt.return %[[ARG]] : memref<32xf16, strided<[?], offset: ?>>
tt.func @forward_block_pointer(%p: !tt.ptr<tensor<32xf16>>) -> !tt.ptr<tensor<32xf16>> {
  tt.return %p : !tt.ptr<tensor<32xf16>>
}
