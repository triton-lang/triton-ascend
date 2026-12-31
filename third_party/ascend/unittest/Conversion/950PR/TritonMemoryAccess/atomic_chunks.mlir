// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --bubble-up-operation --canonicalize --verify-each --split-input-file | FileCheck %s --implicit-check-not='tensor<4096xi64>' --implicit-check-not=tt.atomic_rmw --implicit-check-not=tt.atomic_cas

// Repeated addresses still return one observed value for each source lane.
// Slice the exact offsets and mask before forming bounded VF operands.
// CHECK-LABEL: tt.func @rmw_chunks(
// CHECK: %[[RESULT:.*]] = memref.alloc() : memref<4096xi32>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: hivm.hir.custom
// CHECK-SAME: operate=add
// CHECK-SAME: tensor<1024xi64>
// CHECK: %[[DEST:.*]] = memref.subview %[[RESULT]][%[[I]]] [1024] [1]
// CHECK: bufferization.materialize_in_destination {{.*}} in writable %[[DEST]]
// CHECK: %[[OLD:.*]] = bufferization.to_tensor %[[RESULT]]
// CHECK: tt.return %[[OLD]]
tt.func @rmw_chunks(%base: !tt.ptr<i32>, %updates: tensor<4096xi32>, %mask: tensor<4096xi1>) -> tensor<4096xi32> {
  %four = arith.constant dense<4> : tensor<4096xi32>
  %range = tt.make_range {start = 0 : i32, end = 4096 : i32} : tensor<4096xi32>
  %offset = arith.remsi %range, %four : tensor<4096xi32>
  %bases = tt.splat %base : !tt.ptr<i32> -> tensor<4096x!tt.ptr<i32>>
  %ptrs = tt.addptr %bases, %offset : tensor<4096x!tt.ptr<i32>>, tensor<4096xi32>
  %old = tt.atomic_rmw add, acq_rel, gpu, %ptrs, %updates, %mask : (tensor<4096x!tt.ptr<i32>>, tensor<4096xi32>, tensor<4096xi1>) -> tensor<4096xi32>
  tt.return %old : tensor<4096xi32>
}

// -----

// Multidimensional chunking preserves the compare/update order and writes
// the returned old values to the matching rows of the complete result.
// CHECK-LABEL: tt.func @cas_chunks(
// CHECK: %[[RESULT:.*]] = memref.alloc() : memref<64x64xi32>
// CHECK: scf.for %[[ROW:[^ ]+]] =
// CHECK: hivm.hir.custom
// CHECK-SAME: operate=cas
// CHECK-SAME: tensor<1024xi64>
// CHECK: %[[DEST:.*]] = memref.subview %[[RESULT]][%[[ROW]], 0] [16, 64] [1, 1]
// CHECK: bufferization.materialize_in_destination {{.*}} in writable %[[DEST]]
// CHECK: %[[OLD:.*]] = bufferization.to_tensor %[[RESULT]]
// CHECK: tt.return %[[OLD]]
tt.func @cas_chunks(%base: !tt.ptr<i32>, %compare: tensor<64x64xi32>, %updates: tensor<64x64xi32>) -> tensor<64x64xi32> {
  %pitch = arith.constant dense<64> : tensor<64x1xi32>
  %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %row = tt.expand_dims %range {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %col = tt.expand_dims %range {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %row_offset = arith.muli %row, %pitch : tensor<64x1xi32>
  %rows = tt.broadcast %row_offset : tensor<64x1xi32> -> tensor<64x64xi32>
  %cols = tt.broadcast %col : tensor<1x64xi32> -> tensor<64x64xi32>
  %offset = arith.addi %rows, %cols : tensor<64x64xi32>
  %bases = tt.splat %base : !tt.ptr<i32> -> tensor<64x64x!tt.ptr<i32>>
  %ptrs = tt.addptr %bases, %offset : tensor<64x64x!tt.ptr<i32>>, tensor<64x64xi32>
  %old = tt.atomic_cas acq_rel, gpu, %ptrs, %compare, %updates : (tensor<64x64x!tt.ptr<i32>>, tensor<64x64xi32>, tensor<64x64xi32>) -> tensor<64x64xi32>
  tt.return %old : tensor<64x64xi32>
}
