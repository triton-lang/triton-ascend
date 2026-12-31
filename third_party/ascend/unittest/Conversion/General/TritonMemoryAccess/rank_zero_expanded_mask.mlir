// RUN: triton-opt %s --triton-convert-memory-access --verify-each --split-input-file | FileCheck %s --check-prefixes=CHECK,CONVERT
// RUN: triton-opt %s --triton-memory-access --verify-each --split-input-file | FileCheck %s --check-prefixes=CHECK,FULL

// The shape alone cannot encode a false rank-zero splat. Expanding it
// into eight lanes must not turn a suppressed write into a full copy.
// CHECK-LABEL: tt.func public @rank_zero_mask_expansion(
// CHECK-SAME: %[[GATE:[^:]+]]: i1,
// CONVERT: %[[T:.*]] = tt.splat %[[GATE]]
// CONVERT: %[[BIT:.*]] = tensor.extract %[[T]][]
// CONVERT: scf.if %[[BIT]]
// CONVERT: memref.copy
// FULL: %[[SIZE:.*]] = arith.constant 8 : index
// FULL: %[[ACTIVE:.*]] = arith.index_castui %[[GATE]] : i1 to index
// FULL: %[[N:.*]] = arith.muli %[[ACTIVE]], %[[SIZE]] : index
// FULL: %[[SRC:.*]] = tensor.extract_slice {{.*}} [%[[N]]] [1]
// FULL: %[[DEST:.*]] = memref.subview {{.*}} [%[[N]]] [1]
// FULL: bufferization.materialize_in_destination %[[SRC]] in writable %[[DEST]]
// CHECK: tt.return
tt.func public @rank_zero_mask_expansion(%dst: !tt.ptr<f32>, %gate: i1, %data: tensor<8xf32>) {
  %scalar_mask = tt.splat %gate : i1 -> tensor<i1>
  %one = tt.expand_dims %scalar_mask {axis = 0 : i32} : tensor<i1> -> tensor<1xi1>
  %mask = tt.broadcast %one : tensor<1xi1> -> tensor<8xi1>
  %lanes = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %p = tt.addptr %base, %lanes : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %p, %data, %mask : tensor<8x!tt.ptr<f32>>
  tt.return
}

// -----

// Both the scalar gate and the tensor bit must guard the write.
// CHECK-LABEL: tt.func public @rank_zero_split_mask(
// CHECK-SAME: %[[GATE:[^:]+]]: i1, %[[OTHER:[^:]+]]: tensor<i1>,
// CHECK: %[[SPLAT:.*]] = tt.splat %[[GATE]]
// CHECK: %[[AND:.*]] = arith.andi %[[SPLAT]], %[[OTHER]]
// CHECK: %[[BIT:.*]] = tensor.extract %[[AND]][] : tensor<i1>
// CHECK: scf.if %[[BIT]]
// CHECK: memref.copy
// CHECK: tt.return
tt.func public @rank_zero_split_mask(%dst: !tt.ptr<f32>, %gate: i1, %other: tensor<i1>, %data: tensor<8xf32>) {
  %scalar_mask = tt.splat %gate : i1 -> tensor<i1>
  %and = arith.andi %scalar_mask, %other : tensor<i1>
  %one = tt.expand_dims %and {axis = 0 : i32} : tensor<i1> -> tensor<1xi1>
  %mask = tt.broadcast %one : tensor<1xi1> -> tensor<8xi1>
  %lanes = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %p = tt.addptr %base, %lanes : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %p, %data, %mask : tensor<8x!tt.ptr<f32>>
  tt.return
}
