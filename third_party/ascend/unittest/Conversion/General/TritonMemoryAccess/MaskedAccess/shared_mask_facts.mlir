// RUN: triton-opt %s '--triton-memory-access=compile-mode=simd' --verify-each | FileCheck %s --implicit-check-not=tt.store

// The same broadcast(and(prefix, gate)) is used in sibling regions. Its
// rectangle and residual must be materialized before the branch and reused.
// Inactive rows execute no stores, and the gate still guards every active row.
// CHECK-LABEL: tt.func @shared_broadcast_mask(
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[EIGHT:.*]] = arith.constant 8 : index
// CHECK: %[[EXP:.*]] = tt.expand_dims %arg3
// CHECK: %[[GATE:.*]] = tt.broadcast %[[EXP]] : tensor<8x1xi1> -> tensor<8x4xi1>
// CHECK: %[[LIMIT:.*]] = arith.index_cast %arg2 : i32 to index
// CHECK: %[[LOWER:.*]] = arith.maxsi {{.*}} : index
// CHECK: %[[END:.*]] = arith.minsi {{.*}} : index
// CHECK: scf.if %arg4 {
// CHECK: scf.for %[[I:.*]] = %[[ZERO]] to %[[END]] step
// CHECK: %[[ON:.*]] = tensor.extract %[[GATE]][%[[I]], %[[ZERO]]]
// CHECK: scf.if %[[ON]] {
// CHECK: memref.copy
// CHECK: } else {
// CHECK: scf.for %[[I2:.*]] = %[[ZERO]] to %[[END]] step
// CHECK: %[[ON2:.*]] = tensor.extract %[[GATE]][%[[I2]], %[[ZERO]]]
// CHECK: scf.if %[[ON2]] {
// CHECK: memref.copy
// CHECK: tt.return
tt.func @shared_broadcast_mask(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %limit: i32, %gate: tensor<8xi1>, %take: i1, %values: tensor<8x4xi32>) {
  %rows = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %cols = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %limitv = tt.splat %limit : i32 -> tensor<8xi32>
  %prefix = arith.cmpi slt, %rows, %limitv : tensor<8xi32>
  %both = arith.andi %prefix, %gate : tensor<8xi1>
  %maskrow = tt.expand_dims %both {axis = 1 : i32} : tensor<8xi1> -> tensor<8x1xi1>
  %mask = tt.broadcast %maskrow : tensor<8x1xi1> -> tensor<8x4xi1>
  %four = arith.constant dense<4> : tensor<8xi32>
  %rowoff = arith.muli %rows, %four : tensor<8xi32>
  %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %rb = tt.broadcast %r : tensor<8x1xi32> -> tensor<8x4xi32>
  %cb = tt.broadcast %c : tensor<1x4xi32> -> tensor<8x4xi32>
  %offset = arith.addi %rb, %cb : tensor<8x4xi32>
  %pb = tt.splat %p : !tt.ptr<i32> -> tensor<8x4x!tt.ptr<i32>>
  %qb = tt.splat %q : !tt.ptr<i32> -> tensor<8x4x!tt.ptr<i32>>
  %pp = tt.addptr %pb, %offset : tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>
  %qp = tt.addptr %qb, %offset : tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>
  scf.if %take {
    tt.store %pp, %values, %mask : tensor<8x4x!tt.ptr<i32>>
  } else {
    tt.store %qp, %values, %mask : tensor<8x4x!tt.ptr<i32>>
  }
  tt.return
}
