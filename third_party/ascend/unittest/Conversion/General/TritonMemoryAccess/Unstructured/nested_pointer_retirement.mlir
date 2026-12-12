// RUN: triton-opt %s --triton-control-flow-opt --triton-memory-access | FileCheck %s
// RUN: triton-opt %s --triton-control-flow-opt --triton-memory-access | FileCheck %s --check-prefix=COUNT
//
// Nested scalar and tensor pointer carriers must retain their live offsets.
// Retired copies must not remain in the function and duplicate its stores.

// CHECK-LABEL: tt.func public @nested_pointer_retirement(
// CHECK: scf.for {{.*}} iter_args(%[[OUTER_CURSOR:[^ ]+]] = {{[^,]+}}, %[[OUTER_OFF:[^ ]+]] = {{[^)]+}}) -> (i64, i32)
// CHECK: %[[INNER:.*]]:2 = scf.for {{.*}} iter_args(%[[CURSOR:[^ ]+]] = {{[^,]+}}, %[[OFF:[^ ]+]] = %[[OUTER_OFF]]) -> (i64, i32)
// CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFF]] : i32 to index
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[INDEX]]], sizes: [4], strides: [1]
// CHECK: %[[L:.*]] = memref.load
// CHECK: %[[V:.*]] = tt.splat %[[L]] : i32 -> tensor<4xi32>
// CHECK: bufferization.materialize_in_destination %[[V]] in writable %[[DST]]
// CHECK-DAG: %[[NEXT_CURSOR:.*]] = arith.addi %[[CURSOR]], %{{[^ ]+}} : i64
// CHECK-DAG: %[[NEXT_OFF:.*]] = arith.addi %[[OFF]], %{{[^ ]+}} : i32
// CHECK: scf.yield %[[NEXT_CURSOR]], %[[NEXT_OFF]] : i64, i32
// CHECK: scf.yield %{{[^,]+}}, %[[INNER]]#1 : i64, i32
// CHECK: tt.return
// COUNT-LABEL: tt.func public @nested_pointer_retirement(
// COUNT-COUNT-2: scf.for
// COUNT-NOT: scf.for
// COUNT: bufferization.materialize_in_destination
// COUNT-NOT: bufferization.materialize_in_destination
// COUNT-NOT: memref.store
// COUNT-NOT: scf.for
// COUNT: tt.return
tt.func public @nested_pointer_retirement(%base: !tt.ptr<i32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %step = arith.constant dense<1> : tensor<4xi32>
  %splat = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
  %initial = tt.addptr %splat, %range : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
  %outer:2 = scf.for %i = %c0 to %n step %c1 iter_args(%p = %base, %v = %initial) -> (!tt.ptr<i32>, tensor<4x!tt.ptr<i32>>) : i32 {
    %inner:2 = scf.for %j = %c0 to %n step %c1 iter_args(%q = %p, %w = %v) -> (!tt.ptr<i32>, tensor<4x!tt.ptr<i32>>) : i32 {
      %y = tt.load %q : !tt.ptr<i32>
      %ys = tt.splat %y : i32 -> tensor<4xi32>
      tt.store %w, %ys : tensor<4x!tt.ptr<i32>>
      %nextq = tt.addptr %q, %c1 : !tt.ptr<i32>, i32
      %nextw = tt.addptr %w, %step : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
      scf.yield %nextq, %nextw : !tt.ptr<i32>, tensor<4x!tt.ptr<i32>>
    }
    scf.yield %inner#0, %inner#1 : !tt.ptr<i32>, tensor<4x!tt.ptr<i32>>
  }
  tt.return
}
