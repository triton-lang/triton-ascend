// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --implicit-check-not=triton_indirect --implicit-check-not=memref.load

// The predicate varies by column, but is shared by all eight rows. Fill
// directly into the result allocation, then copy only active columns. The
// positive stride is four elements in both GM and the local tile.
// CHECK-LABEL: tt.func @masked_columns(
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK: %[[MASK:.*]] = tt.broadcast {{.*}} : tensor<1x4xi1> -> tensor<8x4xi1>
// CHECK: %[[RESULT:.*]] = memref.alloc() : memref<8x4xf32>
// CHECK: linalg.fill ins(%arg2 : f32) outs(%[[RESULT]] : memref<8x4xf32>)
// CHECK: scf.for %[[COL:.*]] = %[[ZERO]] to %[[FOUR]] step
// CHECK: %[[ACTIVE:.*]] = tensor.extract %[[MASK]][%[[ZERO]], %[[COL]]]
// CHECK: scf.if %[[ACTIVE]] {
// CHECK: %[[GM:.*]] = memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [8], strides: [4]
// CHECK: %[[SLICE:.*]] = memref.subview %[[RESULT]][0, %[[COL]]] [8, 1] [1, 1]
// CHECK: memref.copy %[[GM]], %[[SLICE]]
// CHECK: bufferization.to_tensor %[[RESULT]] restrict writable
// CHECK: tt.return
tt.func @masked_columns(%base: !tt.ptr<f32>, %gate: tensor<4xi1>, %padding: f32) -> tensor<8x4xf32> {
  %rows = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %cols = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %four = arith.constant dense<4> : tensor<8xi32>
  %rowoff = arith.muli %rows, %four : tensor<8xi32>
  %r = tt.expand_dims %rowoff {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %rb = tt.broadcast %r : tensor<8x1xi32> -> tensor<8x4xi32>
  %cb = tt.broadcast %c : tensor<1x4xi32> -> tensor<8x4xi32>
  %offset = arith.addi %rb, %cb : tensor<8x4xi32>
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<8x4x!tt.ptr<f32>>
  %ptr = tt.addptr %bases, %offset : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
  %g = tt.expand_dims %gate {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
  %mask = tt.broadcast %g : tensor<1x4xi1> -> tensor<8x4xi1>
  %other = tt.splat %padding : f32 -> tensor<8x4xf32>
  %value = tt.load %ptr, %mask, %other : tensor<8x4x!tt.ptr<f32>>
  tt.return %value : tensor<8x4xf32>
}
