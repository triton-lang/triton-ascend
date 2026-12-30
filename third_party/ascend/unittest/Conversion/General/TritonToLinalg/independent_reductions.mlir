// RUN: triton-opt --triton-to-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @sum_product
// CHECK-DAG: arith.constant 0.000000e+00 : f32
// CHECK-DAG: arith.constant 1.000000e+00 : f32
// CHECK: linalg.reduce
// CHECK-SAME: dimensions = [1]
// CHECK: arith.addf
// CHECK: linalg.reduce
// CHECK-SAME: dimensions = [1]
// CHECK: arith.mulf
// CHECK-NOT: tt.reduce
// CHECK: return
func.func @sum_product(%x: tensor<4x8x8xf32>, %y: tensor<4x8x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %r:2 = "tt.reduce"(%x, %y) <{axis = 1 : i32}> ({
  ^bb0(%x0: f32, %y0: f32, %x1: f32, %y1: f32):
    %s = arith.addf %x0, %x1 : f32
    %p = arith.mulf %y0, %y1 : f32
    tt.reduce.return %s, %p : f32, f32
  }) : (tensor<4x8x8xf32>, tensor<4x8x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>)
  return %r#0, %r#1 : tensor<4x8xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func.func @three_sums
// CHECK-COUNT-3: linalg.reduce
// CHECK-NOT: tt.reduce
// CHECK: return
func.func @three_sums(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>, %z: tensor<16x16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) {
  %r:3 = "tt.reduce"(%x, %y, %z) <{axis = 1 : i32}> ({
  ^bb0(%x0: f32, %y0: f32, %z0: f32, %x1: f32, %y1: f32, %z1: f32):
    %s = arith.addf %x0, %x1 : f32
    %q = arith.addf %y0, %y1 : f32
    %c = arith.addf %z0, %z1 : f32
    tt.reduce.return %s, %q, %c : f32, f32, f32
  }) : (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  return %r#0, %r#1, %r#2 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>
}
