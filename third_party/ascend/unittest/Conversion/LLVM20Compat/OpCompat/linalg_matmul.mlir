// RUN: triton-opt %s --export-bishengir | FileCheck %s
// CHECK-LABEL: func.func @matmul
// CHECK: %{{.*}} = linalg.matmul ins(%{{.*}} : tensor<4x8xf32>, tensor<8x4xf32>)
// CHECK-SAME: outs(%{{.*}} : tensor<4x4xf32>) -> tensor<4x4xf32>
// CHECK: return %{{.*}} : tensor<4x4xf32>
// CHECK-NOT: linalg.matmul{{[[:space:]]+}}indexing_maps{{[[:space:]]}}*=

func.func @matmul(%A: tensor<4x8xf32>, %B: tensor<8x4xf32>, %C: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x4xf32>)
                     outs(%C : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @transpose_b
// CHECK: linalg.generic
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield
func.func @transpose_b(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %0 = linalg.matmul indexing_maps = [
     affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>,
     affine_map<(m, n, k) -> (m, n)>]
     ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>)
     outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
