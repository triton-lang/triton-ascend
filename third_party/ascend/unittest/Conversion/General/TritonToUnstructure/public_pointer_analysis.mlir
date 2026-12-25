// RUN: triton-opt %s --triton-to-unstructure --verify-each --split-input-file | FileCheck %s

// Equal addresses do not allow an unconditional load when all lanes can be
// masked. Keep the extracted predicate on the actual scalar access.
// CHECK-LABEL: tt.func @uniform_masked
// CHECK: scf.for
// CHECK: %[[MASK:.*]] = tensor.extract
// CHECK: tt.load {{.*}}, %[[MASK]],
// CHECK: tt.return
tt.func @uniform_masked(%base: !tt.ptr<f32>, %mask: tensor<4xi1>) -> tensor<4xf32> {
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %other = arith.constant dense<0.0> : tensor<4xf32>
  %value = tt.load %ptr, %mask, %other : tensor<4x!tt.ptr<f32>>
  tt.return %value : tensor<4xf32>
}
