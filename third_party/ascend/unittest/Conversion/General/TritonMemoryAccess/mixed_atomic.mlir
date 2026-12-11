// RUN: not triton-opt %s --triton-memory-access 2>&1 | FileCheck %s
// RUN: not triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' 2>&1 | FileCheck %s

// Both targets must preserve the old value in every executing subblock.
// CHECK: this atomic requires one AIV executor per program to observe the old value
tt.func public @mixed_old(%p: !tt.ptr<i32>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> (tensor<16x16xf32>, i32) {
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %one = arith.constant 1 : i32
  %old = tt.atomic_rmw add, relaxed, cta, %p, %one : (!tt.ptr<i32>, i32) -> i32
  tt.return %dot, %old : tensor<16x16xf32>, i32
}
