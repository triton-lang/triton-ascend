// RUN: triton-opt %s --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each | FileCheck %s
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s

// The dead dot must not impose a MIX ratio on the surviving extrema.
// CHECK-LABEL: tt.func public @masked_rmw_dot
// CHECK-NOT: tt.dot
// CHECK: arith.maxsi
// CHECK: hfusion.atomic_cas
// CHECK: arith.minui
// CHECK: hfusion.atomic_cas
// CHECK: tt.return
tt.func public @masked_rmw_dot(%p: !tt.ptr<f32>, %value: f32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) attributes {hivm.core_ratio = array<i32: 1, 2>} {
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %ptrs = tt.splat %p : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %none = arith.constant dense<false> : tensor<16x16xi1>
  %ignored = tt.atomic_rmw fadd, relaxed, gpu, %ptrs, %dot, %none : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>, tensor<16x16xi1>) -> tensor<16x16xf32>
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %x = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i32>, i32, i1) -> i32
  %y = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}
