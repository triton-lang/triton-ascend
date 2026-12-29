// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s
// RUN: triton-opt %s --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each | FileCheck %s
// RUN: not triton-opt %s --triton-convert-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=RAW
// RUN: sed 's/dense<false>/dense<true>/' %s | not triton-opt --triton-memory-access 2>&1 | FileCheck %s --check-prefix=LIVE

// No lane participates, so the signed i64 min must not force a 1:1 ratio.
// Keep this file independent of any module containing umin or umax.
// RAW: error: 'tt.atomic_rmw' op requires triton-canonicalize-memory-access before conversion
// CHECK-LABEL: tt.func public @inactive_signed_min
// CHECK-SAME: hivm.core_ratio = array<i32: 1, 2>
// CHECK: %[[DOT:[^ ]+]] = tt.dot
// CHECK-NOT: atomic
// CHECK-NOT: scf.while
// CHECK: tt.return %[[DOT]] : tensor<16x16xf32>
// LIVE: mixed atomic readback requires a 1:1 core ratio
tt.func public @inactive_signed_min(%p: !tt.ptr<i64>, %v: tensor<4xi64>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.core_ratio = array<i32: 1, 2>} {
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %ptrs = tt.splat %p : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
  %mask = arith.constant dense<false> : tensor<4xi1>
  %unused = tt.atomic_rmw min, relaxed, gpu, %ptrs, %v, %mask : (tensor<4x!tt.ptr<i64>>, tensor<4xi64>, tensor<4xi1>) -> tensor<4xi64>
  tt.return %dot : tensor<16x16xf32>
}

// Running Canonicalize without Optimize sees this mask before the splat folder.
// CHECK-LABEL: tt.func public @inactive_splat_min
// CHECK-SAME: hivm.core_ratio = array<i32: 1, 2>
// CHECK: %[[DOT:[^ ]+]] = tt.dot
// CHECK-NOT: atomic
// CHECK-NOT: scf.while
// CHECK: tt.return %[[DOT]] : tensor<16x16xf32>
tt.func public @inactive_splat_min(%p: !tt.ptr<i64>, %v: tensor<4xi64>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.core_ratio = array<i32: 1, 2>} {
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %ptrs = tt.splat %p : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
  %off = arith.constant false
  %mask = tt.splat %off : i1 -> tensor<4xi1>
  %unused = tt.atomic_rmw min, relaxed, gpu, %ptrs, %v, %mask : (tensor<4x!tt.ptr<i64>>, tensor<4xi64>, tensor<4xi1>) -> tensor<4xi64>
  tt.return %dot : tensor<16x16xf32>
}
