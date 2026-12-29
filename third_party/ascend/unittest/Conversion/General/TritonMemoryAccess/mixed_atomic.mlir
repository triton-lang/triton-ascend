// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefixes=CHECK,SW
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefixes=CHECK,VF
// RUN: triton-opt %s --triton-memory-access --triton-to-linalg=global-kernel=false --verify-each | FileCheck %s --check-prefix=LOWERED
// RUN: sed 's/ -> (tensor<16x16xf32>, i32) {/ -> (tensor<16x16xf32>, i32) attributes {hivm.core_ratio = array<i32: 1, 2>} {/' %s | not triton-opt --triton-memory-access 2>&1 | FileCheck %s --check-prefix=CONFLICT

// RUN: sed 's/ -> (tensor<16x16xf32>, i32) {/ -> (tensor<16x16xf32>, i32) attributes {hivm.core_ratio = #hivm.core_ratio<1, 1>} {/' %s | triton-opt --triton-memory-access --verify-each | FileCheck %s --check-prefix=TYPED

// TYPED-LABEL: tt.func public @mixed_old
// TYPED-SAME: hivm.core_ratio = #hivm.core_ratio<1, 1>
// A single vector subblock must observe the old value. Preserve the ratio
// when rebuilding the kernel signature, and diagnose conflicting requests.
// CHECK-LABEL: tt.func public @mixed_old
// CHECK-SAME: hivm.core_ratio = array<i32: 1, 1>
// CHECK: tt.dot
// SW-NOT: llvm.load volatile
// SW: hivm.hir.sync_block_lock
// SW: memref.copy
// SW: hivm.hir.store
// SW-SAME: {already_sync} atomic = <add>
// SW: hivm.hir.sync_block_unlock
// SW-NOT: llvm.store volatile
// VF: operate=add
// CHECK: tt.return
// LOWERED-LABEL: func.func @mixed_old
// LOWERED-SAME: hivm.core_ratio = array<i32: 1, 1>
// LOWERED: linalg.matmul
// LOWERED: return {{.*}} : tensor<16x16xf32>, i32
// CONFLICT: mixed atomic readback requires a 1:1 core ratio
tt.func public @mixed_old(%p: !tt.ptr<i32>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> (tensor<16x16xf32>, i32) {
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %one = arith.constant 1 : i32
  %old = tt.atomic_rmw add, relaxed, cta, %p, %one : (!tt.ptr<i32>, i32) -> i32
  tt.return %dot, %old : tensor<16x16xf32>, i32
}
