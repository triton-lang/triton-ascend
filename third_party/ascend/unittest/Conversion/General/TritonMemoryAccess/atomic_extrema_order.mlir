// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s

// Even an unused add result cannot bypass the software CAS protecting an
// unsigned extremum. Distinct formal parameters may alias at launch.
// CHECK-LABEL: tt.func public @add_and_extremum
// CHECK-NOT: hivm.hir.store
// CHECK: scf.while
// CHECK: arith.addf
// CHECK: hfusion.atomic_cas
// CHECK-NOT: hivm.hir.store
// CHECK: scf.while
// CHECK: arith.maxui
// CHECK: hfusion.atomic_cas
// CHECK-NOT: hivm.hir.store
// CHECK: tt.return
tt.func public @add_and_extremum(%p: !tt.ptr<f32>, %q: !tt.ptr<i32>, %x: f32, %y: i32) {
  %a = tt.atomic_rmw fadd, relaxed, gpu, %p, %x : (!tt.ptr<f32>, f32) -> f32
  %b = tt.atomic_rmw umax, relaxed, gpu, %q, %y : (!tt.ptr<i32>, i32) -> i32
  tt.return
}

// A different function without unsigned extrema still uses DMA.
// CHECK-LABEL: tt.func public @unrelated_add
// CHECK: hivm.hir.store
// CHECK-SAME: atomic = <add>
// CHECK-NOT: scf.while
// CHECK: tt.return
tt.func public @unrelated_add(%p: !tt.ptr<f32>, %x: f32) {
  %a = tt.atomic_rmw fadd, relaxed, gpu, %p, %x : (!tt.ptr<f32>, f32) -> f32
  tt.return
}
