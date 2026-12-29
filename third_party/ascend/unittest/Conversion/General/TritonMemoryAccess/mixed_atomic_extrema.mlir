// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefixes=CHECK,SW --implicit-check-not='atomic = <max>'
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefixes=CHECK,VF --implicit-check-not='atomic = <max>'

// Both integer updates must survive. A floating DMA can corrupt NaN payloads.
// CHECK-LABEL: tt.func public @mixed_max
// CHECK-SAME: hivm.core_ratio = array<i32: 1, 1>
// CHECK: tt.dot
// SW: hivm.hir.sync_block_lock
// SW: memref.copy
// CHECK: arith.maxsi
// SW: memref.copy
// SW: hivm.hir.sync_block_unlock
// SW: } {ExtractedLoadOrStore}
// VF: operate=cas
// SW: hivm.hir.sync_block_lock
// SW: memref.copy
// CHECK: arith.minui
// SW: memref.copy
// SW: hivm.hir.sync_block_unlock
// SW: } {ExtractedLoadOrStore}
// VF: operate=cas
// CHECK: tt.return
tt.func public @mixed_max(%p: !tt.ptr<f32>, %value: f32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %x = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i32>, i32, i1) -> i32
  %y = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return %dot : tensor<16x16xf32>
}

// A singleton or rank-zero tensor has no loop after canonicalization.
// A conditional lock protects the entire scalar update on VECTOR.
// CHECK-LABEL: tt.func public @mixed_one
// CHECK: scf.if
// SW-NOT: scf.while
// SW: hivm.hir.sync_block_lock
// SW: memref.copy
// SW: memref.load
// SW: scope.scope
// CHECK: arith.minui
// SW: memref.store
// SW: scope.return
// SW: } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// SW: memref.copy
// SW: hivm.hir.sync_block_unlock
// VF: operate=cas
// CHECK: hivm.vec_only
// CHECK: tt.return
tt.func public @mixed_one(%p: !tt.ptr<i32>, %mask: tensor<1xi1>,
    %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
    %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %d = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %q = tt.splat %p : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
  %v = arith.constant dense<1> : tensor<1xi32>
  %r = tt.atomic_rmw umin, acq_rel, gpu, %q, %v, %mask : (tensor<1x!tt.ptr<i32>>, tensor<1xi32>, tensor<1xi1>) -> tensor<1xi32>
  tt.return %d : tensor<16x16xf32>
}

// A singleton or rank-zero tensor has no loop after canonicalization.
// A conditional lock protects the entire scalar update on VECTOR.
// CHECK-LABEL: tt.func public @mixed_zero
// CHECK: scf.if
// SW-NOT: scf.while
// SW: hivm.hir.sync_block_lock
// SW: memref.copy
// SW: memref.load
// SW: scope.scope
// CHECK: arith.minui
// SW: memref.store
// SW: scope.return
// SW: } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// SW: memref.copy
// SW: hivm.hir.sync_block_unlock
// VF: operate=cas
// CHECK: hivm.vec_only
// CHECK: tt.return
tt.func public @mixed_zero(%p: !tt.ptr<i32>, %mask: tensor<i1>,
    %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
    %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %d = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %q = tt.splat %p : !tt.ptr<i32> -> tensor<!tt.ptr<i32>>
  %v = arith.constant dense<1> : tensor<i32>
  %r = tt.atomic_rmw umin, acq_rel, gpu, %q, %v, %mask : (tensor<!tt.ptr<i32>>, tensor<i32>, tensor<i1>) -> tensor<i32>
  tt.return %d : tensor<16x16xf32>
}

// Clip to one lane. Its residual mask still guards the whole update.
// CHECK-LABEL: tt.func public @mixed_clipped
// CHECK-NOT: scf.for
// CHECK: scf.if
// SW: hivm.hir.sync_block_lock
// SW: memref.copy
// SW: memref.load
// SW: scope.scope
// VF: scf.while
// CHECK: arith.minui
// SW: memref.store
// SW: scope.return
// SW: } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// SW: memref.copy
// SW: hivm.hir.sync_block_unlock
// VF: operate=cas
// CHECK: hivm.vec_only
// CHECK-NOT: scf.for
// CHECK: tt.return
tt.func public @mixed_clipped(%p: !tt.ptr<i32>, %flags: !tt.ptr<i32>, %out: !tt.ptr<i32>,
    %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %d = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %f = tt.splat %flags : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %src = tt.addptr %f, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %v = tt.load %src : tensor<8x!tt.ptr<i32>>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %active = arith.cmpi ne, %v, %zero : tensor<8xi32>
  %prefix = arith.cmpi slt, %i, %one : tensor<8xi32>
  %mask = arith.andi %active, %prefix : tensor<8xi1>
  %base = tt.splat %p : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %q = tt.addptr %base, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %r = tt.atomic_rmw umin, acq_rel, gpu, %q, %one, %mask : (tensor<8x!tt.ptr<i32>>, tensor<8xi32>, tensor<8xi1>) -> tensor<8xi32>
  %ob = tt.splat %out : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %dest = tt.addptr %ob, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  tt.store %dest, %r, %mask : tensor<8x!tt.ptr<i32>>
  tt.return %d : tensor<16x16xf32>
}

// A dynamic range must retain its clipped upper bound. In particular,
// n == 0 must skip the loop rather than scan all 8192 lanes.
// CHECK-LABEL: tt.func public @mixed_dynamic_prefix
// CHECK: %[[ZERO:[^ ]+]] = arith.constant 0 : index
// CHECK: scf.for %{{[^ ]+}} = %[[ZERO]] to %{{[0-9]+}} step
// CHECK: arith.minui
// SW: hfusion.atomic_cas
// VF: operate=cas
// CHECK: } {ExtractedLoadOrStore}
// CHECK: tt.return
tt.func public @mixed_dynamic_prefix(%p: !tt.ptr<i32>, %n: i32,
    %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %d = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %i = tt.make_range {start = 0 : i32, end = 8192 : i32} : tensor<8192xi32>
  %s = tt.splat %n : i32 -> tensor<8192xi32>
  %mask = arith.cmpi slt, %i, %s : tensor<8192xi32>
  %two = arith.constant dense<2> : tensor<8192xi32>
  %idx = arith.muli %i, %two : tensor<8192xi32>
  %base = tt.splat %p : !tt.ptr<i32> -> tensor<8192x!tt.ptr<i32>>
  %q = tt.addptr %base, %idx : tensor<8192x!tt.ptr<i32>>, tensor<8192xi32>
  %r = tt.atomic_rmw umin, acq_rel, gpu, %q, %two, %mask : (tensor<8192x!tt.ptr<i32>>, tensor<8192xi32>, tensor<8192xi1>) -> tensor<8192xi32>
  tt.return %d : tensor<16x16xf32>
}

// A folded one-trip loop must not leave the retry or its old-value
// store visible to the matrix core. The tensor is consumed outside.
// CHECK-LABEL: tt.func public @mixed_one_return
// CHECK: tt.dot
// VF: scope.scope
// VF: %[[OLD:[^ ]+]] = scf.while
// VF: operate=cas
// VF: scf.condition
// VF: memref.store %[[OLD]]
// VF: scope.return
// VF: } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CHECK: bufferization.to_tensor
// CHECK: tt.return
tt.func public @mixed_one_return(%p: !tt.ptr<i32>,
    %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
    %acc: tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<1xi32>) {
  %d = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %q = tt.splat %p : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
  %v = arith.constant dense<5> : tensor<1xi32>
  %mask = arith.constant dense<true> : tensor<1xi1>
  %r = tt.atomic_rmw umin, acq_rel, gpu, %q, %v, %mask : (tensor<1x!tt.ptr<i32>>, tensor<1xi32>, tensor<1xi1>) -> tensor<1xi32>
  tt.return %d, %r : tensor<16x16xf32>, tensor<1xi32>
}
