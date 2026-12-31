// RUN: triton-opt %s --triton-canonicalize-memory-access '--triton-convert-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s

// Even a raw scalar input must keep the observed value and the CAS retry
// on VECTOR. Only the result handed off via the one-lane buffer may escape.
// CHECK-LABEL: tt.func public @mixed_scalar_return(
// CHECK-SAME: hivm.core_ratio = array<i32: 1, 1>
// CHECK: tt.dot
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: hivm.hir.dcci
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK: %[[BUF:[^ ]+]] = memref.alloc() : memref<1xi32>
// CHECK: scope.scope
// CHECK: %[[OLD:[^ ]+]] = scf.while
// CHECK: arith.minui
// CHECK: operate=cas
// CHECK: scf.condition
// CHECK: memref.store %[[OLD]], %[[BUF]]
// CHECK: scope.return
// CHECK: } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CHECK: %[[T:[^ ]+]] = bufferization.to_tensor %[[BUF]]
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: hivm.hir.dcci
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK: %[[E:[^ ]+]] = tensor.extract %[[T]]
// CHECK: tt.return {{.*}}, %[[E]]
tt.func public @mixed_scalar_return(%p: !tt.ptr<i32>, %v: i32,
    %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
    %acc: tensor<16x16xf32>) -> (tensor<16x16xf32>, i32) {
  %d = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %old = tt.atomic_rmw umin, acq_rel, gpu, %p, %v : (!tt.ptr<i32>, i32) -> i32
  tt.return %d, %old : tensor<16x16xf32>, i32
}

// The predicate still limits the trip count to zero or one.
// CHECK-LABEL: tt.func public @mixed_scalar_masked(
// CHECK: arith.index_castui
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: hivm.hir.dcci
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK: %[[BUF:[^ ]+]] = memref.alloc() : memref<1xi32>
// CHECK: scf.for
// CHECK: scope.scope
// CHECK: %[[OLD:[^ ]+]] = scf.while
// CHECK: arith.maxui
// CHECK: operate=cas
// CHECK: memref.store %[[OLD]], %[[BUF]]
// CHECK: scope.return
// CHECK: } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CHECK: } {ExtractedLoadOrStore}
// CHECK: %[[T:[^ ]+]] = bufferization.to_tensor %[[BUF]]
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: hivm.hir.dcci
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK: %[[E:[^ ]+]] = tensor.extract %[[T]]
// CHECK: %[[S:[^ ]+]] = arith.select {{.*}}, %[[E]],
// CHECK: tt.return {{.*}}, %[[S]]
tt.func public @mixed_scalar_masked(%p: !tt.ptr<i32>, %v: i32, %on: i1,
    %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
    %acc: tensor<16x16xf32>) -> (tensor<16x16xf32>, i32) {
  %d = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %old = tt.atomic_rmw umax, acq_rel, gpu, %p, %v, %on : (!tt.ptr<i32>, i32, i1) -> i32
  %result = arith.select %on, %old, %v : i32
  tt.return %d, %result : tensor<16x16xf32>, i32
}
