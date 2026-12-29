// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefixes=CHECK,SIMD --implicit-check-not='!tt.ptr'
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefixes=CHECK,VF --implicit-check-not='!tt.ptr'

// The pointer argument has no defining op. Read one GM element and keep
// the original rank-zero tensor at the function boundary.
// CHECK-LABEL: tt.func @rank_zero_load(
// CHECK: %[[READ:.*]] = memref.load {{.*}} : memref<1xf32
// CHECK: memref.store %[[READ]], %[[BUF:.*]][] : memref<f32>
// CHECK: %[[VALUE:.*]] = bufferization.to_tensor %[[BUF]]
// CHECK: tt.return %[[VALUE]] : tensor<f32>
tt.func @rank_zero_load(%src: !tt.ptr<f32>) -> tensor<f32> {
  %ptr = tt.splat %src : !tt.ptr<f32> -> tensor<!tt.ptr<f32>>
  %value = tt.load %ptr : tensor<!tt.ptr<f32>>
  tt.return %value : tensor<f32>
}

// CHECK-LABEL: tt.func public @rank_zero_store(
// CHECK: %[[LANE:.*]] = tensor.extract %arg1[] : tensor<f32>
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg0 to offset: [{{.*}}], sizes: [1], strides: [1]
// CHECK: memref.store %[[LANE]], %[[STAGING:[a-zA-Z0-9_]+]][
// CHECK: memref.copy %[[STAGING]], %[[DST]]
// CHECK: tt.return
tt.func public @rank_zero_store(%dst: !tt.ptr<f32>, %value: tensor<f32>) {
  %ptr = tt.splat %dst : !tt.ptr<f32> -> tensor<!tt.ptr<f32>>
  tt.store %ptr, %value : tensor<!tt.ptr<f32>>
  tt.return
}

// The mask has no axes to clip. Guard the read itself and keep the fill
// value when the single lane is inactive.
// CHECK-LABEL: tt.func @rank_zero_masked(
// CHECK-NOT: memref.load
// CHECK: %[[SELECTED:.*]] = scf.if {{.*}} -> (f32)
// CHECK: %[[ACTIVE:.*]] = memref.load
// CHECK: scf.yield %[[ACTIVE]] : f32
// CHECK: } else {
// CHECK-NOT: memref.load
// CHECK: %[[OTHER:.*]] = tensor.extract %arg2[] : tensor<f32>
// CHECK: scf.yield %[[OTHER]] : f32
// CHECK: memref.store %[[SELECTED]], %{{.*}}[] : memref<f32>
// CHECK: tt.return
tt.func @rank_zero_masked(%src: !tt.ptr<f32>, %flag: i1, %fill: tensor<f32>) -> tensor<f32> {
  %ptr = tt.splat %src : !tt.ptr<f32> -> tensor<!tt.ptr<f32>>
  %mask = tt.splat %flag : i1 -> tensor<i1>
  %value = tt.load %ptr, %mask, %fill : tensor<!tt.ptr<f32>>
  tt.return %value : tensor<f32>
}

// Each target primitive returns the old GM value for the single lane.
// CHECK-LABEL: tt.func @rank_zero_add(
// CHECK: tensor.extract %arg1[] : tensor<i32>
// SIMD: %[[OLD:.*]] = scf.while
// SIMD: hfusion.atomic_cas
// VF: %[[ADD:.*]] = hivm.hir.custom
// VF-SAME: operate=add
// VF: %[[OLD:.*]] = tensor.extract %[[ADD]]
// CHECK: memref.store %[[OLD]], %{{.*}}[] : memref<i32>
// CHECK: tt.return {{.*}} : tensor<i32>
tt.func @rank_zero_add(%base: !tt.ptr<i32>, %value: tensor<i32>) -> tensor<i32> {
  %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<!tt.ptr<i32>>
  %old = tt.atomic_rmw add, acq_rel, gpu, %ptr, %value : (tensor<!tt.ptr<i32>>, tensor<i32>) -> tensor<i32>
  tt.return %old : tensor<i32>
}

// CHECK-LABEL: tt.func @rank_zero_cas(
// CHECK: tensor.extract %arg1[] : tensor<i32>
// SIMD: %[[CAS:.*]] = hfusion.atomic_cas
// VF: %[[CAS:.*]] = hivm.hir.custom
// VF-SAME: operate=cas
// CHECK: %[[SEEN:.*]] = tensor.extract %[[CAS]]
// CHECK: memref.store %[[SEEN]], %{{.*}}[] : memref<i32>
// CHECK: tt.return {{.*}} : tensor<i32>
tt.func @rank_zero_cas(%base: !tt.ptr<i32>, %cmp: tensor<i32>, %value: tensor<i32>) -> tensor<i32> {
  %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<!tt.ptr<i32>>
  %old = tt.atomic_cas acq_rel, gpu, %ptr, %cmp, %value : (tensor<!tt.ptr<i32>>, tensor<i32>, tensor<i32>) -> tensor<i32>
  tt.return %old : tensor<i32>
}
