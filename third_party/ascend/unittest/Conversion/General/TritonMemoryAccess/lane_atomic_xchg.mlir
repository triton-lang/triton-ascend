// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s

// A runtime origin may wrap in i32. An unused XCHG still uses the hardware
// atomic at each exact active address, without requiring a whole-block view.
// CHECK-LABEL: tt.func @wrapped_xchg(
// CHECK: %[[OFFSETS:.*]] = arith.addi {{.*}} : tensor<8xi32>
// CHECK: %[[WIDE:.*]] = arith.extsi %[[OFFSETS]] : tensor<8xi32> to tensor<8xi64>
// CHECK: scf.for %[[LANE:[^ ]+]] =
// CHECK: %[[ACTIVE:.*]] = tensor.extract %arg3[%[[LANE]]]
// CHECK: %[[OFFSET:.*]] = tensor.extract %[[WIDE]][%[[LANE]]]
// CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFFSET]] : i64 to index
// CHECK: scf.if %[[ACTIVE]] {
// CHECK: %[[VALUE:.*]] = tensor.extract %arg2[%[[LANE]]]
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[INDEX]]], sizes: [1], strides: [1]
// CHECK: %[[SINGLE:.*]] = tensor.from_elements %[[VALUE]] : tensor<1xf32>
// CHECK: %[[INPUT:.*]] = bufferization.to_memref %[[SINGLE]] : memref<1xf32, strided<[1], offset: ?>>
// CHECK: hfusion.atomic_xchg ins(%[[INPUT]] : memref<1xf32, strided<[1], offset: ?>>) outs(%[[DST]]
// CHECK: tt.return
tt.func @wrapped_xchg(%base: !tt.ptr<f32>, %origin: i32, %value: tensor<8xf32>, %mask: tensor<8xi1>) {
  %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %origins = tt.splat %origin : i32 -> tensor<8xi32>
  %offsets = arith.addi %origins, %range : tensor<8xi32>
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %bases, %offsets : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %old = tt.atomic_rmw exch, acq_rel, gpu, %ptr, %value, %mask : (tensor<8x!tt.ptr<f32>>, tensor<8xf32>, tensor<8xi1>) -> tensor<8xf32>
  tt.return
}

// Used results must come from the atomic itself, not a pre-update GM copy.
// A residual mask keeps each aliased lane in a separate critical section.
// CHECK-LABEL: tt.func @fetch_xchg(
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: %[[P:.*]] = tensor.extract %arg2[%[[I]]]
// CHECK-NOT: memref.copy
// CHECK: %[[VALUE:.*]] = scf.if %[[P]] -> (f32)
// CHECK-NOT: memref.copy
// CHECK: %[[OLD:.*]] = hfusion.atomic_xchg
// CHECK-SAME: -> tensor<1xf32>
// CHECK: %[[SCALAR:.*]] = tensor.extract %[[OLD]][{{.*}}]
// CHECK: scf.yield %[[SCALAR]] : f32
// CHECK: memref.store %[[VALUE]],
// CHECK: tt.return
tt.func @fetch_xchg(%base: !tt.ptr<f32>, %value: tensor<8xf32>, %mask: tensor<8xi1>) -> tensor<8xf32> {
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %old = tt.atomic_rmw exch, acq_rel, gpu, %ptr, %value, %mask : (tensor<8x!tt.ptr<f32>>, tensor<8xf32>, tensor<8xi1>) -> tensor<8xf32>
  tt.return %old : tensor<8xf32>
}

// CHECK-LABEL: tt.func @fetch_xor_i64(
// CHECK: scf.for
// CHECK-NOT: memref.copy
// CHECK: %[[VALUE:.*]] = scf.if {{.*}} -> (i64)
// CHECK-NOT: memref.copy
// CHECK: %[[RESULT:.*]] = scf.while
// CHECK: arith.xori {{.*}} : i64
// CHECK: %[[OLD:.*]] = hfusion.atomic_cas
// CHECK-SAME: -> tensor<1xi64>
// CHECK: %[[SCALAR:.*]] = tensor.extract %[[OLD]][{{.*}}]
// CHECK: %[[RETRY:.*]] = arith.cmpi ne, %[[SCALAR]], {{.*}} : i64
// CHECK: scf.condition(%[[RETRY]]) %[[SCALAR]] : i64
// CHECK: scf.yield %[[RESULT]] : i64
// CHECK: memref.store %[[VALUE]],
// CHECK: tt.return
tt.func @fetch_xor_i64(%base: !tt.ptr<i64>, %value: tensor<8xi64>, %mask: tensor<8xi1>) -> tensor<8xi64> {
  %ptr = tt.splat %base : !tt.ptr<i64> -> tensor<8x!tt.ptr<i64>>
  %old = tt.atomic_rmw xor, acq_rel, gpu, %ptr, %value, %mask : (tensor<8x!tt.ptr<i64>>, tensor<8xi64>, tensor<8xi1>) -> tensor<8xi64>
  tt.return %old : tensor<8xi64>
}
