// RUN: triton-opt --triton-memory-access --split-input-file %s | FileCheck %s

tt.func public @test_non_splat_mask(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
  %non_splat_mask = arith.constant dense<[false, true]> : tensor<2xi1>
  %c0_f32 = arith.constant dense<0.000000e+00> : tensor<2xf32>
  %0 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
  %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
  %ptr_load = tt.addptr %1, %0 : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
  %2 = tt.load %ptr_load, %non_splat_mask, %c0_f32 : tensor<2x!tt.ptr<f32>>
  %3 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
  %ptr_store = tt.addptr %3, %0 : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
  tt.store %ptr_store, %2 : tensor<2x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: tt.func public @test_non_splat_mask(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<?xf32>{{[^}]*}}}, %[[DST:[^:]+]]: memref<?xf32>
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[MASK:.*]] = arith.constant dense<[false, true]> : tensor<2xi1>
// CHECK: %[[RANGE:.*]] = tt.make_range {end = 2 : i32, start = 0 : i32}
// CHECK: %[[OFFSETS:.*]] = arith.extsi %[[RANGE]] : tensor<2xi32> to tensor<2xi64>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<2xf32>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: %[[ACTIVE:.*]] = tensor.extract %[[MASK]][%[[I]]]
// CHECK: %[[OFFSET:.*]] = tensor.extract %[[OFFSETS]][%[[I]]]
// CHECK: %[[IDX:.*]] = arith.index_cast %[[OFFSET]] : i64 to index
// CHECK: %[[V:.*]] = scf.if %[[ACTIVE]] -> (f32)
// CHECK: %[[P:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [%[[IDX]]], sizes: [1], strides: [1]
// CHECK: %[[READ:.*]] = memref.load %[[P]]
// CHECK: scf.yield %[[READ]] : f32
// CHECK: } else {
// CHECK: scf.yield %[[ZERO]] : f32
// CHECK: memref.store %[[V]], %[[TMP]][%[[I]]]
// CHECK: %[[RESULT:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [0], sizes: [2], strides: [1]
// CHECK: bufferization.materialize_in_destination %[[RESULT]] in writable %[[OUT]]
