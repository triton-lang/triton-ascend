// RUN: triton-opt --triton-memory-access --split-input-file %s | FileCheck %s

tt.func public @test_cmp_ult(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %cst_0 = arith.constant dense<512> : tensor<1024xi32>
  %c1024_i32 = arith.constant 1024 : i32
  %0 = tt.get_program_id x : i32
  %1 = arith.muli %0, %c1024_i32 {tt.divisibility = dense<512> : tensor<1xi32>} : i32
  %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %3 = tt.splat %1 : i32 -> tensor<1024xi32>
  %4 = arith.addi %3, %2 : tensor<1024xi32>
  %5 = arith.divsi %4, %cst_0 : tensor<1024xi32>
  %6 = arith.cmpi ult, %5, %cst_0 : tensor<1024xi32>
  %7 = arith.muli %5, %cst_0 : tensor<1024xi32>
  %8 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
  %9 = tt.addptr %8, %7 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
  %10 = tt.load %9, %6, %cst : tensor<1024x!tt.ptr<f32>>
  %11 = arith.muli %0, %c1024_i32 : i32
  %12 = tt.splat %11 : i32 -> tensor<1024xi32>
  %13 = arith.addi %12, %2 : tensor<1024xi32>
  %14 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
  %15 = tt.addptr %14, %13 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
  tt.store %15, %10 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: tt.func public @test_cmp_ult(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<?xf32>{{[^}]*}}}, %[[DST:[^:]+]]: memref<?xf32>
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[BATCH:.*]] = arith.constant 1024 : i32
// CHECK-DAG: %[[D:.*]] = arith.constant dense<512> : tensor<1024xi32>
// CHECK: %[[PID:.*]] = tt.get_program_id x
// CHECK: %[[BASE:.*]] = arith.muli %[[PID]], %[[BATCH]] {tt.divisibility = dense<512> : tensor<1xi32>} : i32
// CHECK: %[[R:.*]] = tt.make_range {end = 1024 : i32, start = 0 : i32}
// CHECK: %[[S:.*]] = tt.splat %[[BASE]] : i32 -> tensor<1024xi32>
// CHECK: %[[POS:.*]] = arith.addi %[[S]], %[[R]] : tensor<1024xi32>
// CHECK: %[[Q:.*]] = arith.divsi %[[POS]], %[[D]] : tensor<1024xi32>
// CHECK: %[[M:.*]] = arith.cmpi ult, %[[Q]], %[[D]] : tensor<1024xi32>
// CHECK: %[[ADDR:.*]] = arith.muli %[[Q]], %[[D]] : tensor<1024xi32>
// CHECK: %[[OFFSETS:.*]] = arith.extsi %[[ADDR]] : tensor<1024xi32> to tensor<1024xi64>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<1024xf32>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: %[[MASK:.*]] = tensor.extract %[[M]][%[[I]]]
// CHECK: %[[OFF:.*]] = tensor.extract %[[OFFSETS]][%[[I]]]
// CHECK: %[[IDX:.*]] = arith.index_cast %[[OFF]] : i64 to index
// CHECK: %[[V:.*]] = scf.if %[[MASK]] -> (f32)
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [%[[IDX]]], sizes: [1], strides: [1]
// CHECK: %[[READ:.*]] = memref.load %[[VIEW]]
// CHECK: scf.yield %[[READ]] : f32
// CHECK: } else {
// CHECK: scf.yield %[[ZERO]] : f32
// CHECK: memref.store %[[V]], %[[TMP]][%[[I]]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [%{{.*}}], sizes: [1024], strides: [1]
// CHECK: bufferization.materialize_in_destination %[[T]] in writable %[[OUT]]


// -----


tt.func public @test_cmp_uge(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %cst_0 = arith.constant dense<511> : tensor<1024xi32>
  %cst_1 = arith.constant dense<512> : tensor<1024xi32>
  %c1024_i32 = arith.constant 1024 : i32
  %0 = tt.get_program_id x : i32
  %1 = arith.muli %0, %c1024_i32 {tt.divisibility = dense<512> : tensor<1xi32>} : i32
  %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %3 = tt.splat %1 : i32 -> tensor<1024xi32>
  %4 = arith.addi %3, %2 : tensor<1024xi32>
  %5 = arith.divsi %4, %cst_1 : tensor<1024xi32>
  %6 = arith.cmpi uge, %cst_0, %5 : tensor<1024xi32>
  %7 = arith.muli %5, %cst_1 : tensor<1024xi32>
  %8 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
  %9 = tt.addptr %8, %7 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
  %10 = tt.load %9, %6, %cst : tensor<1024x!tt.ptr<f32>>
  %11 = arith.muli %0, %c1024_i32 : i32
  %12 = tt.splat %11 : i32 -> tensor<1024xi32>
  %13 = arith.addi %12, %2 : tensor<1024xi32>
  %14 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
  %15 = tt.addptr %14, %13 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
  tt.store %15, %10 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: tt.func public @test_cmp_uge(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<?xf32>{{[^}]*}}}, %[[DST:[^:]+]]: memref<?xf32>
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[BATCH:.*]] = arith.constant 1024 : i32
// CHECK-DAG: %[[D:.*]] = arith.constant dense<512> : tensor<1024xi32>
// CHECK-DAG: %[[BOUND:.*]] = arith.constant dense<511> : tensor<1024xi32>
// CHECK: %[[PID:.*]] = tt.get_program_id x
// CHECK: %[[BASE:.*]] = arith.muli %[[PID]], %[[BATCH]] {tt.divisibility = dense<512> : tensor<1xi32>} : i32
// CHECK: %[[R:.*]] = tt.make_range {end = 1024 : i32, start = 0 : i32}
// CHECK: %[[S:.*]] = tt.splat %[[BASE]] : i32 -> tensor<1024xi32>
// CHECK: %[[POS:.*]] = arith.addi %[[S]], %[[R]] : tensor<1024xi32>
// CHECK: %[[Q:.*]] = arith.divsi %[[POS]], %[[D]] : tensor<1024xi32>
// CHECK: %[[M:.*]] = arith.cmpi ule, %[[Q]], %[[BOUND]] : tensor<1024xi32>
// CHECK: %[[ADDR:.*]] = arith.muli %[[Q]], %[[D]] : tensor<1024xi32>
// CHECK: %[[OFFSETS:.*]] = arith.extsi %[[ADDR]] : tensor<1024xi32> to tensor<1024xi64>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<1024xf32>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: %[[MASK:.*]] = tensor.extract %[[M]][%[[I]]]
// CHECK: %[[OFF:.*]] = tensor.extract %[[OFFSETS]][%[[I]]]
// CHECK: %[[IDX:.*]] = arith.index_cast %[[OFF]] : i64 to index
// CHECK: %[[V:.*]] = scf.if %[[MASK]] -> (f32)
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [%[[IDX]]], sizes: [1], strides: [1]
// CHECK: %[[READ:.*]] = memref.load %[[VIEW]]
// CHECK: scf.yield %[[READ]] : f32
// CHECK: } else {
// CHECK: scf.yield %[[ZERO]] : f32
// CHECK: memref.store %[[V]], %[[TMP]][%[[I]]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [%{{.*}}], sizes: [1024], strides: [1]
// CHECK: bufferization.materialize_in_destination %[[T]] in writable %[[OUT]]
