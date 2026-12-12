// RUN: triton-opt --triton-memory-access --split-input-file --verify-each %s | FileCheck %s

// CHECK-LABEL: tt.func @discrete_load(
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[MASK:.*]] = arith.ori
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1024]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<1024xi32>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: %[[P:.*]] = tensor.extract %[[MASK]][%[[I]]]
// CHECK: %[[RESULT:.*]] = scf.if %[[P]] -> (i32)
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %arg0
// CHECK: %[[V:.*]] = memref.load %[[SRC]]
// CHECK: scf.yield %[[V]] : i32
// CHECK: } else {
// CHECK-NEXT: scf.yield %[[ZERO]] : i32
// CHECK: memref.store %[[RESULT]], %[[TMP]][%[[I]]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: bufferization.materialize_in_destination %[[T]] in writable %[[DST]]
tt.func @discrete_load(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %cst_0 = arith.constant dense<200> : tensor<1024xi32>
  %cst_1 = arith.constant dense<400> : tensor<1024xi32>
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %1 = arith.cmpi slt, %0, %cst_0 : tensor<1024xi32>
  %2 = arith.cmpi sgt, %0, %cst_1 : tensor<1024xi32>
  %3 = arith.ori %1, %2 : tensor<1024xi1>
  %4 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %7 = tt.addptr %6, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %5, %3, %cst : tensor<1024x!tt.ptr<i32>>
  tt.store %7, %8 : tensor<1024x!tt.ptr<i32>>
  tt.return
}

// CHECK-LABEL: tt.func @discrete_load_without_other(
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[MASK:.*]] = arith.ori
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1024]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<1024xi32>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: %[[P:.*]] = tensor.extract %[[MASK]][%[[I]]]
// CHECK: %[[RESULT:.*]] = scf.if %[[P]] -> (i32)
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %arg0
// CHECK: %[[V:.*]] = memref.load %[[SRC]]
// CHECK: scf.yield %[[V]] : i32
// CHECK: } else {
// CHECK-NEXT: scf.yield %[[ZERO]] : i32
// CHECK: memref.store %[[RESULT]], %[[TMP]][%[[I]]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: bufferization.materialize_in_destination %[[T]] in writable %[[DST]]
tt.func @discrete_load_without_other(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %cst_0 = arith.constant dense<200> : tensor<1024xi32>
  %cst_1 = arith.constant dense<400> : tensor<1024xi32>
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %1 = arith.cmpi slt, %0, %cst_0 : tensor<1024xi32>
  %2 = arith.cmpi sgt, %0, %cst_1 : tensor<1024xi32>
  %3 = arith.ori %1, %2 : tensor<1024xi1>
  %4 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %7 = tt.addptr %6, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %5, %3 : tensor<1024x!tt.ptr<i32>>
  tt.store %7, %8 : tensor<1024x!tt.ptr<i32>>
  tt.return
}

// CHECK-LABEL: tt.func @discrete_store(
// CHECK: %[[MASK:.*]] = arith.ori
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %arg0
// CHECK: memref.copy %[[SRC]], %[[TMP:[^ ]+]]
// CHECK: %[[DATA:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: %[[P:.*]] = tensor.extract %[[MASK]][%[[I]]]
// CHECK: scf.if %[[P]] {
// CHECK: %[[VAL:.*]] = tensor.extract %[[DATA]][%[[I]]]
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg1
// CHECK: memref.store %[[VAL]], %[[STAGING:[a-zA-Z0-9_]+]][
// CHECK-NEXT: memref.copy %[[STAGING]], %[[DST]]
// CHECK-NEXT: }
// CHECK-NOT: memref.store
// CHECK: tt.return
tt.func @discrete_store(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %cst_0 = arith.constant dense<200> : tensor<1024xi32>
  %cst_1 = arith.constant dense<400> : tensor<1024xi32>
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %1 = arith.cmpi slt, %0, %cst_0 : tensor<1024xi32>
  %2 = arith.cmpi sgt, %0, %cst_1 : tensor<1024xi32>
  %3 = arith.ori %1, %2 : tensor<1024xi1>
  %4 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %7 = tt.addptr %6, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %5 : tensor<1024x!tt.ptr<i32>>
  tt.store %7, %8, %3 : tensor<1024x!tt.ptr<i32>>
  tt.return
}
