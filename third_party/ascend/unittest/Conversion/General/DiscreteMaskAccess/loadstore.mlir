// RUN: triton-opt --discrete-mask-access-conversion --split-input-file --verify-each %s | FileCheck %s --check-prefix=MARK
// RUN: triton-opt --discrete-mask-access-conversion --triton-to-unstructure --split-input-file --verify-each %s | FileCheck %s

// MARK-LABEL: tt.func @discrete_load(
// MARK-NOT: arith.select
// MARK: tt.load {{.*}} {SimdDiscreteMask} : tensor<1024x!tt.ptr<i32>>
// MARK-NOT: arith.select
// MARK: tt.return
// CHECK-LABEL: tt.func @discrete_load
// CHECK: %[[loaded_value:.*]] = tt.load %[[load_ptr:.*]]
// CHECK: %[[value:.*]] = arith.select %[[mask:.*]], %[[loaded_value]], %[[other:.*]]
// CHECK: tt.store %[[store_ptr:.*]], %[[value]]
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

// MARK-LABEL: tt.func @discrete_load_without_other(
// MARK-NOT: arith.select
// MARK: tt.load %{{[^,]+}}, %{{[^,]+}} {SimdDiscreteMask} : tensor<1024x!tt.ptr<i32>>
// MARK-NOT: arith.select
// MARK: tt.return
// CHECK-LABEL: tt.func @discrete_load_without_other
// CHECK: %[[other:.*]] = arith.constant dense<0>
// CHECK: %[[loaded_value:.*]] = tt.load %[[load_ptr:.*]]
// CHECK: %[[value:.*]] = arith.select %[[mask:.*]], %[[loaded_value]], %[[other]]
// CHECK: tt.store %[[store_ptr:.*]], %[[value]]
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

// CHECK-LABEL: tt.func @discrete_store
// CHECK: %[[loaded_value:.*]] = tt.load %[[load_ptr:.*]] : tensor<1024x!tt.ptr<i32>>
// CHECK: %[[origin_value:.*]] = tt.load %[[store_ptr:.*]] : tensor<1024x!tt.ptr<i32>>
// CHECK: %[[store_value:.*]] = arith.select %[[mask:.*]], %[[loaded_value]], %[[origin_value]]
// CHECK: tt.store %[[store_ptr]], %[[store_value]]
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

// -----

// A mixed mask can now use the scaled range as the continuous leaf.
// MARK-LABEL: tt.func @mixed_product(
// MARK: tt.load {{.*}} {SimdDiscreteMask}
// CHECK-LABEL: tt.func @mixed_product(
// CHECK: %[[PREFIX:.*]] = arith.cmpi slt
// CHECK: %[[LOADED:.*]] = tt.load %{{[^,]+}}, %[[PREFIX]],
// CHECK: arith.select %{{[^,]+}}, %[[LOADED]],
tt.func @mixed_product(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %flags: tensor<8xi1>) {
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %three = arith.constant dense<3> : tensor<8xi32>
  %ten = arith.constant dense<10> : tensor<8xi32>
  %scaled = arith.muli %r, %three : tensor<8xi32>
  %prefix = arith.cmpi slt, %scaled, %ten : tensor<8xi32>
  %mask = arith.andi %prefix, %flags : tensor<8xi1>
  %base = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptrs = tt.addptr %base, %r : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %a = tt.load %ptrs, %mask : tensor<8x!tt.ptr<i32>>
  %out = tt.splat %dst : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %outptrs = tt.addptr %out, %r : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  tt.store %outptrs, %a : tensor<8x!tt.ptr<i32>>
  tt.return
}
