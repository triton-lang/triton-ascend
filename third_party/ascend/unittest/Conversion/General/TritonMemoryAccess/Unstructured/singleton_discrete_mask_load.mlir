// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --implicit-check-not=tt.load

// A discrete predicate does not require SIMT for a single address. The two
// offsets contribute 7 + 5 = 12 elements. A false predicate must not load even
// if that address is invalid; the supplied, potentially nonzero other wins.
// CHECK-LABEL: tt.func @masked_singleton(
// CHECK: %[[OFF:.*]] = arith.constant 12 : index
// CHECK: %[[P:.*]] = tensor.extract %arg1{{.*}} : tensor<1xi1>
// CHECK: scf.if %[[P]] -> (f32)
// CHECK: %[[ADDR:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[OFF]]]
// CHECK: %[[V:.*]] = memref.load {{.*}} : memref<1xf32
// CHECK: scf.yield %[[V]] : f32
// CHECK: } else {
// CHECK: %[[PAD:.*]] = tensor.extract %arg2{{.*}} : tensor<1xf32>
// CHECK: scf.yield %[[PAD]] : f32
// CHECK-NOT: call @triton_indirect_load
// CHECK: tt.return
tt.func @masked_singleton(%base: !tt.ptr<f32>, %mask: tensor<1xi1>, %other: tensor<1xf32>) -> tensor<1xf32> {
  %seven = arith.constant 7 : i64
  %five = arith.constant dense<5> : tensor<1xi64>
  %shifted = tt.addptr %base, %seven : !tt.ptr<f32>, i64
  %bases = tt.splat %shifted : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
  %ptr = tt.addptr %bases, %five : tensor<1x!tt.ptr<f32>>, tensor<1xi64>
  %value = tt.load %ptr, %mask, %other : tensor<1x!tt.ptr<f32>>
  tt.return %value : tensor<1xf32>
}

// Without other, the inactive value is unspecified. Zero is valid, and the
// false branch must still avoid the memory access.
// CHECK-LABEL: tt.func @masked_singleton_no_other(
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[P:.*]] = tensor.extract %arg1{{.*}} : tensor<1xi1>
// CHECK: scf.if %[[P]] -> (i32)
// CHECK: %[[V:.*]] = memref.load {{.*}} : memref<1xi32
// CHECK: scf.yield %[[V]] : i32
// CHECK: } else {
// CHECK: scf.yield %[[ZERO]] : i32
// CHECK-NOT: call @triton_indirect_load
// CHECK: tt.return
tt.func @masked_singleton_no_other(%base: !tt.ptr<i32>, %mask: tensor<1xi1>) -> tensor<1xi32> {
  %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
  %value = tt.load %ptr, %mask : tensor<1x!tt.ptr<i32>>
  tt.return %value : tensor<1xi32>
}

// Rank does not change the one-address contract.
// CHECK-LABEL: tt.func @masked_singleton_rank2(
// CHECK: %[[P:.*]] = tensor.extract %arg1{{.*}} : tensor<1x1xi1>
// CHECK: scf.if %[[P]] -> (f32)
// CHECK: %[[V:.*]] = memref.load {{.*}} : memref<1xf32
// CHECK: scf.yield %[[V]] : f32
// CHECK: } else {
// CHECK: %[[PAD:.*]] = tensor.extract %arg2{{.*}} : tensor<1x1xf32>
// CHECK: scf.yield %[[PAD]] : f32
// CHECK-NOT: call @triton_indirect_load
// CHECK: tt.return
tt.func @masked_singleton_rank2(%base: !tt.ptr<f32>, %mask: tensor<1x1xi1>, %other: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<1x1x!tt.ptr<f32>>
  %value = tt.load %ptr, %mask, %other : tensor<1x1x!tt.ptr<f32>>
  tt.return %value : tensor<1x1xf32>
}

// The annotation does not imply that a mask exists.
// CHECK-LABEL: tt.func @singleton_without_mask(
// CHECK-NOT: scf.if
// CHECK: memref.copy {{.*}} to memref<1xf32>
// CHECK-NOT: scf.if
// CHECK: tt.return
tt.func @singleton_without_mask(%base: !tt.ptr<f32>) -> tensor<1xf32> {
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
  %value = tt.load %ptr : tensor<1x!tt.ptr<f32>>
  tt.return %value : tensor<1xf32>
}

// Explicit and inferred volatile loads keep the existing indirect path.
// CHECK-LABEL: tt.func @volatile_singleton(
// CHECK: %[[V:.*]] = func.call @triton_indirect_load{{[^(]*}}(%arg0, %{{[^,]+}}, %arg1, %arg2) {isVolatile = true} {{.*}}tensor<1xi64>
// CHECK: tt.return %[[V]]
tt.func @volatile_singleton(%base: !tt.ptr<f32>, %mask: tensor<1xi1>, %other: tensor<1xf32>) -> tensor<1xf32> {
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
  %value = tt.load %ptr, %mask, %other {isVolatile = true} : tensor<1x!tt.ptr<f32>>
  tt.return %value : tensor<1xf32>
}

// CHECK-LABEL: tt.func @written_singleton(
// CHECK: bufferization.materialize_in_destination
// CHECK: %[[V:.*]] = func.call @triton_indirect_load{{[^(]*}}(%arg0, %{{[^,]+}}, %arg1, %arg2) {isVolatile = true} {{.*}}tensor<1xi64>
// CHECK: tt.return %[[V]]
tt.func @written_singleton(%base: !tt.ptr<f32>, %mask: tensor<1xi1>, %other: tensor<1xf32>, %written: f32) -> tensor<1xf32> {
  tt.store %base, %written : !tt.ptr<f32>
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
  %value = tt.load %ptr, %mask, %other : tensor<1x!tt.ptr<f32>>
  tt.return %value : tensor<1xf32>
}

// Boolean storage uses a byte load. Only the logical i1 result needs truncation.
// CHECK-LABEL: tt.func @bool_singleton(
// CHECK: %[[M:.*]] = tensor.extract %arg1
// CHECK: scf.if %[[M]] -> (i1)
// CHECK: %[[BYTE:.*]] = memref.load {{.*}} : memref<1xi8
// CHECK: %[[BIT:.*]] = arith.trunci %[[BYTE]] : i8 to i1
// CHECK: scf.yield %[[BIT]] : i1
// CHECK: } else {
// CHECK: %[[OTHER:.*]] = tensor.extract %arg2
// CHECK: scf.yield %[[OTHER]] : i1
// CHECK: tt.return
tt.func @bool_singleton(%base: !tt.ptr<i1>, %mask: tensor<1xi1>, %other: tensor<1xi1>) -> tensor<1xi1> {
  %ptr = tt.splat %base : !tt.ptr<i1> -> tensor<1x!tt.ptr<i1>>
  %value = tt.load %ptr, %mask, %other : tensor<1x!tt.ptr<i1>>
  tt.return %value : tensor<1xi1>
}

// CHECK-LABEL: tt.func @normalized_bool_singleton(
// CHECK: %[[P:.*]] = tensor.extract %arg1{{.*}} : tensor<1xi1>
// CHECK: scf.if %[[P]] -> (i8)
// CHECK: %[[BYTE:.*]] = memref.load {{.*}} : memref<1xi8
// CHECK: scf.yield %[[BYTE]] : i8
// CHECK: } else {
// CHECK: %[[OTHER:.*]] = tensor.extract %arg2{{.*}} : tensor<1xi8>
// CHECK: scf.yield %[[OTHER]] : i8
// CHECK: tt.return
tt.func @normalized_bool_singleton(%base: !tt.ptr<i8>, %mask: tensor<1xi1>, %other: tensor<1xi8>) -> tensor<1xi8> {
  %ptr = tt.splat %base : !tt.ptr<i8> -> tensor<1x!tt.ptr<i8>>
  %value = tt.load %ptr, %mask, %other {was_bool_to_int8 = true} : tensor<1x!tt.ptr<i8>>
  tt.return %value : tensor<1xi8>
}

// Multiple lanes still need the original discrete access implementation.
// CHECK-LABEL: tt.func @multiple_masked_lanes(
// CHECK: %[[V:.*]] = func.call @triton_indirect_load{{[^(]*}}(%arg0, %{{[^,]+}}, %arg1, %arg2) {isVolatile = false} {{.*}}tensor<2xi64>
// CHECK: tt.return %[[V]]
tt.func @multiple_masked_lanes(%base: !tt.ptr<f32>, %mask: tensor<2xi1>, %other: tensor<2xf32>) -> tensor<2xf32> {
  %range = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
  %ptr = tt.addptr %bases, %range : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
  %value = tt.load %ptr, %mask, %other : tensor<2x!tt.ptr<f32>>
  tt.return %value : tensor<2xf32>
}
