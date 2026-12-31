// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefixes=CHECK,SCALAR --implicit-check-not=allow_reorder
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --check-prefixes=CHECK,INDIRECT --implicit-check-not=allow_reorder

// Rank reduction must retain the common base, the i64 offsets, the mask, and
// the nonzero "other" value. It must not leave a pointer reshape for T2L.
// CHECK-LABEL: tt.func @masked_pointer_reshape(
// INDIRECT-DAG: %[[OTHER:.*]] = arith.constant dense<-7.000000e+00> : tensor<4x4xf32>
// SCALAR-DAG: %[[PAD:.*]] = arith.constant -7.000000e+00 : f32
// CHECK: %[[R:.*]] = tt.reshape %arg1 : tensor<2x2x4xi64> -> tensor<4x4xi64>
// SCALAR: scf.for %[[I:[^ ]+]] =
// SCALAR: scf.for %[[J:[^ ]+]] =
// SCALAR: %[[P:.*]] = tensor.extract %arg2[%[[I]], %[[J]]]
// SCALAR: tensor.extract %[[R]][%[[I]], %[[J]]]
// SCALAR: scf.if %[[P]] -> (f32)
// SCALAR: memref.load
// SCALAR: } else {
// SCALAR: scf.yield %[[PAD]] : f32
// INDIRECT: func.call @triton_indirect_load{{[^(]*}}(%arg0, %[[R]], %arg2, %[[OTHER]])
// INDIRECT: tt.return
tt.func @masked_pointer_reshape(%base: !tt.ptr<f32>, %offsets: tensor<2x2x4xi64>, %mask: tensor<4x4xi1>) -> tensor<4x4xf32> {
  %other = arith.constant dense<-7.0> : tensor<4x4xf32>
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<2x2x4x!tt.ptr<f32>>
  %ptrs = tt.addptr %bases, %offsets : tensor<2x2x4x!tt.ptr<f32>>, tensor<2x2x4xi64>
  %flat = tt.reshape %ptrs : tensor<2x2x4x!tt.ptr<f32>> -> tensor<4x4x!tt.ptr<f32>>
  %loaded = tt.load %flat, %mask, %other : tensor<4x4x!tt.ptr<f32>>
  tt.return %loaded : tensor<4x4xf32>
}

// Reshape the complete displacement after addptr analysis has performed the
// signed extension. The original narrow integer computation remains intact.
// CHECK-LABEL: tt.func @store_pointer_reshape(
// CHECK: %[[W:.*]] = arith.extsi %arg1 : tensor<2x4xi32> to tensor<2x4xi64>
// CHECK: %[[R:.*]] = tt.reshape %[[W]] : tensor<2x4xi64> -> tensor<8xi64>
// SCALAR: scf.for %[[I:[^ ]+]] =
// SCALAR: %[[P:.*]] = tensor.extract %arg3[%[[I]]]
// SCALAR: tensor.extract %[[R]][%[[I]]]
// SCALAR: scf.if %[[P]]
// SCALAR: %[[V:.*]] = tensor.extract %arg2[%[[I]]]
// SCALAR: memref.store %[[V]]
// INDIRECT: func.call @triton_indirect_store{{[^(]*}}(%arg0, %[[R]], %arg2, %arg3)
tt.func @store_pointer_reshape(%base: !tt.ptr<i32>, %offsets: tensor<2x4xi32>, %values: tensor<8xi32>, %mask: tensor<8xi1>) {
  %bases = tt.splat %base : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
  %ptrs = tt.addptr %bases, %offsets : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
  %flat = tt.reshape %ptrs : tensor<2x4x!tt.ptr<i32>> -> tensor<8x!tt.ptr<i32>>
  tt.store %flat, %values, %mask : tensor<8x!tt.ptr<i32>>
  tt.return
}

// Fix one legal lane order for both analyzed memory uses and remaining pointer
// users. The layout hint and the unreshaped pointer's other uses survive.
// CHECK-LABEL: tt.func @reshape_attributes_and_other_use(
// CHECK-NOT: allow_reorder
// CHECK-DAG: %[[W:.*]] = arith.extsi %arg1 : tensor<8xi32> to tensor<8xi64>
// CHECK-DAG: %[[OFFSET:.*]] = tt.reshape %[[W]] efficient_layout : tensor<8xi64> -> tensor<2x4xi64>
// SCALAR-DAG: tensor.extract %[[OFFSET]]
// SCALAR-DAG: memref.load
// INDIRECT-DAG: func.call @triton_indirect_load{{[^(]*}}(%arg0, %[[OFFSET]])
// CHECK-DAG: %[[SIZE:.*]] = arith.constant dense<4> : tensor<8xi64>
// CHECK-DAG: %[[ADDR:.*]] = memref.extract_aligned_pointer_as_index %arg0
// CHECK-DAG: %[[BASE:.*]] = arith.index_cast %[[ADDR]] : index to i64
// CHECK-DAG: %[[BASES:.*]] = tt.splat %[[BASE]] : i64 -> tensor<8xi64>
// CHECK-DAG: %[[SCALED:.*]] = arith.muli {{.*}}, %[[SIZE]] : tensor<8xi64>
// CHECK-DAG: %[[BYTES:.*]] = arith.addi %[[BASES]], %[[SCALED]] : tensor<8xi64>
// CHECK-DAG: %[[RESHAPED:.*]] = tt.reshape %[[BYTES]] efficient_layout : tensor<8xi64> -> tensor<2x4xi64>
// CHECK: tt.return {{[^,]+}}, %[[RESHAPED]], %[[BYTES]] : tensor<2x4xf32>, tensor<2x4xi64>, tensor<8xi64>
tt.func @reshape_attributes_and_other_use(%base: !tt.ptr<f32>, %offsets: tensor<8xi32>) -> (tensor<2x4xf32>, tensor<2x4x!tt.ptr<f32>>, tensor<8x!tt.ptr<f32>>) {
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptrs = tt.addptr %bases, %offsets : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %reshaped = tt.reshape %ptrs allow_reorder efficient_layout : tensor<8x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
  %loaded = tt.load %reshaped : tensor<2x4x!tt.ptr<f32>>
  tt.return %loaded, %reshaped, %ptrs : tensor<2x4xf32>, tensor<2x4x!tt.ptr<f32>>, tensor<8x!tt.ptr<f32>>
}

// A common base can be behind multiple addptr and reshape operations. Widen
// each addptr offset before accumulating it, then reshape the complete sum.
// CHECK-LABEL: tt.func @nested_addptr_and_reshape(
// CHECK: %[[W:.*]] = arith.extsi %arg1 : tensor<2x4xi32> to tensor<2x4xi64>
// CHECK: %[[S:.*]] = arith.addi %[[W]], %arg2 : tensor<2x4xi64>
// CHECK: %[[R:.*]] = tt.reshape %[[S]] : tensor<2x4xi64> -> tensor<8xi64>
// SCALAR: tensor.extract %[[R]]
// SCALAR: memref.load
// INDIRECT: func.call @triton_indirect_load{{[^(]*}}(%arg0, %[[R]])
tt.func @nested_addptr_and_reshape(%base: !tt.ptr<f32>, %first: tensor<2x4xi32>, %second: tensor<2x4xi64>) -> tensor<8xf32> {
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
  %p0 = tt.addptr %bases, %first : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
  %p1 = tt.addptr %p0, %second : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi64>
  %p2 = tt.reshape %p1 : tensor<2x4x!tt.ptr<f32>> -> tensor<4x2x!tt.ptr<f32>>
  %p3 = tt.reshape %p2 : tensor<4x2x!tt.ptr<f32>> -> tensor<8x!tt.ptr<f32>>
  %loaded = tt.load %p3 : tensor<8x!tt.ptr<f32>>
  tt.return %loaded : tensor<8xf32>
}

// A broadcast changes which lanes share offsets. Keep the complete broadcast
// displacement, without copying the source's axis classification through reshape.
// CHECK-LABEL: tt.func @broadcast_pointer_reshape(
// CHECK: %[[B:.*]] = tt.broadcast %arg1 : tensor<2x1xi64> -> tensor<2x4xi64>
// CHECK: %[[R:.*]] = tt.reshape %[[B]] : tensor<2x4xi64> -> tensor<8xi64>
// SCALAR: tensor.extract %[[R]]
// SCALAR: memref.load
// INDIRECT: func.call @triton_indirect_load{{[^(]*}}(%arg0, %[[R]])
tt.func @broadcast_pointer_reshape(%base: !tt.ptr<f32>, %offsets: tensor<2x1xi64>) -> tensor<8xf32> {
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<2x1x!tt.ptr<f32>>
  %ptrs = tt.addptr %bases, %offsets : tensor<2x1x!tt.ptr<f32>>, tensor<2x1xi64>
  %broadcast = tt.broadcast %ptrs : tensor<2x1x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
  %flat = tt.reshape %broadcast : tensor<2x4x!tt.ptr<f32>> -> tensor<8x!tt.ptr<f32>>
  %loaded = tt.load %flat : tensor<8x!tt.ptr<f32>>
  tt.return %loaded : tensor<8xf32>
}

// A reshape of a uniform pointer tensor remains uniform. One scalar load
// followed by splat preserves the addresses without a per-lane loop.
// CHECK-LABEL: tt.func @uniform_pointer_reshape(
// CHECK-NOT: scf.for
// CHECK: %[[V:.*]] = memref.load
// CHECK: tt.splat %[[V]] : f32 -> tensor<8xf32>
// CHECK-NOT: memref.load
// CHECK: tt.return
tt.func @uniform_pointer_reshape(%base: !tt.ptr<f32>) -> tensor<8xf32> {
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
  %flat = tt.reshape %bases : tensor<2x4x!tt.ptr<f32>> -> tensor<8x!tt.ptr<f32>>
  %loaded = tt.load %flat : tensor<8x!tt.ptr<f32>>
  tt.return %loaded : tensor<8xf32>
}

// Reshape the lane-wise bases and offsets consistently, then combine the
// corresponding lanes. No single allocation can represent all these bases.
// CHECK-LABEL: tt.func @keep_lane_wise_base(
// CHECK-DAG: %[[W:.*]] = arith.extsi %arg1 : tensor<2x4xi32> to tensor<2x4xi64>
// CHECK-DAG: %[[BASE:.*]] = tt.reshape %arg0 : tensor<2x4xi64> -> tensor<8xi64>
// CHECK-DAG: %[[OFF:.*]] = tt.reshape %[[W]] : tensor<2x4xi64> -> tensor<8xi64>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK-DAG: tensor.extract %[[BASE]][%[[I]]]
// CHECK-DAG: tensor.extract %[[OFF]][%[[I]]]
// CHECK: memref.load
// CHECK-NOT: call @triton_indirect_load
// CHECK: tt.return
tt.func @keep_lane_wise_base(%bases: tensor<2x4x!tt.ptr<f32>>, %offsets: tensor<2x4xi32>) -> tensor<8xf32> {
  %ptrs = tt.addptr %bases, %offsets : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
  %flat = tt.reshape %ptrs : tensor<2x4x!tt.ptr<f32>> -> tensor<8x!tt.ptr<f32>>
  %loaded = tt.load %flat : tensor<8x!tt.ptr<f32>>
  tt.return %loaded : tensor<8xf32>
}
