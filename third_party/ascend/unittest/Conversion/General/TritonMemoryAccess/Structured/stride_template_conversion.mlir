// RUN: triton-opt %s '--triton-convert-memory-access=compile-on-910-95=true' --verify-each --split-input-file | FileCheck %s --implicit-check-not=ascend.stride_ --implicit-check-not=ascend.indirect_
// RUN: triton-opt %s '--triton-convert-memory-access=compile-on-910-95=true compile-mode=simd' --verify-each --split-input-file | FileCheck %s --check-prefix=SIMD

// The scalar pointer displacement and per-lane stride are in elements. The
// two operations share a dynamic prefix. The load alone takes scalar other.
// CHECK-LABEL: tt.func public @shared_prefix
// CHECK-DAG: %[[BIAS:.*]] = arith.constant 5 : i64
// CHECK-DAG: %[[STRIDE:.*]] = arith.constant 3 : i64
// CHECK: %[[VAL:.*]] = {{.*}}call @triton_stride_load{{.*}}(%arg0, %[[BIAS]], %arg3, %[[STRIDE]], %[[LEN:[a-zA-Z0-9_]+]])
// CHECK: call @triton_stride_store{{.*}}(%arg1, %[[VAL]], %{{.*}}, %[[STRIDE]], %[[LEN]])
// CHECK: tt.return
// SIMD-LABEL: tt.func public @shared_prefix
// SIMD-NOT: call @triton_
// SIMD: memref.copy
// SIMD-NOT: call @triton_
// SIMD: bufferization.materialize_in_destination
// SIMD: tt.return
tt.func public @shared_prefix(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %n: i32, %other: f32) {
  %bias = arith.constant 5 : i32
  %three = arith.constant dense<3> : tensor<16xi32>
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %limits = tt.splat %n : i32 -> tensor<16xi32>
  %mask = arith.cmpi slt, %i, %limits : tensor<16xi32>
  %offs = arith.muli %i, %three : tensor<16xi32>
  %origin = tt.addptr %src, %bias : !tt.ptr<f32>, i32
  %a = tt.splat %origin : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %b = tt.splat %dst : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %p = tt.addptr %a, %offs : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %q = tt.addptr %b, %offs : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %padding = tt.splat %other : f32 -> tensor<16xf32>
  %v = tt.load %p, %mask, %padding : tensor<16x!tt.ptr<f32>>
  tt.store %q, %v, %mask : tensor<16x!tt.ptr<f32>>
  tt.return
}

// -----

// An arbitrary predicate is not a prefix. Preserve the full mask and other.
// CHECK-LABEL: tt.func public @strided_residual
// CHECK-NOT: call @triton_stride_load
// CHECK: call @triton_indirect_load{{.*}}(%arg0, %{{.*}}, %arg1, %arg2) {isVolatile = false}
// CHECK: tt.return
// SIMD-LABEL: tt.func public @strided_residual
// SIMD-NOT: call @triton_
// SIMD: scf.if
// SIMD-NOT: call @triton_
// SIMD: tt.return
tt.func public @strided_residual(%src: !tt.ptr<f32>, %mask: tensor<16xi1>, %other: tensor<16xf32>) -> tensor<16xf32> {
  %three = arith.constant dense<3> : tensor<16xi32>
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %offs = arith.muli %i, %three : tensor<16xi32>
  %a = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %p = tt.addptr %a, %offs : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %v = tt.load %p, %mask, %other : tensor<16x!tt.ptr<f32>>
  tt.return %v : tensor<16xf32>
}

// -----

// Explicit Ascend inputs already carry the template contract. Even without
// automatic template selection they must retain i32 operands and volatility.
// CHECK-LABEL: tt.func public @explicit_templates
// CHECK: %[[READ:.*]] = {{.*}}call @triton_stride_load{{.*}}(%arg0, %arg2, %arg5, %arg3, %arg4) : (memref<?xf32>, i32, f32, i32, i32) -> tensor<16xf32>
// CHECK: call @triton_stride_store{{.*}}(%arg1, %[[READ]], %arg2, %arg3, %arg4)
// CHECK: %[[GATHER:.*]] = {{.*}}call @triton_indirect_load{{.*}}(%arg0, %arg6) {isVolatile = true}
// CHECK: call @triton_indirect_store{{.*}}(%arg1, %arg6, %[[GATHER]])
// SIMD-LABEL: tt.func public @explicit_templates
// SIMD: call @triton_stride_load
// SIMD: call @triton_stride_store
// SIMD: call @triton_indirect_load
// SIMD: call @triton_indirect_store
tt.func public @explicit_templates(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %offset: i32, %stride: i32, %count: i32, %other: f32, %lanes: tensor<16xi32>) {
  %v = ascend.stride_load %src : !tt.ptr<f32>, %offset : i32, %other : f32, [%stride : i32], [%count : i32] -> tensor<16xf32>
  ascend.stride_store %dst : !tt.ptr<f32>, %v : tensor<16xf32>, %offset : i32, [%stride : i32], [%count : i32]
  %gather = ascend.indirect_load %src : !tt.ptr<f32>, %lanes : tensor<16xi32> {isVolatile = true} -> tensor<16xf32>
  ascend.indirect_store %dst : !tt.ptr<f32>, %lanes : tensor<16xi32>, %gather : tensor<16xf32>
  tt.return
}

// -----

// A single statically bounded tile uses the original mask for both calls.
// CHECK-LABEL: tt.func public @static_prefix
// CHECK-DAG: %[[I:.*]] = tt.make_range
// CHECK-DAG: %[[SEVEN:.*]] = arith.constant dense<7> : tensor<16xi32>
// CHECK: %[[ACTIVE:.*]] = arith.cmpi slt, %[[I]], %[[SEVEN]]
// CHECK: %[[DATA:.*]] = {{.*}}call @triton_indirect_load{{.*}}(%arg0, %[[ADDR:[a-zA-Z0-9_]+]], %[[ACTIVE]]) {{.*}}tensor<16xi64>
// CHECK: call @triton_indirect_store{{.*}}(%arg1, %[[ADDR]], %[[DATA]], %[[ACTIVE]])
// SIMD-LABEL: tt.func public @static_prefix
// SIMD-NOT: call @triton_
// SIMD: tt.return
tt.func public @static_prefix(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
  %three = arith.constant dense<3> : tensor<16xi32>
  %five = arith.constant dense<5> : tensor<16xi32>
  %seven = arith.constant dense<7> : tensor<16xi32>
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %mask = arith.cmpi slt, %i, %seven : tensor<16xi32>
  %prod = arith.muli %i, %three : tensor<16xi32>
  %offs = arith.addi %prod, %five : tensor<16xi32>
  %a = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %b = tt.splat %dst : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %p = tt.addptr %a, %offs : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %q = tt.addptr %b, %offs : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %v = tt.load %p, %mask : tensor<16x!tt.ptr<f32>>
  tt.store %q, %v, %mask : tensor<16x!tt.ptr<f32>>
  tt.return
}

// -----

// The advanced last coordinate is -1. Only columns 1 and 2 are in bounds.
// CHECK-LABEL: tt.func public @advanced_checked_4d
// CHECK-DAG: arith.constant dense<-3> : tensor<1x1x2x4xi64>
// CHECK-DAG: arith.constant dense<0x7FC00000> : tensor<1x1x2x4xf32>
// CHECK-DAG: arith.cmpi sge, {{.*}} : tensor<4xi64>
// CHECK-DAG: arith.cmpi slt, {{.*}} : tensor<4xi64>
// CHECK: arith.andi {{.*}} : tensor<4xi1>
// CHECK: call @triton_indirect_load{{.*}} : (memref<?xf32>, tensor<1x1x2x4xi64>, tensor<1x1x2x4xi1>, tensor<1x1x2x4xf32>)
// SIMD-LABEL: tt.func public @advanced_checked_4d
// SIMD-NOT: call @triton_
// SIMD: tt.return
tt.func public @advanced_checked_4d(%src: !tt.ptr<f32>) -> tensor<1x1x2x4xf32> {
  %m2 = arith.constant -2 : i32
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %two = arith.constant 2 : i64
  %step = arith.constant 3 : i64
  %pitch = arith.constant 16 : i64
  %p = tt.make_tensor_ptr %src, [%two, %two, %two, %two], [%pitch, %pitch, %pitch, %step], [%c0, %c0, %c0, %m2]
       {order = array<i32: 3, 2, 1, 0>} : <tensor<1x1x2x4xf32>>
  %q = tt.advance %p, [%c0, %c0, %c0, %c1] : !tt.ptr<tensor<1x1x2x4xf32>>
  %v = tt.load %q {boundaryCheck = array<i32: 3>, padding = 2 : i32} : !tt.ptr<tensor<1x1x2x4xf32>>
  tt.return %v : tensor<1x1x2x4xf32>
}

// -----

// Indirect uses the aligned GM pointer. Fold the five-element displacement
// into the base address and preserve the original i32 indices.
// CHECK-LABEL: tt.func public @shifted_indirect
// CHECK: %[[BYTES:.*]] = arith.constant 20 : index
// CHECK: arith.addi %{{.*}}, %[[BYTES]] : index
// CHECK: %[[IN:.*]] = hivm.hir.pointer_cast
// CHECK: %[[LOAD:.*]] = {{.*}}call @triton_indirect_load{{.*}}(%[[IN]], %arg2) {isVolatile = true} : (memref<?xi32>, tensor<16xi32>)
// CHECK: arith.addi %{{.*}}, %[[BYTES]] : index
// CHECK: %[[OUT:.*]] = hivm.hir.pointer_cast
// CHECK: call @triton_indirect_store{{.*}}(%[[OUT]], %arg2, %[[LOAD]]) : (memref<?xi32>, tensor<16xi32>, tensor<16xi32>)
// SIMD-LABEL: tt.func public @shifted_indirect
// SIMD: call @triton_indirect_load
// SIMD: call @triton_indirect_store
tt.func public @shifted_indirect(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %idx: tensor<16xi32>) {
  %five = arith.constant 5 : i32
  %a = tt.addptr %src, %five : !tt.ptr<i32>, i32
  %b = tt.addptr %dst, %five : !tt.ptr<i32>, i32
  %v = ascend.indirect_load %a : !tt.ptr<i32>, %idx : tensor<16xi32> {isVolatile = true} -> tensor<16xi32>
  ascend.indirect_store %b : !tt.ptr<i32>, %idx : tensor<16xi32>, %v : tensor<16xi32>
  tt.return
}
