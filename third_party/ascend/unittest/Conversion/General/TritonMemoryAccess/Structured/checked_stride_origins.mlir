// RUN: triton-opt %s --split-input-file --triton-decompose-pointers '--triton-optimize-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --implicit-check-not=ascend.stride
// RUN: triton-opt %s --split-input-file '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --check-prefix=MEM

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // Only the checked axis needs a sign guard. Both branches must use the
  // original coordinates, with NaN padding preserved on the block path.
  // CHECK-LABEL: tt.func public @dynamic_origin
  // CHECK: %[[DATA:.*]] = tt.load {{.*}}boundaryCheck = array<i32: 1>{{.*}}padding = 2 : i32
  // CHECK: tt.store {{.*}}%[[DATA]]{{.*}}boundaryCheck = array<i32: 1>
  // MEM-LABEL: tt.func public @dynamic_origin
  // MEM: %[[ORIGIN:.*]] = arith.extsi %arg2 : i32 to i64
  // MEM: %[[OK:.*]] = arith.cmpi sge, %[[ORIGIN]], %{{.*}} : i64
  // MEM: scf.if %[[OK]] {
  // MEM: %[[FAST:.*]] = {{.*}}call @triton_stride_load{{.*}}(%arg0,
  // MEM: call @triton_stride_store{{.*}}(%arg1, {{.*}}%[[FAST]]
  // MEM: } else {
  // MEM: memref.copy
  // MEM: bufferization.materialize_in_destination
  // MEM: tt.return
  tt.func public @dynamic_origin(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %col: i32) {
    %n = arith.constant 8 : i64
    %pitch = arith.constant 24 : i64
    %stride = arith.constant 3 : i64
    %row = arith.constant -1 : i32
    %a = tt.make_tensor_ptr %src, [%n, %n], [%pitch, %stride], [%row, %col]
         {order = array<i32: 1, 0>} : <tensor<4x8xf32>>
    %b = tt.make_tensor_ptr %dst, [%n, %n], [%pitch, %stride], [%row, %col]
         {order = array<i32: 1, 0>} : <tensor<4x8xf32>>
    %v = tt.load %a {boundaryCheck = array<i32: 1>, padding = 2 : i32} : !tt.ptr<tensor<4x8xf32>>
    tt.store %b, %v {boundaryCheck = array<i32: 1>} : !tt.ptr<tensor<4x8xf32>>
    tt.return
  }

  // The input needs a leading lane skipped. The output advance cancels its
  // negative start, so the complete prefix is representable.
  // CHECK-LABEL: tt.func public @advance_origin
  // CHECK-NOT: ascend.stride_load
  // CHECK: tt.load {{.*}}boundaryCheck
  // CHECK-NOT: scf.if
  // CHECK: tt.store {{.*}}boundaryCheck
  // MEM-LABEL: tt.func public @advance_origin
  // MEM-NOT: call @triton_stride_load
  // MEM: memref.copy
  // MEM-NOT: scf.if
  // MEM: call @triton_stride_store
  // MEM: tt.return
  tt.func public @advance_origin(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %n = arith.constant 8 : i64
    %stride = arith.constant 3 : i64
    %neg = arith.constant -1 : i32
    %one = arith.constant 1 : i32
    %a = tt.make_tensor_ptr %src, [%n], [%stride], [%neg]
         {order = array<i32: 0>} : <tensor<8xf32>>
    %b = tt.make_tensor_ptr %dst, [%n], [%stride], [%neg]
         {order = array<i32: 0>} : <tensor<8xf32>>
    %out = tt.advance %b, [%one] : !tt.ptr<tensor<8xf32>>
    %v = tt.load %a {boundaryCheck = array<i32: 0>, padding = 1 : i32} : !tt.ptr<tensor<8xf32>>
    tt.store %out, %v {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.return
  }

  // CHECK-LABEL: tt.func public @clamped_origin
  // CHECK-NOT: scf.if
  // CHECK-NOT: ascend.stride_load
  // CHECK: tt.load {{.*}}boundaryCheck
  // CHECK-NOT: scf.if
  // CHECK-NOT: ascend.stride_store
  // CHECK: tt.store {{.*}}boundaryCheck
  // CHECK: tt.return
  // MEM-LABEL: tt.func public @clamped_origin
  // Only guard the padding fill. The clamped view needs no template dispatch.
  // MEM-NOT: scf.if
  // MEM-NOT: call @triton_stride_load
  // MEM: %[[PAD:.*]] = arith.cmpi slt, {{.*}}, %c8 : index
  // MEM-NEXT: scf.if %[[PAD]] {
  // MEM-NEXT: linalg.fill
  // MEM-NEXT: } {hivm.unlikely_condition}
  // MEM-NOT: scf.if
  // MEM-NOT: call @triton_stride_load
  // MEM: memref.copy
  // MEM-NOT: scf.if
  // MEM-NOT: call @triton_stride_store
  // MEM: bufferization.materialize_in_destination
  // MEM: tt.return
  tt.func public @clamped_origin(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %start: i32) {
    %n = arith.constant 8 : i64
    %stride = arith.constant 3 : i64
    %zero = arith.constant 0 : index
    %index = arith.index_cast %start : i32 to index
    %min = arith.minsi %index, %zero : index
    %origin = arith.index_cast %min : index to i32
    %a = tt.make_tensor_ptr %src, [%n], [%stride], [%origin]
         {order = array<i32: 0>} : <tensor<8xf32>>
    %b = tt.make_tensor_ptr %dst, [%n], [%stride], [%origin]
         {order = array<i32: 0>} : <tensor<8xf32>>
    %v = tt.load %a {boundaryCheck = array<i32: 0>, padding = 1 : i32} : !tt.ptr<tensor<8xf32>>
    tt.store %b, %v {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.return
  }
}

// -----

// Lanes [0,1] and [1,0] alias. Reordering the axes after selecting the base
// would reverse the order of those two writes.
// CHECK-LABEL: tt.func public @overlapping_block_store
// CHECK-NOT: tt.trans
// CHECK: %[[P:.*]] = tt.make_tensor_ptr {{.*}} {order = array<i32: 0, 1>}
// CHECK-NOT: tt.trans
// CHECK: tt.store %[[P]], %arg3
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @overlapping_block_store(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>,
                                          %c: i1, %v: tensor<2x2xf32>) {
    %zero = arith.constant 0 : i32
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %p = scf.if %c -> !tt.ptr<tensor<2x2xf32>> {
      %x = tt.make_tensor_ptr %a, [%two, %two], [%three, %three], [%zero, %zero]
           {order = array<i32: 0, 1>} : <tensor<2x2xf32>>
      scf.yield %x : !tt.ptr<tensor<2x2xf32>>
    } else {
      %y = tt.make_tensor_ptr %b, [%two, %two], [%three, %three], [%zero, %zero]
           {order = array<i32: 0, 1>} : <tensor<2x2xf32>>
      scf.yield %y : !tt.ptr<tensor<2x2xf32>>
    }
    tt.store %p, %v : !tt.ptr<tensor<2x2xf32>>
    tt.return
  }
}
