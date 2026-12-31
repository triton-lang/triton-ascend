// RUN: triton-opt %s --triton-memory-access --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --bubble-up-operation --triton-to-linalg=compile-on-910-95=true --verify-each | FileCheck %s

module {
  // The odd lanes must receive the newly written even lanes.
  // CHECK-LABEL: func.func @read_between_stores(
  // CHECK: bufferization.materialize_in_destination
  // CHECK: memref.copy
  // CHECK: %[[READ:.*]] = bufferization.to_tensor
  // CHECK: bufferization.materialize_in_destination %[[READ]] in writable
  // CHECK: return
  tt.func public @read_between_stores(%dst: !tt.ptr<f32>, %a: tensor<8xf32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i64
    %width = arith.constant 8 : i64
    %next = tt.addptr %dst, %one : !tt.ptr<f32>, i32
    %even = tt.make_tensor_ptr %dst, [%width], [%two], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
    %odd = tt.make_tensor_ptr %next, [%width], [%two], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
    tt.store %even, %a : !tt.ptr<tensor<8xf32>>
    %x = tt.load %even : !tt.ptr<tensor<8xf32>>
    tt.store %odd, %x : !tt.ptr<tensor<8xf32>>
    tt.return
  }

  // With an active first row and a taken branch, element 0 must keep
  // the branch's write. The two masked stores share a block and a mask.
  // CHECK-LABEL: func.func @conditional_write_between_masked_stores(
  // CHECK: bufferization.materialize_in_destination {{.*}} : (tensor<?x8xf32>,
  // CHECK: scf.if
  // CHECK: bufferization.materialize_in_destination {{.*}} : (tensor<8xf32>,
  // CHECK: }
  // CHECK: bufferization.materialize_in_destination {{.*}} : (tensor<?x8xf32>,
  // CHECK: return
  tt.func public @conditional_write_between_masked_stores(%dst: !tt.ptr<f32>, %a: tensor<2x8xf32>, %b: tensor<2x8xf32>, %c: tensor<8xf32>, %rows: i64, %cond: i1) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %unit = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %width = arith.constant 8 : i64
    %pitch = arith.constant 16 : i64
    %next = tt.addptr %dst, %one : !tt.ptr<f32>, i32
    %even = tt.make_tensor_ptr %dst, [%rows, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    %odd = tt.make_tensor_ptr %next, [%rows, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    tt.store %even, %a {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<2x8xf32>>
    scf.if %cond {
      %line = tt.make_tensor_ptr %dst, [%width], [%unit], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
      tt.store %line, %c : !tt.ptr<tensor<8xf32>>
    }
    tt.store %odd, %b {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<2x8xf32>>
    tt.return
  }
}
