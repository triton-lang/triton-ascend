// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --check-prefix=NARROW
// RUN: triton-opt %s --triton-memory-access --bubble-up-operation --triton-to-linalg --verify-each | FileCheck %s
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --bubble-up-operation --triton-to-linalg=compile-on-910-95=true --verify-each | FileCheck %s

module {
  // Lane 3 starts at element 6. The five active pairs cover [6, 16).
  // NARROW-LABEL: tt.func public @masked_suffix(
  // NARROW-DAG: %[[E:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [8], strides: [2]
  // NARROW-DAG: %[[O:.*]] = memref.reinterpret_cast {{.*}} to offset: [1], sizes: [8], strides: [2]
  // NARROW-DAG: %[[A:.*]] = tensor.extract_slice {{.*}}[3] [5] [1]
  // NARROW-DAG: %[[EVEN:.*]] = memref.subview %[[E]][3] [5] [1]
  // NARROW-DAG: bufferization.materialize_in_destination %[[A]] in writable %[[EVEN]]
  // NARROW-DAG: %[[B:.*]] = tensor.extract_slice {{.*}}[3] [5] [1]
  // NARROW-DAG: %[[ODD:.*]] = memref.subview %[[O]][3] [5] [1]
  // NARROW: bufferization.materialize_in_destination %[[B]] in writable %[[ODD]]
  // CHECK-LABEL: func.func @masked_suffix(
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK: %[[FIRST:.*]] = tensor.insert_slice {{.*}}[0] [8] [2]
  // CHECK: %[[PAIR:.*]] = tensor.insert_slice {{.*}} into %[[FIRST]][1] [8] [2]
  // CHECK: %[[SRC:.*]] = tensor.extract_slice %[[PAIR]][6] [10] [1]
  // CHECK: %[[WIDE:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [16], strides: [1]
  // CHECK: %[[DST:.*]] = memref.subview %[[WIDE]][6] [10] [1]
  // CHECK: bufferization.materialize_in_destination %[[SRC]] in writable %[[DST]]
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK: return
  tt.func public @masked_suffix(%dst: !tt.ptr<f32>, %a: tensor<8xf32>, %b: tensor<8xf32>) {
    %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %one = arith.constant dense<1> : tensor<8xi32>
    %two = arith.constant dense<2> : tensor<8xi32>
    %three = arith.constant dense<3> : tensor<8xi32>
    %mask = arith.cmpi sge, %i, %three : tensor<8xi32>
    %offset = arith.muli %i, %two : tensor<8xi32>
    %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %even = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %even, %a, %mask : tensor<8x!tt.ptr<f32>>
    tt.store %odd, %b, %mask : tensor<8x!tt.ptr<f32>>
    tt.return
  }

  // Keep the original bounds and both stores. An unsuccessful match must
  // leave no unused tensor packing operations before the second store.
  // CHECK-LABEL: func.func @dynamic_interval(
  // CHECK-DAG: %[[EV:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [8], strides: [2]
  // CHECK-DAG: %[[OD:.*]] = memref.reinterpret_cast {{.*}} to offset: [1], sizes: [8], strides: [2]
  // CHECK-DAG: %[[LEFT:.*]] = tensor.extract_slice {{.*}}[%[[LO:[a-zA-Z0-9_]+]]] [%[[LEN:[a-zA-Z0-9_]+]]] [1]
  // CHECK-DAG: %[[ES:.*]] = memref.subview %[[EV]][%[[LO]]] [%[[LEN]]] [1]
  // CHECK-DAG: bufferization.materialize_in_destination %[[LEFT]] in writable %[[ES]]
  // CHECK-DAG: %[[RIGHT:.*]] = tensor.extract_slice {{.*}}[%[[LO]]] [%[[LEN]]] [1]
  // CHECK-DAG: %[[OS:.*]] = memref.subview %[[OD]][%[[LO]]] [%[[LEN]]] [1]
  // CHECK-NOT: tensor.empty
  // CHECK-NOT: tensor.insert_slice
  // CHECK: bufferization.materialize_in_destination %[[RIGHT]] in writable %[[OS]]
  // CHECK: return
  tt.func public @dynamic_interval(%dst: !tt.ptr<f32>, %a: tensor<8xf32>, %b: tensor<8xf32>, %lo: i32, %hi: i32) {
    %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %one = arith.constant dense<1> : tensor<8xi32>
    %two = arith.constant dense<2> : tensor<8xi32>
    %lower = tt.splat %lo : i32 -> tensor<8xi32>
    %upper = tt.splat %hi : i32 -> tensor<8xi32>
    %ge = arith.cmpi sge, %i, %lower : tensor<8xi32>
    %lt = arith.cmpi slt, %i, %upper : tensor<8xi32>
    %mask = arith.andi %ge, %lt : tensor<8xi1>
    %offset = arith.muli %i, %two : tensor<8xi32>
    %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %even = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %even, %a, %mask : tensor<8x!tt.ptr<f32>>
    tt.store %odd, %b, %mask : tensor<8x!tt.ptr<f32>>
    tt.return
  }

  // CSE shares the input slice. Erase it once and keep the prefix optimization.
  // NARROW-LABEL: tt.func public @shared_prefix(
  // NARROW: %[[S:.*]] = tensor.extract_slice {{.*}}[0] [5] [1]
  // NARROW-COUNT-2: bufferization.materialize_in_destination %[[S]] in writable
  // CHECK-LABEL: func.func @shared_prefix(
  // CHECK: tensor.insert_slice %[[DATA:[a-zA-Z0-9_]+]] into {{.*}}[0] [8] [2]
  // CHECK: tensor.insert_slice %[[DATA]] into {{.*}}[1] [8] [2]
  // CHECK: %[[SOURCE:.*]] = tensor.extract_slice {{.*}}[0] [10] [1]
  // CHECK: %[[DEST:.*]] = memref.subview {{.*}}[0] [10] [1]
  // CHECK: bufferization.materialize_in_destination %[[SOURCE]] in writable %[[DEST]]
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK: return
  tt.func public @shared_prefix(%dst: !tt.ptr<f32>, %value: tensor<8xf32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i64
    %five = arith.constant 5 : i64
    %next = tt.addptr %dst, %one : !tt.ptr<f32>, i32
    %even = tt.make_tensor_ptr %dst, [%five], [%two], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
    %odd = tt.make_tensor_ptr %next, [%five], [%two], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
    tt.store %even, %value {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.store %odd, %value {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.return
  }
}
