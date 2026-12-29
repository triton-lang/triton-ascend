// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --verify-each | FileCheck %s
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --triton-to-linalg=compile-on-910-95=true --verify-each | FileCheck %s

// The first store writes element 15 at [1, 0]. The second overwrites it
// at [0, 7]. Each store has a disjoint layout, but a combined 2x16 view
// would map [0, 15] and [1, 0] to the same address.
module {
  // CHECK-LABEL: func.func @overlapping_rows(
  // CHECK-DAG: %[[E:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 8], strides: [15, 2]
  // CHECK-DAG: %[[O:.*]] = memref.reinterpret_cast {{.*}} to offset: [1], sizes: [2, 8], strides: [15, 2]
  // CHECK-DAG: bufferization.materialize_in_destination {{.*}} in writable %[[E]]
  // CHECK: bufferization.materialize_in_destination {{.*}} in writable %[[O]]
  // CHECK: return
  tt.func public @overlapping_rows(%dst: !tt.ptr<f32>, %a: tensor<2x8xf32>, %b: tensor<2x8xf32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i64
    %width = arith.constant 8 : i64
    %pitch = arith.constant 15 : i64
    %next = tt.addptr %dst, %one : !tt.ptr<f32>, i32
    %even = tt.make_tensor_ptr %dst, [%two, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    %odd = tt.make_tensor_ptr %next, [%two, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    tt.store %even, %a : !tt.ptr<tensor<2x8xf32>>
    tt.store %odd, %b : !tt.ptr<tensor<2x8xf32>>
    tt.return
  }

  // The next pitch exactly accommodates the combined tile.
  // CHECK-LABEL: func.func @disjoint_rows(
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK: tensor.insert_slice {{.*}}[0, 0] [2, 8] [1, 2]
  // CHECK: tensor.insert_slice {{.*}}[0, 1] [2, 8] [1, 2]
  // CHECK: %[[WIDE:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 16], strides: [16, 1]
  // CHECK: bufferization.materialize_in_destination {{.*}} in writable %[[WIDE]]
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK: return
  tt.func public @disjoint_rows(%dst: !tt.ptr<f32>, %a: tensor<2x8xf32>, %b: tensor<2x8xf32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i64
    %width = arith.constant 8 : i64
    %pitch = arith.constant 16 : i64
    %next = tt.addptr %dst, %one : !tt.ptr<f32>, i32
    %even = tt.make_tensor_ptr %dst, [%two, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    %odd = tt.make_tensor_ptr %next, [%two, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    tt.store %even, %a : !tt.ptr<tensor<2x8xf32>>
    tt.store %odd, %b : !tt.ptr<tensor<2x8xf32>>
    tt.return
  }

  // Both rows are active when rows >= 2. A shared row bound cannot
  // justify an overlapping wide view.
  // CHECK-LABEL: func.func @masked_overlapping_rows(
  // CHECK-DAG: %[[ME:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 8], strides: [15, 2]
  // CHECK-DAG: %[[MO:.*]] = memref.reinterpret_cast {{.*}} to offset: [1], sizes: [2, 8], strides: [15, 2]
  // CHECK-DAG: %[[SE:.*]] = memref.subview %[[ME]][0, 0] [%{{.*}}, 8]
  // CHECK-DAG: %[[SO:.*]] = memref.subview %[[MO]][0, 0] [%{{.*}}, 8]
  // CHECK-DAG: bufferization.materialize_in_destination {{.*}} in writable %[[SE]]
  // CHECK: bufferization.materialize_in_destination {{.*}} in writable %[[SO]]
  // CHECK: return
  tt.func public @masked_overlapping_rows(%dst: !tt.ptr<f32>, %a: tensor<2x8xf32>, %b: tensor<2x8xf32>, %rows: i64) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i64
    %width = arith.constant 8 : i64
    %pitch = arith.constant 15 : i64
    %next = tt.addptr %dst, %one : !tt.ptr<f32>, i32
    %even = tt.make_tensor_ptr %dst, [%rows, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    %odd = tt.make_tensor_ptr %next, [%rows, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    tt.store %even, %a {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<2x8xf32>>
    tt.store %odd, %b {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<2x8xf32>>
    tt.return
  }

  // CHECK-LABEL: func.func @masked_disjoint_rows(
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK: tensor.insert_slice {{.*}}[0, 0] [2, 8] [1, 2]
  // CHECK: tensor.insert_slice {{.*}}[0, 1] [2, 8] [1, 2]
  // CHECK: tensor.extract_slice {{.*}}[0, 0] [%[[ROWS:[a-zA-Z0-9_]+]], 16]
  // CHECK: %[[MWIDE:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 16], strides: [16, 1]
  // CHECK: %[[SLICE:.*]] = memref.subview %[[MWIDE]][0, 0] [%[[ROWS]], 16]
  // CHECK: bufferization.materialize_in_destination {{.*}} in writable %[[SLICE]]
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK: return
  tt.func public @masked_disjoint_rows(%dst: !tt.ptr<f32>, %a: tensor<2x8xf32>, %b: tensor<2x8xf32>, %rows: i64) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i64
    %width = arith.constant 8 : i64
    %pitch = arith.constant 16 : i64
    %next = tt.addptr %dst, %one : !tt.ptr<f32>, i32
    %even = tt.make_tensor_ptr %dst, [%rows, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    %odd = tt.make_tensor_ptr %next, [%rows, %width], [%pitch, %two], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x8xf32>>
    tt.store %even, %a {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<2x8xf32>>
    tt.store %odd, %b {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<2x8xf32>>
    tt.return
  }

  // The base pointer starts at element two of a 16-element allocation.
  // CHECK-LABEL: func.func @negative_store(
  // CHECK: %[[NEG:.*]] = arith.constant -2 : index
  // CHECK: %[[WIDE:.*]] = arith.constant -2 : index
  // CHECK: memref.reinterpret_cast {{.*}} to offset: [%[[WIDE]]], sizes: [16], strides: [1]
  // CHECK: return
  tt.func public @negative_store(%dst: !tt.ptr<f32>, %a: tensor<8xf32>, %b: tensor<8xf32>) {
    %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %two = arith.constant dense<2> : tensor<8xi32>
    %one = arith.constant dense<1> : tensor<8xi32>
    %step = arith.muli %i, %two : tensor<8xi32>
    %offset = arith.subi %step, %two : tensor<8xi32>
    %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %even = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %even, %a : tensor<8x!tt.ptr<f32>>
    tt.store %odd, %b : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
