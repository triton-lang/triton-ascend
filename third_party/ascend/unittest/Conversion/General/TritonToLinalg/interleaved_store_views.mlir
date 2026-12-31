// RUN: triton-opt %s '--triton-to-linalg=global-kernel=false' --verify-each | FileCheck %s

// The odd store comes first. The merged view must start at the dynamic
// origin, keep the destination's memory space and preserve lane order.
// CHECK-LABEL: func.func @nondefault_space(
// CHECK-SAME: %[[ORIGIN:[a-zA-Z0-9_]+]]: index
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: %[[FIRST:.*]] = tensor.insert_slice {{.*}}[1] [8] [2]
// CHECK: %[[PAIR:.*]] = tensor.insert_slice {{.*}} into %[[FIRST]][0] [8] [2]
// CHECK: %[[WIDE:.*]] = memref.reinterpret_cast {{.*}} to offset: [%[[ORIGIN]]], sizes: [16], strides: [1] : memref<?xf32, 3> to memref<16xf32, strided<[1], offset: ?>, 3>
// CHECK: bufferization.materialize_in_destination %[[PAIR]] in writable %[[WIDE]]
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: return
func.func @nondefault_space(%dst: memref<?xf32, 3>, %origin: index, %a: tensor<8xf32>, %b: tensor<8xf32>) {
  %one = arith.constant 1 : index
  %next = arith.addi %origin, %one : index
  %odd = memref.reinterpret_cast %dst to offset: [%next], sizes: [8], strides: [2] : memref<?xf32, 3> to memref<8xf32, strided<[2], offset: ?>, 3>
  bufferization.materialize_in_destination %a in writable %odd : (tensor<8xf32>, memref<8xf32, strided<[2], offset: ?>, 3>) -> ()
  %even = memref.reinterpret_cast %dst to offset: [%origin], sizes: [8], strides: [2] : memref<?xf32, 3> to memref<8xf32, strided<[2], offset: ?>, 3>
  bufferization.materialize_in_destination %b in writable %even : (tensor<8xf32>, memref<8xf32, strided<[2], offset: ?>, 3>) -> ()
  return
}

// A subview can receive a block argument directly, without an extract_slice.
// CHECK-LABEL: func.func @subview_argument(
// CHECK: bufferization.materialize_in_destination
// CHECK: return
func.func @subview_argument(%dst: memref<?xf32>, %value: tensor<4xf32>) {
  %view = memref.reinterpret_cast %dst to offset: [0], sizes: [8], strides: [2] : memref<?xf32> to memref<8xf32, strided<[2]>>
  %slice = memref.subview %view[0] [4] [1] : memref<8xf32, strided<[2]>> to memref<4xf32, strided<[2]>>
  bufferization.materialize_in_destination %value in writable %slice : (tensor<4xf32>, memref<4xf32, strided<[2]>>) -> ()
  return
}
