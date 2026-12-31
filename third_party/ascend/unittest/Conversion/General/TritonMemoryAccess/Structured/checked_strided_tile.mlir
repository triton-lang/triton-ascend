// RUN: triton-opt %s --triton-decompose-pointers '--triton-optimize-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --check-prefix=OPT
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --check-prefix=MEM

// The first valid lane can be one. A length alone cannot represent that tile.
// OPT-LABEL: tt.func public @checked_origin
// OPT: tt.load {{.*}}boundaryCheck
// OPT: tt.store {{.*}}boundaryCheck
// MEM-LABEL: tt.func public @checked_origin
// MEM: %[[SELECTED:.*]] = arith.select {{.*}} : i32
// MEM: %[[ORIGIN:.*]] = arith.index_cast %[[SELECTED]] : i32 to index
// MEM: %[[OFF:.*]] = arith.muli %[[ORIGIN]], %{{.*}} : index
// MEM: %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[OFF]]], sizes: [8], strides: [3]
// MEM: %[[SKIP:.*]] = arith.subi %{{.*}}, %[[ORIGIN]] : index
// MEM: %[[NONNEG:.*]] = arith.maxsi %[[SKIP]], %{{.*}} : index
// MEM: %[[START:.*]] = arith.minsi %[[NONNEG]], %{{.*}} : index
// MEM: linalg.fill
// MEM: %[[GM:.*]] = memref.subview %[[SRC]][%[[START]]] [%[[LEN:.*]]] [1]
// MEM: %[[UB:.*]] = memref.subview %{{.*}}[%[[START]]] [%[[LEN]]] [1]
// MEM: memref.copy %[[GM]], %[[UB]]
// MEM: %[[DST:.*]] = memref.reinterpret_cast %arg1 to offset: [%[[OFF]]], sizes: [8], strides: [3]
// MEM: %[[DATA:.*]] = tensor.extract_slice %{{.*}}[%[[START]]] [%[[LEN]]] [1]
// MEM: %[[OUT:.*]] = memref.subview %[[DST]][%[[START]]] [%[[LEN]]] [1]
// MEM: bufferization.materialize_in_destination %[[DATA]] in writable %[[OUT]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @checked_origin(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %c: i1) {
    %n = arith.constant 8 : i64
    %s = arith.constant 3 : i64
    %neg = arith.constant -1 : i32
    %zero = arith.constant 0 : i32
    %p:2 = scf.if %c -> (!tt.ptr<tensor<8xf32>>, !tt.ptr<tensor<8xf32>>) {
      %a = tt.make_tensor_ptr %src, [%n], [%s], [%neg] {order = array<i32: 0>} : <tensor<8xf32>>
      %b = tt.make_tensor_ptr %dst, [%n], [%s], [%neg] {order = array<i32: 0>} : <tensor<8xf32>>
      scf.yield %a, %b : !tt.ptr<tensor<8xf32>>, !tt.ptr<tensor<8xf32>>
    } else {
      %a = tt.make_tensor_ptr %src, [%n], [%s], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
      %b = tt.make_tensor_ptr %dst, [%n], [%s], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
      scf.yield %a, %b : !tt.ptr<tensor<8xf32>>, !tt.ptr<tensor<8xf32>>
    }
    %v = tt.load %p#0 {boundaryCheck = array<i32: 0>, padding = 1 : i32} : !tt.ptr<tensor<8xf32>>
    tt.store %p#1, %v {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.return
  }

  // OPT-LABEL: tt.func public @checked_prefix
  // OPT: tt.load {{.*}}boundaryCheck
  // OPT: tt.store {{.*}}boundaryCheck
  // MEM-LABEL: tt.func public @checked_prefix
  // MEM: %[[READ:.*]] = {{.*}}call @triton_stride_load{{.*}}(%arg0,
  // MEM: call @triton_stride_store{{.*}}(%arg1, {{.*}}%[[READ]]
  tt.func public @checked_prefix(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %n = arith.constant 7 : i64
    %s = arith.constant 3 : i64
    %zero = arith.constant 0 : i32
    %a = tt.make_tensor_ptr %src, [%n], [%s], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
    %b = tt.make_tensor_ptr %dst, [%n], [%s], [%zero] {order = array<i32: 0>} : <tensor<8xf32>>
    %v = tt.load %a {boundaryCheck = array<i32: 0>, padding = 1 : i32} : !tt.ptr<tensor<8xf32>>
    tt.store %b, %v {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.return
  }
}
