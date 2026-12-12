// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @packed_64
// CHECK: %[[STORAGE64:.*]] = memref.alloc() {alignment = 32 : i64, packed_bool_storage}
// CHECK-DAG: memref.view %[[STORAGE64]]{{.*}} to memref<4x256xi1, #hivm.address_space<ub>>
// CHECK-DAG: memref.view %[[STORAGE64]]{{.*}} to memref<4x32xi8, #hivm.address_space<ub>>
// CHECK: memref.copy
// CHECK: bufferization.to_tensor
// CHECK-NOT: hfusion.packed_mask_view
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_64(%src: !tt.ptr<i8>) -> tensor<4x64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 64 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x64xi1>>
    %keep = tt.load %ptr {packed_bool} : !tt.ptr<tensor<4x64xi1>>
    tt.return %keep : tensor<4x64xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_128
// CHECK: %[[STORAGE128:.*]] = memref.alloc() {alignment = 32 : i64, packed_bool_storage}
// CHECK-DAG: memref.view %[[STORAGE128]]{{.*}} to memref<4x256xi1, #hivm.address_space<ub>>
// CHECK-DAG: memref.view %[[STORAGE128]]{{.*}} to memref<4x32xi8, #hivm.address_space<ub>>
// CHECK: memref.copy
// CHECK: bufferization.to_tensor
// CHECK-NOT: hfusion.packed_mask_view
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_128(%src: !tt.ptr<i8>) -> tensor<4x128xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 128 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    %keep = tt.load %ptr {packed_bool} : !tt.ptr<tensor<4x128xi1>>
    tt.return %keep : tensor<4x128xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_256
// CHECK: %[[STORAGE256:.*]] = memref.alloc() {alignment = 32 : i64, packed_bool_storage}
// CHECK-DAG: memref.view %[[STORAGE256]]{{.*}} to memref<4x256xi1, #hivm.address_space<ub>>
// CHECK-DAG: memref.view %[[STORAGE256]]{{.*}} to memref<4x32xi8, #hivm.address_space<ub>>
// CHECK: memref.copy
// CHECK: bufferization.to_tensor
// CHECK-NOT: hfusion.packed_mask_view
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_256(%src: !tt.ptr<i8>) -> tensor<4x256xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 256 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x256xi1>>
    %keep = tt.load %ptr {packed_bool} : !tt.ptr<tensor<4x256xi1>>
    tt.return %keep : tensor<4x256xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_512
// CHECK: %[[STORAGE512:.*]] = memref.alloc() {alignment = 32 : i64, packed_bool_storage}
// CHECK-DAG: memref.view %[[STORAGE512]]{{.*}} to memref<4x512xi1, #hivm.address_space<ub>>
// CHECK-DAG: memref.view %[[STORAGE512]]{{.*}} to memref<4x64xi8, #hivm.address_space<ub>>
// CHECK: memref.copy
// CHECK: bufferization.to_tensor
// CHECK-NOT: hfusion.packed_mask_view
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_512(%src: !tt.ptr<i8>) -> tensor<4x512xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 512 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x512xi1>>
    %keep = tt.load %ptr {packed_bool} : !tt.ptr<tensor<4x512xi1>>
    tt.return %keep : tensor<4x512xi1>
  }
}

// -----

// CHECK-LABEL: func.func @poisoned_tail_118
// CHECK: linalg.fill
// CHECK: memref.copy
// CHECK: scf.for %[[ROW:.*]] =
// CHECK: arith.muli %[[ROW]],
// CHECK: memref.view
// CHECK-SAME: to memref<1xi8, #hivm.address_space<ub>>
// CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>}
// CHECK-NOT: linalg.generic
// CHECK-NOT: arith.andi {{.*}} tensor<4x128xi1>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @poisoned_tail_118(%src: !tt.ptr<i8>) -> tensor<4x128xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 118 : i64
    %stride = arith.constant 128 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%stride, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    %keep = tt.load %ptr {boundaryCheck = array<i32: 0, 1>, packed_bool, padding = 1 : i32} : !tt.ptr<tensor<4x128xi1>>
    tt.return %keep : tensor<4x128xi1>
  }
}

// -----

// Keep a runtime, byte-aligned short-read condition as in a byte-mask FA load.
// A constant tail folds the fill branch and cannot check its scheduling hint.
// CHECK-LABEL: func.func @packed_dynamic_columns
// CHECK: scf.if
// CHECK: linalg.fill
// CHECK: } {hivm.unlikely_condition}
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_dynamic_columns(%src: !tt.ptr<i8>, %valid_bytes: i64) -> tensor<4x128xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %stride = arith.constant 128 : i64
    %eight = arith.constant 8 : i64
    %length = arith.muli %valid_bytes, %eight : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %length], [%stride, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    %keep = tt.load %ptr {boundaryCheck = array<i32: 0, 1>, packed_bool, padding = 1 : i32} : !tt.ptr<tensor<4x128xi1>>
    tt.return %keep : tensor<4x128xi1>
  }
}
