// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -add_dynamic_cv_pipeline="compile-on-910-95=true" -split-input-file -verify-each | FileCheck %s

// A full tile starting at bit 3 has a constant nonempty predicate. The
// two AIVs must not both write the untiled result. Only sub-block 0
// may take the lock, read the materialized predicate and update GM.
// CHECK-LABEL: func.func @mixed_shifted_store
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK: %[[ID:.*]] = hivm.hir.get_sub_block_idx -> i64
// CHECK: %[[FIRST:.*]] = arith.cmpi eq, %[[ID]], %[[ZERO]] : i64
// CHECK: scf.if %[[FIRST]] {
// CHECK: hivm.hir.create_sync_block_lock
// CHECK: hivm.hir.sync_block_lock
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: memref.load {{.*}} : memref<16x16xi8, #hivm.address_space<ub>>
// CHECK: memref.store {{.*}} {disableDCache = 0 : i32}
// CHECK: hivm.hir.sync_block_unlock
// CHECK-NEXT: } {hivm.vec_only}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @mixed_shifted_store(%dst: !tt.ptr<i8>, %lhs: !tt.ptr<f16>, %rhs: !tt.ptr<f16>) {
    %zero32 = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %dim = arith.constant 16 : i64
    %pa = tt.make_tensor_ptr %lhs, [%dim, %dim], [%dim, %one], [%zero32, %zero32] {order = array<i32: 1, 0>} : <tensor<16x16xf16>>
    %pb = tt.make_tensor_ptr %rhs, [%dim, %dim], [%dim, %one], [%zero32, %zero32] {order = array<i32: 1, 0>} : <tensor<16x16xf16>>
    %a = tt.load %pa : !tt.ptr<tensor<16x16xf16>>
    %b = tt.load %pb : !tt.ptr<tensor<16x16xf16>>
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %dot = tt.dot %a, %b, %zero : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
    %keep = arith.cmpf ogt, %dot, %zero : tensor<16x16xf32>
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %three = arith.constant 3 : i32
    %base = tt.addptr %bits, %three : !tt.ptr<i1>, i32
    %ptr = tt.make_tensor_ptr %base, [%dim, %dim], [%dim, %one], [%zero32, %zero32] {order = array<i32: 1, 0>} : <tensor<16x16xi1>>
    tt.store %ptr, %keep {packed_bool} : !tt.ptr<tensor<16x16xi1>>
    tt.return
  }
}

// -----

// A constant 125-bit tail folds the inner partial-byte condition. The entire
// read-modify-write must still run on AIV 0, including the old GM read.
// CHECK-LABEL: func.func @mixed_partial_store
// CHECK-SAME: hivm.packed_bool_disable_subblock
// CHECK-DAG: %[[ZERO64:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[LOW:.*]] = arith.constant 31 : i8
// CHECK-DAG: %[[HIGH:.*]] = arith.constant -32 : i8
// CHECK-DAG: %[[SUB:.*]] = hivm.hir.get_sub_block_idx -> i64
// CHECK: %[[OWNER:.*]] = arith.cmpi eq, %[[SUB]], %[[ZERO64]] : i64
// CHECK: scf.if %[[OWNER]] {
// CHECK: %[[LOCK:.*]] = hivm.hir.create_sync_block_lock
// CHECK: hivm.hir.sync_block_lock {{.*}}lock_var(%[[LOCK]]
// CHECK: memref.copy %[[GM:[a-zA-Z0-9_]+]], {{.*}} : memref<128x16xi8,
// CHECK: scf.for
// CHECK: %[[NEW:.*]] = arith.andi %{{.*}}, %[[LOW]] : i8
// CHECK: %[[OLD:.*]] = arith.andi %{{.*}}, %[[HIGH]] : i8
// CHECK: %[[MERGE:.*]] = arith.ori %[[NEW]], %[[OLD]] : i8
// CHECK: memref.store %[[MERGE]],
// CHECK: memref.copy %{{.*}}, %[[GM]] :
// CHECK: hivm.hir.sync_block_unlock {{.*}}lock_var(%[[LOCK]]
// CHECK-NEXT: } {hivm.vec_only}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @mixed_partial_store(%dst: !tt.ptr<i8>, %lhs: !tt.ptr<f16>, %rhs: !tt.ptr<f16>) {
    %zero32 = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %k = arith.constant 32 : i64
    %dim = arith.constant 128 : i64
    %cols = arith.constant 125 : i64
    %pa = tt.make_tensor_ptr %lhs, [%dim, %k], [%k, %one], [%zero32, %zero32] {order = array<i32: 1, 0>} : <tensor<128x32xf16>>
    %pb = tt.make_tensor_ptr %rhs, [%k, %dim], [%dim, %one], [%zero32, %zero32] {order = array<i32: 1, 0>} : <tensor<32x128xf16>>
    %a = tt.load %pa : !tt.ptr<tensor<128x32xf16>>
    %b = tt.load %pb : !tt.ptr<tensor<32x128xf16>>
    %zero = arith.constant dense<0.0> : tensor<128x128xf32>
    %dot = tt.dot %a, %b, %zero : tensor<128x32xf16> * tensor<32x128xf16> -> tensor<128x128xf32>
    %keep = arith.cmpf ogt, %dot, %zero : tensor<128x128xf32>
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %ptr = tt.make_tensor_ptr %bits, [%dim, %cols], [%dim, %one], [%zero32, %zero32] {order = array<i32: 1, 0>} : <tensor<128x128xi1>>
    tt.store %ptr, %keep {boundaryCheck = array<i32: 1>, packed_bool} : !tt.ptr<tensor<128x128xi1>>
    tt.return
  }
}
