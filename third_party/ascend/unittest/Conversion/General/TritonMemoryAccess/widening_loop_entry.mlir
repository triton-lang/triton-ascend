// RUN: triton-opt %s --triton-memory-access --verify-each --split-input-file | FileCheck %s
// RUN: triton-opt %s --triton-decompose-pointers --triton-optimize-memory-access --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each --split-input-file | FileCheck %s

// The first offset is 3+1. The inner +1 by itself is not a violation.
// CHECK-LABEL: tt.func public @aligned_entry(
// CHECK: scf.for
// CHECK: memref.store
// CHECK: tt.return
tt.func public @aligned_entry(%base: tensor<2x!tt.ptr<i8>>, %n: index, %take: tensor<2xi1>, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant dense<1> : tensor<2xi32>
  %four = arith.constant dense<4> : tensor<2xi32>
  %delta = arith.constant dense<3> : tensor<2xi32>
  %init = tt.addptr %base, %delta : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x!tt.ptr<i8>>) {
    %bad = tt.addptr %arg, %one : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %wide = tt.bitcast %bad : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("aligned_entry":1:1)
    tt.store %wide, %v : tensor<2x!tt.ptr<i32>>
    %q = tt.addptr %arg, %four : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %next = arith.select %take, %q, %arg : tensor<2xi1>, tensor<2x!tt.ptr<i8>>
    scf.yield %next : tensor<2x!tt.ptr<i8>>
  }
  tt.return
}

// -----

// An unknown starting offset could be three. Keep the runtime contract.
// CHECK-LABEL: tt.func public @unknown_entry(
// CHECK: scf.for
// CHECK: memref.store
// CHECK: tt.return
tt.func public @unknown_entry(%delta: tensor<2xi32>, %base: tensor<2x!tt.ptr<i8>>, %n: index, %take: tensor<2xi1>, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant dense<1> : tensor<2xi32>
  %four = arith.constant dense<4> : tensor<2xi32>
  %init = tt.addptr %base, %delta : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x!tt.ptr<i8>>) {
    %bad = tt.addptr %arg, %one : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %wide = tt.bitcast %bad : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("unknown_entry":1:1)
    tt.store %wide, %v : tensor<2x!tt.ptr<i32>>
    %q = tt.addptr %arg, %four : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %next = arith.select %take, %q, %arg : tensor<2xi1>, tensor<2x!tt.ptr<i8>>
    scf.yield %next : tensor<2x!tt.ptr<i8>>
  }
  tt.return
}

// -----

// The branch skips iteration zero. On iteration one the offset can be 3+1.
// CHECK-LABEL: tt.func public @conditional_entry(
// CHECK: scf.for
// CHECK: memref.store
// CHECK: tt.return
tt.func public @conditional_entry(%base: tensor<2x!tt.ptr<i8>>, %n: index, %take: tensor<2xi1>, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant dense<1> : tensor<2xi32>
  %three = arith.constant dense<3> : tensor<2xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %base) -> (tensor<2x!tt.ptr<i8>>) {
    %enabled = arith.cmpi eq, %iv, %c1 : index
    scf.if %enabled {
      %bad = tt.addptr %arg, %one : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
      %wide = tt.bitcast %bad : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("conditional_entry":1:1)
      tt.store %wide, %v : tensor<2x!tt.ptr<i32>>
    }
    %q = tt.addptr %arg, %three : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %next = arith.select %take, %q, %arg : tensor<2xi1>, tensor<2x!tt.ptr<i8>>
    scf.yield %next : tensor<2x!tt.ptr<i8>>
  }
  tt.return
}
