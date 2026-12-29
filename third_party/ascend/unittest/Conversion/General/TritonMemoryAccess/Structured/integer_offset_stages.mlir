// RUN: triton-opt %s --verify-each | FileCheck %s --check-prefix=INPUT
// RUN: triton-opt %s --triton-decompose-pointers --verify-each -o %t.decomp
// RUN: FileCheck %s --check-prefix=DECOMP --input-file=%t.decomp
// RUN: triton-opt %t.decomp --triton-optimize-memory-access --verify-each -o %t.opt
// RUN: FileCheck %s --check-prefix=DECOMP --input-file=%t.opt
// RUN: triton-opt %t.opt --triton-canonicalize-memory-access --verify-each -o %t.canonical
// RUN: FileCheck %s --check-prefix=DECOMP --input-file=%t.canonical
// RUN: triton-opt %t.canonical --triton-convert-memory-access --verify-each | FileCheck %s --check-prefix=MEM --implicit-check-not='!tt.ptr'

// Decompose compresses the integer recurrence. Keep the outside tensor,
// carry an i32 delta, and widen after the final i32 addition.
// INPUT-LABEL: tt.func @irregular_offsets(
// INPUT: scf.for {{.*}} iter_args({{.*}}) -> (tensor<8xi32>)
// DECOMP-LABEL: tt.func @irregular_offsets(
// DECOMP: %[[ZERO:.*]] = arith.constant 0 : i32
// DECOMP: %[[END:.*]] = scf.for {{.*}} iter_args(%[[D:[^ ]+]] = %[[ZERO]]) -> (i32)
// DECOMP: %[[NEXT:.*]] = arith.addi %[[D]], %arg2 : i32
// DECOMP: scf.yield %[[NEXT]] : i32
// DECOMP: %[[S:.*]] = tt.splat %[[END]] : i32 -> tensor<8xi32>
// DECOMP: %[[OFFSETS:.*]] = arith.addi %arg1, %[[S]] : tensor<8xi32>
// DECOMP: tt.addptr {{.*}}, %[[OFFSETS]] : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
// MEM-LABEL: tt.func @irregular_offsets(
// MEM: scf.for {{.*}} iter_args({{.*}}) -> (i32)
// MEM: %[[OFFSETS:.*]] = arith.addi {{.*}} : tensor<8xi32>
// MEM: arith.extsi %[[OFFSETS]] : tensor<8xi32> to tensor<8xi64>
// MEM: memref.load
tt.func @irregular_offsets(%p: !tt.ptr<f32>, %initial: tensor<8xi32>, %inc: i32, %n: index) -> tensor<8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %step = tt.splat %inc : i32 -> tensor<8xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%x = %initial) -> (tensor<8xi32>) {
    %next = arith.addi %step, %x : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %end : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// The condition updates the offset even if the body never executes. The
// after region contributes a separate increment only on the backedge.
// INPUT-LABEL: tt.func @two_steps(
// INPUT: scf.while {{.*}} : (tensor<8xi32>) -> tensor<8xi32>
// DECOMP-LABEL: tt.func @two_steps(
// DECOMP: %[[END:.*]] = scf.while (%[[BEFORE:[^ ]+]] = {{.*}}) : (i32) -> i32
// DECOMP: %[[CURR:.*]] = arith.addi %arg1, {{.*}} : tensor<8xi32>
// DECOMP: %[[LANE:.*]] = tensor.extract %[[CURR]]
// DECOMP: %[[MORE:.*]] = arith.cmpi slt, %[[LANE]], %arg4 : i32
// DECOMP: %[[FWD:.*]] = arith.addi %[[BEFORE]], %arg2 : i32
// DECOMP: scf.condition(%[[MORE]]) %[[FWD]] : i32
// DECOMP: ^bb0(%[[AFTER:[^:]+]]: i32):
// DECOMP: %[[NEXT:.*]] = arith.addi %[[AFTER]], %arg3 : i32
// DECOMP: scf.yield %[[NEXT]] : i32
// DECOMP: %[[S:.*]] = tt.splat %[[END]] : i32 -> tensor<8xi32>
// DECOMP: arith.addi %arg1, %[[S]] : tensor<8xi32>
// MEM-LABEL: tt.func @two_steps(
// MEM: scf.while
// MEM: memref.load
tt.func @two_steps(%p: !tt.ptr<f32>, %initial: tensor<8xi32>, %enter: i32, %leave: i32, %limit: i32) -> tensor<8xf32> {
  %c0 = arith.constant 0 : index
  %a = tt.splat %enter : i32 -> tensor<8xi32>
  %b = tt.splat %leave : i32 -> tensor<8xi32>
  %end = scf.while (%before = %initial) : (tensor<8xi32>) -> tensor<8xi32> {
    %first = tensor.extract %before[%c0] : tensor<8xi32>
    %again = arith.cmpi slt, %first, %limit : i32
    %fwd = arith.addi %before, %a : tensor<8xi32>
    scf.condition(%again) %fwd : tensor<8xi32>
  } do {
  ^bb0(%after: tensor<8xi32>):
    %next = arith.addi %after, %b : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %end : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}

// An element-wise, flagged sum cannot be replaced with a modular scalar
// recurrence. Preserve the operation with the original operand width.
// INPUT-LABEL: tt.func @flagged_offsets(
// INPUT: scf.for {{.*}} iter_args({{.*}}) -> (tensor<8xi32>)
// DECOMP-LABEL: tt.func @flagged_offsets(
// DECOMP: scf.for {{.*}} iter_args({{.*}}) -> (tensor<8xi32>)
// DECOMP: arith.addi {{.*}} overflow<nsw> : tensor<8xi32>
tt.func @flagged_offsets(%p: !tt.ptr<f32>, %initial: tensor<8xi32>, %inc: i32, %n: index) -> tensor<8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %step = tt.splat %inc : i32 -> tensor<8xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%x = %initial) -> (tensor<8xi32>) {
    %next = arith.addi %x, %step overflow<nsw> : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %end : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %v = tt.load %ptr : tensor<8x!tt.ptr<f32>>
  tt.return %v : tensor<8xf32>
}
