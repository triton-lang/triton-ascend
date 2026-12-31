// RUN: triton-opt %s --triton-memory-access -verify-each | FileCheck %s

// Different pointer bases selected inside a loop must travel together as a
// complete address, including the initial value and the backedge.
// CHECK-LABEL: tt.func public @for_select_backedge(
// CHECK: %[[ROOT:.*]] = memref.extract_aligned_pointer_as_index %arg0
// CHECK: %[[INIT:.*]] = arith.index_cast %[[ROOT]] : index to i64
// CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[CUR:[^ ]+]] = %[[INIT]]) -> (i64)
// CHECK: %[[OTHER:.*]] = memref.extract_aligned_pointer_as_index %arg1
// CHECK: %[[ALT:.*]] = arith.index_cast %[[OTHER]] : index to i64
// CHECK: %[[S:.*]] = arith.select {{.*}}, %[[ALT]], %[[CUR]] : i64
// CHECK: scf.yield %[[S]] : i64
// CHECK: %[[P:.*]] = hivm.hir.pointer_cast(%[[LOOP]])
// CHECK: memref.load %[[P]]
tt.func public @for_select_backedge(%initial: !tt.ptr<i32>,
    %alternate: !tt.ptr<i32>, %count: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %i = %c0 to %count step %c1
      iter_args(%ptr = %initial) -> (!tt.ptr<i32>) {
    %condition = arith.cmpi eq, %i, %c0 : index
    %next = arith.select %condition, %alternate, %ptr : !tt.ptr<i32>
    scf.yield %next : !tt.ptr<i32>
  }
  %loaded = tt.load %result : !tt.ptr<i32>
  tt.return %loaded : i32
}

// CHECK-LABEL: tt.func public @while_select_backedge(
// CHECK: %[[ROOT:.*]] = memref.extract_aligned_pointer_as_index %arg0
// CHECK: %[[INIT:.*]] = arith.index_cast %[[ROOT]] : index to i64
// CHECK: %[[LOOP:.*]]:2 = scf.while ({{.*}}, %[[CUR:[^ ]+]] = %[[INIT]]) : (i32, i64) -> (i32, i64)
// CHECK: scf.condition({{.*}}) {{.*}}, %[[CUR]] : i32, i64
// CHECK: ^bb0({{.*}}, %[[AFTER:[^:]+]]: i64):
// CHECK: %[[OTHER:.*]] = memref.extract_aligned_pointer_as_index %arg1
// CHECK: %[[ALT:.*]] = arith.index_cast %[[OTHER]] : index to i64
// CHECK: %[[S:.*]] = arith.select {{.*}}, %[[ALT]], %[[AFTER]] : i64
// CHECK: scf.yield {{.*}}, %[[S]] : i32, i64
// CHECK: %[[P:.*]] = hivm.hir.pointer_cast(%[[LOOP]]#1)
// CHECK: memref.load %[[P]]
tt.func public @while_select_backedge(%initial: !tt.ptr<i32>,
    %alternate: !tt.ptr<i32>, %count: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %result:2 = scf.while (%i = %c0, %ptr = %initial)
      : (i32, !tt.ptr<i32>) -> (i32, !tt.ptr<i32>) {
    %continue = arith.cmpi slt, %i, %count : i32
    scf.condition(%continue) %i, %ptr : i32, !tt.ptr<i32>
  } do {
  ^bb0(%i: i32, %ptr: !tt.ptr<i32>):
    %next_i = arith.addi %i, %c1 : i32
    %condition = arith.cmpi eq, %i, %c0 : i32
    %next = arith.select %condition, %alternate, %ptr : !tt.ptr<i32>
    scf.yield %next_i, %next : i32, !tt.ptr<i32>
  }
  %loaded = tt.load %result#1 : !tt.ptr<i32>
  tt.return %loaded : i32
}
