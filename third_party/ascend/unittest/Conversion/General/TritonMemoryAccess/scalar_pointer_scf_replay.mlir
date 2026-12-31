// RUN: triton-opt %s --triton-decompose-pointers --verify-each -o %t.decomp
// RUN: FileCheck %s --check-prefix=SCF --input-file=%t.decomp
// RUN: triton-opt %t.decomp --triton-decompose-pointers --verify-each -o %t.replay
// RUN: diff %t.decomp %t.replay
// RUN: triton-opt %t.decomp --triton-optimize-memory-access --verify-each -o %t.opt
// RUN: FileCheck %s --check-prefix=SCF --input-file=%t.opt
// RUN: triton-opt %s --triton-decompose-pointers --triton-optimize-memory-access --verify-each -o %t.staged
// RUN: diff %t.opt %t.staged
// RUN: triton-opt %t.opt --triton-canonicalize-memory-access --verify-each -o %t.prepared
// RUN: triton-opt %t.prepared --triton-convert-memory-access --verify-each -o %t.converted
// RUN: FileCheck %s --check-prefix=MEM --implicit-check-not='!tt.ptr' --input-file=%t.converted
// RUN: triton-opt %s --triton-memory-access --verify-each -o %t.combined
// RUN: diff %t.combined %t.converted
// RUN: not triton-opt %s --triton-optimize-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=RAW
// RUN: not triton-opt %s --triton-canonicalize-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=RAW
// RUN: not triton-opt %s --triton-convert-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=RAW

// The pointer and the tensor mask both stay live across the join and the
// while backedge. Only the pointer slot changes type during preparation.
// RAW: error: 'scf.if' op requires triton-decompose-pointers before memory access processing
// SCF-LABEL: tt.func public @mixed_pointer_edges(
// SCF: %[[INIT:.*]]:2 = scf.if {{.*}} -> (i64, tensor<4xi1>)
// SCF: scf.yield {{.*}} : i64, tensor<4xi1>
// SCF: scf.yield {{.*}} : i64, tensor<4xi1>
// SCF: scf.while ({{.*}} = %[[INIT]]#1) : (i32, i64, tensor<4xi1>) -> (i32, i64, tensor<4xi1>)
// SCF: scf.condition({{.*}}) {{.*}} : i32, i64, tensor<4xi1>
// SCF: %[[NEXT:.*]]:2 = scf.if {{.*}} -> (i64, tensor<4xi1>)
// SCF: scf.yield {{.*}}, %[[NEXT]]#1 : i32, i64, tensor<4xi1>
// MEM-LABEL: tt.func public @mixed_pointer_edges(
// MEM: %[[INIT:.*]]:2 = scf.if {{.*}} -> (i64, tensor<4xi1>)
// MEM: %[[LOOP:.*]]:3 = scf.while ({{.*}} = %[[INIT]]#0, {{.*}} = %[[INIT]]#1) : (i32, i64, tensor<4xi1>) -> (i32, i64, tensor<4xi1>)
// MEM: %[[NEXT:.*]]:2 = scf.if {{.*}} -> (i64, tensor<4xi1>)
// MEM: scf.yield {{.*}}, %[[NEXT]]#0, %[[NEXT]]#1 : i32, i64, tensor<4xi1>
// MEM: %[[P:.*]] = hivm.hir.pointer_cast(%[[LOOP]]#1)
// MEM: %[[V:.*]] = memref.load %[[P]]
// MEM: tt.return %[[V]], %[[LOOP]]#2 : i32, tensor<4xi1>
tt.func public @mixed_pointer_edges(
    %base: !tt.ptr<i32>, %alt: !tt.ptr<i32>, %pick: i1, %n: i32,
    %a: tensor<4xi1>, %b: tensor<4xi1>) -> (i32, tensor<4xi1>) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %init:2 = scf.if %pick -> (!tt.ptr<i32>, tensor<4xi1>) {
    %start = tt.addptr %base, %one : !tt.ptr<i32>, i32
    %both = arith.andi %a, %b : tensor<4xi1>
    scf.yield %start, %both : !tt.ptr<i32>, tensor<4xi1>
  } else {
    scf.yield %alt, %b : !tt.ptr<i32>, tensor<4xi1>
  }
  %result:3 = scf.while (%i = %zero, %ptr = %init#0, %mask = %init#1)
      : (i32, !tt.ptr<i32>, tensor<4xi1>) -> (i32, !tt.ptr<i32>, tensor<4xi1>) {
    %more = arith.cmpi slt, %i, %n : i32
    scf.condition(%more) %i, %ptr, %mask : i32, !tt.ptr<i32>, tensor<4xi1>
  } do {
  ^bb0(%i: i32, %ptr: !tt.ptr<i32>, %mask: tensor<4xi1>):
    %inc = arith.addi %i, %one : i32
    %first = arith.cmpi eq, %i, %zero : i32
    %next:2 = scf.if %first -> (!tt.ptr<i32>, tensor<4xi1>) {
      %p = tt.addptr %ptr, %one : !tt.ptr<i32>, i32
      %changed = arith.xori %mask, %b : tensor<4xi1>
      scf.yield %p, %changed : !tt.ptr<i32>, tensor<4xi1>
    } else {
      scf.yield %alt, %a : !tt.ptr<i32>, tensor<4xi1>
    }
    scf.yield %inc, %next#0, %next#1 : i32, !tt.ptr<i32>, tensor<4xi1>
  }
  %value = tt.load %result#1 : !tt.ptr<i32>
  tt.return %value, %result#2 : i32, tensor<4xi1>
}
