// RUN: triton-opt %s --triton-decompose-pointers --verify-each -o %t.decomp
// RUN: FileCheck %s --check-prefix=DECOMP --input-file=%t.decomp
// RUN: triton-opt %t.decomp --triton-decompose-pointers --verify-each -o %t.replay
// RUN: diff %t.decomp %t.replay
// RUN: not triton-opt %s --triton-convert-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=RAW
// RUN: triton-opt %t.decomp --triton-optimize-memory-access --triton-canonicalize-memory-access --verify-each -o %t.canon
// RUN: triton-opt %t.canon --triton-convert-memory-access --verify-each | FileCheck %s --implicit-check-not='!tt.ptr'
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --implicit-check-not='!tt.ptr'

// A masked-out slot must use the fallback address without reading the table.
// RAW: error: 'tt.load' op requires triton-decompose-pointers before memory access processing
// DECOMP-LABEL: tt.func public @masked_pointer_slot(
// DECOMP: %[[SLOT:.*]] = tt.int_to_ptr {{.*}} : i64 -> !tt.ptr<i64>
// DECOMP: %[[OTHER:.*]] = tt.ptr_to_int %arg1 : !tt.ptr<f32> -> i64
// DECOMP: %[[ADDR:.*]] = tt.load %[[SLOT]], %arg2, %[[OTHER]] : !tt.ptr<i64>
// DECOMP: %[[P:.*]] = tt.int_to_ptr %[[ADDR]] : i64 -> !tt.ptr<f32>
// DECOMP: tt.load %[[P]] : !tt.ptr<f32>
// CHECK-LABEL: tt.func public @masked_pointer_slot(
// CHECK-SAME: %[[ON:[^:]+]]: i1
// CHECK: %[[ADDR:.*]] = scf.if %[[ON]] -> (i64) {
// CHECK: %[[READ:.*]] = memref.load {{.*}} : memref<?xi64>
// CHECK: scf.yield %[[READ]] : i64
// CHECK: } else {
// CHECK-NOT: memref.load
// CHECK: scf.yield {{.*}} : i64
// CHECK: %[[P:.*]] = hivm.hir.pointer_cast(%[[ADDR]])
// CHECK: memref.load %[[P]]
// CHECK: tt.return
tt.func public @masked_pointer_slot(%table: !tt.ptr<!tt.ptr<f32>>, %fallback: !tt.ptr<f32>, %on: i1) -> f32 {
  %p = tt.load %table, %on, %fallback : !tt.ptr<!tt.ptr<f32>>
  %v = tt.load %p : !tt.ptr<f32>
  tt.return %v : f32
}

// Without an explicit fallback the false branch still carries an i64, not
// a pointer-typed constant. A second mask suppresses the write of that value.
// DECOMP-LABEL: tt.func public @masked_pointer_copy(
// DECOMP: %[[ADDR:.*]] = tt.load {{.*}}, %arg2 : !tt.ptr<i64>
// DECOMP: %[[COPY:.*]] = arith.andi %arg2, %arg3 : i1
// DECOMP: tt.store {{.*}}, %[[ADDR]], %[[COPY]] : !tt.ptr<i64>
// CHECK-LABEL: tt.func public @masked_pointer_copy(
// CHECK-SAME: %[[GATE:[^:]+]]: i1
// CHECK: scf.if %[[GATE]] -> (i64) {
// CHECK: memref.load {{.*}} : memref<?xi64>
// CHECK: } else {
// CHECK-NOT: memref.load
// CHECK: scf.yield {{.*}} : i64
// CHECK: scf.if
// CHECK: {{memref.copy|bufferization.materialize_in_destination}}
// CHECK: tt.return
tt.func public @masked_pointer_copy(%table: !tt.ptr<!tt.ptr<f32>>, %out: !tt.ptr<!tt.ptr<f32>>, %on: i1, %enabled: i1) {
  %p = tt.load %table, %on : !tt.ptr<!tt.ptr<f32>>
  %copy = arith.andi %on, %enabled : i1
  tt.store %out, %p, %copy : !tt.ptr<!tt.ptr<f32>>
  tt.return
}
