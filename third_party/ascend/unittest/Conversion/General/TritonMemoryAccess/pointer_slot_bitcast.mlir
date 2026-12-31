// RUN: triton-opt %s --triton-canonicalize-memory-access --verify-each | FileCheck %s --check-prefix=CANON
// RUN: triton-opt %s --triton-optimize-memory-access --triton-canonicalize-memory-access --verify-each | FileCheck %s --check-prefix=CANON
// RUN: triton-opt %s --triton-convert-memory-access --verify-each | FileCheck %s --implicit-check-not='!tt.ptr'
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --implicit-check-not='!tt.ptr'

// The slot contains an address. The cast can expose its bits as an i64
// without asking for the floating-point or integer width of a pointer.
// CANON-LABEL: tt.func public @address_bits(
// CANON: tt.bitcast {{.*}} : !tt.ptr<!tt.ptr<f32>> -> !tt.ptr<i64>
// CHECK-LABEL: tt.func public @address_bits(
// CHECK-SAME: memref<?xi64>
// CHECK: scf.if {{.*}} -> (i64)
// CHECK: memref.load {{.*}} : memref<?xi64>
// CHECK: } else {
// CHECK-NOT: memref.load
// CHECK: scf.yield {{.*}} : i64
// CHECK: tt.return
tt.func public @address_bits(%slots: !tt.ptr<!tt.ptr<f32>>, %on: i1, %fallback: i64) -> i64 {
  %words = tt.bitcast %slots : !tt.ptr<!tt.ptr<f32>> -> !tt.ptr<i64>
  %bits = tt.load %words, %on, %fallback : !tt.ptr<i64>
  tt.return %bits : i64
}

// A cast to a pointer slot must use the same physical type as the signature.
// CANON-LABEL: tt.func public @as_slots(
// CANON: tt.bitcast {{.*}} : !tt.ptr<i64> -> !tt.ptr<!tt.ptr<f32>>
// CHECK-LABEL: tt.func public @as_slots(
// CHECK-SAME: %[[WORDS:[^:]+]]: memref<?xi64>
// CHECK-SAME: -> memref<?xi64>
// CHECK: tt.return %[[WORDS]] : memref<?xi64>
tt.func public @as_slots(%words: !tt.ptr<i64>) -> !tt.ptr<!tt.ptr<f32>> {
  %slots = tt.bitcast %words : !tt.ptr<i64> -> !tt.ptr<!tt.ptr<f32>>
  tt.return %slots : !tt.ptr<!tt.ptr<f32>>
}
