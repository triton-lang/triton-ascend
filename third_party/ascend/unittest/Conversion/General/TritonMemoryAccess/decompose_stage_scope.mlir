// RUN: triton-opt %s --triton-decompose-pointers --verify-each -o %t.decomp
// RUN: FileCheck %s --check-prefix=DECOMP --input-file=%t.decomp
// RUN: triton-opt %t.decomp --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefix=OPT

// Compress the loop mask without folding the independent descriptor load.
// DECOMP-LABEL: tt.func public @carry_prefix(
// DECOMP: scf.for {{.*}} iter_args({{.*}}) -> (i32)
// DECOMP: arith.minsi
// DECOMP: tt.make_tensor_ptr
// DECOMP: tt.load {{.*}} : !tt.ptr<tensor<8xf32>>
// OPT-LABEL: tt.func public @carry_prefix(
// OPT-NOT: tt.make_tensor_ptr
// OPT: %[[V:.*]] = tt.load %arg0 : !tt.ptr<f32>
// OPT: tt.splat %[[V]] : f32 -> tensor<8xf32>
tt.func public @carry_prefix(%base: !tt.ptr<f32>, %steps: i32) -> (tensor<8xi1>, tensor<8xf32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %init = arith.constant dense<true> : tensor<8xi1>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %mask = scf.for %i = %c0 to %steps step %c1 iter_args(%prior = %init) -> (tensor<8xi1>) : i32 {
    %limit = arith.subi %steps, %i : i32
    %splat = tt.splat %limit : i32 -> tensor<8xi32>
    %current = arith.cmpi slt, %lane, %splat : tensor<8xi32>
    %next = arith.andi %prior, %current : tensor<8xi1>
    scf.yield %next : tensor<8xi1>
  }
  %n = arith.constant 8 : i64
  %stride = arith.constant 0 : i64
  %ptr = tt.make_tensor_ptr %base, [%n], [%stride], [%c0] {order = array<i32: 0>} : <tensor<8xf32>>
  %value = tt.load %ptr : !tt.ptr<tensor<8xf32>>
  tt.return %mask, %value : tensor<8xi1>, tensor<8xf32>
}

// A recurrence in another function must not trigger early simplification.
// DECOMP-LABEL: tt.func public @unrelated_cmp(
// DECOMP: arith.cmpi slt, {{.*}} : tensor<8xi32>
// OPT-LABEL: tt.func public @unrelated_cmp(
// OPT: %[[CMP:.*]] = arith.cmpi slt, %arg0, %arg1 : i32
// OPT: tt.splat %[[CMP]] : i1 -> tensor<8xi1>
tt.func public @unrelated_cmp(%a: i32, %b: i32) -> tensor<8xi1> {
  %left = tt.splat %a : i32 -> tensor<8xi32>
  %right = tt.splat %b : i32 -> tensor<8xi32>
  %cmp = arith.cmpi slt, %left, %right : tensor<8xi32>
  tt.return %cmp : tensor<8xi1>
}
