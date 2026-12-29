// RUN: triton-opt %s --triton-decompose-pointers --verify-each 2>&1 | FileCheck %s --implicit-check-not=error:
// RUN: triton-opt %s --triton-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=MEM --implicit-check-not=error:
// RUN: triton-opt %s --triton-decompose-pointers --mlir-print-op-generic --verify-each | FileCheck %s --check-prefix=ATTR
// RUN: triton-opt %s --triton-memory-access --mlir-print-op-generic --verify-each | FileCheck %s --check-prefix=ATTR

// The LLVM 20 compatible pretty-printer omits unsignedCmp. Check the
// properties of both loops in the generic format.
// ATTR-COUNT-2: "scf.for"({{.*}}) <{unsignedCmp}>
// ATTR: "tt.return"

// Peeling a broadcast rewrites both loops. A lower bound of 0xfe and
// upper bound of 1 must still skip the write with unsigned i8 comparison.
// CHECK-LABEL: tt.func public @unsigned_relay(
// CHECK: scf.for %{{.*}} iter_args({{.*}}) -> (tensor<4xi32>)
// CHECK: scf.for %{{.*}} iter_args({{.*}}) -> (index, index)
// CHECK: tt.store
// MEM-LABEL: tt.func public @unsigned_relay(
// MEM: scf.for %{{.*}} iter_args
// MEM: scf.for %{{.*}} iter_args
// MEM: memref.store
// MEM: tt.return
tt.func public @unsigned_relay(%base: !tt.ptr<i32>, %lo: i8, %hi: i8, %step: i8) {
  %ten = arith.constant dense<10> : tensor<2x4xi32>
  %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %row = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %init = tt.broadcast %row : tensor<1x4xi32> -> tensor<2x4xi32>
  %outer = scf.for unsigned %i = %lo to %hi step %step iter_args(%x = %init) -> (tensor<2x4xi32>) : i8 {
    %inner = scf.for unsigned %j = %lo to %i step %step iter_args(%y = %x) -> (tensor<2x4xi32>) : i8 {
      %ptrs = tt.splat %base : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
      %addr = tt.addptr %ptrs, %y : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
      tt.store %addr, %ten : tensor<2x4x!tt.ptr<i32>>
      %next = arith.subi %ten, %y : tensor<2x4xi32>
      scf.yield %next : tensor<2x4xi32>
    }
    scf.yield %inner : tensor<2x4xi32>
  }
  tt.return
}

// The condition forwards loaded data, not the incoming integer offsets.
// CHECK-LABEL: tt.func public @while_different_types(
// CHECK: scf.while {{.*}} : (tensor<8xi32>) -> tensor<8xf32>
// CHECK: tt.load
// CHECK: scf.condition({{.*}}) {{.*}} : tensor<8xf32>
// CHECK: arith.fptosi
// CHECK: scf.yield {{.*}} : tensor<8xi32>
// MEM-LABEL: tt.func public @while_different_types(
// MEM: scf.while {{.*}} : (tensor<8xi32>) -> tensor<8xf32>
// MEM: scf.condition({{.*}}) {{.*}} : tensor<8xf32>
// MEM: arith.fptosi
// MEM: scf.yield {{.*}} : tensor<8xi32>
tt.func public @while_different_types(%base: !tt.ptr<f32>, %again: i1) -> tensor<8xf32> {
  %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %zero = arith.constant 0 : index
  %out = scf.while (%offsets = %range) : (tensor<8xi32>) -> tensor<8xf32> {
    %q = tt.addptr %p, %offsets : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %x = tt.load %q : tensor<8x!tt.ptr<f32>>
    scf.condition(%again) %x : tensor<8xf32>
  } do {
  ^bb0(%data: tensor<8xf32>):
    %first = tensor.extract %data[%zero] : tensor<8xf32>
    %origin = arith.fptosi %first : f32 to i32
    %shift = tt.splat %origin : i32 -> tensor<8xi32>
    %next = arith.addi %range, %shift : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  tt.return %out : tensor<8xf32>
}
