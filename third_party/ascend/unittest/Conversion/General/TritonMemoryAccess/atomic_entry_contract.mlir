// RUN: split-file %s %t
// RUN: not triton-opt %t/call.mlir --triton-convert-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=CALL-RAW
// RUN: triton-opt %t/call.mlir --triton-decompose-pointers --verify-each -o %t/call.decomp
// RUN: triton-opt %t/call.decomp --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each | FileCheck %s --check-prefix=CALL --implicit-check-not=tt.call
// RUN: not triton-opt %t/ptr_rmw.mlir --triton-convert-memory-access 2>&1 | FileCheck %s --check-prefix=PTR
// RUN: not triton-opt %t/ptr_cas.mlir --triton-convert-memory-access 2>&1 | FileCheck %s --check-prefix=PTR
// RUN: not triton-opt %t/type.mlir --triton-convert-memory-access 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: not triton-opt %t/type.mlir --triton-memory-access 2>&1 | FileCheck %s --check-prefix=TYPE

// RUN: not triton-opt %t/float.mlir --triton-convert-memory-access --verify-each 2>&1 | FileCheck %s --check-prefix=FLOAT-RAW
// RUN: triton-opt %t/float.mlir --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each | FileCheck %s --check-prefix=BITS
// RUN: triton-opt %t/float.mlir --triton-memory-access --verify-each | FileCheck %s --check-prefix=BITS

// RUN: not triton-opt %t/cas_result.mlir --triton-convert-memory-access 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: not triton-opt %t/inactive.mlir --triton-memory-access 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: not triton-opt %t/fadd.mlir --triton-memory-access 2>&1 | FileCheck %s --check-prefix=FADD
// RUN: not triton-opt %t/add.mlir --triton-canonicalize-memory-access 2>&1 | FileCheck %s --check-prefix=IADD
// RUN: not triton-opt %t/umax.mlir --triton-convert-memory-access 2>&1 | FileCheck %s --check-prefix=IADD

// RUN: cat %t/float.mlir %t/subword.mlir | triton-opt '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --verify-each | FileCheck %s --check-prefix=WORD

//--- call.mlir
// A numeric call signature can hide an atomic inside the helper. Gather
// the readback and core-ratio requirements at its actual entry point.
// CALL-RAW: error: 'tt.call' op requires triton-decompose-pointers before memory access processing
// CALL-LABEL: tt.func public @entry
// CALL-SAME: hivm.core_ratio = array<i32: 1, 1>
// CALL-NOT: scf.while
// CALL: hivm.hir.sync_block_lock
// CALL: memref.copy
// CALL: %[[OLD:[^ ]+]] = memref.load
// CALL: scope.scope
// CALL: arith.maxui %[[OLD]]
// CALL: memref.store
// CALL: scope.return
// CALL: } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CALL: memref.copy
// CALL: hivm.hir.sync_block_unlock
// CALL-NOT: scf.while
// CALL: tt.return
tt.func private @helper(%addr: i64, %val: tensor<1xi32>) {
  %base = tt.int_to_ptr %addr : i64 -> !tt.ptr<i32>
  %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
  %v = tt.atomic_rmw umax, relaxed, gpu, %ptr, %val : (tensor<1x!tt.ptr<i32>>, tensor<1xi32>) -> tensor<1xi32>
  tt.return
}
tt.func public @entry(%addr: i64, %val: tensor<1xi32>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  tt.call @helper(%addr, %val) : (i64, tensor<1xi32>) -> ()
  tt.return %dot : tensor<16x16xf32>
}

//--- ptr_rmw.mlir
// PTR: atomic access requires integer or floating-point values
tt.func public @swap_address(%ptr: !tt.ptr<!tt.ptr<i32>>, %val: !tt.ptr<i32>) {
  %old = tt.atomic_rmw exch, relaxed, gpu, %ptr, %val : (!tt.ptr<!tt.ptr<i32>>, !tt.ptr<i32>) -> !tt.ptr<i32>
  tt.return
}

//--- ptr_cas.mlir
tt.func public @cas_address(%ptr: !tt.ptr<!tt.ptr<i32>>, %x: !tt.ptr<i32>, %y: !tt.ptr<i32>) {
  %old = tt.atomic_cas acq_rel, gpu, %ptr, %x, %y : (!tt.ptr<!tt.ptr<i32>>, !tt.ptr<i32>, !tt.ptr<i32>) -> !tt.ptr<i32>
  tt.return
}

//--- type.mlir
// TYPE: atomic value and result types must match
tt.func @wrong_width(%p: !tt.ptr<i32>, %x: i32) {
  %up = tt.atomic_rmw add, relaxed, gpu, %p, %x : (!tt.ptr<i32>, i32) -> i64
  %cas = tt.atomic_cas relaxed, gpu, %p, %x, %x : (!tt.ptr<i32>, i32, i32) -> i32
  tt.return
}

//--- float.mlir
// Compare object representations, including signed zero and NaN payloads.
// FLOAT-RAW: error: 'tt.atomic_cas' op requires triton-canonicalize-memory-access before conversion
// BITS-LABEL: tt.func public @floating_cas
// BITS: arith.bitcast
// BITS: arith.bitcast
// BITS: hfusion.atomic_cas
// BITS-SAME: i32
// BITS: arith.bitcast
// BITS: tt.return
tt.func public @floating_cas(%base: !tt.ptr<f32>, %cmp: tensor<4xf32>, %next: tensor<4xf32>) -> tensor<4xf32> {
  %i = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %p = tt.addptr %ptr, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %old = tt.atomic_cas relaxed, gpu, %p, %cmp, %next : (tensor<4x!tt.ptr<f32>>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  tt.return %old : tensor<4xf32>
}

// Halfword CAS and a second halfword update must share the same lock.
// A 32-bit add in the same function can still use its independent DMA.
// WORD-LABEL: tt.func public @half_cas_add
// WORD: scf.while
// WORD: operate=cas
// WORD-SAME: memref<?xi32>
// WORD-NOT: atomic = <add>
// WORD: scf.while
// WORD: arith.addf
// WORD-SAME: f16
// WORD: operate=cas
// WORD-SAME: memref<?xi32>
// WORD: hivm.hir.store
// WORD-SAME: atomic = <add>
// WORD: tt.return
// BITS-LABEL: tt.func public @half_cas_add
// BITS: hfusion.atomic_cas
// BITS-SAME: i16
// BITS: hivm.hir.sync_block_lock
// BITS: hivm.hir.store
// BITS-SAME: {already_sync} atomic = <add>
// BITS: hivm.hir.sync_block_unlock
// BITS-NOT: hivm.hir.sync_block_lock
// BITS: hivm.hir.store
// BITS-SAME: atomic = <add>
// BITS: tt.return
tt.func public @half_cas_add(%base: !tt.ptr<f16>, %x: tensor<8xf16>, %y: tensor<8xf16>, %other: !tt.ptr<i32>, %v: tensor<8xi32>) -> tensor<8xf16> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %ptr = tt.splat %base : !tt.ptr<f16> -> tensor<8x!tt.ptr<f16>>
  %q = tt.addptr %ptr, %i : tensor<8x!tt.ptr<f16>>, tensor<8xi32>
  %old = tt.atomic_cas relaxed, gpu, %q, %x, %y : (tensor<8x!tt.ptr<f16>>, tensor<8xf16>, tensor<8xf16>) -> tensor<8xf16>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %q, %x : (tensor<8x!tt.ptr<f16>>, tensor<8xf16>) -> tensor<8xf16>
  %p = tt.splat %other : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %dst = tt.addptr %p, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %b = tt.atomic_rmw add, relaxed, gpu, %dst, %v : (tensor<8x!tt.ptr<i32>>, tensor<8xi32>) -> tensor<8xi32>
  tt.return %old : tensor<8xf16>
}

//--- subword.mlir
// The low i16 and high f16 touch disjoint source elements in each aligned word.
// WORD-LABEL: tt.func public @cta_i16_cas_gpu_fadd
// WORD-NOT: atomic = <add>
// WORD: operate=cas
// WORD-SAME: memref<?xi32>
// WORD-NOT: atomic = <add>
// WORD: arith.addf
// WORD-SAME: f16
// WORD-NOT: atomic = <add>
// WORD: operate=cas
// WORD-SAME: memref<?xi32>
// WORD-NOT: atomic = <add>
// WORD: tt.return
tt.func public @cta_i16_cas_gpu_fadd(%base: !tt.ptr<i32> {tt.divisibility = 4 : i32}, %cmp: tensor<8xi16>, %next: tensor<8xi16>, %value: tensor<8xf16>) -> tensor<8xi16> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %lo = arith.muli %i, %two : tensor<8xi32>
  %hi = arith.addi %lo, %one : tensor<8xi32>
  %cas_base = tt.bitcast %base : !tt.ptr<i32> -> !tt.ptr<i16>
  %add_base = tt.bitcast %base : !tt.ptr<i32> -> !tt.ptr<f16>
  %cas_ptr = tt.splat %cas_base : !tt.ptr<i16> -> tensor<8x!tt.ptr<i16>>
  %add_ptr = tt.splat %add_base : !tt.ptr<f16> -> tensor<8x!tt.ptr<f16>>
  %p = tt.addptr %cas_ptr, %lo : tensor<8x!tt.ptr<i16>>, tensor<8xi32>
  %q = tt.addptr %add_ptr, %hi : tensor<8x!tt.ptr<f16>>, tensor<8xi32>
  %old = tt.atomic_cas relaxed, cta, %p, %cmp, %next : (tensor<8x!tt.ptr<i16>>, tensor<8xi16>, tensor<8xi16>) -> tensor<8xi16>
  %unused = tt.atomic_rmw fadd, relaxed, gpu, %q, %value : (tensor<8x!tt.ptr<f16>>, tensor<8xf16>) -> tensor<8xf16>
  tt.return %old : tensor<8xi16>
}

// The low i8 also aliases the widened word containing the high f16.
// WORD-LABEL: tt.func public @gpu_i8_cas_cta_fadd
// WORD-NOT: atomic = <add>
// WORD: operate=cas
// WORD-SAME: memref<?xi32>
// WORD-NOT: atomic = <add>
// WORD: arith.addf
// WORD-SAME: f16
// WORD-NOT: atomic = <add>
// WORD: operate=cas
// WORD-SAME: memref<?xi32>
// WORD-NOT: atomic = <add>
// WORD: tt.return
tt.func public @gpu_i8_cas_cta_fadd(%base: !tt.ptr<i32> {tt.divisibility = 4 : i32}, %cmp: tensor<8xi8>, %next: tensor<8xi8>, %value: tensor<8xf16>) -> tensor<8xi8> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %four = arith.constant dense<4> : tensor<8xi32>
  %lo = arith.muli %i, %four : tensor<8xi32>
  %even = arith.muli %i, %two : tensor<8xi32>
  %hi = arith.addi %even, %one : tensor<8xi32>
  %cas_base = tt.bitcast %base : !tt.ptr<i32> -> !tt.ptr<i8>
  %add_base = tt.bitcast %base : !tt.ptr<i32> -> !tt.ptr<f16>
  %cas_ptr = tt.splat %cas_base : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
  %add_ptr = tt.splat %add_base : !tt.ptr<f16> -> tensor<8x!tt.ptr<f16>>
  %p = tt.addptr %cas_ptr, %lo : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
  %q = tt.addptr %add_ptr, %hi : tensor<8x!tt.ptr<f16>>, tensor<8xi32>
  %old = tt.atomic_cas relaxed, gpu, %p, %cmp, %next : (tensor<8x!tt.ptr<i8>>, tensor<8xi8>, tensor<8xi8>) -> tensor<8xi8>
  %unused = tt.atomic_rmw fadd, relaxed, cta, %q, %value : (tensor<8x!tt.ptr<f16>>, tensor<8xf16>) -> tensor<8xf16>
  tt.return %old : tensor<8xi8>
}

// The same high-halfword FADD can still use DMA without a competing CAS.
// WORD-LABEL: tt.func public @standalone_cta_fadd
// WORD-NOT: operate=cas
// WORD: hivm.hir.store
// WORD-SAME: outs({{.*}} : memref<{{[0-9?]+}}xf16
// WORD-SAME: atomic = <add>
// WORD-NOT: operate=cas
// WORD: tt.return
tt.func public @standalone_cta_fadd(%base: !tt.ptr<i32> {tt.divisibility = 4 : i32}, %value: tensor<8xf16>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %even = arith.muli %i, %two : tensor<8xi32>
  %hi = arith.addi %even, %one : tensor<8xi32>
  %add_base = tt.bitcast %base : !tt.ptr<i32> -> !tt.ptr<f16>
  %add_ptr = tt.splat %add_base : !tt.ptr<f16> -> tensor<8x!tt.ptr<f16>>
  %q = tt.addptr %add_ptr, %hi : tensor<8x!tt.ptr<f16>>, tensor<8xi32>
  %unused = tt.atomic_rmw fadd, relaxed, cta, %q, %value : (tensor<8x!tt.ptr<f16>>, tensor<8xf16>) -> tensor<8xf16>
  tt.return
}

//--- cas_result.mlir
tt.func public @wrong_cas_result(%p: !tt.ptr<f32>, %x: f32) {
  %old = tt.atomic_cas relaxed, gpu, %p, %x, %x : (!tt.ptr<f32>, f32, f32) -> i32
  tt.return
}

//--- inactive.mlir
tt.func public @inactive(%p: !tt.ptr<i32>, %x: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %off = arith.constant false
  %bad = tt.atomic_rmw umin, relaxed, gpu, %p, %x, %off : (!tt.ptr<i32>, i32, i1) -> i64
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  tt.return %dot : tensor<16x16xf32>
}

//--- fadd.mlir
// FADD: atomic fadd requires floating-point values
tt.func public @fadd(%p: !tt.ptr<i32>, %x: i32) {
  %old = tt.atomic_rmw fadd, relaxed, gpu, %p, %x : (!tt.ptr<i32>, i32) -> i32
  tt.return
}

//--- add.mlir
// IADD: integer atomic operation requires integer values
tt.func public @add(%p: !tt.ptr<f32>, %x: f32) {
  %old = tt.atomic_rmw add, relaxed, gpu, %p, %x : (!tt.ptr<f32>, f32) -> f32
  tt.return
}

//--- umax.mlir
tt.func public @umax(%p: !tt.ptr<f32>, %x: f32) {
  %old = tt.atomic_rmw umax, relaxed, gpu, %p, %x : (!tt.ptr<f32>, f32) -> f32
  tt.return
}
