// RUN: not triton-opt %s --triton-memory-access --split-input-file --verify-each 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=CHECK,FULL --implicit-check-not="warning: cannot prove" --implicit-check-not="error: 'tt.bitcast' op widening pointer bitcast"
// RUN: not triton-opt %s --triton-convert-memory-access --split-input-file --verify-each 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=CHECK,RAW --implicit-check-not="warning: cannot prove" --implicit-check-not="error: 'tt.bitcast' op widening pointer bitcast"

// Querying the residual before checking the load address diagnoses the same
// malformed cast twice, because PtrAnalysis does not cache failed queries.
// CHECK: mask-source:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func @invalid_mask_source(%src: !tt.ptr<i8>) -> tensor<8xi8> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
  %p = tt.addptr %s, %i : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
  %wide = tt.bitcast %p : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>> loc("mask-source":1:1)
  %v = tt.load %wide : tensor<8x!tt.ptr<i32>>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %mask = arith.cmpi ne, %v, %zero : tensor<8xi32>
  %out = tt.load %p, %mask : tensor<8x!tt.ptr<i8>>
  tt.return %out : tensor<8xi8>
}

// -----

// CHECK: loop-source:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
// The first address depends on the carried integer tensor. Its fixed point
// follows the second load through the malformed cast before the direct query.
tt.func @invalid_loop_source(%src: !tt.ptr<i8>, %out: !tt.ptr<i32>, %n: index) -> tensor<8xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
  %d = tt.splat %out : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %result = scf.for %iv = %c0 to %n step %c1 iter_args(%idx = %i) -> (tensor<8xi32>) {
    %dst = tt.addptr %d, %idx : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %dst, %i : tensor<8x!tt.ptr<i32>>
    %p = tt.addptr %s, %i : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
    %wide = tt.bitcast %p : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>> loc("loop-source":1:1)
    %next = tt.load %wide : tensor<8x!tt.ptr<i32>>
    scf.yield %next : tensor<8xi32>
  }
  tt.return %result : tensor<8xi32>
}

// -----

// CHECK: impossible-stride:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but two offsets differ by 1
// Both lanes are active. No origin can align offsets x and x + 1 together.
// The loop captures the cast, so even a failed query outside the temporary
// loop cache can be repeated while solving the backedge.
tt.func @impossible_stride(%src: !tt.ptr<i8>, %shift: i32, %out: !tt.ptr<i32>, %n: index) -> tensor<2xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %i = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %p = tt.addptr %src, %shift : !tt.ptr<i8>, i32
  %s = tt.splat %p : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %bytes = tt.addptr %s, %i : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %wide = tt.bitcast %bytes : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("impossible-stride":1:1)
  %d = tt.splat %out : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
  %result = scf.for %iv = %c0 to %n step %c1 iter_args(%idx = %i) -> (tensor<2xi32>) {
    %dst = tt.addptr %d, %idx : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    tt.store %dst, %i : tensor<2x!tt.ptr<i32>>
    %next = tt.load %wide : tensor<2x!tt.ptr<i32>>
    scf.yield %next : tensor<2xi32>
  }
  tt.return %result : tensor<2xi32>
}

// -----

// Widening changes units for the entire pointer tensor. A later load mask
// that selects only the first lane does not change the cast's contract.
// CHECK: masked-static:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func @masked_static_origin(%src: !tt.ptr<i8>) -> tensor<2xi32> {
  %i = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %bytes = tt.addptr %s, %i : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %wide = tt.bitcast %bytes : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("masked-static":1:1)
  %mask = arith.constant dense<[true, false]> : tensor<2xi1>
  %v = tt.load %wide, %mask : tensor<2x!tt.ptr<i32>>
  tt.return %v : tensor<2xi32>
}

// -----

// CHECK: masked-dynamic:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but two offsets differ by 1
tt.func @masked_dynamic_origin(%src: !tt.ptr<i8>, %shift: i32) -> tensor<2xi32> {
  %i = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %p = tt.addptr %src, %shift : !tt.ptr<i8>, i32
  %s = tt.splat %p : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %bytes = tt.addptr %s, %i : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %wide = tt.bitcast %bytes : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("masked-dynamic":1:1)
  %mask = arith.constant dense<[true, false]> : tensor<2xi1>
  %v = tt.load %wide, %mask : tensor<2x!tt.ptr<i32>>
  tt.return %v : tensor<2xi32>
}

// -----

// CHECK: cfg-duplicate:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but two offsets differ by 1
// --triton-convert-memory-access should diagnose this cast once.
// The defining block dominates the read but comes later in storage order.
tt.func @cfg_reverse_order(%src: !tt.ptr<i8>, %shift: i32) -> tensor<2xi32> {
  cf.br ^define
^read:
  %v = tt.load %next : tensor<2x!tt.ptr<i32>>
  tt.return %v : tensor<2xi32>
^define:
  %i = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %p = tt.addptr %src, %shift : !tt.ptr<i8>, i32
  %s = tt.splat %p : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %bytes = tt.addptr %s, %i : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %wide = tt.bitcast %bytes : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("cfg-duplicate":1:1)
  %next = tt.addptr %wide, %i : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
  cf.br ^read
}

// -----

// Erasing the extent preserves the byte offsets [0, 0, 1, 1].
// CHECK: erased-groups:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func @erased_mixed_radix(%src: !tt.ptr<i8>) -> tensor<4xi32> {
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
  %i = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %two = arith.constant dense<2> : tensor<4xi32>
  %groups = arith.divsi %i, %two : tensor<4xi32>
  %p = tt.addptr %s, %groups : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
  %d = tensor.cast %p : tensor<4x!tt.ptr<i8>> to tensor<?x!tt.ptr<i8>>
  %bad = tt.bitcast %d : tensor<?x!tt.ptr<i8>> -> tensor<?x!tt.ptr<i32>> loc("erased-groups":1:1)
  %fixed = tensor.cast %bad : tensor<?x!tt.ptr<i32>> to tensor<4x!tt.ptr<i32>>
  %r = tt.load %fixed : tensor<4x!tt.ptr<i32>>
  tt.return %r : tensor<4xi32>
}

// -----

// Custom result binding and the index load must report this address only once.
// CHECK: distributed-index:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func @distributed_invalid_index(%src: !tt.ptr<i8>, %out: !tt.ptr<i32>) -> tensor<8xi32> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
  %bytes = tt.addptr %s, %i : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
  %bad = tt.bitcast %bytes : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>> loc("distributed-index":1:1)
  %indices = tt.load %bad : tensor<8x!tt.ptr<i32>>
  %d = tt.splat %out : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %ptr = tt.addptr %d, %indices : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %empty = tensor.empty() : tensor<8x!tt.ptr<i32>>
  %remote = hivm.hir.custom
      {hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, symbol = "test_offset_op_impl", SrcPtrIndex = array<i32: 0>}
      "test_offset_op"
      ins(%ptr : tensor<8x!tt.ptr<i32>>)
      outs(%empty : tensor<8x!tt.ptr<i32>>) -> tensor<8x!tt.ptr<i32>>
  %r = tt.load %remote : tensor<8x!tt.ptr<i32>>
  tt.return %r : tensor<8xi32>
}

// -----

// Both the initial pointer and every backedge refer to an offset 0 mod 4.
// The cast sees 4m+1 even after the pointer iter_arg becomes a numeric one.
// FULL: bad-in-loop:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
// RAW: error: 'scf.for' op requires triton-decompose-pointers before memory access processing
tt.func public @invalid_inside_lane_loop(%base: tensor<2x!tt.ptr<i8>>, %n: index, %take: tensor<2xi1>, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant dense<1> : tensor<2xi32>
  %four = arith.constant dense<4> : tensor<2xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %base) -> (tensor<2x!tt.ptr<i8>>) {
    %bad = tt.addptr %arg, %one : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %wide = tt.bitcast %bad : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("bad-in-loop":1:1)
    tt.store %wide, %v : tensor<2x!tt.ptr<i32>>
    %q = tt.addptr %arg, %four : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %next = arith.select %take, %q, %arg : tensor<2xi1>, tensor<2x!tt.ptr<i8>>
    scf.yield %next : tensor<2x!tt.ptr<i8>>
  }
  tt.return
}

// -----

// CHECK: return-only:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func @invalid_return_only(%src: !tt.ptr<i8>) -> tensor<2x!tt.ptr<i32>> {
  %one = arith.constant dense<1> : tensor<2xi32>
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %p = tt.addptr %s, %one : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %wide = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("return-only":1:1)
  tt.return %wide : tensor<2x!tt.ptr<i32>>
}

// -----

// Both the sign and the initial offset are part of the diagnostic.
// After decomposition the displacement includes the initial -2.
// FULL: negative-entry:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found -1
// RAW: error: 'scf.for' op requires triton-decompose-pointers before memory access processing
tt.func public @negative_entry(%base: tensor<2x!tt.ptr<i8>>, %n: index, %take: tensor<2xi1>, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant dense<1> : tensor<2xi32>
  %four = arith.constant dense<4> : tensor<2xi32>
  %minusTwo = arith.constant dense<-2> : tensor<2xi32>
  %init = tt.addptr %base, %minusTwo : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x!tt.ptr<i8>>) {
    %bad = tt.addptr %arg, %one : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %wide = tt.bitcast %bad : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("negative-entry":1:1)
    tt.store %wide, %v : tensor<2x!tt.ptr<i32>>
    %q = tt.addptr %arg, %four : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %next = arith.select %take, %q, %arg : tensor<2xi1>, tensor<2x!tt.ptr<i8>>
    scf.yield %next : tensor<2x!tt.ptr<i8>>
  }
  tt.return
}

// -----

// CHECK: subtract-entry:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found -1
tt.func public @subtract_inside_lane_loop(%base: !tt.ptr<i8>, %n: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %four = arith.constant dense<4> : tensor<2xi64>
  %s = tt.splat %base : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.subi %d, %one : tensor<2xi64>
    %p = tt.addptr %s, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("subtract-entry":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    %next = arith.addi %d, %four : tensor<2xi64>
    scf.yield %next : tensor<2xi64>
  }
  tt.return
}
