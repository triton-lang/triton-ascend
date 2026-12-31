// RUN: not triton-opt %s --triton-convert-memory-access --verify-each --split-input-file 2>&1 | FileCheck %s

// The range [-128, 0) is live. Subtracting the signed i8 bounds at
// their original width would wrap 128 to -128 and hide the bad cast.
// CHECK: i8-bounds:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found -1
tt.func public @signed_i8_loop(%base: !tt.ptr<i8>, %v: tensor<2xi32>) {
  %lb = arith.constant -128 : i8
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %four = arith.constant dense<4> : tensor<2xi64>
  %s = tt.splat %base : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %end = scf.for %iv = %lb to %c0 step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) : i8 {
    %off = arith.subi %d, %one : tensor<2xi64>
    %p = tt.addptr %s, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("i8-bounds":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    %next = arith.addi %d, %four : tensor<2xi64>
    scf.yield %next : tensor<2xi64>
  }
  tt.return
}

// -----

// L is zero or one and U is L + 128 without unsigned overflow. Both
// choices execute 128 iterations. Treating the distance as signed hides
// the bad offset.
// CHECK: unsigned_i8:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found -1
tt.func public @unsigned_i8(%a: i8, %base: !tt.ptr<i8>, %v: tensor<2xi32>) {
  %mask = arith.constant 1 : i8
  %lb = arith.andi %a, %mask : i8
  %high = arith.constant -128 : i8
  %ub = arith.addi %lb, %high overflow<nuw> : i8
  %c1 = arith.constant 1 : i8
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %four = arith.constant dense<4> : tensor<2xi64>
  %s = tt.splat %base : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %end = scf.for unsigned %iv = %lb to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) : i8 {
    %off = arith.subi %d, %one : tensor<2xi64>
    %p = tt.addptr %s, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("unsigned_i8":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    %next = arith.addi %d, %four : tensor<2xi64>
    scf.yield %next : tensor<2xi64>
  }
  tt.return
}

// -----

// An inner max cannot provide an upper bound. Both n and m may be one.
// CHECK: live:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func public @nested_live(%base: tensor<2x!tt.ptr<i8>>, %n: index, %m: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %u = arith.maxsi %n, %c0 : index
  %ub = arith.minsi %m, %u : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %end = scf.for %iv = %c0 to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %base, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("live":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// Unsigned min(n, -1) can be positive in signed order. Do not descend
// into its operands to derive a signed upper bound.
// CHECK: mismatch:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func public @nested_mismatch(%base: tensor<2x!tt.ptr<i8>>, %n: index, %m: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cneg = arith.constant -1 : index
  %u = arith.minui %n, %cneg : index
  %ub = arith.minsi %m, %u : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %end = scf.for %iv = %c0 to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %base, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("mismatch":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// CHECK: live-constant:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 1
tt.func public @live_constant(%base: tensor<2x!tt.ptr<i8>>, %n: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ub = arith.maxsi %n, %c1 : index
  %one = arith.constant dense<1> : tensor<2xi64>
  scf.for %i = %c0 to %ub step %c1 {
    %p = tt.addptr %base, %one : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("live-constant":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
  }
  tt.return
}
