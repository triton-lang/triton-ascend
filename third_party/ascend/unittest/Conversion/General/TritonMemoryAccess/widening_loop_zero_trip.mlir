// RUN: triton-opt %s --triton-convert-memory-access --verify-each --split-input-file | FileCheck %s
// RUN: triton-opt %s --triton-memory-access --verify-each --split-input-file | FileCheck %s

// The conversion can see a loop before canonicalization erases it.
// No iteration witnesses a bad offset.
// CHECK-LABEL: tt.func public @zero_trip_entry(
// CHECK: tt.return
tt.func public @zero_trip_entry(%base: !tt.ptr<i8>, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %s = tt.splat %base : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %end = scf.for %iv = %c0 to %c0 step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %s, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("zero-trip":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// min(n, 0) cannot exceed the lower bound. Keep a tensor argument here
// to exercise the loop check independently of the scalar-base splat.
// CHECK-LABEL: tt.func public @zero_trip_min(
// CHECK: tt.return
tt.func public @zero_trip_min(%base: tensor<2x!tt.ptr<i8>>, %n: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ub = arith.minsi %n, %c0 : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %end = scf.for %iv = %c0 to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %base, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("zero-trip-min":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// A strictly larger lower bound can also rule out the first iteration.
// CHECK-LABEL: tt.func public @zero_trip_max(
// CHECK: tt.return
tt.func public @zero_trip_max(%base: tensor<2x!tt.ptr<i8>>, %n: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %lb = arith.maxsi %n, %c1 : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %end = scf.for %iv = %lb to %c0 step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %base, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("zero-trip-max":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// The upper bound directly includes the whole lower bound.
// CHECK-LABEL: tt.func public @zero_trip_clamp(
// CHECK: tt.return
tt.func public @zero_trip_clamp(%base: tensor<2x!tt.ptr<i8>>, %n: index, %k: index, %m: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %lb = arith.maxsi %n, %k : index
  %ub = arith.minsi %m, %lb : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %end = scf.for %iv = %lb to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %base, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("zero-trip-clamp":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// The zero upper bound is inside a second min.
// CHECK-LABEL: tt.func public @zero_trip_nested_upper(
// CHECK: tt.return
tt.func public @zero_trip_nested_upper(%base: tensor<2x!tt.ptr<i8>>, %n: index, %m: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %u = arith.minsi %n, %c0 : index
  %ub = arith.minsi %m, %u : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %end = scf.for %iv = %c0 to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %base, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("nested_upper":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// Both trees share a bound at depth two.
// CHECK-LABEL: tt.func public @zero_trip_shared_leaf(
// CHECK: tt.return
tt.func public @zero_trip_shared_leaf(%base: tensor<2x!tt.ptr<i8>>, %n: index, %k: index, %m: index, %r: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %lo = arith.maxsi %n, %k : index
  %lb = arith.maxsi %lo, %c0 : index
  %hi = arith.minsi %k, %r : index
  %ub = arith.minsi %m, %hi : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %end = scf.for %iv = %lb to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %base, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("shared_leaf":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// The lower bound is at least one, the upper bound at most zero.
// CHECK-LABEL: tt.func public @zero_trip_strict_bounds(
// CHECK: tt.return
tt.func public @zero_trip_strict_bounds(%base: tensor<2x!tt.ptr<i8>>, %n: index, %k: index, %m: index, %r: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %lo = arith.maxsi %n, %c1 : index
  %lb = arith.maxsi %lo, %k : index
  %hi = arith.minsi %m, %c0 : index
  %ub = arith.minsi %r, %hi : index
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %end = scf.for %iv = %lb to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) {
    %off = arith.addi %d, %one : tensor<2xi64>
    %p = tt.addptr %base, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("strict_bounds":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.yield %off : tensor<2xi64>
  }
  tt.return
}

// -----

// No unsigned i8 is less than zero.
// CHECK-LABEL: tt.func public @zero_trip_unsigned_zero(
// CHECK: tt.return
tt.func public @zero_trip_unsigned_zero(%lb: i8, %base: !tt.ptr<i8>, %v: tensor<2xi32>) {
  %ub = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %four = arith.constant dense<4> : tensor<2xi64>
  %s = tt.splat %base : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %end = scf.for unsigned %iv = %lb to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) : i8 {
    %off = arith.subi %d, %one : tensor<2xi64>
    %p = tt.addptr %s, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("unsigned_zero":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    %next = arith.addi %d, %four : tensor<2xi64>
    scf.yield %next : tensor<2xi64>
  }
  tt.return
}

// -----

// No signed i8 is less than -128.
// CHECK-LABEL: tt.func public @zero_trip_signed_min(
// CHECK: tt.return
tt.func public @zero_trip_signed_min(%lb: i8, %base: !tt.ptr<i8>, %v: tensor<2xi32>) {
  %ub = arith.constant -128 : i8
  %c1 = arith.constant 1 : i8
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %four = arith.constant dense<4> : tensor<2xi64>
  %s = tt.splat %base : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %end = scf.for %iv = %lb to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) : i8 {
    %off = arith.subi %d, %one : tensor<2xi64>
    %p = tt.addptr %s, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("signed_min":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    %next = arith.addi %d, %four : tensor<2xi64>
    scf.yield %next : tensor<2xi64>
  }
  tt.return
}

// -----

// Unsigned min must be interpreted using the comparison of the loop.
// CHECK-LABEL: tt.func public @zero_trip_unsigned_clamp(
// CHECK: tt.return
tt.func public @zero_trip_unsigned_clamp(%n: i8, %m: i8, %base: !tt.ptr<i8>, %v: tensor<2xi32>) {
  %lb = arith.constant 0 : i8
  %u = arith.minui %n, %lb : i8
  %ub = arith.minui %m, %u : i8
  %c1 = arith.constant 1 : i8
  %zero = arith.constant dense<0> : tensor<2xi64>
  %one = arith.constant dense<1> : tensor<2xi64>
  %four = arith.constant dense<4> : tensor<2xi64>
  %s = tt.splat %base : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %end = scf.for unsigned %iv = %lb to %ub step %c1 iter_args(%d = %zero) -> (tensor<2xi64>) : i8 {
    %off = arith.subi %d, %one : tensor<2xi64>
    %p = tt.addptr %s, %off : tensor<2x!tt.ptr<i8>>, tensor<2xi64>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>> loc("unsigned_clamp":1:1)
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    %next = arith.addi %d, %four : tensor<2xi64>
    scf.yield %next : tensor<2xi64>
  }
  tt.return
}

// -----

// Static offsets and strides also require a reachable iteration.
// CHECK-LABEL: tt.func public @zero_trip_static(
// CHECK: tt.return
tt.func public @zero_trip_static(%base: !tt.ptr<i8>, %n: index, %v: tensor<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ub = arith.minsi %n, %c0 : index
  %one = arith.constant dense<1> : tensor<2xi32>
  %lanes = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %s = tt.splat %base : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  scf.for %i = %c0 to %ub step %c1 {
    %p = tt.addptr %s, %one : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>>
    tt.store %w, %v : tensor<2x!tt.ptr<i32>>
    scf.for %j = %c0 to %c1 step %c1 {
      %q = tt.addptr %s, %lanes : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
      %z = tt.bitcast %q : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>>
      tt.store %z, %v : tensor<2x!tt.ptr<i32>>
    }
  }
  tt.return
}
