// RUN: triton-opt %s --triton-memory-access --verify-each --split-input-file | FileCheck %s
// RUN: triton-opt %s --triton-decompose-pointers --triton-optimize-memory-access --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each --split-input-file | FileCheck %s

// Byte offsets [0,4,8,12] become word offsets [[0,1],[2,3]]. With two
// iterations and a diagonal mask the final addresses are [[32,4],[8,44]]
// in bytes. Zero trips must use the original addresses.
// CHECK-LABEL: tt.func public @widen_reshape_loop(
// CHECK: scf.for
// CHECK-SAME: tensor<2x2xi64>
// CHECK: arith.select
// CHECK-NOT: !tt.ptr
// CHECK: tt.return
tt.func public @widen_reshape_loop(%src: !tt.ptr<i8>, %bytes: tensor<4xi32>, %n: index, %take: tensor<2x2xi1>) -> tensor<2x2xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %inc = arith.constant dense<4> : tensor<2x2xi32>
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
  %p = tt.addptr %s, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
  %w = tt.bitcast %p : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<i32>>
  %init = tt.reshape %w : tensor<4x!tt.ptr<i32>> -> tensor<2x2x!tt.ptr<i32>>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x2x!tt.ptr<i32>>) {
    %q = tt.addptr %arg, %inc : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    %next = arith.select %take, %q, %arg : tensor<2x2xi1>, tensor<2x2x!tt.ptr<i32>>
    scf.yield %next : tensor<2x2x!tt.ptr<i32>>
  }
  %v = tt.load %end : tensor<2x2x!tt.ptr<i32>>
  tt.return %v : tensor<2x2xi32>
}

// -----

// Materializing the base of reshape(addptr(widen, ...)) creates a new
// SSA value. A backedge can still reset any lane to the initializer.
// CHECK-LABEL: tt.func public @widen_reset_loop(
// CHECK: scf.for
// CHECK-SAME: tensor<2x2xi64>
// CHECK: arith.select
// CHECK-NOT: !tt.ptr
// CHECK: tt.return
tt.func public @widen_reset_loop(%src: !tt.ptr<i8>, %bytes: tensor<4xi32>, %n: index, %take: tensor<2x2xi1>) -> tensor<2x2xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %inc = arith.constant dense<4> : tensor<2x2xi32>
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
  %p = tt.addptr %s, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
  %w = tt.bitcast %p : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<i32>>
  %one = arith.constant dense<1> : tensor<4xi32>
  %start = tt.addptr %w, %one : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
  %init = tt.reshape %start : tensor<4x!tt.ptr<i32>> -> tensor<2x2x!tt.ptr<i32>>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x2x!tt.ptr<i32>>) {
    %q = tt.addptr %arg, %inc : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    %next = arith.select %take, %q, %init : tensor<2x2xi1>, tensor<2x2x!tt.ptr<i32>>
    scf.yield %next : tensor<2x2x!tt.ptr<i32>>
  }
  %v = tt.load %end : tensor<2x2x!tt.ptr<i32>>
  tt.return %v : tensor<2x2xi32>
}

// -----

// bytes = [0,4], take = [true,false], step = [1,2].
// The i16 pointers start at [0,4] bytes, reaching [4,4] after two iterations.
// CHECK-LABEL: tt.func public @widen_then_narrow(
// CHECK: scf.for
// CHECK-SAME: tensor<2xi64>
// CHECK: arith.select
// CHECK-NOT: !tt.ptr
// CHECK: tt.return
tt.func public @widen_then_narrow(%src: !tt.ptr<i8>, %bytes: tensor<2xi32>, %n: index, %take: tensor<2xi1>, %step: tensor<2xi32>) -> tensor<2xi16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
  %p = tt.addptr %s, %bytes : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
  %w = tt.bitcast %p : tensor<2x!tt.ptr<i8>> -> tensor<2x!tt.ptr<i32>>
  %init = tt.bitcast %w : tensor<2x!tt.ptr<i32>> -> tensor<2x!tt.ptr<i16>>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x!tt.ptr<i16>>) {
    %q = tt.addptr %arg, %step : tensor<2x!tt.ptr<i16>>, tensor<2xi32>
    %next = arith.select %take, %q, %arg : tensor<2xi1>, tensor<2x!tt.ptr<i16>>
    scf.yield %next : tensor<2x!tt.ptr<i16>>
  }
  %v = tt.load %end : tensor<2x!tt.ptr<i16>>
  tt.return %v : tensor<2xi16>
}

// -----

// bytes = [0,4,8,12], take = [true,false], step = [1,2].
// The sliced i32 pointers start at [4,12] bytes and reach [12,12] after two iterations.
// CHECK-LABEL: tt.func public @widen_then_slice(
// CHECK: scf.for
// CHECK-SAME: tensor<2xi64>
// CHECK: arith.select
// CHECK-NOT: !tt.ptr
// CHECK: tt.return
tt.func public @widen_then_slice(%src: !tt.ptr<i8>, %bytes: tensor<4xi32>, %n: index, %take: tensor<2xi1>, %step: tensor<2xi32>) -> tensor<2xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
  %p = tt.addptr %s, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
  %w = tt.bitcast %p : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<i32>>
  %init = tensor.extract_slice %w[1] [2] [2] : tensor<4x!tt.ptr<i32>> to tensor<2x!tt.ptr<i32>>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x!tt.ptr<i32>>) {
    %q = tt.addptr %arg, %step : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %next = arith.select %take, %q, %arg : tensor<2xi1>, tensor<2x!tt.ptr<i32>>
    scf.yield %next : tensor<2x!tt.ptr<i32>>
  }
  %v = tt.load %end : tensor<2x!tt.ptr<i32>>
  tt.return %v : tensor<2xi32>
}

// -----

// bytes = [0,4,8,12], first = [[true,false],[false,true]], extra = [1,2,3,4].
// The initial byte offsets are [[0,12],[20,12]].
// CHECK-LABEL: tt.func public @widen_reshape_select_init(
// CHECK: scf.for
// CHECK-SAME: tensor<2x2xi64>
// CHECK: arith.select
// CHECK-NOT: !tt.ptr
// CHECK: tt.return
tt.func public @widen_reshape_select_init(%src: !tt.ptr<i8>, %bytes: tensor<4xi32>, %extra: tensor<4xi32>, %n: index, %first: tensor<2x2xi1>, %take: tensor<2x2xi1>) -> tensor<2x2xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %inc = arith.constant dense<4> : tensor<2x2xi32>
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
  %p = tt.addptr %s, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
  %w = tt.bitcast %p : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<i32>>
  %shifted = tt.addptr %w, %extra : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
  %a = tt.reshape %w : tensor<4x!tt.ptr<i32>> -> tensor<2x2x!tt.ptr<i32>>
  %b = tt.reshape %shifted : tensor<4x!tt.ptr<i32>> -> tensor<2x2x!tt.ptr<i32>>
  %init = arith.select %first, %a, %b : tensor<2x2xi1>, tensor<2x2x!tt.ptr<i32>>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x2x!tt.ptr<i32>>) {
    %q = tt.addptr %arg, %inc : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    %next = arith.select %take, %q, %arg : tensor<2x2xi1>, tensor<2x2x!tt.ptr<i32>>
    scf.yield %next : tensor<2x2x!tt.ptr<i32>>
  }
  %v = tt.load %end : tensor<2x2x!tt.ptr<i32>>
  tt.return %v : tensor<2x2xi32>
}

// -----

// With byte offsets [0,4,8,12] and bias [0,1,0,2] the shared slice starts
// at [8,20] bytes. For extra=[1,3], step=[1,2], take=[true,false], zero
// trips must read [12,32] and two trips must read [20,20].
// CHECK-LABEL: tt.func public @reset_to_shared_slice(
// CHECK: scf.for
// CHECK-SAME: tensor<2xi64>
// CHECK: arith.select
// CHECK-NOT: !tt.ptr
// CHECK: tt.return
tt.func public @reset_to_shared_slice(%src: !tt.ptr<i8>, %bytes: tensor<4xi32>, %bias: tensor<4xi32>, %extra: tensor<2xi32>, %n: index, %take: tensor<2xi1>, %step: tensor<2xi32>) -> tensor<2xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s = tt.splat %src : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
  %p = tt.addptr %s, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
  %w = tt.bitcast %p : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<i32>>
  %biased = tt.addptr %w, %bias : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
  %r = tensor.extract_slice %biased[1] [2] [2] : tensor<4x!tt.ptr<i32>> to tensor<2x!tt.ptr<i32>>
  %init = tt.addptr %r, %extra : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
  %end = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<2x!tt.ptr<i32>>) {
    %q = tt.addptr %arg, %step : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %next = arith.select %take, %q, %r : tensor<2xi1>, tensor<2x!tt.ptr<i32>>
    scf.yield %next : tensor<2x!tt.ptr<i32>>
  }
  %v = tt.load %end : tensor<2x!tt.ptr<i32>>
  tt.return %v : tensor<2xi32>
}
