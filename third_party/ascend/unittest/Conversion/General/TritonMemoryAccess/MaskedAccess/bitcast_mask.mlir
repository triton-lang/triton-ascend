// RUN: triton-opt %s --triton-convert-memory-access --verify-each | FileCheck %s --implicit-check-not=tt.load --implicit-check-not='!tt.ptr'
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --implicit-check-not=tt.load --implicit-check-not='!tt.ptr'

// The mask depends on a load through two changes of pointer element width.
// Residual analysis must reuse the scalar bases prepared for conversion.
// CHECK-LABEL: tt.func @mask_from_bitcast_load(
// CHECK: memref.copy
// CHECK: arith.cmpi ne
// CHECK: scf.if
// CHECK: memref.load
// CHECK: tt.return
tt.func @mask_from_bitcast_load(%src: !tt.ptr<i32>) -> tensor<8xi16> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %h = tt.bitcast %s : tensor<8x!tt.ptr<i32>> -> tensor<8x!tt.ptr<i16>>
  %p = tt.addptr %h, %i : tensor<8x!tt.ptr<i16>>, tensor<8xi32>
  %b = tt.bitcast %p : tensor<8x!tt.ptr<i16>> -> tensor<8x!tt.ptr<i8>>
  %v = tt.load %b : tensor<8x!tt.ptr<i8>>
  %zero = arith.constant dense<0> : tensor<8xi8>
  %mask = arith.cmpi ne, %v, %zero : tensor<8xi8>
  %out = tt.load %p, %mask : tensor<8x!tt.ptr<i16>>
  tt.return %out : tensor<8xi16>
}

// Each byte load determines the next iteration's addresses. Solving this
// backedge visits both pointer bitcasts under temporary loop assumptions.
// The final offsets guard the read after the loop, including zero trips.
// CHECK-LABEL: tt.func @mask_from_loop_bitcasts(
// CHECK: %[[RESULT:.*]] = scf.for {{.*}} iter_args(
// CHECK: memref.load
// CHECK: scf.yield {{.*}} : tensor<8xi32>
// CHECK: %[[MASK:.*]] = arith.cmpi ne, %[[RESULT]],
// CHECK: %[[PRED:.*]] = tensor.extract %[[MASK]]
// CHECK: scf.if %[[PRED]]
// CHECK: memref.load
// CHECK: tt.return
tt.func @mask_from_loop_bitcasts(%src: !tt.ptr<i32>, %n: index) -> tensor<8xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant dense<0> : tensor<8xi32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
  %result = scf.for %iv = %c0 to %n step %c1 iter_args(%idx = %i) -> (tensor<8xi32>) {
    %p = tt.addptr %s, %idx : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %h = tt.bitcast %p : tensor<8x!tt.ptr<i32>> -> tensor<8x!tt.ptr<i16>>
    %q = tt.addptr %h, %i : tensor<8x!tt.ptr<i16>>, tensor<8xi32>
    %b = tt.bitcast %q : tensor<8x!tt.ptr<i16>> -> tensor<8x!tt.ptr<i8>>
    %v = tt.load %b : tensor<8x!tt.ptr<i8>>
    %next = arith.extui %v : tensor<8xi8> to tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  %mask = arith.cmpi ne, %result, %zero : tensor<8xi32>
  %dst = tt.addptr %s, %i : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  %out = tt.load %dst, %mask, %zero : tensor<8x!tt.ptr<i32>>
  tt.return %out : tensor<8xi32>
}
