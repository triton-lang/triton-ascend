// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s --implicit-check-not='sizes: [16]' --implicit-check-not=tensor.extract_slice
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --implicit-check-not='sizes: [16]' --implicit-check-not=tensor.extract_slice

// The odd lanes must see the intervening write. Neither read on its own
// proves that reading the neighboring elements is legal.
// CHECK-LABEL: tt.func @intervening_store(
// CHECK: memref.copy
// CHECK: bufferization.materialize_in_destination
// CHECK: memref.copy
// CHECK: tt.return
tt.func @intervening_store(%src: !tt.ptr<f32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %a = tt.load %even : tensor<8x!tt.ptr<f32>>
  tt.store %odd, %a : tensor<8x!tt.ptr<f32>>
  %b = tt.load %odd : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b : tensor<8xf32>, tensor<8xf32>
}

// An adjacent volatile read cannot serve as the other half of a wide copy.
// CHECK-LABEL: tt.func @volatile_neighbor(
// CHECK: memref.copy
// CHECK: scf.for
// CHECK: llvm.load volatile
// CHECK: tt.return
tt.func @volatile_neighbor(%src: !tt.ptr<f32>, %start: i32) -> (tensor<8xf32>, tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %bias = tt.splat %start : i32 -> tensor<8xi32>
  %offset = arith.addi %step, %bias : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %a = tt.load %even : tensor<8x!tt.ptr<f32>>
  %b = tt.load %odd {isVolatile = true} : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b : tensor<8xf32>, tensor<8xf32>
}
