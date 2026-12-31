// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --verify-each --split-input-file | FileCheck %s

// The load can be shared across lanes. The per-lane fallback still has to
// be selected, even when the shared scalar load has already been guarded.
// In the last case, start=INT32_MAX-3 makes only the final four lanes active.
// CHECK-LABEL: func.func @broadcast_select(
// CHECK: arith.select
tt.func public @broadcast_select(%enabled: i1, %loaded: tensor<8xf32>, %fallback: tensor<8xf32>) -> tensor<8xf32> {
  %zero = arith.constant 0 : index
  %empty = tensor.empty() : tensor<1xi1>
  %one = tensor.insert %enabled into %empty[%zero] : tensor<1xi1>
  %mask = tt.broadcast %one : tensor<1xi1> -> tensor<8xi1>
  %result = arith.select %mask, %loaded, %fallback : tensor<8xi1>, tensor<8xf32>
  tt.return %result : tensor<8xf32>
}

// -----

// A rank-zero predicate cannot be represented by an empty list of extents.
// CHECK-LABEL: func.func @rank_zero_select(
// CHECK: arith.select
tt.func public @rank_zero_select(%enabled: i1, %loaded: tensor<f32>, %fallback: tensor<f32>) -> tensor<f32> {
  %mask = tt.splat %enabled : i1 -> tensor<i1>
  %result = arith.select %mask, %loaded, %fallback : tensor<i1>, tensor<f32>
  tt.return %result : tensor<f32>
}

// -----

// CHECK-LABEL: func.func @broadcast_mask_insert(
// CHECK: arith.select
tt.func public @broadcast_mask_insert(%src: !tt.ptr<f32>, %index: tensor<1xi32>, %enabled: i1, %fallback: tensor<8xf32>) -> tensor<8xf32> {
  %zero = arith.constant 0 : index
  %empty = tensor.empty() : tensor<1xi1>
  %one = tensor.insert %enabled into %empty[%zero] : tensor<1xi1>
  %mask = tt.broadcast %one : tensor<1xi1> -> tensor<8xi1>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
  %single = tt.addptr %base, %index : tensor<1x!tt.ptr<f32>>, tensor<1xi32>
  %ptr = tt.broadcast %single : tensor<1x!tt.ptr<f32>> -> tensor<8x!tt.ptr<f32>>
  %loaded = tt.load %ptr, %mask, %fallback : tensor<8x!tt.ptr<f32>>
  tt.return %loaded : tensor<8xf32>
}

// -----

// CHECK-LABEL: func.func @broadcast_wrap(
// CHECK: arith.select
tt.func public @broadcast_wrap(%src: !tt.ptr<f32>, %start: i32) -> tensor<2x8xf32> {
  %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %row = tt.expand_dims %r {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<2x1x!tt.ptr<f32>>
  %small = tt.addptr %base, %row : tensor<2x1x!tt.ptr<f32>>, tensor<2x1xi32>
  %ptr = tt.broadcast %small : tensor<2x1x!tt.ptr<f32>> -> tensor<2x8x!tt.ptr<f32>>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %a = tt.splat %start : i32 -> tensor<8xi32>
  %x = arith.addi %i, %a : tensor<8xi32>
  %zeros = arith.constant dense<0> : tensor<8xi32>
  %mask1d = arith.cmpi slt, %x, %zeros : tensor<8xi32>
  %cols = tt.expand_dims %mask1d {axis = 0 : i32} : tensor<8xi1> -> tensor<1x8xi1>
  %mask = tt.broadcast %cols : tensor<1x8xi1> -> tensor<2x8xi1>
  %fallback = arith.constant dense<7.0> : tensor<2x8xf32>
  %loaded = tt.load %ptr, %mask, %fallback : tensor<2x8x!tt.ptr<f32>>
  tt.return %loaded : tensor<2x8xf32>
}
