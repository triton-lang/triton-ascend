// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --canonicalize --cse --verify-each --split-input-file | FileCheck %s --implicit-check-not=cache_modifier

// Each store carries its own cache modifier; stores without a modifier do not
// inherit hints from neighbouring operations.
// CHECK-LABEL: func.func @per_store_cache_modifier(
// CHECK: bufferization.materialize_in_destination {{.*}} {cache_modifier = "wb"}
// CHECK: bufferization.materialize_in_destination {{.*}} {cache_modifier = "cg"}
// CHECK: bufferization.materialize_in_destination {{.*}} {cache_modifier = "cs"}
// CHECK: bufferization.materialize_in_destination {{.*}} {cache_modifier = "wt"}
// CHECK: bufferization.materialize_in_destination
module {
  tt.func public @per_store_cache_modifier(%src: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ptr = tt.addptr %s, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %v = tt.load %ptr : tensor<16x!tt.ptr<f32>>
    %d = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %q = tt.addptr %d, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %q, %v cacheModifier = wb : tensor<16x!tt.ptr<f32>>
    tt.store %q, %v cacheModifier = cg : tensor<16x!tt.ptr<f32>>
    tt.store %q, %v cacheModifier = cs : tensor<16x!tt.ptr<f32>>
    tt.store %q, %v cacheModifier = wt : tensor<16x!tt.ptr<f32>>
    tt.store %q, %v : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Boundary-checked store with cache modifier hint.
// CHECK-LABEL: func.func @checked_store_cache_modifier(
// CHECK: bufferization.materialize_in_destination {{.*}} {cache_modifier = "cs"}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @checked_store_cache_modifier(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %n: i64, %offset: i32) {
    %one = arith.constant 1 : i64
    %p = tt.make_tensor_ptr %src, [%n], [%one], [%offset] {order = array<i32: 0>} : <tensor<8xf32>>
    %q = tt.make_tensor_ptr %dst, [%n], [%one], [%offset] {order = array<i32: 0>} : <tensor<8xf32>>
    %v = tt.load %p {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.store %q, %v cacheModifier = cs {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    tt.return
  }
}

// -----

// Different hints must survive both source and final-view interleaving.
// CHECK-LABEL: func.func @interleaved_store_policy(
// CHECK: bufferization.materialize_in_destination {{.*}} {cache_modifier = "wb"}
// CHECK: bufferization.materialize_in_destination {{.*}} {cache_modifier = "wt"}
// CHECK: return
tt.func public @interleaved_store_policy(%dst: !tt.ptr<f32>, %a: tensor<8xf32>, %b: tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %even, %a cacheModifier = wb : tensor<8x!tt.ptr<f32>>
  tt.store %odd, %b cacheModifier = wt : tensor<8x!tt.ptr<f32>>
  tt.return
}
