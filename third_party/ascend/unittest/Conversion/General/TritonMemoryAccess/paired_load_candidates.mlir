// RUN: triton-opt %s --split-input-file --triton-optimize-memory-access --verify-each | FileCheck %s --implicit-check-not=tensor.extract_slice --implicit-check-not=tt.load
// RUN: triton-opt %s --split-input-file '--triton-optimize-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s --implicit-check-not=tensor.extract_slice --implicit-check-not=tt.load

// A prior write through this root makes both reads implicitly volatile.
// CHECK-LABEL: tt.func @prior_write(
// CHECK: tt.store
// CHECK-COUNT-2: tt.load {{.*}} : tensor<8x!tt.ptr<f32>>
// CHECK: tt.return
tt.func @prior_write(%src: !tt.ptr<f32>, %value: f32) -> (tensor<8xf32>, tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %src, %value : !tt.ptr<f32>
  %a = tt.load %even : tensor<8x!tt.ptr<f32>>
  %b = tt.load %odd : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b : tensor<8xf32>, tensor<8xf32>
}

// Even lane 7 is at offset 14. Masking out odd lane 7 can make a load
// from a 15-element allocation valid.
// CHECK-LABEL: tt.func @partial_odd(
// CHECK: tt.load {{.*}} : tensor<8x!tt.ptr<f32>>
// CHECK: tt.load %{{[^, ]+}}, %arg1 {{.*}}: tensor<8x!tt.ptr<f32>>
// CHECK: tt.return
tt.func @partial_odd(%src: !tt.ptr<f32>, %active: tensor<8xi1>) -> (tensor<8xf32>, tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %a = tt.load %even : tensor<8x!tt.ptr<f32>>
  %b = tt.load %odd, %active : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b : tensor<8xf32>, tensor<8xf32>
}

// Both the cache modifier and the eviction policy must agree.
// CHECK-LABEL: tt.func @cache_policies(
// CHECK: tt.load {{.*}} cacheModifier = ca
// CHECK: tt.load {{.*}} cacheModifier = cg
// CHECK: tt.load {{.*}} cacheModifier = cg evictionPolicy = evict_last
// CHECK: tt.return
tt.func @cache_policies(%src: !tt.ptr<f32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %a = tt.load %even cacheModifier = ca : tensor<8x!tt.ptr<f32>>
  %b = tt.load %odd cacheModifier = cg : tensor<8x!tt.ptr<f32>>
  %c = tt.load %even cacheModifier = cg evictionPolicy = evict_last : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b, %c : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>
}

// A matching offset in a different allocation cannot establish coverage.
// Two shifted even reads of the second allocation still miss all odd lanes.
// CHECK-LABEL: tt.func @different_allocations(
// CHECK-COUNT-3: tt.load {{.*}} : tensor<8x!tt.ptr<f32>>
// CHECK: tt.return
tt.func @different_allocations(%src: !tt.ptr<f32>, %other: !tt.ptr<f32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %s = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %t = tt.splat %other : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %src_even = tt.addptr %s, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %src_odd = tt.addptr %src_even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %other_even = tt.addptr %t, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %other_shift = tt.addptr %other_even, %two : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %a = tt.load %src_odd : tensor<8x!tt.ptr<f32>>
  %b = tt.load %other_even : tensor<8x!tt.ptr<f32>>
  %c = tt.load %other_shift : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b, %c : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>
}

// -----

// Keep the single-AIV restriction on dynamic origins in a mixed kernel.
// CHECK-LABEL: tt.func @mixed_origin(
// CHECK-COUNT-2: tt.load {{.*}} : tensor<8x!tt.ptr<f32>>
// CHECK: tt.dot
// CHECK: tt.return
tt.func @mixed_origin(%src: !tt.ptr<f32>, %bias: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %acc: tensor<16x16xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<16x16xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %origin = tt.addptr %src, %bias : !tt.ptr<f32>, i32
  %s = tt.splat %origin : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %s, %step : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %x = tt.load %even : tensor<8x!tt.ptr<f32>>
  %y = tt.load %odd : tensor<8x!tt.ptr<f32>>
  %dot = tt.dot %a, %b, %acc : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  tt.return %x, %y, %dot : tensor<8xf32>, tensor<8xf32>, tensor<16x16xf32>
}
