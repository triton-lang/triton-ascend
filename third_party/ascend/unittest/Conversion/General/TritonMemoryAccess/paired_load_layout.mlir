// RUN: triton-opt %s --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefix=OPT --implicit-check-not=scf.for --implicit-check-not=tensor.insert_slice --implicit-check-not=memref.copy
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true' --verify-each | FileCheck %s

// Each narrow view spans 15 elements. Widening to 16 would make
// [0, 15] and [1, 0] of the same view refer to element 15.
// OPT-LABEL: tt.func @overlapping_wide_rows(
// OPT-COUNT-2: tt.load {{.*}} : tensor<2x8x!tt.ptr<f32>>
// OPT-NOT: tensor.extract_slice
// OPT: tt.return
// CHECK-LABEL: tt.func @overlapping_wide_rows(
// CHECK-NOT: sizes: [2, 16]
// CHECK: memref.copy {{.*}} : memref<2x8xf32, strided<[15, 2]
// CHECK-NOT: sizes: [2, 16]
// CHECK: memref.copy {{.*}} : memref<2x8xf32, strided<[15, 2]
// CHECK-NOT: sizes: [2, 16]
// CHECK: tt.return
tt.func @overlapping_wide_rows(%src: !tt.ptr<f32>) -> (tensor<2x8xf32>, tensor<2x8xf32>) {
  %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %pitch = arith.constant dense<15> : tensor<2xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<2x8xi32>
  %rows = arith.muli %r, %pitch : tensor<2xi32>
  %cols = arith.muli %c, %two : tensor<8xi32>
  %re = tt.expand_dims %rows {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %ce = tt.expand_dims %cols {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %rb = tt.broadcast %re : tensor<2x1xi32> -> tensor<2x8xi32>
  %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<2x8xi32>
  %offset = arith.addi %rb, %cb : tensor<2x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<2x8x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  %odd = tt.addptr %even, %one : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  %a = tt.load %even : tensor<2x8x!tt.ptr<f32>>
  %b = tt.load %odd : tensor<2x8x!tt.ptr<f32>>
  tt.return %a, %b : tensor<2x8xf32>, tensor<2x8xf32>
}

// A pitch of exactly 16 keeps the widened rows disjoint.
// OPT-LABEL: tt.func @disjoint_wide_rows(
// OPT-NOT: tt.load
// OPT: %[[WIDE:.*]] = tt.load {{.*}} : tensor<2x16x!tt.ptr<f32>>
// OPT: tensor.extract_slice %[[WIDE]][0, 0] [2, 8] [1, 2]
// OPT: tensor.extract_slice %[[WIDE]][0, 1] [2, 8] [1, 2]
// OPT-NOT: tt.load
// OPT: tt.return
// CHECK-LABEL: tt.func @disjoint_wide_rows(
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 16], strides: [16, 1]
// CHECK: memref.copy %[[VIEW]], %[[BUFFER:[a-zA-Z0-9_]+]] : memref<2x16xf32
// CHECK: %[[BOTH:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: tensor.extract_slice %[[BOTH]][0, 0] [2, 8] [1, 2]
// CHECK-NOT: memref.copy
// CHECK: tensor.extract_slice %[[BOTH]][0, 1] [2, 8] [1, 2]
// CHECK-NOT: memref.copy
// CHECK: tt.return
tt.func @disjoint_wide_rows(%src: !tt.ptr<f32>) -> (tensor<2x8xf32>, tensor<2x8xf32>) {
  %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %pitch = arith.constant dense<16> : tensor<2xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<2x8xi32>
  %rows = arith.muli %r, %pitch : tensor<2xi32>
  %cols = arith.muli %c, %two : tensor<8xi32>
  %re = tt.expand_dims %rows {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %ce = tt.expand_dims %cols {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %rb = tt.broadcast %re : tensor<2x1xi32> -> tensor<2x8xi32>
  %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<2x8xi32>
  %offset = arith.addi %rb, %cb : tensor<2x8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<2x8x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  %odd = tt.addptr %even, %one : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi32>
  %a = tt.load %even : tensor<2x8x!tt.ptr<f32>>
  %b = tt.load %odd : tensor<2x8x!tt.ptr<f32>>
  tt.return %a, %b : tensor<2x8xf32>, tensor<2x8xf32>
}

// The base pointer starts at element two of a 16-element allocation.
// OPT-LABEL: tt.func @negative_pair(
// OPT: %[[NEG_WIDE:.*]] = tt.load {{.*}} : tensor<16x!tt.ptr<f32>>
// OPT: tensor.extract_slice %[[NEG_WIDE]][0] [8] [2]
// OPT: tensor.extract_slice %[[NEG_WIDE]][1] [8] [2]
// OPT-NOT: tt.load
// OPT: tt.return
// CHECK-LABEL: tt.func @negative_pair(
// CHECK: %[[NEG:.*]] = arith.constant -2 : index
// CHECK: memref.reinterpret_cast {{.*}} to offset: [%[[NEG]]], sizes: [16], strides: [1]
// CHECK: return
tt.func @negative_pair(%src: !tt.ptr<f32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %two = arith.constant dense<2> : tensor<8xi32>
  %one = arith.constant dense<1> : tensor<8xi32>
  %step = arith.muli %i, %two : tensor<8xi32>
  %offset = arith.subi %step, %two : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %odd = tt.addptr %even, %one : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %a = tt.load %even : tensor<8x!tt.ptr<f32>>
  %b = tt.load %odd : tensor<8x!tt.ptr<f32>>
  tt.return %a, %b : tensor<8xf32>, tensor<8xf32>
}

// The first pointer names the odd columns. Keep both outer pitches and
// return the odd result first, even though the wide read starts at zero.
// OPT-LABEL: tt.func @odd_first_3d(
// OPT-NOT: tt.load
// OPT: %[[CUBE:.*]] = tt.load {{.*}} cacheModifier = cg evictionPolicy = evict_first {{.*}}: tensor<2x2x8x!tt.ptr<f32>>
// OPT: %[[ODD:.*]] = tensor.extract_slice %[[CUBE]][0, 0, 1] [2, 2, 4] [1, 1, 2]
// OPT: %[[EVEN:.*]] = tensor.extract_slice %[[CUBE]][0, 0, 0] [2, 2, 4] [1, 1, 2]
// OPT-NOT: tt.load
// OPT: tt.return %[[ODD]], %[[EVEN]]
// CHECK-LABEL: tt.func @odd_first_3d(
// CHECK: %[[SRC3:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 2, 8], strides: [16, 8, 1]
// CHECK: memref.copy %[[SRC3]], %[[BUF3:[a-zA-Z0-9_]+]]
// CHECK: %[[T3:.*]] = bufferization.to_tensor %[[BUF3]]
// CHECK: %[[ODD3:.*]] = tensor.extract_slice %[[T3]][0, 0, 1] [2, 2, 4] [1, 1, 2]
// CHECK: %[[EVEN3:.*]] = tensor.extract_slice %[[T3]][0, 0, 0] [2, 2, 4] [1, 1, 2]
// CHECK-NOT: memref.copy
// CHECK: tt.return %[[ODD3]], %[[EVEN3]]
tt.func @odd_first_3d(%src: !tt.ptr<f32>) -> (tensor<2x2x4xf32>, tensor<2x2x4xf32>) {
  %i = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %j = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %s0 = arith.constant dense<16> : tensor<2xi32>
  %s1 = arith.constant dense<8> : tensor<2xi32>
  %two = arith.constant dense<2> : tensor<4xi32>
  %one = arith.constant dense<1> : tensor<2x2x4xi32>
  %planes = arith.muli %i, %s0 : tensor<2xi32>
  %rows = arith.muli %i, %s1 : tensor<2xi32>
  %cols = arith.muli %j, %two : tensor<4xi32>
  %p = tt.expand_dims %planes {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
  %r = tt.expand_dims %rows {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
  %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %pe = tt.expand_dims %p {axis = 2 : i32} : tensor<2x1xi32> -> tensor<2x1x1xi32>
  %re = tt.expand_dims %r {axis = 2 : i32} : tensor<1x2xi32> -> tensor<1x2x1xi32>
  %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<1x4xi32> -> tensor<1x1x4xi32>
  %pb = tt.broadcast %pe : tensor<2x1x1xi32> -> tensor<2x2x4xi32>
  %rb = tt.broadcast %re : tensor<1x2x1xi32> -> tensor<2x2x4xi32>
  %cb = tt.broadcast %ce : tensor<1x1x4xi32> -> tensor<2x2x4xi32>
  %origin = arith.addi %pb, %rb : tensor<2x2x4xi32>
  %offset = arith.addi %origin, %cb : tensor<2x2x4xi32>
  %base = tt.splat %src : !tt.ptr<f32> -> tensor<2x2x4x!tt.ptr<f32>>
  %even = tt.addptr %base, %offset : tensor<2x2x4x!tt.ptr<f32>>, tensor<2x2x4xi32>
  %odd = tt.addptr %even, %one : tensor<2x2x4x!tt.ptr<f32>>, tensor<2x2x4xi32>
  %a = tt.load %odd cacheModifier = cg evictionPolicy = evict_first : tensor<2x2x4x!tt.ptr<f32>>
  %b = tt.load %even cacheModifier = cg evictionPolicy = evict_first : tensor<2x2x4x!tt.ptr<f32>>
  tt.return %a, %b : tensor<2x2x4xf32>, tensor<2x2x4xf32>
}
