// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true force-explicit-load-transpose=true' --verify-each %s | FileCheck %s --check-prefixes=PERMUTE,ON
// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true' --verify-each %s | FileCheck %s --check-prefix=OFF
// RUN: triton-opt --triton-memory-access --verify-each %s | FileCheck %s --check-prefix=PERMUTE
// RUN: triton-opt '--triton-memory-access=force-explicit-load-transpose=false' --verify-each %s | FileCheck %s --check-prefix=PERMUTE
// RUN: triton-opt '--triton-memory-access=force-explicit-load-transpose=true' --verify-each %s | FileCheck %s --check-prefix=PERMUTE
// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true force-explicit-load-transpose=true' --triton-to-linalg=compile-on-910-95=true --verify-each %s | FileCheck %s --check-prefix=HANDOFF

// The GM rows are indexed [r,x] and the caller consumes [x,r].
// PERMUTE-LABEL: tt.func @strided_load(
// PERMUTE: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [8, 16], strides: [32, 1]
// PERMUTE: memref.copy %[[VIEW]], %[[TMP:[^ ]+]] : memref<8x16xf32, strided<[32, 1]>> to memref<8x16xf32>
// PERMUTE: %[[LOAD:.*]] = bufferization.to_tensor %[[TMP]]
// PERMUTE: %[[RESTORED:.*]] = tt.trans %[[LOAD]] {implicit_load_permute, order = array<i32: 1, 0>} : tensor<8x16xf32> -> tensor<16x8xf32>
// PERMUTE: tt.return %[[RESTORED]]
// OFF-LABEL: tt.func @strided_load(
// OFF: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [16, 8], strides: [1, 32]
// OFF: memref.copy %[[VIEW]], %[[TMP:[^ ]+]] : memref<16x8xf32, strided<[1, 32]>> to memref<16x8xf32>
// OFF: %[[LOAD:.*]] = bufferization.to_tensor %[[TMP]]
// OFF-NOT: tt.trans
// OFF: tt.return %[[LOAD]] : tensor<16x8xf32>
// HANDOFF-LABEL: func.func @strided_load(
// HANDOFF: %[[INPUT:.*]] = bufferization.to_tensor {{.*}} : memref<8x16xf32>
// HANDOFF: %[[T:.*]] = linalg.transpose ins(%[[INPUT]] : tensor<8x16xf32>) outs({{.*}} : tensor<16x8xf32>) permutation = [1, 0] {{.*}}implicit_load_permute
// HANDOFF: return %[[T]] : tensor<16x8xf32>
tt.func @strided_load(%base: !tt.ptr<f32>) -> tensor<16x8xf32> {
  %x = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %stride = arith.constant dense<32> : tensor<8xi32>
  %row = arith.muli %r, %stride : tensor<8xi32>
  %xx = tt.expand_dims %x {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
  %rr = tt.expand_dims %row {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %xb = tt.broadcast %xx : tensor<16x1xi32> -> tensor<16x8xi32>
  %rb = tt.broadcast %rr : tensor<1x8xi32> -> tensor<16x8xi32>
  %off = arith.addi %xb, %rb : tensor<16x8xi32>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<16x8x!tt.ptr<f32>>
  %ptr = tt.addptr %p, %off : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xi32>
  %v = tt.load %ptr : tensor<16x8x!tt.ptr<f32>>
  tt.return %v : tensor<16x8xf32>
}

// A user transpose has the same op type but different provenance.
// ON-LABEL: tt.func @user_transpose(
// ON: %[[T:.*]] = tt.trans {{%[^ ]+}} {order = array<i32: 1, 0>} : tensor<8x16xf32> -> tensor<16x8xf32>
// ON: tt.return %[[T]] : tensor<16x8xf32>
// HANDOFF-LABEL: func.func @user_transpose(
// HANDOFF: %[[T:.*]] = linalg.transpose {{.*}}permutation = [1, 0]{{ *$}}
// HANDOFF: return %[[T]] : tensor<16x8xf32>
tt.func @user_transpose(%base: !tt.ptr<f32>) -> tensor<16x8xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i64
  %c32 = arith.constant 32 : i64
  %p = tt.make_tensor_ptr %base, [%c32, %c32], [%c32, %c1], [%c0, %c0] {order = array<i32: 1, 0>} : <tensor<8x16xf32>>
  %x = tt.load %p : !tt.ptr<tensor<8x16xf32>>
  %v = tt.trans %x {order = array<i32: 1, 0>} : tensor<8x16xf32> -> tensor<16x8xf32>
  tt.return %v : tensor<16x8xf32>
}

// A store also transposes to match memory order, in the opposite direction.
// ON-LABEL: tt.func @strided_store(
// ON: %[[IN:.*]] = bufferization.to_tensor {{.*}} : memref<4x8xf32>
// ON: %[[T:.*]] = tt.trans %[[IN]] {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
// ON: %[[DST:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [8, 4], strides: [32, 1]
// ON: bufferization.materialize_in_destination %[[T]] in writable %[[DST]]
// HANDOFF-LABEL: func.func @strided_store(
// HANDOFF: %[[T:.*]] = linalg.transpose {{.*}}permutation = [1, 0]{{ *$}}
// HANDOFF: bufferization.materialize_in_destination %[[T]] in writable
tt.func @strided_store(%base: !tt.ptr<f32>, %src: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i64
  %c32 = arith.constant 32 : i64
  %p = tt.make_tensor_ptr %base, [%c32, %c32], [%c1, %c32], [%c0, %c0] {order = array<i32: 0, 1>} : <tensor<4x8xf32>>
  %q = tt.make_tensor_ptr %src, [%c32, %c32], [%c32, %c1], [%c0, %c0] {order = array<i32: 1, 0>} : <tensor<4x8xf32>>
  %v = tt.load %q : !tt.ptr<tensor<4x8xf32>>
  tt.store %p, %v : !tt.ptr<tensor<4x8xf32>>
  tt.return
}

// A broadcast of pointers preserves the sign-extended offset from the
// inner addptr. With origin = INT32_MAX, row 1 starts at INT32_MIN.
// Rebuilding origin + row in i64 would move this row by 2^32 elements.
// PERMUTE-LABEL: tt.func @wrapped_inner_addptr(
// PERMUTE: %[[INNER:.*]] = arith.addi {{.*}} : tensor<16xi32>
// PERMUTE-NOT: implicit_load_permute
// PERMUTE: tt.return {{.*}} : tensor<16x8xf32>
tt.func @wrapped_inner_addptr(%base: !tt.ptr<f32>, %origin: i32) -> tensor<16x8xf32> {
  %x = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %origins = tt.splat %origin : i32 -> tensor<16xi32>
  %inner = arith.addi %origins, %x : tensor<16xi32>
  %inner2d = tt.expand_dims %inner {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
  %bases = tt.splat %base : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
  %row = tt.addptr %bases, %inner2d : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
  %rows = tt.broadcast %row : tensor<16x1x!tt.ptr<f32>> -> tensor<16x8x!tt.ptr<f32>>
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %stride = arith.constant dense<32> : tensor<8xi32>
  %col = arith.muli %r, %stride : tensor<8xi32>
  %col2d = tt.expand_dims %col {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %cols = tt.broadcast %col2d : tensor<1x8xi32> -> tensor<16x8xi32>
  %p = tt.addptr %rows, %cols : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xi32>
  %v = tt.load %p : tensor<16x8x!tt.ptr<f32>>
  tt.return %v : tensor<16x8xf32>
}
