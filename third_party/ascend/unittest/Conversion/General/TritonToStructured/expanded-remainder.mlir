// RUN: triton-opt %s --triton-to-structured --verify-each | FileCheck %s
// RUN: triton-opt %s --triton-to-structured='compile-on-910-95=true' \
// RUN:   --triton-to-unstructure='compile-on-910-95=true compile-mode=simd_simt_template' \
// RUN:   --bubble-up-operation --triton-to-linalg='compile-on-910-95=true compile-mode=simd_simt_template' \
// RUN:   --verify-each | FileCheck %s --check-prefix=LOWER

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // The quotient selects the row and its product is reused to get the column.
  // CHECK-LABEL: tt.func @strided_rows(
  // CHECK: %[[TILE:.*]] = tt.load {{.*}} : tensor<16x32x!tt.ptr<f32>>
  // CHECK: tensor.reshape %[[TILE]]{{.*}} -> tensor<512xf32>
  // LOWER-LABEL: func.func @strided_rows(
  // LOWER: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} sizes: [16, 32], strides: [512, 1]
  // LOWER: memref.copy %[[VIEW]],
  tt.func @strided_rows(%x: !tt.ptr<f32>) -> tensor<512xf32> {
    %j = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
    %d = arith.constant dense<32> : tensor<512xi32>
    %stride = arith.constant dense<512> : tensor<512xi32>
    %q = arith.divsi %j, %d : tensor<512xi32>
    %product = arith.muli %q, %d : tensor<512xi32>
    %col = arith.subi %j, %product : tensor<512xi32>
    %row = arith.muli %q, %stride : tensor<512xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
    %rows = tt.addptr %base, %row : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %ptr = tt.addptr %rows, %col : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v = tt.load %ptr : tensor<512x!tt.ptr<f32>>
    tt.return %v : tensor<512xf32>
  }

  // The divisor can be on the left. Keep the quotient for its other user.
  // CHECK-LABEL: tt.func @shared_quotient(
  // CHECK: %[[Q:.*]] = arith.divsi
  // CHECK-NOT: arith.divsi
  // CHECK-NOT: arith.remsi
  // CHECK: %[[ROW:.*]] = tt.load {{.*}} : tensor<1024x!tt.ptr<f16>>
  // CHECK: %[[BCAST:.*]] = linalg.broadcast ins(%[[ROW]] {{.*}}tensor<4x1024xf16>) dimensions = [0]
  // CHECK: %[[FLAT:.*]] = tensor.reshape %[[BCAST]]
  // CHECK: tt.return %[[FLAT]], %[[Q]]
  // LOWER-LABEL: func.func @shared_quotient(
  // LOWER: memref.reinterpret_cast {{.*}} sizes: [1024], strides: [1]
  tt.func @shared_quotient(%x: !tt.ptr<f16>) -> (tensor<4096xf16>, tensor<4096xi32>) {
    %j = tt.make_range {start = 0 : i32, end = 4096 : i32} : tensor<4096xi32>
    %d = arith.constant dense<1024> : tensor<4096xi32>
    %q = arith.divsi %j, %d : tensor<4096xi32>
    %product = arith.muli %d, %q : tensor<4096xi32>
    %r = arith.subi %j, %product : tensor<4096xi32>
    %base = tt.splat %x : !tt.ptr<f16> -> tensor<4096x!tt.ptr<f16>>
    %ptr = tt.addptr %base, %r : tensor<4096x!tt.ptr<f16>>, tensor<4096xi32>
    %v = tt.load %ptr : tensor<4096x!tt.ptr<f16>>
    tt.return %v, %q : tensor<4096xf16>, tensor<4096xi32>
  }

  // One addptr can contain the complete expression. Preserve the wide scalar
  // base, and reject strides that overlap rows or overflow at the last column.
  // CHECK-LABEL: tt.func @row_bounds(
  // CHECK: %[[BASE:.*]] = tt.addptr {{.*}} : !tt.ptr<f32>, i64
  // CHECK: tt.splat %[[BASE]] : !tt.ptr<f32> -> tensor<16x32x!tt.ptr<f32>>
  // CHECK: tt.load {{.*}} : tensor<16x32x!tt.ptr<f32>>
  // CHECK-COUNT-2: tt.load {{.*}} : tensor<512x!tt.ptr<f32>>
  // LOWER-LABEL: func.func @row_bounds(
  // LOWER: sizes: [16, 32], strides: [128, 1]
  // LOWER-COUNT-2: call @triton_indirect_load
  tt.func @row_bounds(%x: !tt.ptr<f32>, %b: i64) -> (tensor<512xf32>, tensor<512xf32>, tensor<512xf32>) {
    %j = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
    %d = arith.constant dense<32> : tensor<512xi32>
    %stride = arith.constant dense<128> : tensor<512xi32>
    %small = arith.constant dense<16> : tensor<512xi32>
    %large = arith.constant dense<143165576> : tensor<512xi32>
    %q = arith.divsi %j, %d : tensor<512xi32>
    %product = arith.muli %q, %d : tensor<512xi32>
    %r = arith.subi %j, %product : tensor<512xi32>
    %ptr = tt.addptr %x, %b : !tt.ptr<f32>, i64
    %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
    %row = arith.muli %stride, %q : tensor<512xi32>
    %off = arith.addi %r, %row : tensor<512xi32>
    %p0 = tt.addptr %base, %off : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v0 = tt.load %p0 : tensor<512x!tt.ptr<f32>>
    %overlap = arith.muli %q, %small : tensor<512xi32>
    %off1 = arith.addi %overlap, %r : tensor<512xi32>
    %p1 = tt.addptr %base, %off1 : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v1 = tt.load %p1 : tensor<512x!tt.ptr<f32>>
    // 15 * 143165576 fits i32, but adding column 31 would overflow.
    %last = arith.muli %q, %large : tensor<512xi32>
    %rows = tt.addptr %base, %last : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %p2 = tt.addptr %rows, %r : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v2 = tt.load %p2 : tensor<512x!tt.ptr<f32>>
    tt.return %v0, %v1, %v2 : tensor<512xf32>, tensor<512xf32>, tensor<512xf32>
  }

  // Keep the original offsets for mismatched operands, a dynamic divisor,
  // a partial period, and a nonzero start (even when it is a multiple of d).
  // CHECK-LABEL: tt.func @unsupported(
  // CHECK-COUNT-5: tt.load {{.*}} : tensor<512x!tt.ptr<f32>>
  // LOWER-LABEL: func.func @unsupported(
  // LOWER-COUNT-5: call @triton_indirect_load
  tt.func @unsupported(%x: !tt.ptr<f32>, %n: i32) -> (tensor<512xf32>, tensor<512xf32>, tensor<512xf32>, tensor<512xf32>, tensor<512xf32>) {
    %j = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
    %k = tt.make_range {start = 32 : i32, end = 544 : i32} : tensor<512xi32>
    %d = arith.constant dense<32> : tensor<512xi32>
    %c = arith.constant dense<48> : tensor<512xi32>
    %dyn = tt.splat %n : i32 -> tensor<512xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
    %q0 = arith.divsi %j, %d : tensor<512xi32>
    %m0 = arith.muli %q0, %c : tensor<512xi32>
    %r0 = arith.subi %j, %m0 : tensor<512xi32>
    %p0 = tt.addptr %base, %r0 : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v0 = tt.load %p0 : tensor<512x!tt.ptr<f32>>
    %q1 = arith.divsi %k, %d : tensor<512xi32>
    %m1 = arith.muli %q1, %d : tensor<512xi32>
    %r1 = arith.subi %j, %m1 : tensor<512xi32>
    %p1 = tt.addptr %base, %r1 : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v1 = tt.load %p1 : tensor<512x!tt.ptr<f32>>
    %q2 = arith.divsi %j, %dyn : tensor<512xi32>
    %m2 = arith.muli %q2, %dyn : tensor<512xi32>
    %r2 = arith.subi %j, %m2 : tensor<512xi32>
    %p2 = tt.addptr %base, %r2 : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v2 = tt.load %p2 : tensor<512x!tt.ptr<f32>>
    %q3 = arith.divsi %j, %c : tensor<512xi32>
    %m3 = arith.muli %q3, %c : tensor<512xi32>
    %r3 = arith.subi %j, %m3 : tensor<512xi32>
    %p3 = tt.addptr %base, %r3 : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v3 = tt.load %p3 : tensor<512x!tt.ptr<f32>>
    %r4 = arith.subi %k, %m1 : tensor<512xi32>
    %p4 = tt.addptr %base, %r4 : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %v4 = tt.load %p4 : tensor<512x!tt.ptr<f32>>
    tt.return %v0, %v1, %v2, %v3, %v4 : tensor<512xf32>, tensor<512xf32>, tensor<512xf32>, tensor<512xf32>, tensor<512xf32>
  }

  // Do not distribute division across a sum, or truncate a wide offset.
  // CHECK-LABEL: tt.func @nested_offsets(
  // CHECK: arith.divsi {{.*}} : tensor<512xi32>
  // CHECK: %[[HALF:.*]] = arith.divsi {{.*}} : tensor<512xi32>
  // CHECK: tt.addptr {{.*}}, %[[HALF]]
  // CHECK: tt.addptr {{.*}} tensor<512xi64>
  tt.func @nested_offsets(%x: !tt.ptr<f32>) -> (tensor<512xf32>, tensor<512xf32>) {
    %j = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
    %d = arith.constant dense<32> : tensor<512xi32>
    %two = arith.constant dense<2> : tensor<512xi32>
    %high = arith.constant dense<4294967296> : tensor<512xi64>
    %q = arith.divsi %j, %d : tensor<512xi32>
    %product = arith.muli %q, %d : tensor<512xi32>
    %r = arith.subi %j, %product : tensor<512xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
    %sum = arith.addi %q, %r : tensor<512xi32>
    %half = arith.divsi %sum, %two : tensor<512xi32>
    %p = tt.addptr %base, %half : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %a = tt.load %p : tensor<512x!tt.ptr<f32>>
    %ext = arith.extsi %r : tensor<512xi32> to tensor<512xi64>
    %wide = arith.addi %ext, %high : tensor<512xi64>
    %pw = tt.addptr %base, %wide : tensor<512x!tt.ptr<f32>>, tensor<512xi64>
    %b = tt.load %pw : tensor<512x!tt.ptr<f32>>
    tt.return %a, %b : tensor<512xf32>, tensor<512xf32>
  }

  // Don't collapse repeated addresses for arbitrary masks, volatile reads or stores.
  // CHECK-LABEL: tt.func @preserve_accesses(
  // CHECK: %[[R:.*]] = arith.subi
  // CHECK: %[[P:.*]] = tt.addptr {{.*}}, %[[R]]
  // CHECK: tt.load %[[P]], %{{.*}}
  // CHECK: tt.load %[[P]] {isVolatile = true}
  // CHECK: tt.store %[[P]],
  tt.func @preserve_accesses(%x: !tt.ptr<f32>, %limit: i32) {
    %j = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
    %d = arith.constant dense<32> : tensor<512xi32>
    %q = arith.divsi %j, %d : tensor<512xi32>
    %product = arith.muli %q, %d : tensor<512xi32>
    %r = arith.subi %j, %product : tensor<512xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %r : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %limits = tt.splat %limit : i32 -> tensor<512xi32>
    %mask = arith.cmpi slt, %j, %limits : tensor<512xi32>
    %a = tt.load %ptr, %mask : tensor<512x!tt.ptr<f32>>
    %b = tt.load %ptr {isVolatile = true} : tensor<512x!tt.ptr<f32>>
    %v = arith.addf %a, %b : tensor<512xf32>
    tt.store %ptr, %v : tensor<512x!tt.ptr<f32>>
    tt.return
  }
}
