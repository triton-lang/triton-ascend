// RUN: triton-opt %s -triton-combine | FileCheck %s

// Exact integer reconstruction; unrelated strides and poison flags stay intact.

// CHECK-LABEL: @signed_tensor(
tt.func @signed_tensor(%x: tensor<16xi32>, %other: tensor<16xi32>, %runtime: tensor<16xi32>) -> tensor<16xi32> {
  // CHECK-NOT: arith.addi
  // CHECK: tt.return %arg0
  %d = arith.constant dense<1200> : tensor<16xi32>
  %q = arith.divsi %x, %d : tensor<16xi32>
  %r = arith.remsi %x, %d : tensor<16xi32>
  %m = arith.muli %q, %d : tensor<16xi32>
  %a = arith.addi %m, %r : tensor<16xi32>
  tt.return %a : tensor<16xi32>
}

// CHECK-LABEL: @signed_commuted(
tt.func @signed_commuted(%x: i64, %other: i64, %runtime: i64) -> i64 {
  // CHECK-NOT: arith.addi
  // CHECK: tt.return %arg0
  %d = arith.constant 1200 : i64
  %q = arith.divsi %x, %d : i64
  %r = arith.remsi %x, %d : i64
  %m = arith.muli %d, %q : i64
  %a = arith.addi %r, %m : i64
  tt.return %a : i64
}

// CHECK-LABEL: @unsigned_tensor(
tt.func @unsigned_tensor(%x: tensor<16xi32>, %other: tensor<16xi32>, %runtime: tensor<16xi32>) -> tensor<16xi32> {
  // CHECK-NOT: arith.addi
  // CHECK: tt.return %arg0
  %d = arith.constant dense<512> : tensor<16xi32>
  %q = arith.divui %x, %d : tensor<16xi32>
  %r = arith.remui %x, %d : tensor<16xi32>
  %m = arith.muli %d, %q : tensor<16xi32>
  %a = arith.addi %r, %m : tensor<16xi32>
  tt.return %a : tensor<16xi32>
}

// CHECK-LABEL: @negative_divisor(
tt.func @negative_divisor(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK-NOT: arith.addi
  // CHECK: tt.return %arg0
  %d = arith.constant -3 : i32
  %q = arith.divsi %x, %d : i32
  %r = arith.remsi %x, %d : i32
  %m = arith.muli %q, %d : i32
  %a = arith.addi %m, %r : i32
  tt.return %a : i32
}

// CHECK-LABEL: @different_stride(
tt.func @different_stride(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK: arith.addi
  %d = arith.constant 1200 : i32
  %stride = arith.constant 1216 : i32
  %q = arith.divsi %x, %d : i32
  %r = arith.remsi %x, %d : i32
  %m = arith.muli %q, %stride : i32
  %a = arith.addi %m, %r : i32
  tt.return %a : i32
}

// CHECK-LABEL: @different_dividend(
tt.func @different_dividend(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK: arith.addi
  %d = arith.constant 1200 : i32
  %q = arith.divsi %x, %d : i32
  %r = arith.remsi %other, %d : i32
  %m = arith.muli %q, %d : i32
  %a = arith.addi %m, %r : i32
  tt.return %a : i32
}

// CHECK-LABEL: @different_signedness(
tt.func @different_signedness(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK: arith.addi
  %d = arith.constant 1200 : i32
  %q = arith.divsi %x, %d : i32
  %r = arith.remui %x, %d : i32
  %m = arith.muli %q, %d : i32
  %a = arith.addi %m, %r : i32
  tt.return %a : i32
}

// CHECK-LABEL: @runtime_divisor(
tt.func @runtime_divisor(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK: arith.addi
  %d = arith.constant 1200 : i32
  %q = arith.divsi %x, %runtime : i32
  %r = arith.remsi %x, %runtime : i32
  %m = arith.muli %q, %runtime : i32
  %a = arith.addi %m, %r : i32
  tt.return %a : i32
}

// CHECK-LABEL: @zero_divisor(
tt.func @zero_divisor(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK: arith.remsi
  %d = arith.constant 0 : i32
  %q = arith.divsi %x, %d : i32
  %r = arith.remsi %x, %d : i32
  %m = arith.muli %q, %d : i32
  %a = arith.addi %m, %r : i32
  tt.return %a : i32
}

// CHECK-LABEL: @signed_minus_one(
tt.func @signed_minus_one(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK: arith.addi
  %d = arith.constant -1 : i32
  %q = arith.divsi %x, %d : i32
  %r = arith.remsi %x, %d : i32
  %m = arith.muli %q, %d : i32
  %a = arith.addi %m, %r : i32
  tt.return %a : i32
}

// CHECK-LABEL: @flagged_add(
tt.func @flagged_add(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK: arith.addi
  %d = arith.constant 1200 : i32
  %q = arith.divsi %x, %d : i32
  %r = arith.remsi %x, %d : i32
  %m = arith.muli %q, %d : i32
  %a = arith.addi %m, %r overflow<nsw> : i32
  tt.return %a : i32
}

// CHECK-LABEL: @flagged_multiply(
tt.func @flagged_multiply(%x: i32, %other: i32, %runtime: i32) -> i32 {
  // CHECK: arith.addi
  %d = arith.constant 1200 : i32
  %q = arith.divsi %x, %d : i32
  %r = arith.remsi %x, %d : i32
  %m = arith.muli %q, %d overflow<nuw> : i32
  %a = arith.addi %m, %r : i32
  tt.return %a : i32
}

// RUN: triton-opt %s -triton-combine '--triton-to-unstructure=compile-on-910-95=true compile-mode=simd' | FileCheck %s --check-prefix=MEMORY

// Recomposition precedes pointer classification. Retain block accesses for a
// proven contiguous source; a runtime stride must still take discrete lowering.
// MEMORY-LABEL: @contiguous_load(
// MEMORY-NOT: DiscreteMemAccess
// MEMORY-NOT: ExtractedLoadOrStore
// MEMORY: tt.load {{.*}} : tensor<16x!tt.ptr<f32>>
// MEMORY-NOT: DiscreteMemAccess
// MEMORY-NOT: ExtractedLoadOrStore
// MEMORY: tt.return
tt.func @contiguous_load(%ptr: !tt.ptr<f32>) -> tensor<16xf32> {
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %d = arith.constant dense<3> : tensor<16xi32>
  %q = arith.divsi %i, %d : tensor<16xi32>
  %r = arith.remsi %i, %d : tensor<16xi32>
  %m = arith.muli %q, %d : tensor<16xi32>
  %offset = arith.addi %m, %r : tensor<16xi32>
  %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %p = tt.addptr %base, %offset : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %v = tt.load %p : tensor<16x!tt.ptr<f32>>
  tt.return %v : tensor<16xf32>
}

// MEMORY-LABEL: @runtime_stride_load(
// MEMORY: DiscreteMemAccess
// MEMORY: ExtractedLoadOrStore
// MEMORY: tt.return
tt.func @runtime_stride_load(%ptr: !tt.ptr<f32>, %stride: i32) -> tensor<16xf32> {
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %d = arith.constant dense<3> : tensor<16xi32>
  %s = tt.splat %stride : i32 -> tensor<16xi32>
  %q = arith.divsi %i, %d : tensor<16xi32>
  %r = arith.remsi %i, %d : tensor<16xi32>
  %m = arith.muli %q, %s : tensor<16xi32>
  %offset = arith.addi %m, %r : tensor<16xi32>
  %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %p = tt.addptr %base, %offset : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %v = tt.load %p : tensor<16x!tt.ptr<f32>>
  tt.return %v : tensor<16xf32>
}
