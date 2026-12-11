// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' %s --split-input-file | FileCheck %s

// CHECK-LABEL: tt.func public @triton_ldst_indirect_05_kernel(
// CHECK: memref.copy {{.*}} to memref<16xi64>
// CHECK: %[[ROW:.*]] = arith.muli {{.*}} : tensor<8x1xi32>
// CHECK: %[[EXT:.*]] = arith.extsi %[[ROW]] : tensor<8x1xi32> to tensor<8x1xi64>
// CHECK: %[[ROWS:.*]] = tt.broadcast %[[EXT]] {{.*}}tensor<8x16xi64>
// CHECK: %[[COLS:.*]] = tt.broadcast {{.*}}tensor<8x16xi64>
// CHECK: %[[ADDR:.*]] = arith.addi %[[ROWS]], %[[COLS]] : tensor<8x16xi64>
// CHECK: %[[VALUES:.*]] = func.call @triton_indirect_load(%arg2, %[[ADDR]])
// CHECK: %[[EXP:.*]] = math.exp %[[VALUES]] : tensor<8x16xf32>
// CHECK: %[[WIDE:.*]] = arith.extsi {{.*}} : tensor<8x16xi32> to tensor<8x16xi64>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: scf.for %[[J:[^ ]+]] =
// CHECK: tensor.extract %[[WIDE]][%[[I]], %[[J]]]
// CHECK: %[[V:.*]] = tensor.extract %[[EXP]][%[[I]], %[[J]]]
// CHECK: memref.store %[[V]]
// CHECK: tt.return
tt.func public @triton_ldst_indirect_05_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i64>, %arg2: !tt.ptr<f32>, %arg3: i32) attributes {noinline = false} {
  %cst = arith.constant dense<16> : tensor<8x1xi32>
  %c8_i32 = arith.constant 8 : i32
  %0 = tt.get_program_id x : i32
  %1 = arith.muli %0, %c8_i32 : i32
  %2 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
  %3 = tt.splat %1 : i32 -> tensor<8xi32>
  %4 = arith.addi %3, %2 : tensor<8xi32>
  %5 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i64> -> tensor<16x!tt.ptr<i64>>
  %7 = tt.addptr %6, %5 : tensor<16x!tt.ptr<i64>>, tensor<16xi32>
  %8 = tt.load %7 : tensor<16x!tt.ptr<i64>>
  %9 = tt.expand_dims %2 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %10 = tt.splat %arg3 : i32 -> tensor<8x1xi32>
  %11 = arith.muli %9, %10 : tensor<8x1xi32>
  %12 = tt.expand_dims %8 {axis = 0 : i32} : tensor<16xi64> -> tensor<1x16xi64>
  %13 = arith.extsi %11 : tensor<8x1xi32> to tensor<8x1xi64>
  %14 = tt.broadcast %13 : tensor<8x1xi64> -> tensor<8x16xi64>
  %15 = tt.broadcast %12 : tensor<1x16xi64> -> tensor<8x16xi64>
  %16 = arith.addi %14, %15 : tensor<8x16xi64>
  %17 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>>
  %18 = tt.addptr %17, %16 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi64>
  %19 = tt.load %18 : tensor<8x16x!tt.ptr<f32>>
  %20 = math.exp %19 : tensor<8x16xf32>
  %21 = tt.expand_dims %4 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %22 = arith.muli %21, %cst : tensor<8x1xi32>
  %23 = tt.expand_dims %5 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %24 = tt.broadcast %22 : tensor<8x1xi32> -> tensor<8x16xi32>
  %25 = tt.broadcast %23 : tensor<1x16xi32> -> tensor<8x16xi32>
  %26 = arith.addi %24, %25 : tensor<8x16xi32>
  %27 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>>
  %28 = tt.addptr %27, %26 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
  tt.store %28, %20 : tensor<8x16x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: tt.func public @triton_ldst_indirect_08_kernel(
// CHECK: memref.copy {{.*}} to memref<16xi64>
// CHECK: %[[ROW:.*]] = arith.muli {{.*}} : tensor<8x1xi32>
// CHECK: %[[EXT:.*]] = arith.extsi %[[ROW]] : tensor<8x1xi32> to tensor<8x1xi64>
// CHECK: %[[ROWS:.*]] = tt.broadcast %[[EXT]] {{.*}}tensor<8x16xi64>
// CHECK: %[[COLS:.*]] = tt.broadcast {{.*}}tensor<8x16xi64>
// CHECK: %[[ADDR:.*]] = arith.addi %[[ROWS]], %[[COLS]] : tensor<8x16xi64>
// CHECK: %[[VALUES:.*]] = func.call @triton_indirect_load(%arg2, %[[ADDR]])
// CHECK: %[[EXP:.*]] = math.exp %[[VALUES]] : tensor<8x16xf32>
// CHECK: %[[OUT:.*]] = arith.addi {{.*}} : tensor<8x16xi64>
// CHECK: func.call @triton_indirect_store(%arg0, %[[OUT]], %[[EXP]])
// CHECK: tt.return
tt.func public @triton_ldst_indirect_08_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i64>, %arg2: !tt.ptr<f32>, %arg3: i32) attributes {noinline = false} {
  %cst = arith.constant dense<32> : tensor<8x1xi32>
  %c8_i32 = arith.constant 8 : i32
  %0 = tt.get_program_id x : i32
  %1 = arith.muli %0, %c8_i32 : i32
  %2 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
  %3 = tt.splat %1 : i32 -> tensor<8xi32>
  %4 = arith.addi %3, %2 : tensor<8xi32>
  %5 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i64> -> tensor<16x!tt.ptr<i64>>
  %7 = tt.addptr %6, %5 : tensor<16x!tt.ptr<i64>>, tensor<16xi32>
  %8 = tt.load %7 : tensor<16x!tt.ptr<i64>>
  %9 = tt.expand_dims %2 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %10 = tt.splat %arg3 : i32 -> tensor<8x1xi32>
  %11 = arith.muli %9, %10 : tensor<8x1xi32>
  %12 = tt.expand_dims %8 {axis = 0 : i32} : tensor<16xi64> -> tensor<1x16xi64>
  %13 = arith.extsi %11 : tensor<8x1xi32> to tensor<8x1xi64>
  %14 = tt.broadcast %13 : tensor<8x1xi64> -> tensor<8x16xi64>
  %15 = tt.broadcast %12 : tensor<1x16xi64> -> tensor<8x16xi64>
  %16 = arith.addi %14, %15 : tensor<8x16xi64>
  %17 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>>
  %18 = tt.addptr %17, %16 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi64>
  %19 = tt.load %18 : tensor<8x16x!tt.ptr<f32>>
  %20 = math.exp %19 : tensor<8x16xf32>
  %21 = tt.expand_dims %4 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %22 = arith.muli %21, %cst : tensor<8x1xi32>
  %23 = arith.extsi %22 : tensor<8x1xi32> to tensor<8x1xi64>
  %24 = tt.broadcast %23 : tensor<8x1xi64> -> tensor<8x16xi64>
  %25 = arith.addi %24, %15 : tensor<8x16xi64>
  %26 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>>
  %27 = tt.addptr %26, %25 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi64>
  tt.store %27, %20 : tensor<8x16x!tt.ptr<f32>>
  tt.return
}
