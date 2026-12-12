// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true compile-mode=simd' '--triton-to-linalg=global-kernel=false named-ops=True enable-nd2nz-on-vector=False compile-on-910-95=true' --split-input-file %s | FileCheck %s
// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' '--triton-to-linalg=global-kernel=false named-ops=True enable-nd2nz-on-vector=False compile-on-910-95=true' --split-input-file %s | FileCheck %s

// Dynamic pitches permit row copies along the contiguous dimension.
// Both modes preserve the active row and column counts.
// CHECK-LABEL: func.func @addptr_implicit_perm_load_2d(
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[SIXTYFOUR:.*]] = arith.constant 64 : index
// CHECK: %[[RCLAMP:.*]] = arith.minsi {{.*}}, %[[FOUR]] : index
// CHECK: %[[ROWS:.*]] = arith.maxsi %[[RCLAMP]], %[[ZERO]] : index
// CHECK: %[[CCLAMP:.*]] = arith.minsi {{.*}}, %[[SIXTYFOUR]] : index
// CHECK: %[[COLS:.*]] = arith.maxsi %[[CCLAMP]], %[[ZERO]] : index
// CHECK: arith.muli {{.*}} : tensor<1x64xi32>
// CHECK: %[[INPUT32:.*]] = arith.addi {{.*}} : tensor<4x64xi32>
// CHECK: %[[INPUT64:.*]] = arith.extsi %[[INPUT32]] : tensor<4x64xi32> to tensor<4x64xi64>
// CHECK: %[[BUFFER:.*]] = memref.alloc() : memref<4x64xf32>
// CHECK: linalg.fill {{.*}} outs(%[[BUFFER]] : memref<4x64xf32>)
// CHECK: scf.for %[[R:.*]] = %[[ZERO]] to %[[ROWS]] step
// CHECK: scf.for %[[C:.*]] = %[[ZERO]] to %[[COLS]] step
// CHECK: %[[ADDRESS:.*]] = tensor.extract %[[INPUT64]][%[[R]], %[[C]]]
// CHECK: %[[OFFSET:.*]] = arith.index_cast %[[ADDRESS]] : i64 to index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %arg2 to offset: [%[[OFFSET]]], sizes: [1], strides: [1]
// CHECK: %[[VALUE:.*]] = memref.load %[[VIEW]]
// CHECK: memref.store %[[VALUE]], %[[BUFFER]][%[[R]], %[[C]]]
// CHECK-NOT: linalg.transpose
// CHECK: arith.muli {{.*}} : tensor<4x1xi32>
// CHECK: %[[OUTPUT32:.*]] = arith.addi {{.*}} : tensor<4x64xi32>
// CHECK: %[[OUTPUT64:.*]] = arith.extsi %[[OUTPUT32]] : tensor<4x64xi32> to tensor<4x64xi64>
// CHECK: scf.for %[[R2:.*]] = %[[ZERO]] to %[[ROWS]] step
// CHECK: %[[WRITE:.*]] = arith.cmpi sgt, %[[COLS]], %[[ZERO]] : index
// CHECK: scf.if %[[WRITE]]
// CHECK: %[[ADDRESS2:.*]] = tensor.extract %[[OUTPUT64]][%[[R2]], %[[ZERO]]]
// CHECK: %[[OFFSET2:.*]] = arith.index_cast %[[ADDRESS2]] : i64 to index
// CHECK: %[[VIEW2:.*]] = memref.reinterpret_cast %arg3 to offset: [%[[OFFSET2]]], sizes: [%[[COLS]]], strides: [1]
// CHECK: %[[ROW2:.*]] = memref.subview %[[BUFFER]][%[[R2]], 0] [1, %[[COLS]]]
// CHECK: memref.copy %[[ROW2]], %[[VIEW2]]
// CHECK-NOT: linalg.transpose
// CHECK: return

// CHECK-LABEL: func.func @addptr_implicit_perm_store_2d(
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[SIXTYFOUR:.*]] = arith.constant 64 : index
// CHECK: %[[RCLAMP:.*]] = arith.minsi {{.*}}, %[[FOUR]] : index
// CHECK: %[[ROWS:.*]] = arith.maxsi %[[RCLAMP]], %[[ZERO]] : index
// CHECK: %[[CCLAMP:.*]] = arith.minsi {{.*}}, %[[SIXTYFOUR]] : index
// CHECK: %[[COLS:.*]] = arith.maxsi %[[CCLAMP]], %[[ZERO]] : index
// CHECK: arith.muli {{.*}} : tensor<4x1xi32>
// CHECK: %[[INPUT32:.*]] = arith.addi {{.*}} : tensor<4x64xi32>
// CHECK: %[[INPUT64:.*]] = arith.extsi %[[INPUT32]] : tensor<4x64xi32> to tensor<4x64xi64>
// CHECK: %[[BUFFER:.*]] = memref.alloc() : memref<4x64xf32>
// CHECK: linalg.fill {{.*}} outs(%[[BUFFER]] : memref<4x64xf32>)
// CHECK: scf.for %[[R:.*]] = %[[ZERO]] to %[[ROWS]] step
// CHECK: %[[READ:.*]] = arith.cmpi sgt, %[[COLS]], %[[ZERO]] : index
// CHECK: scf.if %[[READ]]
// CHECK: %[[ADDRESS:.*]] = tensor.extract %[[INPUT64]][%[[R]], %[[ZERO]]]
// CHECK: %[[OFFSET:.*]] = arith.index_cast %[[ADDRESS]] : i64 to index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %arg2 to offset: [%[[OFFSET]]], sizes: [%[[COLS]]], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview %[[BUFFER]][%[[R]], 0] [1, %[[COLS]]]
// CHECK: memref.copy %[[VIEW]], %[[ROW]]
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: %[[BASE64:.*]] = arith.addi {{.*}} : tensor<64x4xi64>
// CHECK: %[[OUTPUT64:.*]] = arith.addi %[[BASE64]], {{.*}} : tensor<64x4xi64>
// CHECK: %[[TRANS:.*]] = linalg.transpose ins(%[[TENSOR]] : tensor<4x64xf32>) {{.*}} permutation = [1, 0]
// CHECK: %[[LOCAL:.*]] = bufferization.to_memref %[[TRANS]] : memref<64x4xf32>
// CHECK: scf.for %[[R2:.*]] = %[[ZERO]] to %[[COLS]] step
// CHECK: %[[WRITE:.*]] = arith.cmpi sgt, %[[ROWS]], %[[ZERO]] : index
// CHECK: scf.if %[[WRITE]]
// CHECK: %[[ADDRESS2:.*]] = tensor.extract %[[OUTPUT64]][%[[R2]], %[[ZERO]]]
// CHECK: %[[OFFSET2:.*]] = arith.index_cast %[[ADDRESS2]] : i64 to index
// CHECK: %[[VIEW2:.*]] = memref.reinterpret_cast %arg3 to offset: [%[[OFFSET2]]], sizes: [%[[ROWS]]], strides: [1]
// CHECK: %[[ROW2:.*]] = memref.subview %[[LOCAL]][%[[R2]], 0] [1, %[[ROWS]]]
// CHECK: memref.copy %[[ROW2]], %[[VIEW2]]
// CHECK: return

// This block load has no boundaryCheck; only its output store is masked.
// CHECK-LABEL: func.func @make_tensor_ptr_implicit_perm_load_2d(
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[SIXTYFOUR:.*]] = arith.constant 64 : index
// CHECK: %[[RCLAMP:.*]] = arith.minsi {{.*}}, %[[FOUR]] : index
// CHECK: %[[ROWS:.*]] = arith.maxsi %[[RCLAMP]], %[[ZERO]] : index
// CHECK: %[[CCLAMP:.*]] = arith.minsi {{.*}}, %[[SIXTYFOUR]] : index
// CHECK: %[[COLS:.*]] = arith.maxsi %[[CCLAMP]], %[[ZERO]] : index
// CHECK: %[[STRIDE:.*]] = arith.index_cast %arg6 : i32 to index
// CHECK: %[[COLUMNBASE:.*]] = arith.muli {{.*}}, %[[STRIDE]] : index
// CHECK: %[[BASE:.*]] = arith.addi {{.*}}, %[[COLUMNBASE]] : index
// CHECK: %[[BUFFER:.*]] = memref.alloc() : memref<4x64xf32>
// CHECK: scf.for %[[R:.*]] = %[[ZERO]] to %[[FOUR]] step
// CHECK: scf.for %[[C:.*]] = %[[ZERO]] to %[[SIXTYFOUR]] step
// CHECK: %[[ROWADDR:.*]] = arith.addi %[[BASE]], %[[R]] : index
// CHECK: %[[COLADDR:.*]] = arith.muli %[[C]], %[[STRIDE]] : index
// CHECK: %[[ADDR:.*]] = arith.addi %[[ROWADDR]], %[[COLADDR]] : index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %arg2 to offset: [%[[ADDR]]], sizes: [1], strides: [1]
// CHECK: %[[VALUE:.*]] = memref.load %[[VIEW]]
// CHECK: memref.store %[[VALUE]], %[[BUFFER]][%[[R]], %[[C]]]
// CHECK: %[[OUTPUT32:.*]] = arith.addi {{.*}} : tensor<4x64xi32>
// CHECK: %[[OUTPUT64:.*]] = arith.extsi %[[OUTPUT32]] : tensor<4x64xi32> to tensor<4x64xi64>
// CHECK: scf.for %[[R2:.*]] = %[[ZERO]] to %[[ROWS]] step
// CHECK: %[[WRITE:.*]] = arith.cmpi sgt, %[[COLS]], %[[ZERO]] : index
// CHECK: scf.if %[[WRITE]]
// CHECK: %[[ADDRESS2:.*]] = tensor.extract %[[OUTPUT64]][%[[R2]], %[[ZERO]]]
// CHECK: %[[OFFSET2:.*]] = arith.index_cast %[[ADDRESS2]] : i64 to index
// CHECK: %[[VIEW2:.*]] = memref.reinterpret_cast %arg3 to offset: [%[[OFFSET2]]], sizes: [%[[COLS]]], strides: [1]
// CHECK: %[[ROW2:.*]] = memref.subview %[[BUFFER]][%[[R2]], 0] [1, %[[COLS]]]
// CHECK: memref.copy %[[ROW2]], %[[VIEW2]]
// CHECK-NOT: linalg.transpose
// CHECK: return

// Transposing the block descriptor swaps both value axes and boundary axes.
// CHECK-LABEL: func.func @make_tensor_ptr_implicit_perm_store_2d(
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[SIXTYFOUR:.*]] = arith.constant 64 : index
// CHECK: %[[RCLAMP:.*]] = arith.minsi {{.*}}, %[[FOUR]] : index
// CHECK: %[[ROWS:.*]] = arith.maxsi %[[RCLAMP]], %[[ZERO]] : index
// CHECK: %[[CCLAMP:.*]] = arith.minsi {{.*}}, %[[SIXTYFOUR]] : index
// CHECK: %[[COLS:.*]] = arith.maxsi %[[CCLAMP]], %[[ZERO]] : index
// CHECK: %[[INPUT32:.*]] = arith.addi {{.*}} : tensor<4x64xi32>
// CHECK: %[[INPUT64:.*]] = arith.extsi %[[INPUT32]] : tensor<4x64xi32> to tensor<4x64xi64>
// CHECK: %[[BUFFER:.*]] = memref.alloc() : memref<4x64xf32>
// CHECK: linalg.fill {{.*}} outs(%[[BUFFER]] : memref<4x64xf32>)
// CHECK: scf.for %[[R:.*]] = %[[ZERO]] to %[[ROWS]] step
// CHECK: %[[READ:.*]] = arith.cmpi sgt, %[[COLS]], %[[ZERO]] : index
// CHECK: scf.if %[[READ]]
// CHECK: %[[ADDRESS:.*]] = tensor.extract %[[INPUT64]][%[[R]], %[[ZERO]]]
// CHECK: %[[OFFSET:.*]] = arith.index_cast %[[ADDRESS]] : i64 to index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %arg2 to offset: [%[[OFFSET]]], sizes: [%[[COLS]]], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview %[[BUFFER]][%[[R]], 0] [1, %[[COLS]]]
// CHECK: memref.copy %[[VIEW]], %[[ROW]]
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: %[[STRIDE:.*]] = arith.index_cast %arg7 : i32 to index
// CHECK: %[[COLUMNBASE:.*]] = arith.muli {{.*}}, %[[STRIDE]] : index
// CHECK: %[[BASE:.*]] = arith.addi %[[COLUMNBASE]], {{.*}} : index
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<64x4xf32>
// CHECK: %[[TRANS:.*]] = linalg.transpose ins(%[[TENSOR]] : tensor<4x64xf32>) outs(%[[EMPTY]] : tensor<64x4xf32>) permutation = [1, 0]
// CHECK: %[[CSTART:.*]] = arith.minsi {{.*}}, %[[SIXTYFOUR]] : index
// CHECK: %[[CEND:.*]] = arith.minsi {{.*}}, %[[SIXTYFOUR]] : index
// CHECK: %[[CRAW:.*]] = arith.subi %[[CEND]], %[[CSTART]] : index
// CHECK: %[[CCOUNT:.*]] = arith.maxsi %[[CRAW]], %[[ZERO]] : index
// CHECK: %[[RSTART:.*]] = arith.minsi {{.*}}, %[[FOUR]] : index
// CHECK: %[[REND:.*]] = arith.minsi {{.*}}, %[[FOUR]] : index
// CHECK: %[[RRAW:.*]] = arith.subi %[[REND]], %[[RSTART]] : index
// CHECK: %[[RCOUNT:.*]] = arith.maxsi %[[RRAW]], %[[ZERO]] : index
// CHECK: %[[LOCAL:.*]] = bufferization.to_memref %[[TRANS]] : memref<64x4xf32>
// CHECK: %[[STOP:.*]] = arith.addi %[[CSTART]], %[[CCOUNT]] : index
// CHECK: scf.for %[[C:.*]] = %[[CSTART]] to %[[STOP]] step
// CHECK: %[[NONEMPTY:.*]] = arith.cmpi sgt, %[[RCOUNT]], %[[ZERO]] : index
// CHECK: scf.if %[[NONEMPTY]] {
// CHECK: %[[DELTA:.*]] = arith.muli %[[C]], %[[STRIDE]] : index
// CHECK: %[[ROWADDR:.*]] = arith.addi %[[BASE]], %[[DELTA]] : index
// CHECK: %[[ADDR:.*]] = arith.addi %[[ROWADDR]], %[[RSTART]] : index
// CHECK: %[[GM:.*]] = memref.reinterpret_cast %arg3 to offset: [%[[ADDR]]], sizes: [%[[RCOUNT]]], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview %[[LOCAL]][%[[C]], %[[RSTART]]] [1, %[[RCOUNT]]] [1, 1]
// CHECK: memref.copy %[[ROW]], %[[GM]]
// CHECK: return

// addptr load implicit permutation
module {
  tt.func public @addptr_implicit_perm_load_2d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<4x64xf32>
    %c64_i32 = arith.constant 64 : i32
    %c4_i32 = arith.constant 4 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c4_i32 : i32
    %2 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %4 = tt.splat %1 : i32 -> tensor<4x1xi32>
    %5 = arith.addi %4, %3 : tensor<4x1xi32>
    %6 = tt.get_program_id y : i32
    %7 = arith.muli %6, %c64_i32 : i32
    %8 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %9 = tt.expand_dims %8 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %10 = tt.splat %7 : i32 -> tensor<1x64xi32>
    %11 = arith.addi %10, %9 : tensor<1x64xi32>
    %12 = tt.splat %arg3 : i32 -> tensor<4x1xi32>
    %13 = arith.cmpi slt, %5, %12 : tensor<4x1xi32>
    %14 = tt.splat %arg2 : i32 -> tensor<1x64xi32>
    %15 = arith.cmpi slt, %11, %14 : tensor<1x64xi32>
    %16 = tt.broadcast %13 : tensor<4x1xi1> -> tensor<4x64xi1>
    %17 = tt.broadcast %15 : tensor<1x64xi1> -> tensor<4x64xi1>
    %18 = arith.andi %16, %17 : tensor<4x64xi1>
    %19 = tt.splat %arg4 : i32 -> tensor<1x64xi32>
    %20 = arith.muli %11, %19 : tensor<1x64xi32>
    %21 = tt.broadcast %5 : tensor<4x1xi32> -> tensor<4x64xi32>
    %22 = tt.broadcast %20 : tensor<1x64xi32> -> tensor<4x64xi32>
    %23 = arith.addi %21, %22 : tensor<4x64xi32>
    %24 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x64x!tt.ptr<f32>>
    %25 = tt.addptr %24, %23 : tensor<4x64x!tt.ptr<f32>>, tensor<4x64xi32>
    %26 = tt.load %25, %18, %cst : tensor<4x64x!tt.ptr<f32>>
    %27 = tt.splat %arg5 : i32 -> tensor<4x1xi32>
    %28 = arith.muli %5, %27 : tensor<4x1xi32>
    %29 = tt.broadcast %28 : tensor<4x1xi32> -> tensor<4x64xi32>
    %30 = tt.broadcast %11 : tensor<1x64xi32> -> tensor<4x64xi32>
    %31 = arith.addi %29, %30 : tensor<4x64xi32>
    %32 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x64x!tt.ptr<f32>>
    %33 = tt.addptr %32, %31 : tensor<4x64x!tt.ptr<f32>>, tensor<4x64xi32>
    tt.store %33, %26, %18 : tensor<4x64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// addptr store implicit permutation
module {
  tt.func public @addptr_implicit_perm_store_2d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<4x64xf32>
    %c64_i32 = arith.constant 64 : i32
    %c4_i32 = arith.constant 4 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c4_i32 : i32
    %2 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %4 = tt.splat %1 : i32 -> tensor<4x1xi32>
    %5 = arith.addi %4, %3 : tensor<4x1xi32>
    %6 = tt.get_program_id y : i32
    %7 = arith.muli %6, %c64_i32 : i32
    %8 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %9 = tt.expand_dims %8 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %10 = tt.splat %7 : i32 -> tensor<1x64xi32>
    %11 = arith.addi %10, %9 : tensor<1x64xi32>
    %12 = tt.splat %arg3 : i32 -> tensor<4x1xi32>
    %13 = arith.cmpi slt, %5, %12 : tensor<4x1xi32>
    %14 = tt.splat %arg2 : i32 -> tensor<1x64xi32>
    %15 = arith.cmpi slt, %11, %14 : tensor<1x64xi32>
    %16 = tt.broadcast %13 : tensor<4x1xi1> -> tensor<4x64xi1>
    %17 = tt.broadcast %15 : tensor<1x64xi1> -> tensor<4x64xi1>
    %18 = arith.andi %16, %17 : tensor<4x64xi1>
    %19 = tt.splat %arg4 : i32 -> tensor<4x1xi32>
    %20 = arith.muli %5, %19 : tensor<4x1xi32>
    %21 = tt.broadcast %20 : tensor<4x1xi32> -> tensor<4x64xi32>
    %22 = tt.broadcast %11 : tensor<1x64xi32> -> tensor<4x64xi32>
    %23 = arith.addi %21, %22 : tensor<4x64xi32>
    %24 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x64x!tt.ptr<f32>>
    %25 = tt.addptr %24, %23 : tensor<4x64x!tt.ptr<f32>>, tensor<4x64xi32>
    %26 = tt.load %25, %18, %cst : tensor<4x64x!tt.ptr<f32>>
    %27 = tt.splat %arg5 : i32 -> tensor<1x64xi32>
    %28 = arith.muli %11, %27 : tensor<1x64xi32>
    %29 = tt.broadcast %5 : tensor<4x1xi32> -> tensor<4x64xi32>
    %30 = tt.broadcast %28 : tensor<1x64xi32> -> tensor<4x64xi32>
    %31 = arith.addi %29, %30 : tensor<4x64xi32>
    %32 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x64x!tt.ptr<f32>>
    %33 = tt.addptr %32, %31 : tensor<4x64x!tt.ptr<f32>>, tensor<4x64xi32>
    tt.store %33, %26, %18 : tensor<4x64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// make_tensor_ptr load implicit permutation
module {
  tt.func public @make_tensor_ptr_implicit_perm_load_2d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c1_i64 = arith.constant 1 : i64
    %c4_i32 = arith.constant 4 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id y : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.get_program_id x : i32
    %3 = arith.muli %2, %c4_i32 : i32
    %4 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %5 = tt.expand_dims %4 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %6 = tt.splat %1 : i32 -> tensor<1x64xi32>
    %7 = arith.addi %6, %5 : tensor<1x64xi32>
    %8 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %9 = tt.expand_dims %8 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %10 = tt.splat %3 : i32 -> tensor<4x1xi32>
    %11 = arith.addi %10, %9 : tensor<4x1xi32>
    %12 = tt.splat %arg3 : i32 -> tensor<4x1xi32>
    %13 = arith.cmpi slt, %11, %12 : tensor<4x1xi32>
    %14 = tt.splat %arg2 : i32 -> tensor<1x64xi32>
    %15 = arith.cmpi slt, %7, %14 : tensor<1x64xi32>
    %16 = tt.broadcast %13 : tensor<4x1xi1> -> tensor<4x64xi1>
    %17 = tt.broadcast %15 : tensor<1x64xi1> -> tensor<4x64xi1>
    %18 = arith.andi %16, %17 : tensor<4x64xi1>
    %19 = arith.extsi %arg3 : i32 to i64
    %20 = arith.extsi %arg2 : i32 to i64
    %21 = arith.extsi %arg4 : i32 to i64
    %22 = tt.make_tensor_ptr %arg0, [%19, %20], [%c1_i64, %21], [%3, %1] {order = array<i32: 0, 1>} : <tensor<4x64xf32>>
    %23 = tt.load %22 : !tt.ptr<tensor<4x64xf32>>
    %24 = tt.splat %arg5 : i32 -> tensor<4x1xi32>
    %25 = arith.muli %11, %24 : tensor<4x1xi32>
    %26 = tt.broadcast %25 : tensor<4x1xi32> -> tensor<4x64xi32>
    %27 = tt.broadcast %7 : tensor<1x64xi32> -> tensor<4x64xi32>
    %28 = arith.addi %26, %27 : tensor<4x64xi32>
    %29 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x64x!tt.ptr<f32>>
    %30 = tt.addptr %29, %28 : tensor<4x64x!tt.ptr<f32>>, tensor<4x64xi32>
    tt.store %30, %23, %18 : tensor<4x64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// make_tensor_ptr store implicit permutation
module {
  tt.func public @make_tensor_ptr_implicit_perm_store_2d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<4x64xf32>
    %c4_i32 = arith.constant 4 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id y : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.get_program_id x : i32
    %3 = arith.muli %2, %c4_i32 : i32
    %4 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %5 = tt.expand_dims %4 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %6 = tt.splat %1 : i32 -> tensor<1x64xi32>
    %7 = arith.addi %6, %5 : tensor<1x64xi32>
    %8 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %9 = tt.expand_dims %8 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %10 = tt.splat %3 : i32 -> tensor<4x1xi32>
    %11 = arith.addi %10, %9 : tensor<4x1xi32>
    %12 = tt.splat %arg3 : i32 -> tensor<4x1xi32>
    %13 = arith.cmpi slt, %11, %12 : tensor<4x1xi32>
    %14 = tt.splat %arg2 : i32 -> tensor<1x64xi32>
    %15 = arith.cmpi slt, %7, %14 : tensor<1x64xi32>
    %16 = tt.broadcast %13 : tensor<4x1xi1> -> tensor<4x64xi1>
    %17 = tt.broadcast %15 : tensor<1x64xi1> -> tensor<4x64xi1>
    %18 = arith.andi %16, %17 : tensor<4x64xi1>
    %19 = tt.splat %arg4 : i32 -> tensor<4x1xi32>
    %20 = arith.muli %11, %19 : tensor<4x1xi32>
    %21 = tt.broadcast %20 : tensor<4x1xi32> -> tensor<4x64xi32>
    %22 = tt.broadcast %7 : tensor<1x64xi32> -> tensor<4x64xi32>
    %23 = arith.addi %21, %22 : tensor<4x64xi32>
    %24 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x64x!tt.ptr<f32>>
    %25 = tt.addptr %24, %23 : tensor<4x64x!tt.ptr<f32>>, tensor<4x64xi32>
    %26 = tt.load %25, %18, %cst : tensor<4x64x!tt.ptr<f32>>
    %27 = arith.extsi %arg3 : i32 to i64
    %28 = arith.extsi %arg2 : i32 to i64
    %29 = arith.extsi %arg5 : i32 to i64
    %30 = tt.make_tensor_ptr %arg1, [%27, %28], [%c1_i64, %29], [%3, %1] {order = array<i32: 0, 1>} : <tensor<4x64xf32>>
    tt.store %30, %26 {boundaryCheck = array<i32: 0, 1>} : !tt.ptr<tensor<4x64xf32>>
    tt.return
  }
}
