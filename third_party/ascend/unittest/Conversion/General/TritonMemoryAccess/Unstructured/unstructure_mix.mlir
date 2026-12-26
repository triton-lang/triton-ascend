// RUN: triton-opt --triton-memory-access %s | FileCheck %s

// CHECK-LABEL: tt.func public @indirect_mix_kernel(
// CHECK: memref.copy {{.*}} to memref<16xi64>
// CHECK: arith.extsi {{.*}} : tensor<1x8xi32> to tensor<1x8xi64>
// CHECK: %[[SUM:.*]] = arith.addi {{.*}} : tensor<16x8xi64>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: scf.for %[[J:[^ ]+]] =
// CHECK: %[[OFF:.*]] = tensor.extract %[[SUM]][%[[I]], %[[J]]]
// CHECK: %[[IDX:.*]] = arith.index_cast %[[OFF]] : i64 to index
// CHECK: %[[P:.*]] = memref.reinterpret_cast %arg2 to offset: [%[[IDX]]]
// CHECK: %[[V:.*]] = memref.load %[[P]]
// CHECK: memref.store %[[V]], {{.*}}[%[[I]], %[[J]]]
// CHECK: %[[EXP:.*]] = math.exp
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %arg0 {{.*}} sizes: [8, 16], strides: [16, 1]
// CHECK: %[[OUT:.*]] = tt.trans %[[EXP]] {order = array<i32: 1, 0>}
// CHECK: bufferization.materialize_in_destination %[[OUT]] in writable %[[DST]]
// CHECK: tt.return
tt.func public @indirect_mix_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<16> : tensor<1x8xi32>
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
    %9 = tt.expand_dims %2 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %10 = tt.splat %arg3 : i32 -> tensor<1x8xi32>
    %11 = arith.muli %9, %10 : tensor<1x8xi32>
    %12 = tt.expand_dims %8 {axis = 1 : i32} : tensor<16xi64> -> tensor<16x1xi64>
    %13 = arith.extsi %11 : tensor<1x8xi32> to tensor<1x8xi64>
    %14 = tt.broadcast %13 : tensor<1x8xi64> -> tensor<16x8xi64>
    %15 = tt.broadcast %12 : tensor<16x1xi64> -> tensor<16x8xi64>
    %16 = arith.addi %14, %15 : tensor<16x8xi64>
    %17 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x8x!tt.ptr<f32>>
    %18 = tt.addptr %17, %16 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xi64>
    %19 = tt.load %18 : tensor<16x8x!tt.ptr<f32>>
    %20 = math.exp %19 : tensor<16x8xf32>
    %21 = tt.expand_dims %4 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %22 = arith.muli %21, %cst : tensor<1x8xi32>
    %23 = tt.expand_dims %5 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %24 = tt.broadcast %22 : tensor<1x8xi32> -> tensor<16x8xi32>
    %25 = tt.broadcast %23 : tensor<16x1xi32> -> tensor<16x8xi32>
    %26 = arith.addi %24, %25 : tensor<16x8xi32>
    %27 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x8x!tt.ptr<f32>>
    %28 = tt.addptr %27, %26 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xi32>
    tt.store %28, %20 : tensor<16x8x!tt.ptr<f32>>
    tt.return
}
