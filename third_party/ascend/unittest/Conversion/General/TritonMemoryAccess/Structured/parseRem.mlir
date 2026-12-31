// RUN: triton-opt --triton-memory-access --split-input-file %s | FileCheck %s

tt.func public @kernel_with_rem_safe(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
  %cst = arith.constant dense<0.000000e+00> : tensor<256xf32>
  %cst_0 = arith.constant dense<1024> : tensor<256xi32>
  %c256_i32 = arith.constant 256 : i32
  %cst_1 = arith.constant dense<64> : tensor<256xi32>
  %cst_2 = arith.constant dense<128> : tensor<256xi32>
  %0 = tt.get_program_id x : i32
  %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
  %2 = arith.remsi %1, %cst_2 : tensor<256xi32>
  %3 = arith.cmpi slt, %2, %cst_1 : tensor<256xi32>
  %4 = arith.muli %0, %c256_i32 : i32
  %5 = tt.splat %4 : i32 -> tensor<256xi32>
  %6 = arith.addi %5, %1 : tensor<256xi32>
  %7 = arith.cmpi slt, %6, %cst_0 : tensor<256xi32>
  %8 = arith.andi %3, %7 : tensor<256xi1>
  %9 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
  %10 = tt.addptr %9, %2 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
  %11 = tt.load %10, %8, %cst : tensor<256x!tt.ptr<f32>>
  %12 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
  %13 = tt.addptr %12, %1 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
  tt.store %13, %11, %8 : tensor<256x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: tt.func public @kernel_with_rem_safe(
// CHECK-DAG: %[[OTHER:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[PERIOD:.*]] = arith.constant dense<128> : tensor<256xi32>
// CHECK-DAG: %[[HALF:.*]] = arith.constant dense<64> : tensor<256xi32>
// CHECK-DAG: %[[LIMIT:.*]] = arith.constant 1024 : index
// CHECK-DAG: %[[TILE_SIZE:.*]] = arith.constant 256 : index
// CHECK: %[[LANES:.*]] = tt.make_range {end = 256 : i32, start = 0 : i32}
// CHECK: %[[REM:.*]] = arith.remsi %[[LANES]], %[[PERIOD]]
// CHECK: %[[FIRST:.*]] = arith.cmpi slt, %[[REM]], %[[HALF]]
// CHECK: %[[ORIGIN:.*]] = arith.index_cast {{.*}} : i32 to index
// CHECK: %[[TILE_END:.*]] = arith.addi %[[ORIGIN]], %[[TILE_SIZE]] : index
// CHECK: %[[UPPER:.*]] = arith.maxsi %[[ORIGIN]], %[[LIMIT]] : index
// CHECK: %[[END:.*]] = arith.minsi %[[TILE_END]], %[[UPPER]] : index
// CHECK: %[[COUNT:.*]] = arith.subi %[[END]], %[[ORIGIN]] : index
// CHECK: %[[SRC_OFF:.*]] = arith.extsi %[[REM]] : tensor<256xi32> to tensor<256xi64>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<256xf32>
// CHECK: linalg.fill ins(%[[OTHER]] : f32) outs(%[[TMP]] : memref<256xf32>)
// CHECK: scf.for %[[R:[^ ]+]] = {{.*}} to %[[COUNT]] step
// CHECK: %[[READ_MASK:.*]] = tensor.extract %[[FIRST]][%[[R]]]
// CHECK: %[[R_OFF:.*]] = tensor.extract %[[SRC_OFF]][%[[R]]]
// CHECK: %[[SRC_IDX:.*]] = arith.index_cast %[[R_OFF]] : i64 to index
// CHECK: %[[VAL:.*]] = scf.if %[[READ_MASK]] -> (f32)
// CHECK: %[[SRC_VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [%[[SRC_IDX]]]
// CHECK: %[[V:.*]] = memref.load %[[SRC_VIEW]]
// CHECK: scf.yield %[[V]] : f32
// CHECK: } else {
// CHECK: scf.yield %[[OTHER]] : f32
// CHECK: memref.store %[[VAL]], %[[TMP]][%[[R]]]
// CHECK: %[[READS:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: %[[DST_OFF:.*]] = arith.extsi %[[LANES]] : tensor<256xi32> to tensor<256xi64>
// CHECK: scf.for %[[W:[^ ]+]] = {{.*}} to %[[COUNT]] step
// CHECK: %[[WRITE_MASK:.*]] = tensor.extract %[[FIRST]][%[[W]]]
// CHECK: %[[W_OFF:.*]] = tensor.extract %[[DST_OFF]][%[[W]]]
// CHECK: %[[DST_IDX:.*]] = arith.index_cast %[[W_OFF]] : i64 to index
// CHECK: scf.if %[[WRITE_MASK]] {
// CHECK: %[[OUT:.*]] = tensor.extract %[[READS]][%[[W]]]
// CHECK: %[[DST_VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [%[[DST_IDX]]]
// CHECK: memref.store %[[OUT]], %[[STAGING:[a-zA-Z0-9_]+]][
// CHECK-NEXT: memref.copy %[[STAGING]], %[[DST_VIEW]]


// -----


tt.func public @test_remsi_with_broadcast(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<2x2xf32> {
  %c0_f32 = arith.constant dense<0.000000e+00> : tensor<2x2xf32>
  %c4 = arith.constant dense<4> : tensor<2x2xi32>
  %0 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
  %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
  %2 = tt.broadcast %1 : tensor<1x2xi32> -> tensor<2x2xi32>
  %3 = arith.remsi %2, %c4 : tensor<2x2xi32>
  %4 = arith.trunci %3 : tensor<2x2xi32> to tensor<2x2xi1>
  %ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x2x!tt.ptr<f32>>
  %vals = tt.load %ptrs, %4, %c0_f32 : tensor<2x2x!tt.ptr<f32>>
  tt.return %vals : tensor<2x2xf32>
}

// CHECK-LABEL: tt.func public @test_remsi_with_broadcast(
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[MOD:.*]] = arith.constant dense<4> : tensor<2x2xi32>
// CHECK: %[[R:.*]] = tt.make_range {end = 2 : i32, start = 0 : i32}
// CHECK: %[[E:.*]] = tt.expand_dims %[[R]] {axis = 0 : i32}
// CHECK: %[[B:.*]] = tt.broadcast %[[E]] : tensor<1x2xi32> -> tensor<2x2xi32>
// CHECK: %[[REM:.*]] = arith.remsi %[[B]], %[[MOD]]
// CHECK: %[[MASK:.*]] = arith.trunci %[[REM]] : tensor<2x2xi32> to tensor<2x2xi1>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<2x2xf32>
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: scf.for %[[J:[^ ]+]] =
// CHECK: %[[BIT:.*]] = tensor.extract %[[MASK]][%[[I]], %[[J]]]
// CHECK: %[[V:.*]] = scf.if %[[BIT]] -> (f32)
// CHECK: %[[P:.*]] = memref.reinterpret_cast {{.*}} to offset: [%[[C0]]], sizes: [1], strides: [1]
// CHECK: %[[READ:.*]] = memref.load %[[P]][%[[C0]]]
// CHECK: scf.yield %[[READ]] : f32
// CHECK: } else {
// CHECK: scf.yield %[[ZERO]] : f32
// CHECK: memref.store %[[V]], %[[TMP]][%[[I]], %[[J]]]
// CHECK: %[[RESULT:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: tt.return %[[RESULT]] : tensor<2x2xf32>
