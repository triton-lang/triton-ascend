// RUN: triton-opt %s --triton-memory-access --bubble-up-operation --triton-to-linalg --canonicalize --cse --verify-each | FileCheck %s --implicit-check-not='!tt.ptr' --implicit-check-not=unrealized_conversion_cast

// Both load paths must use the memref materialized from public pointer facts.
// Adjacent complementary reads cover the entire widened transfer.
// CHECK-LABEL: func.func @unmasked_pair
// CHECK: memref.reinterpret_cast {{.*}} to offset: [64], sizes: [32], strides: [1]
// CHECK: tensor.extract_slice {{.*}}[0] [16] [2]
// CHECK: tensor.extract_slice {{.*}}[1] [16] [2]
// CHECK: return
module {
  tt.func public @unmasked_pair(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %two = arith.constant dense<2> : tensor<16xi32>
    %bias = arith.constant dense<64> : tensor<16xi32>
    %one = arith.constant dense<1> : tensor<16xi32>
    %half = arith.constant dense<16> : tensor<16xi32>
    %step = arith.muli %r, %two : tensor<16xi32>
    %offset = arith.addi %step, %bias : tensor<16xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %even = tt.addptr %s, %offset : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %odd = tt.addptr %even, %one : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %x = tt.load %even : tensor<16x!tt.ptr<f32>>
    %y = tt.load %odd : tensor<16x!tt.ptr<f32>>
    %out0 = tt.addptr %d, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %out1 = tt.addptr %out0, %half : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %out0, %x : tensor<16x!tt.ptr<f32>>
    tt.store %out1, %y : tensor<16x!tt.ptr<f32>>
    tt.return
  }

  // The mask limits rows while covering the entire interleaved last axis.
  // CHECK-LABEL: func.func @masked_odd_rows
  // CHECK: %[[ODD:.*]] = memref.reinterpret_cast {{.*}} to offset: [1], sizes: [4, 8], strides: [16, 2]
  // CHECK: %[[SRC:.*]] = memref.subview %[[ODD]][0, 0] [%{{.*}}, 8]
  // CHECK: memref.copy %[[SRC]]
  // CHECK: return
  tt.func public @masked_odd_rows(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %n: i32) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %width = arith.constant dense<16> : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<8xi32>
    %one = arith.constant dense<1> : tensor<4x8xi32>
    %zero = arith.constant dense<0.0> : tensor<4x8xf32>
    %row = arith.muli %r, %width : tensor<4xi32>
    %col = arith.muli %c, %two : tensor<8xi32>
    %re = tt.expand_dims %row {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %ce = tt.expand_dims %col {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rb = tt.broadcast %re : tensor<4x1xi32> -> tensor<4x8xi32>
    %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<4x8xi32>
    %even = arith.addi %rb, %cb : tensor<4x8xi32>
    %offset = arith.addi %even, %one : tensor<4x8xi32>
    %limit = tt.splat %n : i32 -> tensor<4xi32>
    %valid = arith.cmpi slt, %r, %limit : tensor<4xi32>
    %me = tt.expand_dims %valid {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %mask = tt.broadcast %me : tensor<4x1xi1> -> tensor<4x8xi1>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %sp = tt.addptr %s, %offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %dp = tt.addptr %d, %offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %value = tt.load %sp, %mask, %zero : tensor<4x8x!tt.ptr<f32>>
    tt.store %dp, %value, %mask : tensor<4x8x!tt.ptr<f32>>
    tt.return
  }

  // Legacy extraction places the reads in separate loops. Neither row copy
  // may access its neighboring lane without a complementary read in that loop.
  // CHECK-LABEL: func.func @discrete_pair
  // row*24 is only 8-aligned. The even column offset can wrap i32
  // within the row; the odd pointer adds one after sign extension.
  // CHECK: %[[IDS:.*]] = bufferization.to_tensor {{.*}} : memref<4xi32>
  // CHECK: %[[EVENS:.*]] = memref.alloc() : memref<4x8xf32>
  // CHECK: scf.for %[[R:.*]] = %c0 to %c4 step %c1
  // CHECK: scf.for %[[C:.*]] = %c0 to %c8 step %c1
  // CHECK: %[[ROW:.*]] = tensor.extract %[[IDS]][%[[R]]]
  // CHECK: %[[ROWOFF:.*]] = arith.muli %[[ROW]], %c24_i32 : i32
  // CHECK: %[[COL:.*]] = arith.index_cast %[[C]] : index to i32
  // CHECK: %[[COLOFF:.*]] = arith.muli %[[COL]], %c2_i32 : i32
  // CHECK: %[[EVEN:.*]] = arith.addi %[[ROWOFF]], %[[COLOFF]] : i32
  // CHECK: %[[OFF:.*]] = arith.index_cast %[[EVEN]] : i32 to index
  // CHECK: %[[SRC:.*]] = memref.reinterpret_cast %arg3 to offset: [%[[OFF]]], sizes: [1], strides: [1]
  // CHECK: %[[VAL:.*]] = memref.load %[[SRC]][%c0]
  // CHECK: memref.store %[[VAL]], %[[EVENS]][%[[R]], %[[C]]]
  // CHECK: %[[EVEN_TILE:.*]] = bufferization.to_tensor %[[EVENS]]
  // CHECK: %[[ODDS:.*]] = memref.alloc() : memref<4x8xf32>
  // CHECK: scf.for %[[R:.*]] = %c0 to %c4 step %c1
  // CHECK: scf.for %[[C:.*]] = %c0 to %c8 step %c1
  // CHECK: %[[ROW:.*]] = tensor.extract %[[IDS]][%[[R]]]
  // CHECK: %[[ROWOFF:.*]] = arith.muli %[[ROW]], %c24_i32 : i32
  // CHECK: %[[COL:.*]] = arith.index_cast %[[C]] : index to i32
  // CHECK: %[[COLOFF:.*]] = arith.muli %[[COL]], %c2_i32 : i32
  // CHECK: %[[EVEN:.*]] = arith.addi %[[ROWOFF]], %[[COLOFF]] : i32
  // CHECK: %[[WIDE:.*]] = arith.extsi %[[EVEN]] : i32 to i64
  // CHECK: %[[ODD:.*]] = arith.addi %[[WIDE]], %c1_i64 : i64
  // CHECK: %[[OFF:.*]] = arith.index_cast %[[ODD]] : i64 to index
  // CHECK: %[[SRC:.*]] = memref.reinterpret_cast %arg3 to offset: [%[[OFF]]], sizes: [1], strides: [1]
  // CHECK: %[[VAL:.*]] = memref.load %[[SRC]][%c0]
  // CHECK: memref.store %[[VAL]], %[[ODDS]][%[[R]], %[[C]]]
  // CHECK: %[[ODD_TILE:.*]] = bufferization.to_tensor %[[ODDS]]
  // CHECK: %[[EVEN_DST:.*]] = memref.reinterpret_cast %arg4 to offset: [0], sizes: [4, 8], strides: [16, 1]
  // CHECK: %[[ODD_DST:.*]] = memref.reinterpret_cast %arg4 to offset: [8], sizes: [4, 8], strides: [16, 1]
  // CHECK: bufferization.materialize_in_destination %[[EVEN_TILE]] in writable %[[EVEN_DST]]
  // CHECK: bufferization.materialize_in_destination %[[ODD_TILE]] in writable %[[ODD_DST]]
  tt.func public @discrete_pair(%indices: !tt.ptr<i32>, %src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %row_width = arith.constant dense<24> : tensor<4xi32>
    %out_width = arith.constant dense<16> : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<8xi32>
    %one = arith.constant dense<1> : tensor<4x8xi32>
    %half = arith.constant dense<8> : tensor<4x8xi32>
    %ib = tt.splat %indices : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %rows = tt.load %ip : tensor<4x!tt.ptr<i32>>
    %row = arith.muli %rows, %row_width : tensor<4xi32>
    %col = arith.muli %c, %two : tensor<8xi32>
    %re = tt.expand_dims %row {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %ce = tt.expand_dims %col {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rb = tt.broadcast %re : tensor<4x1xi32> -> tensor<4x8xi32>
    %cb = tt.broadcast %ce : tensor<1x8xi32> -> tensor<4x8xi32>
    %offset = arith.addi %rb, %cb : tensor<4x8xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %even = tt.addptr %s, %offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %odd = tt.addptr %even, %one : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %x = tt.load %even : tensor<4x8x!tt.ptr<f32>>
    %y = tt.load %odd : tensor<4x8x!tt.ptr<f32>>
    %out_row = arith.muli %r, %out_width : tensor<4xi32>
    %ore = tt.expand_dims %out_row {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %oce = tt.expand_dims %c {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %orb = tt.broadcast %ore : tensor<4x1xi32> -> tensor<4x8xi32>
    %ocb = tt.broadcast %oce : tensor<1x8xi32> -> tensor<4x8xi32>
    %out_offset = arith.addi %orb, %ocb : tensor<4x8xi32>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %out0 = tt.addptr %d, %out_offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %out1 = tt.addptr %out0, %half : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    tt.store %out0, %x : tensor<4x8x!tt.ptr<f32>>
    tt.store %out1, %y : tensor<4x8x!tt.ptr<f32>>
    tt.return
  }
}
