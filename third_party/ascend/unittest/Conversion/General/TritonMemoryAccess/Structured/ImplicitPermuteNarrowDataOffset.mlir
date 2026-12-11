// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true' --verify-each --split-input-file %s | FileCheck %s

// Keep the input multiplication width, including narrow integer wraparound.
// CHECK-LABEL: tt.func public @i8_mul_before_extend(
// CHECK: %[[SCALED:.*]] = arith.muli {{.*}} : tensor<1x16xi8>
// CHECK: arith.extsi %[[SCALED]] : tensor<1x16xi8> to tensor<1x16xi64>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<16x32xf32>
// CHECK: %[[GM:.*]] = memref.reinterpret_cast {{.*}} to offset: [%{{.*}}], sizes: [32], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview %[[TMP]]{{.*}}[1, 32] [1, 1]
// CHECK: memref.copy %[[GM]], %[[ROW]]
// CHECK: %[[LOAD:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<16x32xf32>
// CHECK: %[[T:.*]] = tt.trans %[[LOAD]] {implicit_load_permute, order = array<i32: 1, 0>} : tensor<16x32xf32> -> tensor<32x16xf32>
// CHECK: tt.return %[[T]] : tensor<32x16xf32>
module {
  tt.func public @i8_mul_before_extend(%base: !tt.ptr<f32>, %idx: !tt.ptr<i8>) -> tensor<32x16xf32> {
    %n = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %d = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %idxvec = tt.splat %idx : !tt.ptr<i8> -> tensor<16x!tt.ptr<i8>>
    %idxptr = tt.addptr %idxvec, %n : tensor<16x!tt.ptr<i8>>, tensor<16xi32>
    %t = tt.load %idxptr : tensor<16x!tt.ptr<i8>>
    %trow = tt.expand_dims %t {axis = 0 : i32} : tensor<16xi8> -> tensor<1x16xi8>
    %c = arith.constant dense<64> : tensor<1x16xi8>
    %offset = arith.muli %trow, %c : tensor<1x16xi8>
    %basevec = tt.splat %base : !tt.ptr<f32> -> tensor<1x16x!tt.ptr<f32>>
    %rowptr = tt.addptr %basevec, %offset : tensor<1x16x!tt.ptr<f32>>, tensor<1x16xi8>
    %rowptrs = tt.broadcast %rowptr : tensor<1x16x!tt.ptr<f32>> -> tensor<32x16x!tt.ptr<f32>>
    %dcol = tt.expand_dims %d {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %ds = tt.broadcast %dcol : tensor<32x1xi32> -> tensor<32x16xi32>
    %p = tt.addptr %rowptrs, %ds : tensor<32x16x!tt.ptr<f32>>, tensor<32x16xi32>
    %val = tt.load %p : tensor<32x16x!tt.ptr<f32>>
    tt.return %val : tensor<32x16xf32>
  }
}

// -----

// CHECK-LABEL: tt.func public @i16_combined_offset_mul(
// CHECK: %[[SUM:.*]] = arith.addi {{.*}} : tensor<1x16xi16>
// CHECK: %[[SCALED:.*]] = arith.muli %[[SUM]], {{.*}} : tensor<1x16xi16>
// CHECK: arith.extsi %[[SCALED]] : tensor<1x16xi16> to tensor<1x16xi64>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<16x32xf32>
// CHECK: %[[GM:.*]] = memref.reinterpret_cast {{.*}} to offset: [%{{.*}}], sizes: [32], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview %[[TMP]]{{.*}}[1, 32] [1, 1]
// CHECK: memref.copy %[[GM]], %[[ROW]]
// CHECK: %[[LOAD:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<16x32xf32>
// CHECK: %[[T:.*]] = tt.trans %[[LOAD]] {implicit_load_permute, order = array<i32: 1, 0>} : tensor<16x32xf32> -> tensor<32x16xf32>
// CHECK: tt.return %[[T]] : tensor<32x16xf32>
module {
  tt.func public @i16_combined_offset_mul(%base: !tt.ptr<f32>, %idx: !tt.ptr<i16>, %idx2: !tt.ptr<i16>) -> tensor<32x16xf32> {
    %n = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %d = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %idxvec = tt.splat %idx : !tt.ptr<i16> -> tensor<16x!tt.ptr<i16>>
    %idxptr = tt.addptr %idxvec, %n : tensor<16x!tt.ptr<i16>>, tensor<16xi32>
    %t = tt.load %idxptr : tensor<16x!tt.ptr<i16>>
    %trow = tt.expand_dims %t {axis = 0 : i32} : tensor<16xi16> -> tensor<1x16xi16>
    %idxvec2 = tt.splat %idx2 : !tt.ptr<i16> -> tensor<16x!tt.ptr<i16>>
    %idxptr2 = tt.addptr %idxvec2, %n : tensor<16x!tt.ptr<i16>>, tensor<16xi32>
    %t2 = tt.load %idxptr2 : tensor<16x!tt.ptr<i16>>
    %trow2 = tt.expand_dims %t2 {axis = 0 : i32} : tensor<16xi16> -> tensor<1x16xi16>
    %sum = arith.addi %trow, %trow2 : tensor<1x16xi16>
    %c = arith.constant dense<64> : tensor<1x16xi16>
    %offset = arith.muli %sum, %c : tensor<1x16xi16>
    %basevec = tt.splat %base : !tt.ptr<f32> -> tensor<1x16x!tt.ptr<f32>>
    %rowptr = tt.addptr %basevec, %offset : tensor<1x16x!tt.ptr<f32>>, tensor<1x16xi16>
    %rowptrs = tt.broadcast %rowptr : tensor<1x16x!tt.ptr<f32>> -> tensor<32x16x!tt.ptr<f32>>
    %dcol = tt.expand_dims %d {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %ds = tt.broadcast %dcol : tensor<32x1xi32> -> tensor<32x16xi32>
    %p = tt.addptr %rowptrs, %ds : tensor<32x16x!tt.ptr<f32>>, tensor<32x16xi32>
    %val = tt.load %p : tensor<32x16x!tt.ptr<f32>>
    tt.return %val : tensor<32x16xf32>
  }
}

// -----

// Keep an explicit extension before the multiplication.
// CHECK-LABEL: tt.func public @i8_extend_before_mul(
// CHECK: %[[EXTENDED:.*]] = arith.extsi {{.*}} : tensor<1x16xi8> to tensor<1x16xi32>
// CHECK: arith.muli %[[EXTENDED]], {{.*}} : tensor<1x16xi32>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<16x32xf32>
// CHECK: %[[GM:.*]] = memref.reinterpret_cast {{.*}} to offset: [%{{.*}}], sizes: [32], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview %[[TMP]]{{.*}}[1, 32] [1, 1]
// CHECK: memref.copy %[[GM]], %[[ROW]]
// CHECK: %[[LOAD:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<16x32xf32>
// CHECK: %[[T:.*]] = tt.trans %[[LOAD]] {implicit_load_permute, order = array<i32: 1, 0>} : tensor<16x32xf32> -> tensor<32x16xf32>
// CHECK: tt.return %[[T]] : tensor<32x16xf32>
module {
  tt.func public @i8_extend_before_mul(%base: !tt.ptr<f32>, %idx: !tt.ptr<i8>) -> tensor<32x16xf32> {
    %n = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %d = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %idxvec = tt.splat %idx : !tt.ptr<i8> -> tensor<16x!tt.ptr<i8>>
    %idxptr = tt.addptr %idxvec, %n : tensor<16x!tt.ptr<i8>>, tensor<16xi32>
    %t = tt.load %idxptr : tensor<16x!tt.ptr<i8>>
    %trow = tt.expand_dims %t {axis = 0 : i32} : tensor<16xi8> -> tensor<1x16xi8>
    %wide = arith.extsi %trow : tensor<1x16xi8> to tensor<1x16xi32>
    %c = arith.constant dense<64> : tensor<1x16xi32>
    %offset = arith.muli %wide, %c : tensor<1x16xi32>
    %basevec = tt.splat %base : !tt.ptr<f32> -> tensor<1x16x!tt.ptr<f32>>
    %rowptr = tt.addptr %basevec, %offset : tensor<1x16x!tt.ptr<f32>>, tensor<1x16xi32>
    %rowptrs = tt.broadcast %rowptr : tensor<1x16x!tt.ptr<f32>> -> tensor<32x16x!tt.ptr<f32>>
    %dcol = tt.expand_dims %d {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %ds = tt.broadcast %dcol : tensor<32x1xi32> -> tensor<32x16xi32>
    %p = tt.addptr %rowptrs, %ds : tensor<32x16x!tt.ptr<f32>>, tensor<32x16xi32>
    %val = tt.load %p : tensor<32x16x!tt.ptr<f32>>
    tt.return %val : tensor<32x16xf32>
  }
}

// -----

// The i8 sum wraps before sign extension, e.g. 127 + 1 becomes -128.
// CHECK-LABEL: tt.func public @i8_combined_offset_extend_before_mul(
// CHECK: %[[SUM:.*]] = arith.addi {{.*}} : tensor<1x16xi8>
// CHECK: %[[EXTENDED:.*]] = arith.extsi %[[SUM]] : tensor<1x16xi8> to tensor<1x16xi32>
// CHECK: arith.muli %[[EXTENDED]], {{.*}} : tensor<1x16xi32>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<16x32xf32>
// CHECK: %[[GM:.*]] = memref.reinterpret_cast {{.*}} to offset: [%{{.*}}], sizes: [32], strides: [1]
// CHECK: %[[ROW:.*]] = memref.subview %[[TMP]]{{.*}}[1, 32] [1, 1]
// CHECK: memref.copy %[[GM]], %[[ROW]]
// CHECK: %[[LOAD:.*]] = bufferization.to_tensor %[[TMP]] restrict writable : memref<16x32xf32>
// CHECK: %[[T:.*]] = tt.trans %[[LOAD]] {implicit_load_permute, order = array<i32: 1, 0>} : tensor<16x32xf32> -> tensor<32x16xf32>
// CHECK: tt.return %[[T]] : tensor<32x16xf32>
module {
  tt.func public @i8_combined_offset_extend_before_mul(%base: !tt.ptr<f32>, %idx1: !tt.ptr<i8>, %idx2: !tt.ptr<i8>) -> tensor<32x16xf32> {
    %n = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %d = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %idxvec1 = tt.splat %idx1 : !tt.ptr<i8> -> tensor<16x!tt.ptr<i8>>
    %idxptr1 = tt.addptr %idxvec1, %n : tensor<16x!tt.ptr<i8>>, tensor<16xi32>
    %t1 = tt.load %idxptr1 : tensor<16x!tt.ptr<i8>>
    %trow1 = tt.expand_dims %t1 {axis = 0 : i32} : tensor<16xi8> -> tensor<1x16xi8>
    %idxvec2 = tt.splat %idx2 : !tt.ptr<i8> -> tensor<16x!tt.ptr<i8>>
    %idxptr2 = tt.addptr %idxvec2, %n : tensor<16x!tt.ptr<i8>>, tensor<16xi32>
    %t2 = tt.load %idxptr2 : tensor<16x!tt.ptr<i8>>
    %trow2 = tt.expand_dims %t2 {axis = 0 : i32} : tensor<16xi8> -> tensor<1x16xi8>
    %sum = arith.addi %trow1, %trow2 : tensor<1x16xi8>
    %wide = arith.extsi %sum : tensor<1x16xi8> to tensor<1x16xi32>
    %c = arith.constant dense<64> : tensor<1x16xi32>
    %offset = arith.muli %wide, %c : tensor<1x16xi32>
    %basevec = tt.splat %base : !tt.ptr<f32> -> tensor<1x16x!tt.ptr<f32>>
    %rowptr = tt.addptr %basevec, %offset : tensor<1x16x!tt.ptr<f32>>, tensor<1x16xi32>
    %rowptrs = tt.broadcast %rowptr : tensor<1x16x!tt.ptr<f32>> -> tensor<32x16x!tt.ptr<f32>>
    %dcol = tt.expand_dims %d {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %ds = tt.broadcast %dcol : tensor<32x1xi32> -> tensor<32x16xi32>
    %p = tt.addptr %rowptrs, %ds : tensor<32x16x!tt.ptr<f32>>, tensor<32x16xi32>
    %val = tt.load %p : tensor<32x16x!tt.ptr<f32>>
    tt.return %val : tensor<32x16xf32>
  }
}

// -----

// A narrow add mixes a data index with the axis that would be reconstructed.
// For index=127 and coordinate=1, the source i8 offset is -128, not 128.
// Keep the full source-width expression instead of permuting this access.
// CHECK-LABEL: tt.func public @i8_data_plus_coordinate_wraps(
// CHECK-NOT: implicit_load_permute
// CHECK: tt.return {{.*}} : tensor<32x16xf32>
module {
  tt.func public @i8_data_plus_coordinate_wraps(%base: !tt.ptr<f32>, %idx: !tt.ptr<i8>) -> tensor<32x16xf32> {
    %n = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %d = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %d8 = arith.trunci %d : tensor<32xi32> to tensor<32xi8>
    %indices = tt.splat %idx : !tt.ptr<i8> -> tensor<16x!tt.ptr<i8>>
    %ip = tt.addptr %indices, %n : tensor<16x!tt.ptr<i8>>, tensor<16xi32>
    %data = tt.load %ip : tensor<16x!tt.ptr<i8>>
    %row = tt.expand_dims %data {axis = 0 : i32} : tensor<16xi8> -> tensor<1x16xi8>
    %rows = tt.broadcast %row : tensor<1x16xi8> -> tensor<32x16xi8>
    %col = tt.expand_dims %d8 {axis = 1 : i32} : tensor<32xi8> -> tensor<32x1xi8>
    %cols = tt.broadcast %col : tensor<32x1xi8> -> tensor<32x16xi8>
    %offset = arith.addi %rows, %cols : tensor<32x16xi8>
    %bases = tt.splat %base : !tt.ptr<f32> -> tensor<32x16x!tt.ptr<f32>>
    %p = tt.addptr %bases, %offset : tensor<32x16x!tt.ptr<f32>>, tensor<32x16xi8>
    %value = tt.load %p : tensor<32x16x!tt.ptr<f32>>
    tt.return %value : tensor<32x16xf32>
  }
}
