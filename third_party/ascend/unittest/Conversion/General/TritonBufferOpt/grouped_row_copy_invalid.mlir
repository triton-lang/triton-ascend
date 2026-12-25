// RUN: triton-opt --triton-buffer-opt --split-input-file --verify-each %s | FileCheck %s --implicit-check-not=arith.ceildiv --implicit-check-not=arith.minsi --implicit-check-not=scf.if

// CHECK-LABEL: func.func @group_crosses_sub_block
// CHECK: scf.for %[[ROW:.*]] = %c0 to %c6 step %c1 {
// CHECK: arith.remui %[[ROW]], %c2 : index
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 1], strides: [1, 1]
// CHECK: memref.subview %{{.*}}[%[[ROW]], 0] [1, 1] [1, 1]
// CHECK: memref.copy
module {
  func.func @group_crosses_sub_block(%input: memref<?xf32>, %table: tensor<3xindex>) -> memref<6x1xf32> attributes {mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c6 = arith.constant 6 : index
    %buffer = memref.alloc() : memref<6x1xf32>
    scf.for %row = %c0 to %c6 step %c1 {
      %group = arith.divui %row, %c2 : index
      %base = tensor.extract %table[%group] : tensor<3xindex>
      %rem = arith.remui %row, %c2 : index
      %offset = arith.addi %base, %rem : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 1], strides: [1, 1] : memref<?xf32> to memref<1x1xf32, strided<[1, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 1] [1, 1] : memref<6x1xf32> to memref<1x1xf32, strided<[1, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x1xf32, strided<[1, 1], offset: ?>> to memref<1x1xf32, strided<[1, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<6x1xf32>
  }
}

// -----

// CHECK-LABEL: func.func @narrow_signed_lane
// CHECK: scf.for %[[ROW:.*]] = %c0 to %c512 step %c1 {
// CHECK: %[[REM:.*]] = arith.remui %[[ROW]], %c256 : index
// CHECK: %[[NARROW:.*]] = arith.index_cast %[[REM]] : index to i8
// CHECK: arith.extsi %[[NARROW]] : i8 to i64
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 1], strides: [1, 1]
// CHECK: %[[DST:.*]] = memref.subview %{{.*}}[%[[ROW]], 0] [1, 1] [1, 1]
// CHECK: memref.copy %[[SRC]], %[[DST]]
module {
  func.func @narrow_signed_lane(%input: memref<?xf32>, %table: tensor<2xi64>) -> memref<512x1xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %buffer = memref.alloc() : memref<512x1xf32>
    scf.for %row = %c0 to %c512 step %c1 {
      %group = arith.divui %row, %c256 : index
      %base = tensor.extract %table[%group] : tensor<2xi64>
      %rem = arith.remui %row, %c256 : index
      %narrow = arith.index_cast %rem : index to i8
      %lane = arith.extsi %narrow : i8 to i64
      %offset64 = arith.addi %base, %lane : i64
      %offset = arith.index_cast %offset64 : i64 to index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 1], strides: [1, 1] : memref<?xf32> to memref<1x1xf32, strided<[1, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 1] [1, 1] : memref<512x1xf32> to memref<1x1xf32, strided<[1, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x1xf32, strided<[1, 1], offset: ?>> to memref<1x1xf32, strided<[1, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<512x1xf32>
  }
}

// -----

// CHECK-LABEL: func.func @row_dependent_destination_pitch
// CHECK: scf.for %[[ROW:.*]] = %c0 to %c4 step %c1 {
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 1], strides: [1, 1]
// CHECK: %[[PITCH:.*]] = arith.addi %[[ROW]], %c1 : index
// CHECK: %[[TILE:.*]] = memref.reinterpret_cast %{{.*}} to offset: [0], sizes: [4, %[[PITCH]]], strides: [%[[PITCH]], 1]
// CHECK: %[[DST:.*]] = memref.subview %[[TILE]][%[[ROW]], 0] [1, 1] [1, 1]
// CHECK: memref.copy %[[SRC]], %[[DST]]
module {
  func.func @row_dependent_destination_pitch(%input: memref<?xf32>, %table: tensor<2xindex>) -> memref<16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %buffer = memref.alloc() : memref<16xf32>
    scf.for %row = %c0 to %c4 step %c1 {
      %group = arith.divui %row, %c2 : index
      %base = tensor.extract %table[%group] : tensor<2xindex>
      %rem = arith.remui %row, %c2 : index
      %offset = arith.addi %base, %rem : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 1], strides: [1, 1] : memref<?xf32> to memref<1x1xf32, strided<[1, 1], offset: ?>>
      %pitch = arith.addi %row, %c1 : index
      %tile = memref.reinterpret_cast %buffer to offset: [0], sizes: [4, %pitch], strides: [%pitch, 1] : memref<16xf32> to memref<4x?xf32>
      %dst = memref.subview %tile[%row, 0] [1, 1] [1, 1] : memref<4x?xf32> to memref<1x1xf32, strided<[?, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x1xf32, strided<[1, 1], offset: ?>> to memref<1x1xf32, strided<[?, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<16xf32>
  }
}

// -----

// CHECK-LABEL: func.func @overlapping_strided_rows
// CHECK: scf.for %[[ROW:.*]] = %c0 to %c4 step %c1 {
// CHECK: %[[REM:.*]] = arith.remui %[[ROW]], %c2 : index
// CHECK: arith.muli %[[REM]], %c4 : index
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 3], strides: [6, 2]
// CHECK: %[[DST:.*]] = memref.subview %{{.*}}[%[[ROW]], 0] [1, 3] [1, 1]
// CHECK: memref.copy %[[SRC]], %[[DST]]
module {
  func.func @overlapping_strided_rows(%input: memref<?xf32>, %table: tensor<2xindex>) -> memref<4x3xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %buffer = memref.alloc() : memref<4x3xf32>
    scf.for %row = %c0 to %c4 step %c1 {
      %group = arith.divui %row, %c2 : index
      %base = tensor.extract %table[%group] : tensor<2xindex>
      %rem = arith.remui %row, %c2 : index
      %lane = arith.muli %rem, %c4 : index
      %offset = arith.addi %base, %lane : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 3], strides: [6, 2] : memref<?xf32> to memref<1x3xf32, strided<[6, 2], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 3] [1, 1] : memref<4x3xf32> to memref<1x3xf32, strided<[3, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x3xf32, strided<[6, 2], offset: ?>> to memref<1x3xf32, strided<[3, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<4x3xf32>
  }
}

// -----

// CHECK-LABEL: func.func @row_dependent_columns
// CHECK: scf.for %[[ROW:.*]] = %c0 to %c4 step %c1 {
// CHECK: %[[COLS:.*]] = arith.addi %[[ROW]], %c1 : index
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, %[[COLS]]], strides: [4, 1]
// CHECK: %[[DST:.*]] = memref.subview %{{.*}}[%[[ROW]], 0] [1, %[[COLS]]] [1, 1]
// CHECK: memref.copy %[[SRC]], %[[DST]]
module {
  func.func @row_dependent_columns(%input: memref<?xf32>, %table: tensor<2xindex>) -> memref<4x4xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %buffer = memref.alloc() : memref<4x4xf32>
    scf.for %row = %c0 to %c4 step %c1 {
      %group = arith.divui %row, %c2 : index
      %base = tensor.extract %table[%group] : tensor<2xindex>
      %rem = arith.remui %row, %c2 : index
      %lane = arith.muli %rem, %c4 : index
      %offset = arith.addi %base, %lane : index
      %cols = arith.addi %row, %c1 : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, %cols], strides: [4, 1] : memref<?xf32> to memref<1x?xf32, strided<[4, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, %cols] [1, 1] : memref<4x4xf32> to memref<1x?xf32, strided<[4, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x?xf32, strided<[4, 1], offset: ?>> to memref<1x?xf32, strided<[4, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<4x4xf32>
  }
}
