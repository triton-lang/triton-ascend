// RUN: triton-opt --triton-buffer-opt --split-input-file --verify-each %s | FileCheck %s

// RFC scenario 3: source = key[row / 4] + (row % 4) * 64.
// Rows in each group come from a strided source and go to contiguous targets.
// CHECK-LABEL: func.func @strided_within_group
// CHECK: %[[WIDTH:.*]] = arith.constant 4 : index
// CHECK: %[[GROUPS:.*]] = arith.ceildivsi %{{.*}}, %[[WIDTH]] : index
// CHECK: scf.for %[[GROUP:.*]] = %{{.*}} to %[[GROUPS]] step %{{.*}} {
// CHECK-NOT: arith.remui
// CHECK: %[[ROW:.*]] = arith.muli %[[GROUP]], %[[WIDTH]] : index
// CHECK: tensor.extract %{{.*}}[%[[GROUP]]] : tensor<8xi32>
// CHECK: %[[LEFT:.*]] = arith.subi %{{.*}}, %[[ROW]] : index
// CHECK: %[[COUNT:.*]] = arith.minsi %[[LEFT]], %[[WIDTH]] : index
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [%[[COUNT]], 64], strides: [64, 1]
// CHECK: memref.subview %{{.*}}[%[[ROW]], 0] [%[[COUNT]], 64] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @strided_within_group(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %rem = arith.remui %row, %c4 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %base = arith.muli %q, %c64 : index
      %lane = arith.muli %rem, %c64 : index
      %offset = arith.addi %base, %lane : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// Column stride greater than one still coalesces when adjacent source rows do
// not overlap: 32 columns * stride 2 = 64 elements per source row.
// CHECK-LABEL: func.func @strided_within_group_column_stride
// CHECK: %[[WIDTH:.*]] = arith.constant 4 : index
// CHECK: %[[GROUPS:.*]] = arith.ceildivsi %{{.*}}, %[[WIDTH]] : index
// CHECK: scf.for %[[GROUP:.*]] = %{{.*}} to %[[GROUPS]] step %{{.*}} {
// CHECK-NOT: arith.remui
// CHECK: %[[ROW:.*]] = arith.muli %[[GROUP]], %[[WIDTH]] : index
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [%{{.*}}, 32], strides: [64, 2]
// CHECK: memref.subview %{{.*}}[%[[ROW]], 0] [%{{.*}}, 32] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @strided_within_group_column_stride(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index) -> memref<32x32xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x32xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %rem = arith.remui %row, %c4 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %base = arith.muli %q, %c64 : index
      %lane = arith.muli %rem, %c64 : index
      %offset = arith.addi %base, %lane : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 32], strides: [64, 2] : memref<?xf32> to memref<1x32xf32, strided<[64, 2], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 32] [1, 1] : memref<32x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x32xf32, strided<[64, 2], offset: ?>> to memref<1x32xf32, strided<[32, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x32xf32>
  }
}

// -----

// RFC scenario 2: source = key[row / 4], repeated over one contiguous group.
// Broadcast rows are not represented with a zero-stride multi-row view.
// CHECK-LABEL: func.func @broadcast_contiguous
// CHECK-NOT: arith.ceildiv
// CHECK-NOT: strides: [0,
// CHECK: scf.for %[[ROW:.*]] = %c0 to %{{.*}} step %c1 {
// CHECK-NOT: arith.minsi
// CHECK-NOT: arith.ceildiv
// CHECK-NOT: strides: [0,
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 64], strides: [64, 1]
// CHECK: memref.subview %{{.*}}[%[[ROW]], 0] [1, 64] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @broadcast_contiguous(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %offset = arith.muli %q, %c64 : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// RFC scenario 1: source = key[row % 4].
// Rows p, p + 4, p + 8, ... copy the same source row to strided targets.
// This also stays as a single-row copy instead of using a zero stride.
// CHECK-LABEL: func.func @broadcast_strided
// CHECK-NOT: arith.minsi
// CHECK-NOT: arith.ceildiv
// CHECK-NOT: strides: [0,
// CHECK: scf.for %[[ROW:.*]] = %c0 to %{{.*}} step %c1 {
// CHECK: %[[REM:.*]] = arith.remui %[[ROW]], %{{.*}} : index
// CHECK: tensor.extract %{{.*}}[%[[REM]]] : tensor<8xi32>
// CHECK-NOT: arith.minsi
// CHECK-NOT: strides: [0,
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 64], strides: [64, 1]
// CHECK: memref.subview %{{.*}}[%[[ROW]], 0] [1, 64] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @broadcast_strided(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %rem = arith.remui %row, %c4 : index
      %q32 = tensor.extract %table[%rem] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %offset = arith.muli %q, %c64 : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// Loops without both lowering markers must stay untouched.
// CHECK-LABEL: func.func @unmarked_loop
// CHECK-NOT: arith.minsi
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 64], strides: [64, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @unmarked_loop(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %offset = arith.muli %q, %c64 : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    }
    return %buffer : memref<32x64xf32>
  }
}

// -----

// A source address that depends on the raw row is not one of the RFC groups.
// CHECK-LABEL: func.func @row_address_without_group
// CHECK-NOT: arith.minsi
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 64], strides: [64, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @row_address_without_group(%input: memref<?xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %offset = arith.muli %row, %c64 : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// A destination that is not a local allocation cannot be proven alias-free.
// CHECK-LABEL: func.func @external_destination
// CHECK-NOT: arith.minsi
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 64], strides: [64, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @external_destination(%table: tensor<8xi32>, %input: memref<?xf32>, %buffer: memref<32x64xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %offset = arith.muli %q, %c64 : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// Scenario 3 with a runtime tile start and a non-multiple row count.
// CHECK-LABEL: func.func @strided_within_group_shifted_tail
// CHECK: %[[WIDTH:.*]] = arith.constant 4 : index
// CHECK: %[[GROUPS:.*]] = arith.ceildivsi %{{.*}}, %[[WIDTH]] : index
// CHECK: scf.for %[[GROUP:.*]] = %{{.*}} to %[[GROUPS]] step %{{.*}} {
// CHECK-NOT: arith.remui
// CHECK: %[[ROW:.*]] = arith.muli %[[GROUP]], %[[WIDTH]] : index
// CHECK: %[[Q32:.*]] = tensor.extract %{{.*}}[%[[GROUP]]] : tensor<8xi32>
// CHECK: %[[Q:.*]] = arith.index_cast %[[Q32]] : i32 to index
// CHECK: %[[BASE:.*]] = arith.muli %[[Q]], %{{.*}} : index
// CHECK: %[[DSTROW:.*]] = arith.addi %[[ROW]], %{{.*}} : index
// CHECK: %[[LEFT:.*]] = arith.subi %{{.*}}, %[[ROW]] : index
// CHECK: %[[COUNT:.*]] = arith.minsi %[[LEFT]], %[[WIDTH]] : index
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%[[BASE]]], sizes: [%[[COUNT]], 64], strides: [64, 1]
// CHECK: memref.subview %{{.*}}[%[[DSTROW]], 0] [%[[COUNT]], 64] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @strided_within_group_shifted_tail(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %rem = arith.remui %row, %c4 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %base = arith.muli %q, %c64 : index
      %lane = arith.muli %rem, %c64 : index
      %offset = arith.addi %base, %lane : index
      %dstRow = arith.addi %row, %c8 : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%dstRow, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// Scenario 2 with a runtime tile start and a partial tail group.
// CHECK-LABEL: func.func @broadcast_contiguous_shifted_tail
// CHECK-NOT: arith.minsi
// CHECK-NOT: arith.ceildiv
// CHECK-NOT: strides: [0,
// CHECK: scf.for %[[ROW:.*]] = %c0 to %{{.*}} step %c1 {
// CHECK: %[[DSTROW:.*]] = arith.addi %[[ROW]], %{{.*}} : index
// CHECK-NOT: arith.minsi
// CHECK-NOT: arith.ceildiv
// CHECK-NOT: strides: [0,
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 64], strides: [64, 1]
// CHECK: memref.subview %{{.*}}[%[[DSTROW]], 0] [1, 64] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @broadcast_contiguous_shifted_tail(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %base = arith.muli %q, %c64 : index
      %dstRow = arith.addi %row, %c8 : index
      %src = memref.reinterpret_cast %input to offset: [%base], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%dstRow, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// Scenario 1 with a runtime tile start and a non-multiple total row count.
// CHECK-LABEL: func.func @broadcast_strided_shifted_tail
// CHECK-NOT: arith.minsi
// CHECK-NOT: arith.ceildiv
// CHECK-NOT: strides: [0,
// CHECK: scf.for %[[ROW:.*]] = %c0 to %{{.*}} step %c1 {
// CHECK: %[[REM:.*]] = arith.remui %[[ROW]], %{{.*}} : index
// CHECK: %[[Q32:.*]] = tensor.extract %{{.*}}[%[[REM]]] : tensor<8xi32>
// CHECK: %[[Q:.*]] = arith.index_cast %[[Q32]] : i32 to index
// CHECK: %[[BASE:.*]] = arith.muli %[[Q]], %{{.*}} : index
// CHECK: %[[DSTROW:.*]] = arith.addi %[[ROW]], %{{.*}} : index
// CHECK-NOT: arith.minsi
// CHECK-NOT: strides: [0,
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%[[BASE]]], sizes: [1, 64], strides: [64, 1]
// CHECK: memref.subview %{{.*}}[%[[DSTROW]], 0] [1, 64] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @broadcast_strided_shifted_tail(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %rem = arith.remui %row, %c4 : index
      %q32 = tensor.extract %table[%rem] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %base = arith.muli %q, %c64 : index
      %dstRow = arith.addi %row, %c8 : index
      %src = memref.reinterpret_cast %input to offset: [%base], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%dstRow, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// Dynamic source rows may overlap once multiplied by the column stride.
// Keep both loops and select the coalesced one only when the extent fits.
// CHECK-LABEL: func.func @dynamic_columns_overlap_guard
// CHECK: %[[FITS:.*]] = arith.cmpi ule, %{{.*}}, %{{.*}} : index
// CHECK: scf.if %[[FITS]] {
// CHECK: %[[GROUPS:.*]] = arith.ceildivsi %{{.*}}, %{{.*}} : index
// CHECK: scf.for %[[GROUP:.*]] = %{{.*}} to %[[GROUPS]] step %{{.*}} {
// CHECK: %[[ROW:.*]] = arith.muli %[[GROUP]], %{{.*}} : index
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [%{{.*}}, %{{.*}}], strides: [64, 1]
// CHECK: memref.subview %{{.*}}[%[[ROW]], 0] [%{{.*}}, %{{.*}}] [1, 1]
// CHECK: memref.copy
// CHECK: } else {
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, %{{.*}}], strides: [64, 1]
// CHECK: memref.copy
// CHECK: }
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @dynamic_columns_overlap_guard(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index, %cols: index) -> memref<32x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc(%cols) : memref<32x?xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c2 : index
      %rem = arith.remui %row, %c2 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %base = arith.muli %q, %c64 : index
      %lane = arith.muli %rem, %c64 : index
      %offset = arith.addi %base, %lane : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, %cols], strides: [64, 1] : memref<?xf32> to memref<1x?xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, %cols] [1, 1] : memref<32x?xf32> to memref<1x?xf32, strided<[?, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x?xf32, strided<[64, 1], offset: ?>> to memref<1x?xf32, strided<[?, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x?xf32>
  }
}

// -----

// A source view of the destination tile still aliases it after a reshape.
// CHECK-LABEL: func.func @aliased_source_via_collapse
// CHECK-NOT: arith.minsi
// CHECK-NOT: arith.ceildiv
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %c1 {
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [1, 64], strides: [64, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @aliased_source_via_collapse(%rows: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    %flat = memref.collapse_shape %buffer [[0, 1]] : memref<32x64xf32> into memref<2048xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %offset = arith.muli %group, %c64 : index
      %src = memref.reinterpret_cast %flat to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<2048xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %dst = memref.subview %buffer[%row, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      memref.copy %src, %dst : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}

// -----

// The discrete lowering can keep masked row prefixes as nested subviews.
// CHECK-LABEL: func.func @grouped_copy_with_row_prefix_views
// CHECK: %[[WIDTH:.*]] = arith.constant 4 : index
// CHECK: %[[GROUPS:.*]] = arith.ceildivsi %{{.*}}, %[[WIDTH]] : index
// CHECK: scf.for %[[GROUP:.*]] = %{{.*}} to %[[GROUPS]] step %{{.*}} {
// CHECK-NOT: arith.remui
// CHECK: %[[ROW:.*]] = arith.muli %[[GROUP]], %[[WIDTH]] : index
// CHECK: %[[LEFT:.*]] = arith.subi %{{.*}}, %[[ROW]] : index
// CHECK: %[[COUNT:.*]] = arith.minsi %[[LEFT]], %[[WIDTH]] : index
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [%[[COUNT]], %[[COLS:.*]]], strides: [64, 1]
// CHECK: memref.subview %{{.*}}[%[[ROW]], 0] [%[[COUNT]], %[[COLS]]] [1, 1]
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @grouped_copy_with_row_prefix_views(%table: tensor<8xi32>, %input: memref<?xf32>, %rows: index, %cols: index) -> memref<32x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %buffer = memref.alloc() : memref<32x64xf32>
    scf.for %row = %c0 to %rows step %c1 {
      %group = arith.divui %row, %c4 : index
      %rem = arith.remui %row, %c4 : index
      %q32 = tensor.extract %table[%group] : tensor<8xi32>
      %q = arith.index_cast %q32 : i32 to index
      %base = arith.muli %q, %c64 : index
      %lane = arith.muli %rem, %c64 : index
      %offset = arith.addi %base, %lane : index
      %src = memref.reinterpret_cast %input to offset: [%offset], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %rowView = memref.subview %buffer[%row, 0] [1, 64] [1, 1] : memref<32x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
      %read = memref.subview %src[0, 0] [1, %cols] [1, 1] : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x?xf32, strided<[64, 1], offset: ?>>
      %write = memref.subview %rowView[0, 0] [1, %cols] [1, 1] : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<1x?xf32, strided<[64, 1], offset: ?>>
      memref.copy %read, %write : memref<1x?xf32, strided<[64, 1], offset: ?>> to memref<1x?xf32, strided<[64, 1], offset: ?>>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    return %buffer : memref<32x64xf32>
  }
}
