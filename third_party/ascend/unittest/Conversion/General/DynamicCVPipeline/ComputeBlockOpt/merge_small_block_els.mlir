// RUN: triton-opt %s --split-input-file --merge-small-block --verify-each | FileCheck %s --enable-var-scope

// A block that only moves a tile out of memory and hands it to another core
// gains nothing from a merge: the tile is materialised across the core boundary
// either way, so no UB is saved, while the copy joins a compute block and its
// buffer lifetime then stretches over that whole block. Such a block is neither
// merged itself nor used as a merge target.

// CHECK-LABEL: func.func @test_els_tile_to_cube_not_merged
func.func @test_els_tile_to_cube_not_merged(%src: memref<?xf16>,
                                            %page: tensor<32xi32>,
                                            %lhs: tensor<64x32xf16>,
                                            %init: tensor<32x128xf16>,
                                            %acc: tensor<64x128xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f16
  // Block 39 (VECTOR), outside the k loop: tile initialiser.
  // CHECK: ssbuffer.block_id = 39 : i32, ssbuffer.core_type = "VECTOR"
  %fill = linalg.fill {ssbuffer.block_id = 39 : i32, ssbuffer.core_type = "VECTOR"} ins(%zero : f16) outs(%init : tensor<32x128xf16>) -> tensor<32x128xf16>
  scf.for %k = %c0 to %c1 step %c1 {
    // Block 43 (VECTOR), inside the k loop: the page table the tile block reads
    // one element of. Its 128 bytes are exactly 64 times smaller than the
    // 8192-byte tile, which is the boundary the ratio accepts.
    // CHECK: ssbuffer.block_id = 43 : i32, ssbuffer.core_type = "VECTOR"
    %table = arith.addi %page, %page {ssbuffer.block_id = 43 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32xi32>
    // Block 41 (VECTOR): the tile buffer, the only upstream merge candidate of
    // block 40.
    // CHECK: ssbuffer.block_id = 41 : i32, ssbuffer.core_type = "VECTOR"
    %buf = memref.alloc() {ssbuffer.block_id = 41 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16>
    // Block 40 (VECTOR): the ELS loop and its slice plumbing only. The scalar
    // offset chain reads a tensor element, which is not a tensor computation, so
    // it does not make the block mergeable.
    %off = tensor.extract %table[%c0] {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32xi32>
    %n = arith.index_cast %off {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"} : i32 to index
    // CHECK: } {ExtractedLoadOrStore, ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"}
    scf.for %i = %c0 to %c1 step %c1 {
      %rc = memref.reinterpret_cast %src to offset: [%c0], sizes: [32, 128], strides: [128, 1] {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf16> to memref<32x128xf16, strided<[128, 1], offset: ?>>
      memref.copy %rc, %buf {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16, strided<[128, 1], offset: ?>> to memref<32x128xf16>
    } {ExtractedLoadOrStore, ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"}
    %t = bufferization.to_tensor %buf {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16> to tensor<32x128xf16>
    %x = tensor.extract_slice %t[0, 0] [%n, 128] [1, 1] {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x128xf16> to tensor<?x128xf16>
    // CHECK: tensor.insert_slice {{.*}} {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"}
    %y = tensor.insert_slice %x into %fill[0, 0] [%n, 128] [1, 1] {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "VECTOR"} : tensor<?x128xf16> into tensor<32x128xf16>
    // Block 42 (CUBE): the only consumer of the tile.
    // CHECK: ssbuffer.block_id = 42 : i32, ssbuffer.core_type = "CUBE"
    %mm = linalg.matmul {input_precision = "ieee", ssbuffer.block_id = 42 : i32, ssbuffer.core_type = "CUBE"} ins(%lhs, %y : tensor<64x32xf16>, tensor<32x128xf16>) outs(%acc : tensor<64x128xf32>) -> tensor<64x128xf32>
  }
  return
}

// -----

// The slice extent does not take part in the rule: a full-tile insert is
// rejected as well.

// CHECK-LABEL: func.func @test_els_full_tile_to_cube_not_merged
func.func @test_els_full_tile_to_cube_not_merged(%src: memref<?xf16>,
                                                 %page: tensor<32xi32>,
                                                 %lhs: tensor<64x32xf16>,
                                                 %init: tensor<32x128xf16>,
                                                 %acc: tensor<64x128xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f16
  // CHECK: ssbuffer.block_id = 59 : i32, ssbuffer.core_type = "VECTOR"
  %fill = linalg.fill {ssbuffer.block_id = 59 : i32, ssbuffer.core_type = "VECTOR"} ins(%zero : f16) outs(%init : tensor<32x128xf16>) -> tensor<32x128xf16>
  scf.for %k = %c0 to %c1 step %c1 {
    // CHECK: ssbuffer.block_id = 63 : i32, ssbuffer.core_type = "VECTOR"
    %table = arith.addi %page, %page {ssbuffer.block_id = 63 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32xi32>
    // CHECK: ssbuffer.block_id = 61 : i32, ssbuffer.core_type = "VECTOR"
    %buf = memref.alloc() {ssbuffer.block_id = 61 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16>
    %off = tensor.extract %table[%c0] {ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32xi32>
    // CHECK: } {ExtractedLoadOrStore, ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"}
    scf.for %i = %c0 to %c1 step %c1 {
      %rc = memref.reinterpret_cast %src to offset: [%c0], sizes: [32, 128], strides: [128, 1] {ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf16> to memref<32x128xf16, strided<[128, 1], offset: ?>>
      memref.copy %rc, %buf {ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16, strided<[128, 1], offset: ?>> to memref<32x128xf16>
    } {ExtractedLoadOrStore, ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"}
    %t = bufferization.to_tensor %buf {ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16> to tensor<32x128xf16>
    %x = tensor.extract_slice %t[0, 0] [32, 128] [1, 1] {ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x128xf16> to tensor<32x128xf16>
    // CHECK: tensor.insert_slice {{.*}} {ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"}
    %y = tensor.insert_slice %x into %fill[0, 0] [32, 128] [1, 1] {ssbuffer.block_id = 60 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x128xf16> into tensor<32x128xf16>
    // CHECK: ssbuffer.block_id = 62 : i32, ssbuffer.core_type = "CUBE"
    %mm = linalg.matmul {input_precision = "ieee", ssbuffer.block_id = 62 : i32, ssbuffer.core_type = "CUBE"} ins(%lhs, %y : tensor<64x32xf16>, tensor<32x128xf16>) outs(%acc : tensor<64x128xf32>) -> tensor<64x128xf32>
  }
  return
}

// -----

// A tile block that also takes a tensor as large as the tile from its own MLIR
// block keeps merging, so a kernel that reduces two equally sized tiles per
// block is left alone.

// CHECK-LABEL: func.func @test_els_same_block_dep_not_small_merged
// CHECK-NOT: ssbuffer.block_id = 69 : i32
// CHECK: ssbuffer.block_id = 70 : i32, ssbuffer.core_type = "VECTOR"
func.func @test_els_same_block_dep_not_small_merged(%src: memref<?xf16>,
                                                    %lhs: tensor<64x32xf16>,
                                                    %init: tensor<32x128xf16>,
                                                    %acc: tensor<64x128xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f16
  // Block 69 (VECTOR): tile initialiser, in the same MLIR block as the insert.
  %fill = linalg.fill {ssbuffer.block_id = 69 : i32, ssbuffer.core_type = "VECTOR"} ins(%zero : f16) outs(%init : tensor<32x128xf16>) -> tensor<32x128xf16>
  // Block 70 (VECTOR): the same tile plumbing, inserted into the 4096-element
  // %fill of its own MLIR block, which is not eight times smaller than the tile.
  %buf = memref.alloc() {ssbuffer.block_id = 70 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16>
  scf.for %i = %c0 to %c1 step %c1 {
    %rc = memref.reinterpret_cast %src to offset: [%c0], sizes: [32, 128], strides: [128, 1] {ssbuffer.block_id = 70 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf16> to memref<32x128xf16, strided<[128, 1], offset: ?>>
    memref.copy %rc, %buf {ssbuffer.block_id = 70 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16, strided<[128, 1], offset: ?>> to memref<32x128xf16>
  } {ExtractedLoadOrStore, ssbuffer.block_id = 70 : i32, ssbuffer.core_type = "VECTOR"}
  %t = bufferization.to_tensor %buf {ssbuffer.block_id = 70 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16> to tensor<32x128xf16>
  %x = tensor.extract_slice %t[0, 0] [32, 128] [1, 1] {ssbuffer.block_id = 70 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x128xf16> to tensor<32x128xf16>
  %y = tensor.insert_slice %x into %fill[0, 0] [32, 128] [1, 1] {ssbuffer.block_id = 70 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x128xf16> into tensor<32x128xf16>
  // Block 72 (CUBE): the only consumer of the tile.
  %mm = linalg.matmul {input_precision = "ieee", ssbuffer.block_id = 72 : i32, ssbuffer.core_type = "CUBE"} ins(%lhs, %y : tensor<64x32xf16>, tensor<32x128xf16>) outs(%acc : tensor<64x128xf32>) -> tensor<64x128xf32>
  return
}

// -----

// A tile that also stays on the vector core keeps merging: it is then not
// consumed by another core only.

// CHECK-LABEL: func.func @test_els_tile_to_vector_merged
// CHECK-NOT: ssbuffer.block_id = 80 : i32
func.func @test_els_tile_to_vector_merged(%src: memref<?xf16>,
                                          %page: tensor<32xi32>,
                                          %init: tensor<32x128xf16>,
                                          %other: tensor<32x128xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f16
  %fill = linalg.fill {ssbuffer.block_id = 79 : i32, ssbuffer.core_type = "VECTOR"} ins(%zero : f16) outs(%init : tensor<32x128xf16>) -> tensor<32x128xf16>
  scf.for %k = %c0 to %c1 step %c1 {
    // Block 83 (VECTOR): small page table, as in the rejected cases.
    %table = arith.addi %page, %page {ssbuffer.block_id = 83 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32xi32>
    // Block 80 (VECTOR): the same tile plumbing.
    %buf = memref.alloc() {ssbuffer.block_id = 80 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16>
    %off = tensor.extract %table[%c0] {ssbuffer.block_id = 80 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32xi32>
    scf.for %i = %c0 to %c1 step %c1 {
      %rc = memref.reinterpret_cast %src to offset: [%c0], sizes: [32, 128], strides: [128, 1] {ssbuffer.block_id = 80 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf16> to memref<32x128xf16, strided<[128, 1], offset: ?>>
      memref.copy %rc, %buf {ssbuffer.block_id = 80 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16, strided<[128, 1], offset: ?>> to memref<32x128xf16>
    } {ExtractedLoadOrStore, ssbuffer.block_id = 80 : i32, ssbuffer.core_type = "VECTOR"}
    %t = bufferization.to_tensor %buf {ssbuffer.block_id = 80 : i32, ssbuffer.core_type = "VECTOR"} : memref<32x128xf16> to tensor<32x128xf16>
    %x = tensor.extract_slice %t[0, 0] [32, 128] [1, 1] {ssbuffer.block_id = 80 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x128xf16> to tensor<32x128xf16>
    %y = tensor.insert_slice %x into %fill[0, 0] [32, 128] [1, 1] {ssbuffer.block_id = 80 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x128xf16> into tensor<32x128xf16>
    // Block 81 (VECTOR): the tile also stays on the vector core.
    // CHECK: arith.mulf {{.*}} {ssbuffer.block_id = 81 : i32, ssbuffer.core_type = "VECTOR"}
    %m = arith.mulf %y, %other {ssbuffer.block_id = 81 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x128xf16>
  }
  return
}
