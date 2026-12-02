// RUN: triton-opt --op-classifier %s | FileCheck %s

// Regression test for the extract_slice CUBE classification around a matmul.
//
// An extract_slice of a matmul result is pure data movement. It only belongs
// on CUBE when it feeds a CUBE-side write-back (hivm.store /
// materialize_in_destination), where slicing and storing on the matrix core
// saves a round-trip. Coloring an extract_slice CUBE unconditionally - even
// when every consumer is VECTOR (e.g. a VECTOR addf) - manufactures a
// CUBE_AND_VECTOR whose CUBE clone has no CUBE user, and drags the slice's
// offset scalar chain onto CUBE as well.
//
// Memref view *offset* chains are different: the chain's CUBE copy addresses
// a CUBE-side view that is a real matmul input, so those keep the split.

module {

  // No CUBE-side write-back: the extract_slice feeds a VECTOR addf, so it is
  // a VECTOR slice. Neither the slice nor its offset index_cast is colored
  // CUBE; the chain stays a single VECTOR copy (no clone, no dead CUBE
  // original).
  // CHECK-LABEL: func.func @extract_slice_no_cube_store_reclassified
  // CHECK: %[[MM:.*]] = linalg.matmul {ssbuffer.core_type = "CUBE"}
  // CHECK: %[[IDX:.*]] = arith.index_cast %arg2 {ssbuffer.core_type = "VECTOR"} : i32 to index
  // CHECK-NOT: arith.index_cast
  // CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[MM]][%[[IDX]], 0] [16, 16] [1, 1] {ssbuffer.core_type = "VECTOR"} : tensor<16x16xf32> to tensor<16x16xf32>
  // CHECK: %[[ADD:.*]] = arith.addf %[[SLICE]], %arg3 {ssbuffer.core_type = "VECTOR"} : tensor<16x16xf32>
  // CHECK: return %[[ADD]]
  func.func @extract_slice_no_cube_store_reclassified(
      %a: tensor<16x16xf32>, %b: tensor<16x16xf32>,
      %row: i32, %other: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %init = tensor.empty() : tensor<16x16xf32>
    %mm = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %off = arith.index_cast %row : i32 to index
    %slice = tensor.extract_slice %mm[%off, 0] [16, 16] [1, 1] : tensor<16x16xf32> to tensor<16x16xf32>
    %add = arith.addf %slice, %other : tensor<16x16xf32>
    return %add : tensor<16x16xf32>
  }

  // CUBE-side write-back exists: the slice feeds a materialize_in_destination,
  // so both the slice and the store run on CUBE (slice+store on the matrix
  // core, no round-trip through VECTOR).
  // CHECK-LABEL: func.func @extract_slice_with_cube_store_keeps_cube
  // CHECK: %[[MM2:.*]] = linalg.matmul {ssbuffer.core_type = "CUBE"}
  // CHECK: %[[SLICE2:.*]] = tensor.extract_slice %[[MM2]][0, 0] [16, 16] [1, 1] {ssbuffer.core_type = "CUBE"} : tensor<16x16xf32> to tensor<16x16xf32>
  // CHECK: bufferization.materialize_in_destination {{.*}} {ssbuffer.core_type = "CUBE"}
  // CHECK: return
  func.func @extract_slice_with_cube_store_keeps_cube(
      %a: tensor<16x16xf32>, %b: tensor<16x16xf32>,
      %dest: memref<16x16xf32>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %mm = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %slice = tensor.extract_slice %mm[0, 0] [16, 16] [1, 1] : tensor<16x16xf32> to tensor<16x16xf32>
    bufferization.materialize_in_destination %slice in writable %dest : (tensor<16x16xf32>, memref<16x16xf32>) -> ()
    return
  }

  // Memref view *offset* chain (block-pointer shape): constant -> muli ->
  // index_cast drives the offset of a reinterpret_cast feeding both a CUBE
  // matmul and a VECTOR addf, so every chain op keeps the split. The CUBE copy
  // of the view is a real matmul input, so its address arithmetic must exist.
  // CHECK-LABEL: func.func @memref_view_offset_chain_keeps_split
  // CHECK: %[[CST_V:.*]] = arith.constant {ssbuffer.core_type = "VECTOR"} 16 : i64
  // CHECK: %[[CST_C:.*]] = arith.constant {ssbuffer.core_type = "CUBE"} 16 : i64
  // CHECK: %[[MUL_V:.*]] = arith.muli %arg2, %[[CST_V]] {ssbuffer.core_type = "VECTOR"} : i64
  // CHECK: %[[MUL_C:.*]] = arith.muli %arg2, %[[CST_C]] {ssbuffer.core_type = "CUBE"} : i64
  // CHECK: %[[IDX2_V:.*]] = arith.index_cast %[[MUL_V]] {ssbuffer.core_type = "VECTOR"} : i64 to index
  // CHECK: %[[IDX2_C:.*]] = arith.index_cast %[[MUL_C]] {ssbuffer.core_type = "CUBE"} : i64 to index
  // CHECK: %[[RC_V:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[IDX2_V]]]{{.*}} {ssbuffer.core_type = "VECTOR"}
  // CHECK: %[[RC_C:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[IDX2_C]]]{{.*}} {ssbuffer.core_type = "CUBE"}
  // CHECK: %[[T_V:.*]] = bufferization.to_tensor %[[RC_V]] restrict writable {ssbuffer.core_type = "VECTOR"}
  // CHECK: %[[T_C:.*]] = bufferization.to_tensor %[[RC_C]] restrict writable {ssbuffer.core_type = "CUBE"}
  // CHECK: %[[MM3:.*]] = linalg.matmul {ssbuffer.core_type = "CUBE"} ins({{.*}}, %[[T_C]]
  // CHECK: %[[ADD3:.*]] = arith.addf %[[T_V]], %arg3 {ssbuffer.core_type = "VECTOR"}
  // CHECK: return %[[MM3]], %[[ADD3]]
  func.func @memref_view_offset_chain_keeps_split(
      %base: memref<?xf32>, %a: tensor<16x16xf32>,
      %off0: i64, %other: tensor<16x16xf32>)
      -> (tensor<16x16xf32>, tensor<16x16xf32>) {
    %c16 = arith.constant 16 : i64
    %off64 = arith.muli %off0, %c16 : i64
    %off = arith.index_cast %off64 : i64 to index
    %view = memref.reinterpret_cast %base to offset: [%off], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
    %t = bufferization.to_tensor %view restrict writable : memref<16x16xf32, strided<[16, 1], offset: ?>> to tensor<16x16xf32>
    %init = tensor.empty() : tensor<16x16xf32>
    %mm = linalg.matmul ins(%a, %t : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %add = arith.addf %t, %other : tensor<16x16xf32>
    return %mm, %add : tensor<16x16xf32>, tensor<16x16xf32>
  }
}
