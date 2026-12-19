// RUN: triton-opt --op-classifier %s | FileCheck %s

// Regression test for the view-offset exemption (issue2): scalar chains
// landing in a view op's dynamic *offset* keep their split - the dead CUBE
// original declines the CV pipeline to legacy, the safety net block-pointer
// kernels need; sizes/strides (PD-934/PD-1204 clamp rings) do not count.

module {

  // Tensor view *offset* chain (attention accumulator-slice shape): the
  // index_cast feeds the dynamic offset of a CUBE-seeded extract_slice, so
  // it keeps the split; the extract_slice itself stays reclassified VECTOR
  // in place - the decline is driven by the chain, not by the slice.
  // CHECK-LABEL: func.func @extract_slice_offset_chain_keeps_split
  // CHECK: %[[MM:.*]] = linalg.matmul {ssbuffer.core_type = "CUBE"}
  // CHECK: %[[IDX_V:.*]] = arith.index_cast %arg2 {ssbuffer.core_type = "VECTOR"} : i32 to index
  // CHECK: %[[IDX_C:.*]] = arith.index_cast %arg2 {ssbuffer.core_type = "CUBE"} : i32 to index
  // CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[MM]][{{.*}}, 0] [16, 16] [1, 1] {ssbuffer.core_type = "VECTOR"} : tensor<16x16xf32> to tensor<16x16xf32>
  // No dead CUBE copy of the slice itself.
  // CHECK-NOT: tensor.extract_slice
  // CHECK: return
  func.func @extract_slice_offset_chain_keeps_split(
      %a: tensor<16x16xf32>, %b: tensor<16x16xf32>,
      %row: i32, %other: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %init = tensor.empty() : tensor<16x16xf32>
    %mm = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %off = arith.index_cast %row : i32 to index
    %slice = tensor.extract_slice %mm[%off, 0] [16, 16] [1, 1] : tensor<16x16xf32> to tensor<16x16xf32>
    %add = arith.addf %slice, %other : tensor<16x16xf32>
    return %add : tensor<16x16xf32>
  }

  // Control: a chain feeding a view *size* (the PD-934 clamp-ring shape)
  // must NOT be exempted - the index_cast is reclassified VECTOR in place,
  // no CUBE copy, no clone.
  // CHECK-LABEL: func.func @extract_slice_size_chain_still_reclassified
  // CHECK: %[[MM2:.*]] = linalg.matmul {ssbuffer.core_type = "CUBE"}
  // CHECK: %[[SZ:.*]] = arith.index_cast %arg2 {ssbuffer.core_type = "VECTOR"} : i32 to index
  // CHECK-NOT: arith.index_cast
  // CHECK: %[[SLICE2:.*]] = tensor.extract_slice %[[MM2]][0, 0] [%[[SZ]], 16] [1, 1] {ssbuffer.core_type = "VECTOR"} : tensor<16x16xf32> to tensor<?x16xf32>
  // CHECK: return
  func.func @extract_slice_size_chain_still_reclassified(
      %a: tensor<16x16xf32>, %b: tensor<16x16xf32>,
      %rows: i32, %other: tensor<?x16xf32>) -> tensor<?x16xf32> {
    %init = tensor.empty() : tensor<16x16xf32>
    %mm = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %sz = arith.index_cast %rows : i32 to index
    %slice = tensor.extract_slice %mm[0, 0] [%sz, 16] [1, 1] : tensor<16x16xf32> to tensor<?x16xf32>
    %add = arith.addf %slice, %other : tensor<?x16xf32>
    return %add : tensor<?x16xf32>
  }

  // Memref view *offset* chain (block-pointer shape): constant -> muli ->
  // index_cast drives the offset of a reinterpret_cast feeding both a CUBE
  // matmul and a VECTOR addf, so every chain op keeps the split.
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
