// RUN: triton-opt --fixpipe-opt %s | FileCheck %s

// Moving the shared if into block 7 would create a cycle through blocks 5 and
// 14. Keep the if in block 12 while merging the cast and store into block 7.
// CHECK-LABEL: func.func @shared_multi_result_scalar
func.func @shared_multi_result_scalar(
    %cond: i1, %row: index, %rows: index, %fallback: index,
    %src: tensor<8x4xf32>, %rhs: tensor<4x4xf32>,
    %init: tensor<4x4xf32>, %dst: memref<4x4xf16>) {
  // CHECK: %[[BOUNDS:[0-9]+]]:2 = scf.if {{.*}} -> (index, index)
  // CHECK: } {ssbuffer.block_id = 12 : i32, ssbuffer.core_type = "VECTOR, VECTOR"}
  %bounds:2 = scf.if %cond -> (index, index) {
    scf.yield %row, %rows : index, index
  } else {
    scf.yield %fallback, %fallback : index, index
  } {ssbuffer.block_id = 12 : i32, ssbuffer.core_type = "VECTOR, VECTOR"}

  // CHECK: tensor.extract_slice {{.*}}[%[[BOUNDS]]#0, 0] {{.*}}ssbuffer.block_id = 5 : i32
  %tile = tensor.extract_slice %src[%bounds#0, 0] [4, 4] [1, 1] {ssbuffer.block_id = 5 : i32, ssbuffer.core_type = "CUBE"} : tensor<8x4xf32> to tensor<4x4xf32>
  %scaled = arith.addf %tile, %init {ssbuffer.block_id = 14 : i32, ssbuffer.core_type = "VECTOR"} : tensor<4x4xf32>

  // CHECK: %[[MATMUL:[0-9]+]] = linalg.matmul {{.*}}ssbuffer.block_id = 7 : i32, ssbuffer.core_type = "CUBE"
  %matmul = linalg.matmul {ssbuffer.block_id = 7 : i32, ssbuffer.core_type = "CUBE"} ins(%scaled, %rhs : tensor<4x4xf32>, tensor<4x4xf32>) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  // CHECK: %[[CAST:[0-9]+]] = arith.truncf %[[MATMUL]] {ssbuffer.block_id = 7 : i32, ssbuffer.core_type = "CUBE"}
  %cast = arith.truncf %matmul {ssbuffer.block_id = 8 : i32, ssbuffer.core_type = "CUBE"} : tensor<4x4xf32> to tensor<4x4xf16>
  // CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[CAST]][0, 0] [%[[BOUNDS]]#1, 4] [1, 1] {ssbuffer.block_id = 7 : i32, ssbuffer.core_type = "CUBE"}
  %slice = tensor.extract_slice %cast[0, 0] [%bounds#1, 4] [1, 1] {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : tensor<4x4xf16> to tensor<?x4xf16>
  // CHECK: %[[VIEW:.*]] = memref.subview {{.*}}[%[[BOUNDS]]#1, 4] {{.*}}ssbuffer.block_id = 7 : i32, ssbuffer.core_type = "CUBE"
  %view = memref.subview %dst[0, 0] [%bounds#1, 4] [1, 1] {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : memref<4x4xf16> to memref<?x4xf16, strided<[4, 1]>>
  // CHECK: bufferization.materialize_in_destination %[[SLICE]] in writable %[[VIEW]] {ssbuffer.block_id = 7 : i32, ssbuffer.core_type = "CUBE"}
  bufferization.materialize_in_destination %slice in writable %view {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<?x4xf16>, memref<?x4xf16, strided<[4, 1]>>) -> ()
  return
}
