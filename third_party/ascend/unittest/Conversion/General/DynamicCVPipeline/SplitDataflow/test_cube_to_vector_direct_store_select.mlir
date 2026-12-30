// RUN: triton-opt %s --add-block-id-for-control-ops --data-dependency-analysis --inter-core-transfer-and-sync | FileCheck %s

// A CUBE matmul result consumed on the VECTOR side through the zero-merge of
// `tl.where(cond, x, 0)`: an in-place zero `linalg.fill` on the transferred
// tensor, an `arith.select` merging it, then `tensor.extract_slice` ->
// `bufferization.materialize_in_destination`. Neither the fill nor the select
// computes on the transferred data, so the CUBE->VECTOR sync pair must ride
// the store pipe (`PIPE_FIX` -> `PIPE_MTE3`), not `PIPE_V`.

// CHECK-LABEL: func.func @test_cube_to_vector_direct_store_select
// CHECK: hivm.hir.sync_block_set {{.*}}[<CUBE>, <PIPE_FIX>, <PIPE_MTE3>] flag = [[FLAG:.*]]
// CHECK: hivm.hir.sync_block_wait {{.*}}[<VECTOR>, <PIPE_FIX>, <PIPE_MTE3>] flag = [[FLAG]]
// CHECK-NOT: hivm.hir.sync_block_wait {{.*}}[<VECTOR>, <PIPE_FIX>, <PIPE_V>]
// CHECK: bufferization.materialize_in_destination

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_cube_to_vector_direct_store_select(%arg0: memref<64x16xf32>) {
    %cst = arith.constant 0.000000e+00 : f32
    %a_empty = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<64x16xf32>
    %b_empty = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32>
    %init_empty = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<64x16xf32>
    %a = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%cst : f32) outs(%a_empty : tensor<64x16xf32>) -> tensor<64x16xf32>
    %b = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%cst : f32) outs(%b_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %init = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%cst : f32) outs(%init_empty : tensor<64x16xf32>) -> tensor<64x16xf32>
    %cond = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} dense<1> : tensor<64x16xi1>
    %out = memref.reinterpret_cast %arg0 to offset: [0], sizes: [64, 16], strides: [16, 1] {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} : memref<64x16xf32> to memref<64x16xf32, strided<[16, 1], offset: ?>>
    %mm = linalg.matmul {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE", ssbuffer.loop_carried_l0c} ins(%a, %b : tensor<64x16xf32>, tensor<16x16xf32>) outs(%init : tensor<64x16xf32>) -> tensor<64x16xf32>
    %zero = linalg.fill {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR", ssbuffer.for_may_not_exec} ins(%cst : f32) outs(%mm : tensor<64x16xf32>) -> tensor<64x16xf32>
    %sel = arith.select %cond, %mm, %zero {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR", ssbuffer.for_may_not_exec} : tensor<64x16xi1>, tensor<64x16xf32>
    %slice = tensor.extract_slice %sel[0, 0] [64, 16] [1, 1] {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : tensor<64x16xf32> to tensor<64x16xf32>
    bufferization.materialize_in_destination %slice in writable %out {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<64x16xf32>, memref<64x16xf32, strided<[16, 1], offset: ?>>) -> ()
    return
  }
}
