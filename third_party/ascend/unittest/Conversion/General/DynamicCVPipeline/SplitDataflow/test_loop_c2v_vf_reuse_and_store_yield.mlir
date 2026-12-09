// RUN: triton-opt --add-block-id-for-control-ops --data-dependency-analysis --inter-core-transfer-and-sync --mark-main-loop %s | FileCheck %s

// CUBE -> VECTOR transfers inside loops whose received to_tensor user chain
// matches totensor -> addf -> (mulf -> extract_slice -> store-like)*, with
// the addf result ALSO loop-carried through scf.yield (accumulator re-entering
// through the iter arg). Two variants live in the same function:
//   * first loop:  single mulf branch (totensor -> addf -> mulf -> extract_slice -> store)
//   * second loop: addf fans out into two parallel mulf branches, each ending
//                  in extract_slice -> store-like
// Neither the loop-carried use nor the fan-out breaks the forwarding shape,
// so the loop for-write sync pair must still switch to PIPE_MTE3 -> PIPE_FIX.

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_loop_c2v_vf_reuse_and_store_chain(%arg0: memref<256x256xf16>, %arg1: memref<256x256xf32>, %arg2: memref<256x256xf32>) {
    %c0 = arith.constant {ssbuffer.block_id = 5 : i32, ssbuffer.core_type = "CUBE"} 0 : index
    %c1 = arith.constant {ssbuffer.block_id = 5 : i32, ssbuffer.core_type = "CUBE"} 1 : index
    %c4 = arith.constant {ssbuffer.block_id = 5 : i32, ssbuffer.core_type = "CUBE"} 4 : index
    %cst0 = arith.constant {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "VECTOR"} 0.000000e+00 : f32
    %empty_acc = tensor.empty() {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
    %acc_init = linalg.fill {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "VECTOR"} ins(%cst0 : f32) outs(%empty_acc : tensor<256x256xf32>) -> tensor<256x256xf32>

    // First loop: single branch totensor -> addf -> mulf -> extract_slice -> store,
    // addf result loop-carried through scf.yield.
    scf.for %iv_a = %c0 to %c4 step %c1 iter_args(%acc_a = %acc_init) -> (tensor<256x256xf32>) {
      %cst1 = arith.constant {ssbuffer.block_id = 9 : i32, ssbuffer.core_type = "VECTOR"} 1.000000e+00 : f32
      %empty_pre = tensor.empty() {ssbuffer.block_id = 9 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
      %scale = linalg.fill {ssbuffer.block_id = 9 : i32, ssbuffer.core_type = "VECTOR"} ins(%cst1 : f32) outs(%empty_pre : tensor<256x256xf32>) -> tensor<256x256xf32>

      %empty = tensor.empty() {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} : tensor<256x256xf32>
      %alloc = memref.alloc() {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} : memref<256x256xf16>
      %t0 = bufferization.to_tensor %alloc {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} : memref<256x256xf16> to tensor<256x256xf16>
      %cst = arith.constant {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} 0.000000e+00 : f16
      %init = linalg.fill {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} ins(%cst : f16) outs(%empty : tensor<256x256xf32>) -> tensor<256x256xf32>
      %mat = linalg.matmul {input_precision = "ieee", ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} ins(%t0, %t0 : tensor<256x256xf16>, tensor<256x256xf16>) outs(%init : tensor<256x256xf32>) -> tensor<256x256xf32>

      %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [0], sizes: [256, 256], strides: [256, 1] {ssbuffer.block_id = 11 : i32, ssbuffer.core_type = "VECTOR"} : memref<256x256xf32> to memref<256x256xf32, strided<[256, 1], offset: ?>>
      %subview = memref.subview %reinterpret_cast[0, 0] [256, 256] [1, 1] {ssbuffer.block_id = 11 : i32, ssbuffer.core_type = "VECTOR"} : memref<256x256xf32, strided<[256, 1], offset: ?>> to memref<256x256xf32, strided<[256, 1], offset: ?>>
      %add_a = arith.addf %mat, %acc_a {ssbuffer.block_id = 11 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
      %mul_a = arith.mulf %add_a, %scale {ssbuffer.block_id = 11 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
      %slice_a = tensor.extract_slice %mul_a[0, 0] [256, 256] [1, 1] {ssbuffer.block_id = 11 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32> to tensor<256x256xf32>
      bufferization.materialize_in_destination %slice_a in writable %subview {ssbuffer.block_id = 11 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<256x256xf32>, memref<256x256xf32, strided<[256, 1], offset: ?>>) -> ()
      scf.yield %add_a : tensor<256x256xf32>
    }

    // Second loop: addf fans out into two parallel branches, each
    // mulf -> extract_slice -> store-like, addf result loop-carried too.
    %c0_b = arith.constant {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "CUBE"} 0 : index
    %c1_b = arith.constant {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "CUBE"} 1 : index
    %c4_b = arith.constant {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "CUBE"} 4 : index
    %cst0_b = arith.constant {ssbuffer.block_id = 16 : i32, ssbuffer.core_type = "VECTOR"} 0.000000e+00 : f32
    %empty_acc_b = tensor.empty() {ssbuffer.block_id = 16 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
    %acc_init_b = linalg.fill {ssbuffer.block_id = 16 : i32, ssbuffer.core_type = "VECTOR"} ins(%cst0_b : f32) outs(%empty_acc_b : tensor<256x256xf32>) -> tensor<256x256xf32>
    scf.for %iv_b = %c0_b to %c4_b step %c1_b iter_args(%acc_b = %acc_init_b) -> (tensor<256x256xf32>) {
      %cst1_b = arith.constant {ssbuffer.block_id = 19 : i32, ssbuffer.core_type = "VECTOR"} 1.000000e+00 : f32
      %cst2_b = arith.constant {ssbuffer.block_id = 19 : i32, ssbuffer.core_type = "VECTOR"} 2.000000e+00 : f32
      %empty_pre_b = tensor.empty() {ssbuffer.block_id = 19 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
      %scale1 = linalg.fill {ssbuffer.block_id = 19 : i32, ssbuffer.core_type = "VECTOR"} ins(%cst1_b : f32) outs(%empty_pre_b : tensor<256x256xf32>) -> tensor<256x256xf32>
      %scale2 = linalg.fill {ssbuffer.block_id = 19 : i32, ssbuffer.core_type = "VECTOR"} ins(%cst2_b : f32) outs(%empty_pre_b : tensor<256x256xf32>) -> tensor<256x256xf32>

      %empty_b = tensor.empty() {ssbuffer.block_id = 23 : i32, ssbuffer.core_type = "CUBE"} : tensor<256x256xf32>
      %alloc_b = memref.alloc() {ssbuffer.block_id = 23 : i32, ssbuffer.core_type = "CUBE"} : memref<256x256xf16>
      %t0_b = bufferization.to_tensor %alloc_b {ssbuffer.block_id = 23 : i32, ssbuffer.core_type = "CUBE"} : memref<256x256xf16> to tensor<256x256xf16>
      %cst_b = arith.constant {ssbuffer.block_id = 23 : i32, ssbuffer.core_type = "CUBE"} 0.000000e+00 : f16
      %init_b = linalg.fill {ssbuffer.block_id = 23 : i32, ssbuffer.core_type = "CUBE"} ins(%cst_b : f16) outs(%empty_b : tensor<256x256xf32>) -> tensor<256x256xf32>
      %mat_b = linalg.matmul {input_precision = "ieee", ssbuffer.block_id = 23 : i32, ssbuffer.core_type = "CUBE"} ins(%t0_b, %t0_b : tensor<256x256xf16>, tensor<256x256xf16>) outs(%init_b : tensor<256x256xf32>) -> tensor<256x256xf32>

      %reinterpret_1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [256, 256], strides: [256, 1] {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : memref<256x256xf32> to memref<256x256xf32, strided<[256, 1], offset: ?>>
      %subview_1 = memref.subview %reinterpret_1[0, 0] [256, 256] [1, 1] {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : memref<256x256xf32, strided<[256, 1], offset: ?>> to memref<256x256xf32, strided<[256, 1], offset: ?>>
      %reinterpret_2 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [256, 256], strides: [256, 1] {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : memref<256x256xf32> to memref<256x256xf32, strided<[256, 1], offset: ?>>
      %subview_2 = memref.subview %reinterpret_2[0, 0] [256, 256] [1, 1] {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : memref<256x256xf32, strided<[256, 1], offset: ?>> to memref<256x256xf32, strided<[256, 1], offset: ?>>
      %add_b = arith.addf %mat_b, %acc_b {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
      %mul1 = arith.mulf %add_b, %scale1 {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
      %slice1 = tensor.extract_slice %mul1[0, 0] [256, 256] [1, 1] {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32> to tensor<256x256xf32>
      bufferization.materialize_in_destination %slice1 in writable %subview_1 {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<256x256xf32>, memref<256x256xf32, strided<[256, 1], offset: ?>>) -> ()
      %mul2 = arith.mulf %add_b, %scale2 {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32>
      %slice2 = tensor.extract_slice %mul2[0, 0] [256, 256] [1, 1] {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256x256xf32> to tensor<256x256xf32>
      bufferization.materialize_in_destination %slice2 in writable %subview_2 {ssbuffer.block_id = 21 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<256x256xf32>, memref<256x256xf32, strided<[256, 1], offset: ?>>) -> ()
      scf.yield %add_b : tensor<256x256xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func @test_loop_c2v_vf_reuse_and_store_chain

// CHECK: hivm.hir.sync_block_set {{.*}}[<VECTOR>, <PIPE_MTE3>, <PIPE_FIX>] flag = [[FLAG:[0-9]+]]
// CHECK: scf.for
// CHECK: hivm.hir.sync_block_wait {{.*}}[<CUBE>, <PIPE_MTE3>, <PIPE_FIX>] flag = [[FLAG]]
// CHECK: hivm.hir.fixpipe
// CHECK: hivm.hir.sync_block_set {{.*}}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = [[FLAG]]
// CHECK: hivm.hir.sync_block_wait {{.*}}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = [[FLAG]]
// CHECK: memref.memory_space_cast
// CHECK: bufferization.to_tensor
// CHECK: arith.addf
// CHECK: arith.mulf
// CHECK: tensor.extract_slice
// CHECK: bufferization.materialize_in_destination
// CHECK: hivm.hir.sync_block_set {{.*}}[<VECTOR>, <PIPE_MTE3>, <PIPE_FIX>] flag = [[FLAG]]
// CHECK: scf.yield
// CHECK: scf.for
// CHECK: hivm.hir.sync_block_wait {{.*}}[<CUBE>, <PIPE_MTE3>, <PIPE_FIX>] flag = [[FLAG]]
// CHECK: hivm.hir.fixpipe
// CHECK: hivm.hir.sync_block_set {{.*}}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = [[FLAG]]
// CHECK: hivm.hir.sync_block_wait {{.*}}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = [[FLAG]]
// CHECK: memref.memory_space_cast
// CHECK: bufferization.to_tensor
// CHECK: arith.addf
// CHECK: arith.mulf
// CHECK: tensor.extract_slice
// CHECK: bufferization.materialize_in_destination
// CHECK: arith.mulf
// CHECK: tensor.extract_slice
// CHECK: bufferization.materialize_in_destination
// CHECK: hivm.hir.sync_block_set {{.*}}[<VECTOR>, <PIPE_MTE3>, <PIPE_FIX>] flag = [[FLAG]]
// CHECK: scf.yield
// CHECK: hivm.hir.sync_block_wait {{.*}}[<CUBE>, <PIPE_MTE3>, <PIPE_FIX>] flag = [[FLAG]]
