// RUN: triton-opt %s --add-block-id-for-control-ops --data-dependency-analysis --inter-core-transfer-and-sync | FileCheck %s --implicit-check-not="PIPE_V>"

// A CUBE matmul result is consumed on the VECTOR side only by scalar
// computation: tensor.reshape (transparent non-vf op) -> tensor.extract ->
// arith.divf. The CUBE->VECTOR fixpipe sync pair must ride PIPE_S
// (pipefix pipes) instead of PIPE_V, so the VECTOR-side wait orders against
// scalar-pipe work.

// CHECK-LABEL: func.func @test_cross_core_scaler_user
// CHECK: hivm.hir.sync_block_wait {{.*}}[<CUBE>, <PIPE_S>, <PIPE_FIX>] flag = [[FLAG:.*]]
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: ins({{%.*}} : tensor<1x1xf32>)
// CHECK-SAME: outs({{%.*}} : memref<1x1xf32, #hivm.address_space<ub>>)
// CHECK: hivm.hir.sync_block_set {{.*}}[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = [[FLAG]]
// CHECK: hivm.hir.sync_block_wait {{.*}}[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = [[FLAG]]
// CHECK: %[[R:.*]] = tensor.reshape {{%.*}}({{%.*}}) {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<1x1xf32>, tensor<1xi64>) -> tensor<1xf32>
// CHECK: tensor.extract %[[R]][{{%.*}}] {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : tensor<1xf32>
// CHECK: arith.divf {{%.*}}, {{%.*}} {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : f32
// CHECK: hivm.hir.sync_block_set {{.*}}[<VECTOR>, <PIPE_S>, <PIPE_FIX>] flag = [[FLAG]]

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_cross_core_scaler_user() {
    // CUBE block 1: matmul init and A/B operands (loop-invariant).
    %cst = arith.constant 0.000000e+00 : f32
    %empty = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<1x1xf32>
    %init = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%cst : f32) outs(%empty : tensor<1x1xf32>) -> tensor<1x1xf32>
    %a_empty = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<1x32xf32>
    %a = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%cst : f32) outs(%a_empty : tensor<1x32xf32>) -> tensor<1x32xf32>
    %b_empty = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x1xf32>
    %b = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%cst : f32) outs(%b_empty : tensor<32x1xf32>) -> tensor<32x1xf32>
    // VECTOR block 4: scaler-chain constants and the loop counter.
    %cst_1 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} dense<1> : tensor<1xi64>
    %c0 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} 0 : index
    %cst_3 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} 3.300000e+01 : f32
    %c0_i32 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} 0 : i32
    %c1_i32 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} 1 : i32
    %while = scf.while (%arg0 = %c0_i32) : (i32) -> (i32) {
      %cond = arith.cmpi slt, %arg0, %c1_i32 {ssbuffer.block_id = 7 : i32, ssbuffer.core_type = "VECTOR"} : i32
      scf.condition(%cond) {ssbuffer.core_type = "VECTOR"} %arg0 : i32
    } do {
    ^bb0(%arg0: i32):
      // CUBE block 3: matmul whose result is the cross-core payload.
      %mm = linalg.matmul {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE", ssbuffer.loop_carried_l0c} ins(%a, %b : tensor<1x32xf32>, tensor<32x1xf32>) outs(%init : tensor<1x1xf32>) -> tensor<1x1xf32>
      // VECTOR block 10: scaler user chain reshape -> extract -> divf.
      %reshape = tensor.reshape %mm(%cst_1) {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<1x1xf32>, tensor<1xi64>) -> tensor<1xf32>
      %extracted = tensor.extract %reshape[%c0] {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : tensor<1xf32>
      %scaled = arith.divf %extracted, %cst_3 {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : f32
      %next = arith.addi %arg0, %c1_i32 {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : i32
      scf.yield {ssbuffer.core_type = "VECTOR"} %next : i32
    } attributes {ssbuffer.core_type = "VECTOR"}
    return
  }
}
