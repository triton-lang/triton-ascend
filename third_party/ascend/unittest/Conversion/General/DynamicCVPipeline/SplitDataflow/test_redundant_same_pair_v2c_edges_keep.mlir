// RUN: triton-opt --data-dependency-analysis --inter-core-transfer-and-sync %s | FileCheck %s

// Two values transferred from one V block to the same C block must both remain
// synchronized even when a route through another C block also reaches it.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @keep_same_pair_v2c_edges() {
    %cst = arith.constant {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} 1.0 : f32
    %empty1 = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %seed = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} ins(%cst : f32) outs(%empty1 : tensor<32x32xf32>) -> tensor<32x32xf32>
    %v1 = math.exp %seed {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %v2 = math.exp %v1 {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>

    %empty4 = tensor.empty() {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %m4 = linalg.matmul {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "CUBE"} ins(%v1, %v1 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%empty4 : tensor<32x32xf32>) -> tensor<32x32xf32>

    %empty6 = tensor.empty() {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %m6 = linalg.matmul {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "CUBE"} ins(%v1, %v2 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%empty6 : tensor<32x32xf32>) -> tensor<32x32xf32>
    return
  }
}

// CHECK-LABEL: func.func @keep_same_pair_v2c_edges
// CHECK: math.exp
// CHECK: math.exp
// CHECK: hivm.hir.copy {{.*}}transfer_id = 0
// CHECK: hivm.hir.sync_block_set {{.*}}transfer_id = 0
// CHECK: hivm.hir.copy {{.*}}transfer_id = 1
// CHECK: hivm.hir.sync_block_set {{.*}}transfer_id = 1
// CHECK: hivm.hir.copy {{.*}}transfer_id = 2
// CHECK: hivm.hir.sync_block_set {{.*}}transfer_id = 2
// CHECK: linalg.matmul {{.*}}block_id = 4
// CHECK: hivm.hir.sync_block_wait {{.*}}block_id = 6 {{.*}}transfer_id = 1
// CHECK: hivm.hir.sync_block_wait {{.*}}block_id = 6 {{.*}}transfer_id = 2
// CHECK: linalg.matmul {{.*}}block_id = 6
// CHECK: return
