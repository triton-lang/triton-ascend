// RUN: triton-opt --data-dependency-analysis --inter-core-transfer-and-sync %s | FileCheck %s
 module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {

// A C->V edge from a top-level block must keep its sync when the only
// alternative path runs through a loop body region.
  func.func @keep_c2v_edge_across_loop_region(%a: tensor<32x32xf16>) {
    %c0 = arith.constant {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} 0 : index
    %c1 = arith.constant {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} 1 : index
    %c2 = arith.constant {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} 2 : index
    %zero = arith.constant {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} 0.0 : f32
    %emptyA = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %initA = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%zero : f32) outs(%emptyA : tensor<32x32xf32>) -> tensor<32x32xf32>
    %matA = linalg.matmul {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%a, %a : tensor<32x32xf16>, tensor<32x32xf16>) outs(%initA : tensor<32x32xf32>) -> tensor<32x32xf32>

    scf.for %iv = %c0 to %c2 step %c1 {
      %emptyB = tensor.empty() {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
      %initB = linalg.fill {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} ins(%zero : f32) outs(%emptyB : tensor<32x32xf32>) -> tensor<32x32xf32>
      %matB = linalg.matmul {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} ins(%a, %a : tensor<32x32xf16>, tensor<32x32xf16>) outs(%initB : tensor<32x32xf32>) -> tensor<32x32xf32>
      %expB = math.exp %matB {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    }

    %expA = math.exp %matA {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    return
  }
}

// CHECK-LABEL: func.func @keep_c2v_edge_across_loop_region
// CHECK: hivm.hir.fixpipe {{.*}}ssbuffer.transfer_id = 1
// CHECK: hivm.hir.sync_block_set {{.*}}ssbuffer.transfer_id = 1
// CHECK: scf.for
// CHECK: hivm.hir.sync_block_wait {{.*}}ssbuffer.transfer_id = 0
// CHECK: }
// CHECK: hivm.hir.sync_block_wait {{.*}}ssbuffer.transfer_id = 1
// CHECK: memref.memory_space_cast {{.*}}ssbuffer.transfer_id = 1
// CHECK: math.exp
