// RUN: triton-opt --data-dependency-analysis --inter-core-transfer-and-sync %s | FileCheck %s

// A multi-result loop can carry a CUBE value in a non-zero slot. The consumer
// core type for an init operand must be looked up at the tied yield operand's
// slot, not at result 0 or the condition operands; otherwise the CUBE result
// is misread as VECTOR and a bogus CubeToVector dependency/transfer is created.
// The while conditions carry the opposite slot values on purpose.

// CHECK-LABEL: func.func @for_init_cube_second_result
// CHECK-NOT: hivm.hir.sync_block
// CHECK-NOT: ssbuffer.transfer_id
// CHECK: return

// CHECK-LABEL: func.func @while_init_cube_second_result
// CHECK-NOT: hivm.hir.sync_block
// CHECK-NOT: ssbuffer.transfer_id
// CHECK: return

// CHECK-LABEL: func.func @while_init_cube_computed_yield
// CHECK-NOT: hivm.hir.sync_block
// CHECK-NOT: ssbuffer.transfer_id
// CHECK: return

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @for_init_cube_second_result(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %init: tensor<16x16xf32>) {
    %c0 = arith.constant {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} 0 : index
    %c1 = arith.constant {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} 1 : index
    %cube = linalg.matmul {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %res:2 = scf.for %i = %c0 to %c1 step %c1 iter_args(%x = %init, %y = %cube) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
      scf.yield {ssbuffer.core_type = "VECTOR, CUBE"} %x, %y : tensor<16x16xf32>, tensor<16x16xf32>
    } {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "VECTOR, CUBE"}
    return
  }

  func.func @while_init_cube_second_result(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %init: tensor<16x16xf32>) {
    %c0 = arith.constant {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} 0 : i32
    %c1 = arith.constant {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} 1 : i32
    %cube = linalg.matmul {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %res:2 = scf.while (%x = %init, %y = %cube) : (tensor<16x16xf32>, tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
      %cond = arith.cmpi slt, %c0, %c1 {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} : i32
      scf.condition(%cond) {ssbuffer.core_type = "CUBE, VECTOR"} %x, %y : tensor<16x16xf32>, tensor<16x16xf32>
    } do {
    ^bb0(%x2: tensor<16x16xf32>, %y2: tensor<16x16xf32>):
      scf.yield {ssbuffer.core_type = "VECTOR, CUBE"} %x2, %y2 : tensor<16x16xf32>, tensor<16x16xf32>
    } attributes {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR, CUBE"}
    return
  }

  func.func @while_init_cube_computed_yield(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %init: tensor<16x16xf32>) {
    %c0 = arith.constant {ssbuffer.block_id = 5 : i32, ssbuffer.core_type = "CUBE"} 0 : i32
    %c1 = arith.constant {ssbuffer.block_id = 5 : i32, ssbuffer.core_type = "CUBE"} 1 : i32
    %cube = linalg.matmul {ssbuffer.block_id = 5 : i32, ssbuffer.core_type = "CUBE"} ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %res:2 = scf.while (%x = %init, %y = %cube) : (tensor<16x16xf32>, tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
      %cond = arith.cmpi slt, %c0, %c1 {ssbuffer.block_id = 5 : i32, ssbuffer.core_type = "CUBE"} : i32
      scf.condition(%cond) {ssbuffer.core_type = "CUBE, VECTOR"} %x, %y : tensor<16x16xf32>, tensor<16x16xf32>
    } do {
    ^bb0(%x2: tensor<16x16xf32>, %y2: tensor<16x16xf32>):
      %y3 = arith.addf %y2, %y2 {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32>
      scf.yield {ssbuffer.core_type = "VECTOR, CUBE"} %x2, %y3 : tensor<16x16xf32>, tensor<16x16xf32>
    } attributes {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "VECTOR, CUBE"}
    return
  }
}
