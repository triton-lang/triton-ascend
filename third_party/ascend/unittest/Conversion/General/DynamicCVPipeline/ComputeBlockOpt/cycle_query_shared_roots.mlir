// RUN: triton-opt --unify-alloc-block %s | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // Several external roots share a dependency tail. Reusing visited across
  // roots must preserve successful unification for an acyclic query.
  // CHECK-LABEL: func.func @shared_tail
  func.func @shared_tail(%src: memref<4xf32>, %cond: i1, %x: i32) -> i32 {
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    // CHECK: memref.alloc() {ssbuffer.block_id = 3 : i32
    %alloc = memref.alloc() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "VECTOR"} : memref<4xf32>
    %view = memref.subview %alloc[0] [4] [1] {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "VECTOR"} : memref<4xf32> to memref<4xf32, strided<[1]>>
    scf.if %cond {
      // CHECK: linalg.fill {ssbuffer.block_id = 3 : i32
      linalg.fill {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "VECTOR"} ins(%zero : f32) outs(%alloc : memref<4xf32>)
    } {ssbuffer.block_id = 2 : i32}
    memref.copy %src, %view {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "VECTOR"} : memref<4xf32> to memref<4xf32, strided<[1]>>
    %base = arith.addi %x, %one {ssbuffer.block_id = 3 : i32} : i32
    %left = arith.addi %base, %one {ssbuffer.block_id = 4 : i32} : i32
    %right = arith.subi %base, %one {ssbuffer.block_id = 4 : i32} : i32
    %tail = arith.addi %left, %right {ssbuffer.block_id = 5 : i32} : i32
    return %tail : i32
  }

  // A path through an external block back into the target group must still
  // reject the merge. No visited state may leak from the previous query.
  // CHECK-LABEL: func.func @shared_tail_cycle
  func.func @shared_tail_cycle(%src: memref<4xf32>, %cond: i1, %x: i32) -> i32 {
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    // CHECK: memref.alloc() {ssbuffer.block_id = 11 : i32
    %alloc = memref.alloc() {ssbuffer.block_id = 11 : i32, ssbuffer.core_type = "VECTOR"} : memref<4xf32>
    %view = memref.subview %alloc[0] [4] [1] {ssbuffer.block_id = 13 : i32, ssbuffer.core_type = "VECTOR"} : memref<4xf32> to memref<4xf32, strided<[1]>>
    scf.if %cond {
      // CHECK: linalg.fill {ssbuffer.block_id = 12 : i32
      linalg.fill {ssbuffer.block_id = 12 : i32, ssbuffer.core_type = "VECTOR"} ins(%zero : f32) outs(%alloc : memref<4xf32>)
    } {ssbuffer.block_id = 12 : i32}
    memref.copy %src, %view {ssbuffer.block_id = 13 : i32, ssbuffer.core_type = "VECTOR"} : memref<4xf32> to memref<4xf32, strided<[1]>>
    %base = arith.addi %x, %one {ssbuffer.block_id = 13 : i32} : i32
    %left = arith.addi %base, %one {ssbuffer.block_id = 14 : i32} : i32
    %right = arith.subi %base, %one {ssbuffer.block_id = 14 : i32} : i32
    %tail = arith.addi %left, %right {ssbuffer.block_id = 15 : i32} : i32
    %back = arith.addi %tail, %one {ssbuffer.block_id = 13 : i32} : i32
    return %back : i32
  }
}
