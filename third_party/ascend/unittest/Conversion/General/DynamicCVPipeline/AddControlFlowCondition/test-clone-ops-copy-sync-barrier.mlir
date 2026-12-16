// RUN: triton-opt --clone-ops --allow-unregistered-dialect %s | FileCheck %s

// Regression test for CloneOps cleanup ordering.
//
// Block 10 has an alloc -> alloc -> memref.copy production chain. The copy is
// followed by a sync_block_set before the consumer (block 11's memref.load).
// When Rule 1 is applied after the MemoryDependenceGraph is built, the cloned
// sync_block_set is an unknown barrier: it becomes the exec-after predecessor
// of the consumer, hides the copy's live use, and Rule 3 erases the cloned
// copy (and then cascades through its producers).
//
// Rule 1 must erase cloned handshakes before the graph is built, so the cloned
// copy survives and the consumer still reads the cloned destination buffer.

// CHECK-LABEL: func.func @clone_copy_before_sync_barrier
// CHECK: %[[SRC:.*]] = memref.alloc() {ssbuffer.block_id = 11 : i32, ssbuffer.clone = 10 : i32}
// CHECK: %[[DST:.*]] = memref.alloc() {ssbuffer.block_id = 11 : i32, ssbuffer.clone = 10 : i32}
// CHECK: memref.copy %[[SRC]], %[[DST]] {ssbuffer.block_id = 11 : i32, ssbuffer.clone = 10 : i32}
// CHECK-NOT: hivm.hir.sync_block_set {{.*}}ssbuffer.clone = 10
// CHECK: %{{.*}} = memref.load %[[DST]]

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @clone_copy_before_sync_barrier() attributes {global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %c0_i32 = arith.constant 0 : i32
    %c10_i32 = arith.constant 10 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    scope.scope : () -> () {
      scf.for %iv = %c0_i32 to %c10_i32 step %c1_i32 : i32 {
        %src = memref.alloc() {ssbuffer.block_id = 10 : i32} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        %dst = memref.alloc() {ssbuffer.block_id = 10 : i32} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        memref.copy %src, %dst {ssbuffer.block_id = 10 : i32} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>> to memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.sync_block_set {ssbuffer.block_id = 10 : i32}[<CUBE>, <PIPE_M>, <PIPE_MTE3>] flag = 1
        %v = memref.load %dst[%c0, %c0, %c0, %c0] {ssbuffer.block_id = 11 : i32} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %dst {effects = ["write", "read"], ssbuffer.block_id = 11 : i32} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
      } {ssbuffer.block_id = 10 : i32, ssbuffer.main_loop = 0 : i32}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return
  }
}
