// RUN: triton-opt --add-control-flow-condition %s | FileCheck %s --check-prefix=OK
// RUN: triton-opt --add-control-flow-condition %s | FileCheck %s --check-prefix=NOCREDIT

// The join edge of a cross-core chain is the edge of the producer that consumes
// cross-core data itself and has the greatest depth in the chain. Two producers of
// the same join block can have the same depth then: the shape does not tell which
// one of them is the tail of the chain.
//
// The rule lowered one of the two edges and the block ids decided which one: the
// edges are sorted by the block id before the rule runs, so the edge of the block
// with the smaller id was the one that was lowered. The block ids are the order the
// frontend gave to the blocks, they carry no meaning for the pipeline: the same
// pipeline got a different edge lowered when a block was renumbered.
//
// The join block has no join edge when the depth ties: every edge of it keeps the
// credit of the depth of its buffer.
//
// The rule follows the shape of the pipeline, the name of the kernel does not
// matter: the module of this test is not a kernel of the upstream repository.
//
// The dependency chain of the module of this test is:
//   vector block 1 -> cube block 0 -> vector block 3
//   vector block 1 -> cube block 4 -> vector block 3
// The vector block 3 is the join block, the cube block 0 and the cube block 4 are
// its two producers. Both of them consume cross-core data and both of them have the
// depth 1 in the chain: the depth does not tell which one of them is the tail of the
// chain, so no edge of the module is a join edge.
//
// The two edges of the vector block 1 keep the credit of the depth of their buffer.
// OK-LABEL: func.func @two_cube_same_depth
// OK:      %[[C1:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[COND1:.*]] = arith.cmpi slt, %{{.*}}, %[[C1]] : i32
// OK:      %[[C2:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[COND2:.*]] = arith.cmpi slt, %{{.*}}, %[[C2]] : i32
//
// The two edges of the cube block 4 that feed the join block keep the credit of the
// depth of their buffer as well.
// OK:      ssbuffer.if = 0 : i32
// OK:      %[[C3:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[COND3:.*]] = arith.cmpi slt, %{{.*}}, %[[C3]] : i32
// OK:      %[[C4:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[COND4:.*]] = arith.cmpi slt, %{{.*}}, %[[C4]] : i32
//
// No guard of the module compares a counter with a credit of 1: the join block has no
// join edge, so no edge of it was lowered.
// NOCREDIT-LABEL: func.func @two_cube_same_depth
// NOCREDIT-NOT: arith.cmpi slt, %{{.*}}, %c1_i32

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @two_cube_same_depth(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32} {
    %c0_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
    %c8192_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 8192 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 128 : i32

    scope.scope : () -> () {
      %v_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      %v_g1b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      %v_g2 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      %v_g2b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g2b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      %v_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %v_g4 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_g4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The vector block 1 produces the group 1 for the cube block 0 and the group 2
        // for the cube block 4.
        %t1 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xf16>
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xf16>) outs(%v_g1 : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xf16>) outs(%v_g1b : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        %t2 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xf16>
        hivm.hir.copy ins(%t2 : tensor<2x1x16x16xf16>) outs(%v_g2 : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32]}
        hivm.hir.copy ins(%t2 : tensor<2x1x16x16xf16>) outs(%v_g2b : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32]}
        // The vector block 3 consumes the group 3 of the cube block 0 and the group 4
        // of the cube block 4.
        %m3 = memref.memory_space_cast %v_g3 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        %m4 = memref.memory_space_cast %v_g4 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32, ssbuffer.crossCoreDeps = [4 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}

    scope.scope : () -> () {
      %c_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      %c_g2 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
      %c_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %c_g4 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_g4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The cube block 0 consumes the group 1 of the vector block 1 and produces the
        // group 3 for the vector block 3.
        %conv_0 = hivm.hir.convert_layout %c_g1 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32]} : (memref<2x1x16x16xf16, #hivm.address_space<cbuf>>) -> memref<16x32xf16, #hivm.address_space<cbuf>>
        %t3 = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32]} ins(%t3 : tensor<16x32xf32>) outs(%c_g3 : memref<16x32xf32, #hivm.address_space<ub>>)
        %t3b = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32]} ins(%t3b : tensor<16x32xf32>) outs(%c_g3 : memref<16x32xf32, #hivm.address_space<ub>>)
        // The cube block 4 consumes the group 2 of the vector block 1 and produces the
        // group 4 for the vector block 3.
        %conv_4 = hivm.hir.convert_layout %c_g2 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 0 : i32]} : (memref<2x1x16x16xf16, #hivm.address_space<cbuf>>) -> memref<16x32xf16, #hivm.address_space<cbuf>>
        %t5 = tensor.empty() {ssbuffer.block_id = 4 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 2 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32]} ins(%t5 : tensor<16x32xf32>) outs(%c_g4 : memref<16x32xf32, #hivm.address_space<ub>>)
        %t5b = tensor.empty() {ssbuffer.block_id = 4 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 2 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32]} ins(%t5b : tensor<16x32xf32>) outs(%c_g4 : memref<16x32xf32, #hivm.address_space<ub>>)
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return {ssbuffer.core_type = "VECTOR"}
  }
}
