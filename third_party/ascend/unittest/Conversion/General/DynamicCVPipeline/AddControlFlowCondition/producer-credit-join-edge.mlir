// RUN: triton-opt --add-control-flow-condition --split-input-file %s | FileCheck %s --check-prefix=OK

// The nsa_dkv kernel has a cube block that two vector blocks feed: the first
// vector block feeds it directly and the second one feeds it after the cube
// block of the middle of the chain. The edge of the second vector block is
// the last of the chain, and its producer credit is 1: the vector scope then
// runs one round ahead of the cube scope instead of two, and the steady state
// of the pipeline is V1V2V1V2 instead of V1V1V2V2.
//
// The credit is a property of the shape of the pipeline, not of the block ids
// and not of the name of the kernel, so the shape is found in the edges
// themselves:
//   - the join block is the block that more than one producer block feeds,
//   - the join edge is the edge of the producer that consumes cross core data
//     itself, it is the last edge of the chain.
//
// The dependency chain of the modules of this test is:
//   vector block 1 -> cube block 0 -> vector block 3 -> cube block 2
//   vector block 1 -------------------------------> cube block 2
// The cube block 2 is the join block, the edge 3 -> 2 is the join edge.
//
// The first module is the nsa_dkv kernel: the credit of the join edge is 1.
// OK-LABEL: func.func @parallel_nsa_compression_bwd_kernel_dkv
// The edge 1 -> 0 keeps the credit of the depth of its buffer.
// OK:      %[[D0:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[C0:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[COND0:.*]] = arith.cmpi slt, %[[D0]], %[[C0]] : i32
// The join edge 3 -> 2 follows the consumer side condition of the edge
// 0 -> 3, it has a credit of 1.
// OK:      %[[S:.*]] = arith.cmpi sgt, %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[D:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[C:.*]] = arith.constant 1 : i32
// OK-NEXT: %[[COND:.*]] = arith.cmpi slt, %[[D]], %[[C]] : i32
//
// The second module has the same blocks but the vector block 1 does not feed
// the cube block 2 any more: the cube block 2 has a single producer then, it
// is not a join block, and no edge of the module is a join edge. The credit
// of every edge stays the depth of its buffer, the tail of the chain is not
// lowered either.
// OK-LABEL: func.func @kernel_without_join
// OK:      %[[S2:.*]] = arith.cmpi sgt, %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[D2:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[C2:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[COND2:.*]] = arith.cmpi slt, %[[D2]], %[[C2]] : i32
//
// The third module is the nsa_dkv kernel with the ssbuffer.producer_credit
// attribute of the module. The attribute has the priority over the shape of
// the pipeline: the credit of the join edge is 2 again.
// OK-LABEL: func.func @nsa_dkv_join_with_override
// OK:      %[[S3:.*]] = arith.cmpi sgt, %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[D3:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[C3:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[COND3:.*]] = arith.cmpi slt, %[[D3]], %[[C3]] : i32
//
// The fourth module has two cube blocks that feed the same vector block:
//   vector block 1 -> cube block 0 -> vector block 3
//   vector block 1 -> cube block 4 -> vector block 3
// The vector block 3 is a join block, both cube blocks consume cross core
// data themselves and both of them have the chain depth 1. The depth does not
// tell which one of them is the tail of the chain, so no edge of the join
// block is a join edge: every edge keeps the credit of the depth of its
// buffer.
// OK-LABEL: func.func @two_cube_same_depth
// The cube scope of the module is the second scope of it.
// OK: scope.scope
// OK: scope.scope
// No conjunct of the cube scope compares a counter with a credit of 1: the
// credit of every edge of the join block is the depth of its buffer.
// OK-NOT: arith.cmpi slt, %{{.*}}, %c1_i32
// OK: ssbuffer.if = 4 : i32

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @parallel_nsa_compression_bwd_kernel_dkv(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32} {
    %c0_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
    %c8192_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 8192 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 128 : i32

    scope.scope : () -> () {
      %v_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g1b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g2 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g2b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g2b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The vector block 1 produces the group 1 for the cube block 0 and
        // the group 2 for the cube block 2.
        %t1 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xbf16>) outs(%v_g1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xbf16>) outs(%v_g1b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        %t2 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t2 : tensor<2x1x16x16xbf16>) outs(%v_g2 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32]}
        hivm.hir.copy ins(%t2 : tensor<2x1x16x16xbf16>) outs(%v_g2b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32]}
        // The vector block 3 consumes the group 3 of the cube block 0 and
        // produces the group 4 for the cube block 2.
        %m3 = memref.memory_space_cast %v_g3 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        %t4 = tensor.empty() {ssbuffer.block_id = 3 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t4 : tensor<2x1x16x16xbf16>) outs(%v_g1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32]}
        hivm.hir.copy ins(%t4 : tensor<2x1x16x16xbf16>) outs(%v_g1b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32]}
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}

    scope.scope : () -> () {
      %c_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g2 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g4 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The cube block 0 consumes the group 1 of the vector block 1 and
        // produces the group 3 for the vector block 3.
        %conv_0 = hivm.hir.convert_layout %c_g1 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        %t3 = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32]} ins(%t3 : tensor<16x32xf32>) outs(%c_g3 : memref<16x32xf32, #hivm.address_space<ub>>)
        // The cube block 2 consumes the group 2 of the vector block 1 and the
        // group 4 of the vector block 3.
        %conv_2 = hivm.hir.convert_layout %c_g2 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 2 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        %conv_2b = hivm.hir.convert_layout %c_g4 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 2 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return {ssbuffer.core_type = "VECTOR"}
  }
}
// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @kernel_without_join(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32} {
    %c0_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
    %c8192_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 8192 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 128 : i32

    scope.scope : () -> () {
      %v_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g1b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The vector block 1 produces the group 1 for the cube block 0.
        %t1 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xbf16>) outs(%v_g1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xbf16>) outs(%v_g1b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        // The vector block 3 consumes the group 3 of the cube block 0 and
        // produces the group 4 for the cube block 2.
        %m3 = memref.memory_space_cast %v_g3 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        %t4 = tensor.empty() {ssbuffer.block_id = 3 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t4 : tensor<2x1x16x16xbf16>) outs(%v_g1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32]}
        hivm.hir.copy ins(%t4 : tensor<2x1x16x16xbf16>) outs(%v_g1b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32]}
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}

    scope.scope : () -> () {
      %c_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g4 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The cube block 0 consumes the group 1 of the vector block 1 and
        // produces the group 3 for the vector block 3.
        %conv_0 = hivm.hir.convert_layout %c_g1 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        %t3 = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32]} ins(%t3 : tensor<16x32xf32>) outs(%c_g3 : memref<16x32xf32, #hivm.address_space<ub>>)
        // The cube block 2 consumes the group 4 of the vector block 3.
        %conv_2b = hivm.hir.convert_layout %c_g4 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 2 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return {ssbuffer.core_type = "VECTOR"}
  }
}
// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.producer_credit = [[3, 2, 2]]} {
  func.func @nsa_dkv_join_with_override(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32} {
    %c0_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
    %c8192_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 8192 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 128 : i32

    scope.scope : () -> () {
      %v_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g1b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g2 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g2b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g2b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The vector block 1 produces the group 1 for the cube block 0 and
        // the group 2 for the cube block 2.
        %t1 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xbf16>) outs(%v_g1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xbf16>) outs(%v_g1b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        %t2 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t2 : tensor<2x1x16x16xbf16>) outs(%v_g2 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32]}
        hivm.hir.copy ins(%t2 : tensor<2x1x16x16xbf16>) outs(%v_g2b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32]}
        // The vector block 3 consumes the group 3 of the cube block 0 and
        // produces the group 4 for the cube block 2.
        %m3 = memref.memory_space_cast %v_g3 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        %t4 = tensor.empty() {ssbuffer.block_id = 3 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t4 : tensor<2x1x16x16xbf16>) outs(%v_g1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32]}
        hivm.hir.copy ins(%t4 : tensor<2x1x16x16xbf16>) outs(%v_g1b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32]}
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}

    scope.scope : () -> () {
      %c_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g2 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g4 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The cube block 0 consumes the group 1 of the vector block 1 and
        // produces the group 3 for the vector block 3.
        %conv_0 = hivm.hir.convert_layout %c_g1 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        %t3 = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32]} ins(%t3 : tensor<16x32xf32>) outs(%c_g3 : memref<16x32xf32, #hivm.address_space<ub>>)
        // The cube block 2 consumes the group 2 of the vector block 1 and the
        // group 4 of the vector block 3.
        %conv_2 = hivm.hir.convert_layout %c_g2 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 2 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        %conv_2b = hivm.hir.convert_layout %c_g4 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 2 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [4 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return {ssbuffer.core_type = "VECTOR"}
  }
}
// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @two_cube_same_depth(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32} {
    %c0_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
    %c8192_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 8192 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 128 : i32

    scope.scope : () -> () {
      %v_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g1b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g1b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g2 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g2b = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_g2b {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %v_g4 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_g4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The vector block 1 produces the group 1 for the cube block 0 and
        // the group 2 for the cube block 4.
        %t1 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xbf16>) outs(%v_g1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        hivm.hir.copy ins(%t1 : tensor<2x1x16x16xbf16>) outs(%v_g1b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        %t2 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%t2 : tensor<2x1x16x16xbf16>) outs(%v_g2 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32]}
        hivm.hir.copy ins(%t2 : tensor<2x1x16x16xbf16>) outs(%v_g2b : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32]}
        // The vector block 3 consumes the group 3 of the cube block 0 and
        // the group 4 of the cube block 4.
        %m3 = memref.memory_space_cast %v_g3 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        %m4 = memref.memory_space_cast %v_g4 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32, ssbuffer.crossCoreDeps = [4 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}

    scope.scope : () -> () {
      %c_g1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g2 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_g2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %c_g3 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_g3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %c_g4 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_g4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x32xf32, #hivm.address_space<ub>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // The cube block 0 consumes the group 1 of the vector block 1 and
        // produces the group 3 for the vector block 3.
        %conv_0 = hivm.hir.convert_layout %c_g1 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        %t3 = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32]} ins(%t3 : tensor<16x32xf32>) outs(%c_g3 : memref<16x32xf32, #hivm.address_space<ub>>)
        %t3b = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32]} ins(%t3b : tensor<16x32xf32>) outs(%c_g3 : memref<16x32xf32, #hivm.address_space<ub>>)
        // The cube block 4 consumes the group 2 of the vector block 1 and
        // produces the group 4 for the vector block 3.
        %conv_4 = hivm.hir.convert_layout %c_g2 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [2 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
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
