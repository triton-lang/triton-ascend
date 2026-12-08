// RUN: triton-opt --add-control-flow-condition --split-input-file %s | FileCheck %s --check-prefix=OK

// The producer credit of a cross-core edge is the number of rounds the
// producer of the edge may run ahead of its consumer. It is the depth of the
// buffer of the edge by default. The ssbuffer.producer_credit attribute
// changes it, one [producerBlockId, consumerBlockId, credit] triple per edge.
//
// The attribute of the function has the priority over the attribute of the
// module.
//
// The dependency chain of the modules of this test is:
//   cube block 0 -> vector block 1 -> cube block 2
// The edge 1 -> 2 is the only one that is overridden. Its producer is the
// vector block 1, so the credit of the edge is in the guard of the vector
// scope.
//
// The first module has no producer credit: the credit of the edge 1 -> 2 is
// the depth of the buffer of the edge, 2.
// OK-LABEL: func.func @producer_credit_default
// OK:      %[[CDIFF:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[CCOND:.*]] = arith.cmpi sgt, %[[CDIFF]], %{{.*}} : i32
// OK-NEXT: %[[PDIFF:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[CREDIT:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[PCOND:.*]] = arith.cmpi slt, %[[PDIFF]], %[[CREDIT]] : i32
//
// The second module overrides the credit of the edge 1 -> 2 with the
// ssbuffer.producer_credit attribute of the module.
// OK-LABEL: func.func @producer_credit_module_attribute
// OK:      %[[CDIFF:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[CCOND:.*]] = arith.cmpi sgt, %[[CDIFF]], %{{.*}} : i32
// OK-NEXT: %[[PDIFF:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[CREDIT:.*]] = arith.constant 1 : i32
// OK-NEXT: %[[PCOND:.*]] = arith.cmpi slt, %[[PDIFF]], %[[CREDIT]] : i32
// The edge 0 -> 1 is not overridden, its credit stays the depth of its
// buffer. Its producer is the cube block 0, its guard is in the cube scope.
// OK:      hivm.tcore_type = #hivm.tcore_type<VECTOR>
// OK:      %[[PDIFF0:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[CREDIT0:.*]] = arith.constant 2 : i32
// OK-NEXT: %[[PCOND0:.*]] = arith.cmpi slt, %[[PDIFF0]], %[[CREDIT0]] : i32
//
// The third module has the attribute of the module and the attribute of the
// function. The attribute of the function has the priority: the credit of the
// edge 1 -> 2 is 1 and not the 2 of the attribute of the module.
// OK-LABEL: func.func @producer_credit_function_attribute
// OK:      %[[CDIFF:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[CCOND:.*]] = arith.cmpi sgt, %[[CDIFF]], %{{.*}} : i32
// OK-NEXT: %[[PDIFF:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// OK-NEXT: %[[CREDIT:.*]] = arith.constant 1 : i32
// OK-NEXT: %[[PCOND:.*]] = arith.cmpi slt, %[[PDIFF]], %[[CREDIT]] : i32

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @producer_credit_default(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32} {
    %c0_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
    %c8192_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 8192 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 128 : i32

    scope.scope : () -> () {
      %v_c0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_c0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %v_p0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_p0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_p1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_p1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // Vector block 1 consumes the group 0 of the cube block 0 and
        // produces the group 1 of the cube block 2.
        %memspacecast_0 = memref.memory_space_cast %v_c0 {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        %reshape_0 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%reshape_0 : tensor<2x1x16x16xbf16>) outs(%v_p0 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        hivm.hir.copy ins(%reshape_0 : tensor<2x1x16x16xbf16>) outs(%v_p1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}

    scope.scope : () -> () {
      %c_p0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_p0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %c_p1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_p1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %c_c0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_c0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // Cube block 0 produces the group 0 of the vector block 1 and cube
        // block 2 consumes the group 1 of the vector block 1.
        %tensor_0 = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32]} ins(%tensor_0 : tensor<16x32xf32>) outs(%c_p0 : memref<16x32xf32, #hivm.address_space<ub>>)
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32]} ins(%tensor_0 : tensor<16x32xf32>) outs(%c_p1 : memref<16x32xf32, #hivm.address_space<ub>>)
        %conv_0 = hivm.hir.convert_layout %c_c0 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 2 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return {ssbuffer.core_type = "VECTOR"}
  }
}
// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.producer_credit = [[1, 2, 1]]} {
  func.func @producer_credit_module_attribute(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32} {
    %c0_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
    %c8192_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 8192 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 128 : i32

    scope.scope : () -> () {
      %v_c0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_c0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %v_p0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_p0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_p1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_p1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // Vector block 1 consumes the group 0 of the cube block 0 and
        // produces the group 1 of the cube block 2.
        %memspacecast_0 = memref.memory_space_cast %v_c0 {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        %reshape_0 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%reshape_0 : tensor<2x1x16x16xbf16>) outs(%v_p0 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        hivm.hir.copy ins(%reshape_0 : tensor<2x1x16x16xbf16>) outs(%v_p1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}

    scope.scope : () -> () {
      %c_p0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_p0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %c_p1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_p1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %c_c0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_c0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // Cube block 0 produces the group 0 of the vector block 1 and cube
        // block 2 consumes the group 1 of the vector block 1.
        %tensor_0 = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32]} ins(%tensor_0 : tensor<16x32xf32>) outs(%c_p0 : memref<16x32xf32, #hivm.address_space<ub>>)
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32]} ins(%tensor_0 : tensor<16x32xf32>) outs(%c_p1 : memref<16x32xf32, #hivm.address_space<ub>>)
        %conv_0 = hivm.hir.convert_layout %c_c0 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 2 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return {ssbuffer.core_type = "VECTOR"}
  }
}
// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.producer_credit = [[1, 2, 2]]} {
  func.func @producer_credit_function_attribute(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32, ssbuffer.producer_credit = [[1, 2, 1]]} {
    %c0_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
    %c8192_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 8192 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 12 : i32} 128 : i32

    scope.scope : () -> () {
      %v_c0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %v_c0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %v_p0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_p0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      %v_p1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %v_p1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // Vector block 1 consumes the group 0 of the cube block 0 and
        // produces the group 1 of the cube block 2.
        %memspacecast_0 = memref.memory_space_cast %v_c0 {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 0 : i32]} : memref<16x32xf32, #hivm.address_space<ub>> to memref<16x32xf32>
        %reshape_0 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<2x1x16x16xbf16>
        hivm.hir.copy ins(%reshape_0 : tensor<2x1x16x16xbf16>) outs(%v_p0 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        hivm.hir.copy ins(%reshape_0 : tensor<2x1x16x16xbf16>) outs(%v_p1 : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 1 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32]}
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}

    scope.scope : () -> () {
      %c_p0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_p0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %c_p1 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      annotation.mark %c_p1 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 0 : i32} : memref<16x32xf32, #hivm.address_space<ub>>
      %c_c0 = memref.alloc() {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %c_c0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 1 : i32} : memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>

      %10:2 = scf.for %arg16 = %c0_i32 to %c8192_i32 step %c128_i32 iter_args(%arg17 = %c0_i32, %arg18 = %c0_i32) -> (i32, i32) : i32 {
        // Cube block 0 produces the group 0 of the vector block 1 and cube
        // block 2 consumes the group 1 of the vector block 1.
        %tensor_0 = tensor.empty() {ssbuffer.block_id = 0 : i32} : tensor<16x32xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32]} ins(%tensor_0 : tensor<16x32xf32>) outs(%c_p0 : memref<16x32xf32, #hivm.address_space<ub>>)
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 0 : i32, ssbuffer.transfer_id = 0 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32]} ins(%tensor_0 : tensor<16x32xf32>) outs(%c_p1 : memref<16x32xf32, #hivm.address_space<ub>>)
        %conv_0 = hivm.hir.convert_layout %c_c0 output_shape [16, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 2 : i32, ssbuffer.transfer_id = 1 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32]} : (memref<2x1x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<16x32xbf16, #hivm.address_space<cbuf>>
        scf.yield %arg17, %arg18 : i32, i32
      } {ssbuffer.block_id = 12 : i32, ssbuffer.main_loop = 0 : i64}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return {ssbuffer.core_type = "VECTOR"}
  }
}
