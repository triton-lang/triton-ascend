// Regression test for stale FlagIdManager.currentMaxId after FlagIdReuse.
//
// The alternating Cube->Vector / Vector->Cube chain below (17 transfers)
// exceeds the multi-buffer flag budget (MULTI_MAX_FLAG_ID = 6), so
// InterCoreTransferAndSync runs FlagIdReuse and compacts the flag ids in the
// IR (C->V transfers collapse to flag 0, V->C transfers to flag 1). The same
// FlagIdManager instance is then used by processCubeToVectorDirectStoreSync:
// the cube->vector direct-store sync must get the compact next id (flag = 2)
// instead of a stale pre-compaction id (e.g. flag = 14), which would exhaust
// the flag budget / emit the reserved PIPE_S id 15 and force a pipeline
// fallback.
//
// RUN: triton-opt --add-block-id-for-control-ops --data-dependency-analysis --inter-core-transfer-and-sync --mark-main-loop %s | FileCheck %s --implicit-check-not="flag = -1" --implicit-check-not="flag = 14" --implicit-check-not="flag = 15"

// CHECK-LABEL: func.func @flag_reuse_direct_store_compact
// Chain transfers are compacted by FlagIdReuse: C->V on flag 0, V->C on flag 1.
// CHECK: hivm.hir.sync_block_set {{.*}}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 0
// CHECK: hivm.hir.sync_block_wait {{.*}}[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
// The cube->vector direct-store sync gets the compact next id (2), not the
// stale pre-compaction id 14.
// CHECK: hivm.hir.sync_block_set {{.*}}[<CUBE>, <PIPE_FIX>, <PIPE_MTE3>] flag = 2
// CHECK: hivm.hir.sync_block_wait {{.*}}[<VECTOR>, <PIPE_FIX>, <PIPE_MTE3>] flag = 2
// CHECK-NEXT: bufferization.materialize_in_destination
// CHECK: return

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @flag_reuse_direct_store_compact(%d_arg0: memref<?xi8>, %d_arg1: memref<?xi8>, %d_arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %d_arg3: memref<?xf32> {tt.tensor_kind = 1 : i32}, %d_arg4: i32, %d_arg5: i32, %d_arg6: i32, %d_arg7: i32, %d_arg8: i32, %d_arg9: i32, %d_arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %d_cst = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} dense<256> : tensor<1xi64>
    %d_cst_0 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} dense<16> : tensor<2xi64>
    %d_c1_i32 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} 1 : i32
    %d_c0_i32 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} 0 : i32
    %d_cst_2 = arith.constant {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} 0.000000e+00 : f32
    %d_3 = arith.muli %d_arg8, %d_c1_i32 {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} : i32
    %d_4 = arith.index_cast %d_3 {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} : i32 to index
    %d_0 = tensor.empty() {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256xf32>
    %d_1 = linalg.fill {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} ins(%d_cst_2 : f32) outs(%d_0 : tensor<256xf32>) -> tensor<256xf32>
    %d_alloc = memref.alloc() {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} : memref<256xf32>
    %d_11 = bufferization.to_tensor %d_alloc restrict writable {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} : memref<256xf32> to tensor<256xf32>

    %d_cst_4 = arith.constant {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} 0.000000e+00 : f32
    %d_12 = tensor.empty() {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32>
    %d_13 = linalg.fill {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%d_cst_4 : f32) outs(%d_12 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %c_cst = arith.constant {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "CUBE"} 0.000000e+00 : f32
    %c_alloc = memref.alloc() {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "CUBE"} : memref<32x32xf32>
    %c_ta = bufferization.to_tensor %c_alloc restrict writable {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "CUBE"} : memref<32x32xf32> to tensor<32x32xf32>
    %c_empty = tensor.empty() {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_fill = linalg.fill {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "CUBE"} ins(%c_cst : f32) outs(%c_empty : tensor<32x32xf32>) -> tensor<32x32xf32>
    %c_mat = linalg.matmul {ssbuffer.block_id = 40 : i32, ssbuffer.core_type = "CUBE"} ins(%c_ta, %c_ta : tensor<32x32xf32>, tensor<32x32xf32>) outs(%c_fill : tensor<32x32xf32>) -> tensor<32x32xf32>
    %c_v2 = math.exp %c_mat {ssbuffer.block_id = 41 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %c_empty_3 = tensor.empty() {ssbuffer.block_id = 42 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_c3 = linalg.transpose ins(%c_v2 : tensor<32x32xf32>) outs(%c_empty_3 : tensor<32x32xf32>) permutation = [1, 0] {ssbuffer.block_id = 42 : i32, ssbuffer.core_type = "CUBE"}
    %c_v4 = math.exp %c_c3 {ssbuffer.block_id = 43 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %c_empty_5 = tensor.empty() {ssbuffer.block_id = 44 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_c5 = linalg.transpose ins(%c_v4 : tensor<32x32xf32>) outs(%c_empty_5 : tensor<32x32xf32>) permutation = [1, 0] {ssbuffer.block_id = 44 : i32, ssbuffer.core_type = "CUBE"}
    %c_v6 = math.exp %c_c5 {ssbuffer.block_id = 45 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %c_empty_7 = tensor.empty() {ssbuffer.block_id = 46 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_c7 = linalg.transpose ins(%c_v6 : tensor<32x32xf32>) outs(%c_empty_7 : tensor<32x32xf32>) permutation = [1, 0] {ssbuffer.block_id = 46 : i32, ssbuffer.core_type = "CUBE"}
    %c_v8 = math.exp %c_c7 {ssbuffer.block_id = 47 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %c_empty_9 = tensor.empty() {ssbuffer.block_id = 48 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_c9 = linalg.transpose ins(%c_v8 : tensor<32x32xf32>) outs(%c_empty_9 : tensor<32x32xf32>) permutation = [1, 0] {ssbuffer.block_id = 48 : i32, ssbuffer.core_type = "CUBE"}
    %c_v10 = math.exp %c_c9 {ssbuffer.block_id = 49 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %c_empty_11 = tensor.empty() {ssbuffer.block_id = 50 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_c11 = linalg.transpose ins(%c_v10 : tensor<32x32xf32>) outs(%c_empty_11 : tensor<32x32xf32>) permutation = [1, 0] {ssbuffer.block_id = 50 : i32, ssbuffer.core_type = "CUBE"}
    %c_v12 = math.exp %c_c11 {ssbuffer.block_id = 51 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %c_empty_13 = tensor.empty() {ssbuffer.block_id = 52 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_c13 = linalg.transpose ins(%c_v12 : tensor<32x32xf32>) outs(%c_empty_13 : tensor<32x32xf32>) permutation = [1, 0] {ssbuffer.block_id = 52 : i32, ssbuffer.core_type = "CUBE"}
    %c_v14 = math.exp %c_c13 {ssbuffer.block_id = 53 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %c_empty_15 = tensor.empty() {ssbuffer.block_id = 54 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_c15 = linalg.transpose ins(%c_v14 : tensor<32x32xf32>) outs(%c_empty_15 : tensor<32x32xf32>) permutation = [1, 0] {ssbuffer.block_id = 54 : i32, ssbuffer.core_type = "CUBE"}
    %c_v16 = math.exp %c_c15 {ssbuffer.block_id = 55 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>
    %c_empty_17 = tensor.empty() {ssbuffer.block_id = 56 : i32, ssbuffer.core_type = "CUBE"} : tensor<32x32xf32>
    %c_c17 = linalg.transpose ins(%c_v16 : tensor<32x32xf32>) outs(%c_empty_17 : tensor<32x32xf32>) permutation = [1, 0] {ssbuffer.block_id = 56 : i32, ssbuffer.core_type = "CUBE"}
    %c_v18 = math.exp %c_c17 {ssbuffer.block_id = 57 : i32, ssbuffer.core_type = "VECTOR"} : tensor<32x32xf32>

    %d_14 = scf.for %d_arg50 = %d_c0_i32 to %d_c1_i32 step %d_c1_i32 iter_args(%d_arg49 = %d_11) -> (tensor<256xf32>)  : i32 {
      %d_19:2 = scf.while (%d_arg15 = %d_c0_i32, %d_arg16 = %d_arg49) : (i32, tensor<256xf32>) -> (i32, tensor<256xf32>) {
        %d_20 = arith.cmpi slt, %d_arg15, %d_c1_i32 {ssbuffer.block_id = 12 : i32, ssbuffer.core_type = "VECTOR"} : i32
        scf.condition(%d_20) {ssbuffer.core_type = "VECTOR"} %d_arg15, %d_arg16 : i32, tensor<256xf32>
      } do {
        ^bb0(%d_arg15: i32, %d_arg16: tensor<256xf32>):
        %d_reshape = tensor.reshape %d_arg16(%d_cst_0) {ssbuffer.block_id = 13 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<256xf32>, tensor<2xi64>) -> tensor<16x16xf32>
        %d_20 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE", ssbuffer.loop_carried_l0c} ins(%d_reshape, %d_reshape : tensor<16x16xf32>, tensor<16x16xf32>) outs(%d_13 : tensor<16x16xf32>) -> tensor<16x16xf32>

        %d_reshape_7 = tensor.reshape %d_20(%d_cst) {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<16x16xf32>, tensor<1xi64>) -> tensor<256xf32>
        %d_add = arith.addf %d_arg16, %d_reshape_7 {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256xf32>

        %d_21:2 = scf.while (%d_arg17 = %d_c0_i32, %d_arg18 = %d_reshape_7) : (i32, tensor<256xf32>) -> (i32, tensor<256xf32>) {
          %d_23 = arith.cmpi slt, %d_arg17, %d_c1_i32 {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : i32
          scf.condition(%d_23) {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} %d_arg17, %d_arg18 : i32, tensor<256xf32>
        } do {
          ^bb0(%d_arg17: i32, %d_arg18: tensor<256xf32>):
          %d_23:2 = scf.while (%d_arg19 = %d_c0_i32, %d_arg20 = %d_arg18) : (i32, tensor<256xf32>) -> (i32, tensor<256xf32>) {
            %d_25 = arith.cmpi slt, %d_arg19, %d_c1_i32 {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : i32
            scf.condition(%d_25) {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} %d_arg19, %d_arg20 : i32, tensor<256xf32>
          } do {
            ^bb0(%d_arg19: i32, %d_arg20: tensor<256xf32>):
            %d_25 = arith.addf %d_arg20, %d_1 {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256xf32>
            %d_26 = arith.addi %d_arg19, %d_c1_i32 {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : i32
            scf.yield {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR, VECTOR"} %d_26, %d_25 : i32, tensor<256xf32>
          } attributes {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR, VECTOR"}
          %d_24 = arith.addi %d_arg17, %d_c1_i32 {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR"} : i32
          scf.yield {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR, VECTOR"} %d_24, %d_23#1 : i32, tensor<256xf32>
        } attributes {ssbuffer.block_id = 15 : i32, ssbuffer.core_type = "VECTOR, VECTOR"}
        %d_22 = arith.addi %d_arg15, %d_c1_i32 {ssbuffer.block_id = 14 : i32, ssbuffer.core_type = "VECTOR"} : i32
        scf.yield {ssbuffer.core_type = "VECTOR, VECTOR"} %d_22, %d_21#1 : i32, tensor<256xf32>
      } attributes {ssbuffer.core_type = "VECTOR, VECTOR"}
      scf.yield {ssbuffer.core_type = "VECTOR"} %d_19#1 : tensor<256xf32>
    } {ssbuffer.core_type = "VECTOR"}

    %d_reinterpret_cast_5 = memref.reinterpret_cast %d_arg3 to offset: [%d_4], sizes: [256], strides: [1] {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "VECTOR"} : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %d_subview_6 = memref.subview %d_reinterpret_cast_5[0] [%d_4] [1] {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "VECTOR"} : memref<256xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    %d_extracted_slice = tensor.extract_slice %d_14[0] [%d_4] [1] {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "VECTOR"} : tensor<256xf32> to tensor<?xf32>
    bufferization.materialize_in_destination %d_extracted_slice in writable %d_subview_6 {ssbuffer.block_id = 6 : i32, ssbuffer.core_type = "VECTOR"} : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}
