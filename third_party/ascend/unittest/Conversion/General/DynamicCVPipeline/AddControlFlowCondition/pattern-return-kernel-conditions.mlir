// RUN: triton-opt --split-input-file --add-control-flow-condition %s | FileCheck %s

// The pre_process backward kernel that exercises the return pattern of the
// cross core analysis.
//
// The kernel holds two alternative pipelines of eleven computation blocks with
// nine cross core directions over twelve tightly coupled buffers (three double
// buffered). The module uses its output tile (memref<128x128xf32> in UB) by
// twelve operations and its reduction tile (memref<64x128xf32> in UB) at least
// once, so the pass falls back with ERRCODE_IGNORED and keeps scf.for.

// CHECK: triton_ascend.dynamic_cv_pipeline.rc = 2 : i32
// CHECK-LABEL: func.func @pre_process_bwd_kernel_merged
// CHECK: scf.for

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization, ssbuffer.inter_core_buf_count = 1 : i32, ssbuffer.intra_buf_count = 2 : i32, ssbuffer.load_store_buf_count = 1 : i32, ssbuffer.merge_small_block_first_run_done = true} {
  func.func @pre_process_bwd_kernel_merged(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg9: f32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %c96_i64 = arith.constant {ssbuffer.block_id = 1 : i32} 96 : i64
    %c6144 = arith.constant {ssbuffer.block_id = 1 : i32} 6144 : index
    %c64 = arith.constant {ssbuffer.block_id = 1 : i32} 64 : index
    %cst = arith.constant {ssbuffer.block_id = 37 : i32} dense<[16, 8, 16, 8]> : tensor<4xi64>
    %cst_0 = arith.constant {ssbuffer.block_id = 37 : i32} dense<[128, 16, 8]> : tensor<3xi64>
    %cst_1 = arith.constant {ssbuffer.block_id = 24 : i32} dense<[8, 1, 16, 16]> : tensor<4xi64>
    %cst_2 = arith.constant {ssbuffer.block_id = 24 : i32} dense<[16, 8, 16]> : tensor<3xi64>
    %cst_3 = arith.constant {ssbuffer.block_id = 22 : i32} dense<[8, 4, 16, 16]> : tensor<4xi64>
    %cst_4 = arith.constant {ssbuffer.block_id = 22 : i32} dense<[64, 8, 16]> : tensor<3xi64>
    %c256_i64 = arith.constant {ssbuffer.block_id = 18 : i32} 256 : i64
    %c64_i64 = arith.constant {ssbuffer.block_id = 18 : i32} 64 : i64
    %c128_i64 = arith.constant {ssbuffer.block_id = 18 : i32} 128 : i64
    %c16384 = arith.constant {ssbuffer.block_id = 18 : i32} 16384 : index
    %c16 = arith.constant {ssbuffer.block_id = 18 : i32} 16 : index
    %c128 = arith.constant {ssbuffer.block_id = 18 : i32} 128 : index
    %c256 = arith.constant {ssbuffer.block_id = 18 : i32} 256 : index
    %cst_5 = arith.constant {ssbuffer.block_id = 18 : i32} 0.000000e+00 : bf16
    %cst_6 = arith.constant {ssbuffer.block_id = 18 : i32} 0.000000e+00 : f16
    %c22528 = arith.constant {ssbuffer.block_id = 18 : i32} 22528 : index
    %c96 = arith.constant {ssbuffer.block_id = 18 : i32} 96 : index
    %cst_7 = arith.constant {ssbuffer.block_id = 18 : i32} 0.000000e+00 : f32
    %cst_8 = arith.constant {ssbuffer.block_id = 18 : i32} 1.000000e+00 : f32
    %c33792_i64 = arith.constant {ssbuffer.block_id = 18 : i32} 33792 : i64
    %c0_i32 = arith.constant {ssbuffer.block_id = 18 : i32} 0 : i32
    %c2_i64 = arith.constant {ssbuffer.block_id = 18 : i32} 2 : i64
    %c1_i32 = arith.constant {ssbuffer.block_id = 1 : i32} 1 : i32
    %c0 = arith.constant {ssbuffer.block_id = 1 : i32} 0 : index
    %c16_i32 = arith.constant {ssbuffer.block_id = 1 : i32} 16 : i32
    %c-1_i32 = arith.constant {ssbuffer.block_id = 1 : i32} -1 : i32
    %c15_i32 = arith.constant {ssbuffer.block_id = 1 : i32} 15 : i32
    scope.scope : () -> () {
      %0 = memref.load %arg8[%c0] {ssbuffer.block_id = 1 : i32} : memref<?xi64>
      %reinterpret_cast = memref.reinterpret_cast %arg8 to offset: [1], sizes: [1], strides: [1] {ssbuffer.block_id = 1 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: 1>>
      %1 = memref.load %reinterpret_cast[%c0] {ssbuffer.block_id = 1 : i32} : memref<1xi64, strided<[1], offset: 1>>
      %2 = arith.subi %1, %0 {ssbuffer.block_id = 1 : i32} : i64
      %3 = arith.trunci %2 {ssbuffer.block_id = 1 : i32} : i64 to i32
      %4 = arith.addi %3, %c15_i32 {ssbuffer.block_id = 1 : i32} : i32
      %5 = arith.divsi %4, %c16_i32 {ssbuffer.block_id = 1 : i32} : i32
      %6 = tensor.empty() {ssbuffer.block_id = 18 : i32} : tensor<64x128xf32>
      %7 = linalg.fill {ssbuffer.block_id = 18 : i32} ins(%cst_7 : f32) outs(%6 : tensor<64x128xf32>) -> tensor<64x128xf32>
      %8 = tensor.empty() {ssbuffer.block_id = 18 : i32} : tensor<128x128xf32>
      %9 = linalg.fill {ssbuffer.block_id = 18 : i32} ins(%cst_8 : f32) outs(%8 : tensor<128x128xf32>) -> tensor<128x128xf32>
      %10 = linalg.fill {ssbuffer.block_id = 18 : i32} ins(%cst_7 : f32) outs(%8 : tensor<128x128xf32>) -> tensor<128x128xf32>
      %11 = arith.extsi %arg14 {ssbuffer.block_id = 18 : i32} : i32 to i64
      %12 = arith.extsi %arg15 {ssbuffer.block_id = 18 : i32} : i32 to i64
      %13 = memref.load %arg8[%c0] {ssbuffer.block_id = 18 : i32} : memref<?xi64>
      %reinterpret_cast_9 = memref.reinterpret_cast %arg8 to offset: [1], sizes: [1], strides: [1] {ssbuffer.block_id = 18 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: 1>>
      %14 = memref.load %reinterpret_cast_9[%c0] {ssbuffer.block_id = 18 : i32} : memref<1xi64, strided<[1], offset: 1>>
      %15 = arith.subi %14, %13 {ssbuffer.block_id = 18 : i32} : i64
      %16 = arith.trunci %15 {ssbuffer.block_id = 18 : i32} : i64 to i32
      %17 = arith.addi %16, %c15_i32 {ssbuffer.block_id = 18 : i32} : i32
      %18 = arith.divsi %17, %c16_i32 {ssbuffer.block_id = 18 : i32} : i32
      %19 = arith.muli %11, %c128_i64 {ssbuffer.block_id = 18 : i32} : i64
      %20 = arith.index_cast %19 {ssbuffer.block_id = 18 : i32} : i64 to index
      %21 = arith.cmpi slt, %19, %c256_i64 {ssbuffer.block_id = 18 : i32} : i64
      %22 = arith.muli %13, %c64_i64 {ssbuffer.block_id = 18 : i32} : i64
      %23 = arith.addi %22, %12 {ssbuffer.block_id = 18 : i32} : i64
      %24 = arith.muli %12, %c33792_i64 {ssbuffer.block_id = 18 : i32} : i64
      %25 = arith.index_cast %24 {ssbuffer.block_id = 18 : i32} : i64 to index
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 5 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 6 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 7 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 5
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 8 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 6
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 9 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
      scf.if %21 {
        %26 = arith.subi %5, %c1_i32 {ssbuffer.block_id = 2 : i32} : i32
        %27 = arith.muli %23, %c256_i64 {ssbuffer.block_id = 19 : i32} : i64
        %28 = arith.index_cast %27 {ssbuffer.block_id = 19 : i32} : i64 to index
        %29 = arith.subi %18, %c1_i32 {ssbuffer.block_id = 19 : i32} : i32
        %30 = linalg.fill {ssbuffer.block_id = 19 : i32} ins(%arg9 : f32) outs(%6 : tensor<64x128xf32>) -> tensor<64x128xf32>
        %alloc = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 0 : i32} : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 0 : i32} : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>
        %alloc_10 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 1 : i32} : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc_10 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 1 : i32} : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>
        %alloc_11 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 2 : i32} : memref<8x1x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc_11 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 2 : i32} : memref<8x1x16x16xf16, #hivm.address_space<cbuf>>
        %alloc_12 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 5 : i32} : memref<16x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_12 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 5 : i32} : memref<16x128xf32, #hivm.address_space<ub>>
        %alloc_13 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 6 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_13 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 6 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_14 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 7 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_14 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 7 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_15 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 8 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_15 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 8 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_16 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 9 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_16 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 9 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        %31:2 = scf.for %arg17 = %c-1_i32 to %26 step %c1_i32 iter_args(%arg18 = %7, %arg19 = %7) -> (tensor<64x128xf32>, tensor<64x128xf32>)  : i32 {
          %41 = arith.truncf %arg18 {ssbuffer.block_id = 22 : i32} : tensor<64x128xf32> to tensor<64x128xf16>
          %42 = arith.truncf %arg19 {ssbuffer.block_id = 22 : i32} : tensor<64x128xf32> to tensor<64x128xf16>
          %reshape = tensor.reshape %41(%cst_4) {ssbuffer.block_id = 22 : i32} : (tensor<64x128xf16>, tensor<3xi64>) -> tensor<64x8x16xf16>
          %43 = tensor.empty() {ssbuffer.block_id = 22 : i32} : tensor<8x64x16xf16>
          %transposed = linalg.transpose ins(%reshape : tensor<64x8x16xf16>) outs(%43 : tensor<8x64x16xf16>) permutation = [1, 0, 2]  {ssbuffer.block_id = 22 : i32}
          %reshape_21 = tensor.reshape %transposed(%cst_3) {ssbuffer.block_id = 22 : i32} : (tensor<8x64x16xf16>, tensor<4xi64>) -> tensor<8x4x16x16xf16>
          %reshape_22 = tensor.reshape %42(%cst_4) {ssbuffer.block_id = 22 : i32} : (tensor<64x128xf16>, tensor<3xi64>) -> tensor<64x8x16xf16>
          %44 = tensor.empty() {ssbuffer.block_id = 22 : i32} : tensor<8x64x16xf16>
          %transposed_23 = linalg.transpose ins(%reshape_22 : tensor<64x8x16xf16>) outs(%44 : tensor<8x64x16xf16>) permutation = [1, 0, 2]  {ssbuffer.block_id = 22 : i32}
          %reshape_24 = tensor.reshape %transposed_23(%cst_3) {ssbuffer.block_id = 22 : i32} : (tensor<8x64x16xf16>, tensor<4xi64>) -> tensor<8x4x16x16xf16>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 22 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
          hivm.hir.copy ins(%reshape_21 : tensor<8x4x16x16xf16>) outs(%alloc : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 22 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32], ssbuffer.transfer_id = 0 : i32}
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 22 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 22 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
          hivm.hir.copy ins(%reshape_24 : tensor<8x4x16x16xf16>) outs(%alloc_10 : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 22 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32], ssbuffer.transfer_id = 1 : i32}
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 22 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 24 : i32, ssbuffer.transfer_id = 5 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 3
          %memspacecast = memref.memory_space_cast %alloc_12 {ssbuffer.block_id = 24 : i32, ssbuffer.crossCoreDeps = [5 : i32, 0 : i32], ssbuffer.transfer_id = 5 : i32} : memref<16x128xf32, #hivm.address_space<ub>> to memref<16x128xf32>
          %45 = bufferization.to_tensor %memspacecast restrict writable {ssbuffer.block_id = 24 : i32, ssbuffer.transfer_id = 5 : i32} : memref<16x128xf32> to tensor<16x128xf32>
          %46 = arith.subi %29, %arg17 {ssbuffer.block_id = 24 : i32} : i32
          %47 = arith.addi %46, %c-1_i32 {ssbuffer.block_id = 24 : i32} : i32
          %48 = arith.muli %47, %c16_i32 {ssbuffer.block_id = 24 : i32} : i32
          %49 = arith.index_cast %48 {ssbuffer.block_id = 24 : i32} : i32 to index
          %50 = arith.muli %49, %c16384 {ssbuffer.block_id = 24 : i32} : index
          %51 = arith.addi %28, %50 {ssbuffer.block_id = 24 : i32} : index
          %52 = arith.addi %51, %20 {ssbuffer.block_id = 24 : i32} : index
          %reinterpret_cast_25 = memref.reinterpret_cast %arg7 to offset: [%52], sizes: [16, 128], strides: [16384, 1] {ssbuffer.block_id = 24 : i32} : memref<?xf16> to memref<16x128xf16, strided<[16384, 1], offset: ?>>
          %53 = arith.addi %49, %c16 {ssbuffer.block_id = 24 : i32} : index
          %54 = arith.index_cast %16 {ssbuffer.block_id = 24 : i32} : i32 to index
          %55 = arith.maxsi %49, %54 {ssbuffer.block_id = 24 : i32} : index
          %56 = arith.minsi %53, %55 {ssbuffer.block_id = 24 : i32} : index
          %57 = arith.subi %56, %49 {ssbuffer.block_id = 24 : i32} : index
          %58 = arith.addi %20, %c128 {ssbuffer.block_id = 24 : i32} : index
          %59 = arith.maxsi %20, %c256 {ssbuffer.block_id = 24 : i32} : index
          %60 = arith.minsi %58, %59 {ssbuffer.block_id = 24 : i32} : index
          %61 = arith.subi %60, %20 {ssbuffer.block_id = 24 : i32} : index
          %62 = arith.minsi %57, %c16 {ssbuffer.block_id = 24 : i32} : index
          %63 = arith.maxsi %62, %c0 {ssbuffer.block_id = 24 : i32} : index
          %64 = arith.minsi %61, %c128 {ssbuffer.block_id = 24 : i32} : index
          %65 = arith.maxsi %64, %c0 {ssbuffer.block_id = 24 : i32} : index
          %66 = arith.cmpi slt, %63, %c16 {ssbuffer.block_id = 24 : i32} : index
          %67 = arith.cmpi slt, %65, %c128 {ssbuffer.block_id = 24 : i32} : index
          %68 = arith.ori %66, %67 {ssbuffer.block_id = 24 : i32} : i1
          %alloc_26 = memref.alloc() {ssbuffer.block_id = 24 : i32} : memref<16x128xf16>
          scf.if %68 {
            linalg.fill {ssbuffer.block_id = 24 : i32} ins(%cst_6 : f16) outs(%alloc_26 : memref<16x128xf16>)
          } {hivm.unlikely_condition, ssbuffer.block_id = 24 : i32}
          %subview_27 = memref.subview %reinterpret_cast_25[0, 0] [%63, %65] [1, 1] {ssbuffer.block_id = 24 : i32} : memref<16x128xf16, strided<[16384, 1], offset: ?>> to memref<?x?xf16, strided<[16384, 1], offset: ?>>
          %subview_28 = memref.subview %alloc_26[0, 0] [%63, %65] [1, 1] {ssbuffer.block_id = 24 : i32} : memref<16x128xf16> to memref<?x?xf16, strided<[128, 1]>>
          memref.copy %subview_27, %subview_28 {ssbuffer.block_id = 24 : i32} : memref<?x?xf16, strided<[16384, 1], offset: ?>> to memref<?x?xf16, strided<[128, 1]>>
          %69 = bufferization.to_tensor %alloc_26 restrict writable {ssbuffer.block_id = 24 : i32} : memref<16x128xf16> to tensor<16x128xf16>
          %70 = arith.extf %69 {ssbuffer.block_id = 24 : i32} : tensor<16x128xf16> to tensor<16x128xf32>
          %71 = arith.addf %45, %70 {ssbuffer.block_id = 24 : i32} : tensor<16x128xf32>
          %72 = arith.truncf %71 {ssbuffer.block_id = 24 : i32} : tensor<16x128xf32> to tensor<16x128xf16>
          %reshape_29 = tensor.reshape %72(%cst_2) {ssbuffer.block_id = 24 : i32} : (tensor<16x128xf16>, tensor<3xi64>) -> tensor<16x8x16xf16>
          %73 = tensor.empty() {ssbuffer.block_id = 24 : i32} : tensor<8x16x16xf16>
          %transposed_30 = linalg.transpose ins(%reshape_29 : tensor<16x8x16xf16>) outs(%73 : tensor<8x16x16xf16>) permutation = [1, 0, 2]  {ssbuffer.block_id = 24 : i32}
          %reshape_31 = tensor.reshape %transposed_30(%cst_1) {ssbuffer.block_id = 24 : i32} : (tensor<8x16x16xf16>, tensor<4xi64>) -> tensor<8x1x16x16xf16>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 24 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 2
          hivm.hir.copy ins(%reshape_31 : tensor<8x1x16x16xf16>) outs(%alloc_11 : memref<8x1x16x16xf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 24 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32], ssbuffer.transfer_id = 2 : i32}
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 24 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 2
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 24 : i32, ssbuffer.transfer_id = 5 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 9 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 7
          %memspacecast_32 = memref.memory_space_cast %alloc_16 {ssbuffer.block_id = 26 : i32, ssbuffer.crossCoreDeps = [9 : i32, 0 : i32], ssbuffer.transfer_id = 9 : i32} : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %74 = bufferization.to_tensor %memspacecast_32 restrict writable {ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 9 : i32} : memref<64x128xf32> to tensor<64x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 8 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 6
          %memspacecast_33 = memref.memory_space_cast %alloc_15 {ssbuffer.block_id = 26 : i32, ssbuffer.crossCoreDeps = [8 : i32, 0 : i32], ssbuffer.transfer_id = 8 : i32} : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %75 = bufferization.to_tensor %memspacecast_33 restrict writable {ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 8 : i32} : memref<64x128xf32> to tensor<64x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 7 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 5
          %memspacecast_34 = memref.memory_space_cast %alloc_14 {ssbuffer.block_id = 26 : i32, ssbuffer.crossCoreDeps = [7 : i32, 0 : i32], ssbuffer.transfer_id = 7 : i32} : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %76 = bufferization.to_tensor %memspacecast_34 restrict writable {ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 7 : i32} : memref<64x128xf32> to tensor<64x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 6 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 4
          %memspacecast_35 = memref.memory_space_cast %alloc_13 {ssbuffer.block_id = 26 : i32, ssbuffer.crossCoreDeps = [6 : i32, 0 : i32], ssbuffer.transfer_id = 6 : i32} : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %77 = bufferization.to_tensor %memspacecast_35 restrict writable {ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 6 : i32} : memref<64x128xf32> to tensor<64x128xf32>
          %78 = arith.mulf %77, %30 {ssbuffer.block_id = 26 : i32} : tensor<64x128xf32>
          %79 = arith.mulf %76, %30 {ssbuffer.block_id = 26 : i32} : tensor<64x128xf32>
          %80 = arith.subf %78, %75 {ssbuffer.block_id = 26 : i32} : tensor<64x128xf32>
          %81 = arith.addf %arg18, %80 {ssbuffer.block_id = 26 : i32} : tensor<64x128xf32>
          %82 = arith.subf %79, %74 {ssbuffer.block_id = 26 : i32} : tensor<64x128xf32>
          %83 = arith.addf %arg19, %82 {ssbuffer.block_id = 26 : i32} : tensor<64x128xf32>
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 6 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 7 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 5
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 8 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 6
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 26 : i32, ssbuffer.transfer_id = 9 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
          scf.yield %81, %83 : tensor<64x128xf32>, tensor<64x128xf32>
        } {ssbuffer.block_id = 32 : i32, ssbuffer.loop_depth = 1 : i32, ssbuffer.main_loop = 0 : i32}
        %32 = arith.addi %25, %20 {ssbuffer.block_id = 21 : i32} : index
        %reinterpret_cast_17 = memref.reinterpret_cast %arg6 to offset: [%32], sizes: [64, 128], strides: [352, 1] {ssbuffer.block_id = 21 : i32} : memref<?xf32> to memref<64x128xf32, strided<[352, 1], offset: ?>>
        %33 = arith.addi %20, %c128 {ssbuffer.block_id = 21 : i32} : index
        %34 = arith.maxsi %20, %c256 {ssbuffer.block_id = 21 : i32} : index
        %35 = arith.minsi %33, %34 {ssbuffer.block_id = 21 : i32} : index
        %36 = arith.subi %35, %20 {ssbuffer.block_id = 21 : i32} : index
        %37 = arith.minsi %36, %c128 {ssbuffer.block_id = 21 : i32} : index
        %38 = arith.maxsi %37, %c0 {ssbuffer.block_id = 21 : i32} : index
        %subview = memref.subview %reinterpret_cast_17[0, 0] [64, %38] [1, 1] {ssbuffer.block_id = 21 : i32} : memref<64x128xf32, strided<[352, 1], offset: ?>> to memref<64x?xf32, strided<[352, 1], offset: ?>>
        %39 = arith.addi %25, %c22528 {ssbuffer.block_id = 21 : i32} : index
        %40 = arith.addi %39, %20 {ssbuffer.block_id = 21 : i32} : index
        %reinterpret_cast_18 = memref.reinterpret_cast %arg6 to offset: [%40], sizes: [64, 128], strides: [352, 1] {ssbuffer.block_id = 21 : i32} : memref<?xf32> to memref<64x128xf32, strided<[352, 1], offset: ?>>
        %subview_19 = memref.subview %reinterpret_cast_18[0, 0] [32, %38] [1, 1] {ssbuffer.block_id = 21 : i32} : memref<64x128xf32, strided<[352, 1], offset: ?>> to memref<32x?xf32, strided<[352, 1], offset: ?>>
        %extracted_slice = tensor.extract_slice %31#0[0, 0] [64, %38] [1, 1] {ssbuffer.block_id = 21 : i32} : tensor<64x128xf32> to tensor<64x?xf32>
        %extracted_slice_20 = tensor.extract_slice %31#1[0, 0] [32, %38] [1, 1] {ssbuffer.block_id = 21 : i32} : tensor<64x128xf32> to tensor<32x?xf32>
        bufferization.materialize_in_destination %extracted_slice in writable %subview {ssbuffer.block_id = 21 : i32} : (tensor<64x?xf32>, memref<64x?xf32, strided<[352, 1], offset: ?>>) -> ()
        bufferization.materialize_in_destination %extracted_slice_20 in writable %subview_19 {ssbuffer.block_id = 21 : i32} : (tensor<32x?xf32>, memref<32x?xf32, strided<[352, 1], offset: ?>>) -> ()
      } else {
        %26 = arith.subi %11, %c2_i64 {ssbuffer.block_id = 27 : i32} : i64
        %27 = tensor.empty() {ssbuffer.block_id = 27 : i32} : tensor<128xi32>
        %28 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%27 : tensor<128xi32>) attrs =  {ssbuffer.block_id = 27 : i32, tt.from_make_range, tt.make_range_offset = 0 : index, tt.make_range_size = 128 : index} {
        ^bb0(%out: i32):
          %51 = linalg.index 0 : index
          %52 = arith.index_cast %51 : index to i32
          linalg.yield %52 : i32
        } -> tensor<128xi32>
        %29 = arith.muli %26, %c128_i64 {ssbuffer.block_id = 27 : i32} : i64
        %30 = arith.extsi %28 {ssbuffer.block_id = 27 : i32} : tensor<128xi32> to tensor<128xi64>
        %31 = tensor.empty() {ssbuffer.block_id = 27 : i32} : tensor<128xi64>
        %32 = linalg.fill {ssbuffer.block_id = 27 : i32} ins(%29 : i64) outs(%31 : tensor<128xi64>) -> tensor<128xi64>
        %33 = arith.addi %30, %32 {ssbuffer.block_id = 27 : i32} : tensor<128xi64>
        %34 = tensor.empty() {ssbuffer.block_id = 27 : i32} : tensor<128x128xi64>
        %35 = arith.extsi %28 {ssbuffer.block_id = 27 : i32} : tensor<128xi32> to tensor<128xi64>
        %broadcasted = linalg.broadcast ins(%35 : tensor<128xi64>) outs(%34 : tensor<128x128xi64>) dimensions = [1]  {ssbuffer.block_id = 27 : i32}
        %broadcasted_10 = linalg.broadcast ins(%33 : tensor<128xi64>) outs(%34 : tensor<128x128xi64>) dimensions = [0]  {ssbuffer.block_id = 27 : i32}
        %36 = arith.cmpi eq, %broadcasted, %broadcasted_10 {ssbuffer.block_id = 27 : i32} : tensor<128x128xi64>
        %37 = arith.select %36, %9, %10 {ssbuffer.block_id = 27 : i32} : tensor<128x128xi1>, tensor<128x128xf32>
        %38 = tensor.empty() {ssbuffer.block_id = 27 : i32} : tensor<128x128xi32>
        %broadcasted_11 = linalg.broadcast ins(%28 : tensor<128xi32>) outs(%38 : tensor<128x128xi32>) dimensions = [1]  {ssbuffer.block_id = 27 : i32}
        %broadcasted_12 = linalg.broadcast ins(%28 : tensor<128xi32>) outs(%38 : tensor<128x128xi32>) dimensions = [0]  {ssbuffer.block_id = 27 : i32}
        %39 = arith.cmpi eq, %broadcasted_11, %broadcasted_12 {ssbuffer.block_id = 27 : i32} : tensor<128x128xi32>
        %40 = arith.select %39, %9, %10 {ssbuffer.block_id = 27 : i32} : tensor<128x128xi1>, tensor<128x128xf32>
        %alloc = memref.alloc() {ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 3 : i32} : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 3 : i32} : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_13 = memref.alloc() {ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 4 : i32} : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_13 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 4 : i32} : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_14 = memref.alloc() {ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 10 : i32} : memref<128x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_14 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<10>, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 10 : i32} : memref<128x128xf32, #hivm.address_space<ub>>
        %alloc_15 = memref.alloc() {ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 11 : i32} : memref<128x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_15 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 11 : i32} : memref<128x128xf32, #hivm.address_space<ub>>
        %41 = scf.for %arg17 = %c0_i32 to %5 step %c1_i32 iter_args(%arg18 = %37) -> (tensor<128x128xf32>)  : i32 {
          %reshape = tensor.reshape %arg18(%cst_0) {ssbuffer.block_id = 37 : i32} : (tensor<128x128xf32>, tensor<3xi64>) -> tensor<128x16x8xf32>
          %51 = tensor.empty() {ssbuffer.block_id = 37 : i32} : tensor<16x128x8xf32>
          %transposed = linalg.transpose ins(%reshape : tensor<128x16x8xf32>) outs(%51 : tensor<16x128x8xf32>) permutation = [1, 0, 2]  {ssbuffer.block_id = 37 : i32}
          %reshape_17 = tensor.reshape %transposed(%cst) {ssbuffer.block_id = 37 : i32} : (tensor<16x128x8xf32>, tensor<4xi64>) -> tensor<16x8x16x8xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 37 : i32, ssbuffer.transfer_id = 3 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
          hivm.hir.copy ins(%reshape_17 : tensor<16x8x16x8xf32>) outs(%alloc : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 37 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32], ssbuffer.transfer_id = 3 : i32}
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 37 : i32, ssbuffer.transfer_id = 3 : i32}[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 30 : i32, ssbuffer.transfer_id = 10 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 3
          %memspacecast = memref.memory_space_cast %alloc_14 {ssbuffer.block_id = 30 : i32, ssbuffer.crossCoreDeps = [10 : i32, 0 : i32], ssbuffer.transfer_id = 10 : i32} : memref<128x128xf32, #hivm.address_space<ub>> to memref<128x128xf32>
          %52 = bufferization.to_tensor %memspacecast restrict writable {ssbuffer.block_id = 30 : i32, ssbuffer.transfer_id = 10 : i32} : memref<128x128xf32> to tensor<128x128xf32>
          %53 = arith.subf %40, %52 {ssbuffer.block_id = 30 : i32} : tensor<128x128xf32>
          %reshape_18 = tensor.reshape %53(%cst_0) {ssbuffer.block_id = 30 : i32} : (tensor<128x128xf32>, tensor<3xi64>) -> tensor<128x16x8xf32>
          %54 = tensor.empty() {ssbuffer.block_id = 30 : i32} : tensor<16x128x8xf32>
          %transposed_19 = linalg.transpose ins(%reshape_18 : tensor<128x16x8xf32>) outs(%54 : tensor<16x128x8xf32>) permutation = [1, 0, 2]  {ssbuffer.block_id = 30 : i32}
          %reshape_20 = tensor.reshape %transposed_19(%cst) {ssbuffer.block_id = 30 : i32} : (tensor<16x128x8xf32>, tensor<4xi64>) -> tensor<16x8x16x8xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 30 : i32, ssbuffer.transfer_id = 4 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
          hivm.hir.copy ins(%reshape_20 : tensor<16x8x16x8xf32>) outs(%alloc_13 : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 30 : i32, ssbuffer.crossCoreDeps = [4 : i32, 1 : i32], ssbuffer.transfer_id = 4 : i32}
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 30 : i32, ssbuffer.transfer_id = 4 : i32}[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 30 : i32, ssbuffer.transfer_id = 10 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 31 : i32, ssbuffer.transfer_id = 11 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 4
          %memspacecast_21 = memref.memory_space_cast %alloc_15 {ssbuffer.block_id = 31 : i32, ssbuffer.crossCoreDeps = [11 : i32, 0 : i32], ssbuffer.transfer_id = 11 : i32} : memref<128x128xf32, #hivm.address_space<ub>> to memref<128x128xf32>
          %55 = bufferization.to_tensor %memspacecast_21 restrict writable {ssbuffer.block_id = 31 : i32, ssbuffer.transfer_id = 11 : i32} : memref<128x128xf32> to tensor<128x128xf32>
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 31 : i32, ssbuffer.transfer_id = 11 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4
          scf.yield %55 : tensor<128x128xf32>
        } {ssbuffer.block_id = 34 : i32, ssbuffer.loop_depth = 1 : i32, ssbuffer.main_loop = 1 : i32}
        %42 = arith.index_cast %29 {ssbuffer.block_id = 29 : i32} : i64 to index
        %43 = arith.addi %25, %c256 {ssbuffer.block_id = 29 : i32} : index
        %44 = arith.addi %43, %42 {ssbuffer.block_id = 29 : i32} : index
        %reinterpret_cast_16 = memref.reinterpret_cast %arg6 to offset: [%44], sizes: [128, 128], strides: [352, 1] {ssbuffer.block_id = 29 : i32} : memref<?xf32> to memref<128x128xf32, strided<[352, 1], offset: ?>>
        %45 = arith.addi %42, %c128 {ssbuffer.block_id = 29 : i32} : index
        %46 = arith.maxsi %42, %c96 {ssbuffer.block_id = 29 : i32} : index
        %47 = arith.minsi %45, %46 {ssbuffer.block_id = 29 : i32} : index
        %48 = arith.subi %47, %42 {ssbuffer.block_id = 29 : i32} : index
        %49 = arith.minsi %48, %c128 {ssbuffer.block_id = 29 : i32} : index
        %50 = arith.maxsi %49, %c0 {ssbuffer.block_id = 29 : i32} : index
        %subview = memref.subview %reinterpret_cast_16[0, 0] [96, %50] [1, 1] {ssbuffer.block_id = 29 : i32} : memref<128x128xf32, strided<[352, 1], offset: ?>> to memref<96x?xf32, strided<[352, 1], offset: ?>>
        %extracted_slice = tensor.extract_slice %41[0, 0] [96, %50] [1, 1] {ssbuffer.block_id = 29 : i32} : tensor<128x128xf32> to tensor<96x?xf32>
        hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 29 : i32, ssbuffer.transfer_id = 12 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_MTE3>] flag = 8
        bufferization.materialize_in_destination %extracted_slice in writable %subview {ssbuffer.block_id = 29 : i32} : (tensor<96x?xf32>, memref<96x?xf32, strided<[352, 1], offset: ?>>) -> ()
      } {ssbuffer.block_id = 36 : i32}
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 2
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
      scope.return
    } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    scope.scope : () -> () {
      %0 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<16x128xf32>
      %1 = linalg.fill {ssbuffer.block_id = 1 : i32} ins(%cst_7 : f32) outs(%0 : tensor<16x128xf32>) -> tensor<16x128xf32>
      %2 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<64x128xf32>
      %3 = linalg.fill {ssbuffer.block_id = 1 : i32} ins(%cst_7 : f32) outs(%2 : tensor<64x128xf32>) -> tensor<64x128xf32>
      %4 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<128x128xf32>
      %5 = linalg.fill {ssbuffer.block_id = 1 : i32} ins(%cst_7 : f32) outs(%4 : tensor<128x128xf32>) -> tensor<128x128xf32>
      %6 = arith.extsi %arg14 {ssbuffer.block_id = 1 : i32} : i32 to i64
      %7 = arith.extsi %arg15 {ssbuffer.block_id = 1 : i32} : i32 to i64
      %8 = memref.load %arg8[%c0] {ssbuffer.block_id = 1 : i32} : memref<?xi64>
      %reinterpret_cast = memref.reinterpret_cast %arg8 to offset: [1], sizes: [1], strides: [1] {ssbuffer.block_id = 1 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: 1>>
      %9 = memref.load %reinterpret_cast[%c0] {ssbuffer.block_id = 1 : i32} : memref<1xi64, strided<[1], offset: 1>>
      %10 = arith.subi %9, %8 {ssbuffer.block_id = 1 : i32} : i64
      %11 = arith.trunci %10 {ssbuffer.block_id = 1 : i32} : i64 to i32
      %12 = arith.addi %11, %c15_i32 {ssbuffer.block_id = 1 : i32} : i32
      %13 = arith.divsi %12, %c16_i32 {ssbuffer.block_id = 1 : i32} : i32
      %14 = arith.muli %6, %c128_i64 {ssbuffer.block_id = 1 : i32} : i64
      %15 = arith.index_cast %14 {ssbuffer.block_id = 1 : i32} : i64 to index
      %16 = arith.muli %8, %c64_i64 {ssbuffer.block_id = 1 : i32} : i64
      %17 = arith.addi %16, %7 {ssbuffer.block_id = 1 : i32} : i64
      %18 = arith.muli %17, %c96_i64 {ssbuffer.block_id = 1 : i32} : i64
      %19 = arith.index_cast %18 {ssbuffer.block_id = 1 : i32} : i64 to index
      %20 = arith.extsi %arg14 {ssbuffer.block_id = 18 : i32} : i32 to i64
      %21 = arith.muli %20, %c128_i64 {ssbuffer.block_id = 18 : i32} : i64
      %22 = arith.cmpi slt, %21, %c256_i64 {ssbuffer.block_id = 18 : i32} : i64
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 2
      scf.if %22 {
        %23 = arith.muli %17, %c256_i64 {ssbuffer.block_id = 2 : i32} : i64
        %24 = arith.index_cast %23 {ssbuffer.block_id = 2 : i32} : i64 to index
        %25 = arith.subi %13, %c1_i32 {ssbuffer.block_id = 2 : i32} : i32
        %alloc = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 0 : i32} : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 0 : i32} : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>
        %alloc_9 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 1 : i32} : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc_9 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 1 : i32} : memref<8x4x16x16xf16, #hivm.address_space<cbuf>>
        %alloc_10 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 2 : i32} : memref<8x1x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc_10 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 2 : i32} : memref<8x1x16x16xf16, #hivm.address_space<cbuf>>
        %alloc_11 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 5 : i32} : memref<16x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_11 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 5 : i32} : memref<16x128xf32, #hivm.address_space<ub>>
        %alloc_12 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 6 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_12 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 6 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_13 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 7 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_13 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 7 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_14 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 8 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_14 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 8 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_15 = memref.alloc() {ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 9 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_15 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>, ssbuffer.block_id = 32 : i32, ssbuffer.transfer_id = 9 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
        scf.for %arg17 = %c-1_i32 to %25 step %c1_i32  : i32 {
          %26 = arith.subi %25, %arg17 {ssbuffer.block_id = 4 : i32} : i32
          %27 = arith.addi %26, %c-1_i32 {ssbuffer.block_id = 4 : i32} : i32
          %28 = arith.muli %27, %c16_i32 {ssbuffer.block_id = 4 : i32} : i32
          %29 = arith.index_cast %28 {ssbuffer.block_id = 4 : i32} : i32 to index
          %30 = arith.addi %29, %c16 {ssbuffer.block_id = 4 : i32} : index
          %31 = arith.index_cast %11 {ssbuffer.block_id = 4 : i32} : i32 to index
          %32 = arith.maxsi %29, %31 {ssbuffer.block_id = 4 : i32} : index
          %33 = arith.minsi %30, %32 {ssbuffer.block_id = 4 : i32} : index
          %34 = arith.subi %33, %29 {ssbuffer.block_id = 4 : i32} : index
          %35 = arith.minsi %34, %c16 {ssbuffer.block_id = 4 : i32} : index
          %36 = arith.maxsi %35, %c0 {ssbuffer.block_id = 4 : i32} : index
          %37 = arith.cmpi slt, %36, %c16 {ssbuffer.block_id = 4 : i32} : index
          %38 = arith.muli %29, %c6144 {ssbuffer.block_id = 4 : i32} : index
          %39 = arith.addi %19, %38 {ssbuffer.block_id = 4 : i32} : index
          %reinterpret_cast_16 = memref.reinterpret_cast %arg3 to offset: [%39], sizes: [16, 64], strides: [6144, 1] {ssbuffer.block_id = 4 : i32} : memref<?xf16> to memref<16x64xf16, strided<[6144, 1], offset: ?>>
          %alloc_17 = memref.alloc() {ssbuffer.block_id = 4 : i32} : memref<16x64xf16>
          scf.if %37 {
            linalg.fill {ssbuffer.block_id = 4 : i32} ins(%cst_6 : f16) outs(%alloc_17 : memref<16x64xf16>)
          } {hivm.unlikely_condition, ssbuffer.block_id = 4 : i32}
          %subview = memref.subview %reinterpret_cast_16[0, 0] [%36, 64] [1, 1] {ssbuffer.block_id = 4 : i32} : memref<16x64xf16, strided<[6144, 1], offset: ?>> to memref<?x64xf16, strided<[6144, 1], offset: ?>>
          %subview_18 = memref.subview %alloc_17[0, 0] [%36, 64] [1, 1] {ssbuffer.block_id = 4 : i32} : memref<16x64xf16> to memref<?x64xf16, strided<[64, 1]>>
          memref.copy %subview, %subview_18 {ssbuffer.block_id = 4 : i32} : memref<?x64xf16, strided<[6144, 1], offset: ?>> to memref<?x64xf16, strided<[64, 1]>>
          %40 = bufferization.to_tensor %alloc_17 restrict writable {ssbuffer.block_id = 4 : i32} : memref<16x64xf16> to tensor<16x64xf16>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
          %41 = hivm.hir.convert_layout %alloc output_shape [64, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 4 : i32, ssbuffer.crossCoreDeps = [0 : i32, 0 : i32], ssbuffer.transfer_id = 0 : i32} : (memref<8x4x16x16xf16, #hivm.address_space<cbuf>>) -> memref<64x128xf16, #hivm.address_space<cbuf>>
          %memspacecast = memref.memory_space_cast %41 {ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 0 : i32} : memref<64x128xf16, #hivm.address_space<cbuf>> to memref<64x128xf16>
          %42 = bufferization.to_tensor %memspacecast restrict writable {ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 0 : i32} : memref<64x128xf16> to tensor<64x128xf16>
          %43 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 4 : i32, ssbuffer.loop_carried_l0c} ins(%40, %42 : tensor<16x64xf16>, tensor<64x128xf16>) outs(%1 : tensor<16x128xf32>) -> tensor<16x128xf32>
          %44 = arith.addi %39, %c64 {ssbuffer.block_id = 4 : i32} : index
          %reinterpret_cast_19 = memref.reinterpret_cast %arg3 to offset: [%44], sizes: [16, 64], strides: [6144, 1] {ssbuffer.block_id = 4 : i32} : memref<?xf16> to memref<16x64xf16, strided<[6144, 1], offset: ?>>
          %alloc_20 = memref.alloc() {ssbuffer.block_id = 4 : i32} : memref<16x64xf16>
          linalg.fill {ssbuffer.block_id = 4 : i32} ins(%cst_6 : f16) outs(%alloc_20 : memref<16x64xf16>)
          %subview_21 = memref.subview %reinterpret_cast_19[0, 0] [%36, 32] [1, 1] {ssbuffer.block_id = 4 : i32} : memref<16x64xf16, strided<[6144, 1], offset: ?>> to memref<?x32xf16, strided<[6144, 1], offset: ?>>
          %subview_22 = memref.subview %alloc_20[0, 0] [%36, 32] [1, 1] {ssbuffer.block_id = 4 : i32} : memref<16x64xf16> to memref<?x32xf16, strided<[64, 1]>>
          memref.copy %subview_21, %subview_22 {ssbuffer.block_id = 4 : i32} : memref<?x32xf16, strided<[6144, 1], offset: ?>> to memref<?x32xf16, strided<[64, 1]>>
          %45 = bufferization.to_tensor %alloc_20 restrict writable {ssbuffer.block_id = 4 : i32} : memref<16x64xf16> to tensor<16x64xf16>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
          %46 = hivm.hir.convert_layout %alloc_9 output_shape [64, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 4 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32], ssbuffer.transfer_id = 1 : i32} : (memref<8x4x16x16xf16, #hivm.address_space<cbuf>>) -> memref<64x128xf16, #hivm.address_space<cbuf>>
          %memspacecast_23 = memref.memory_space_cast %46 {ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x128xf16, #hivm.address_space<cbuf>> to memref<64x128xf16>
          %47 = bufferization.to_tensor %memspacecast_23 restrict writable {ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x128xf16> to tensor<64x128xf16>
          %48 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 4 : i32, ssbuffer.loop_carried_l0c} ins(%45, %47 : tensor<16x64xf16>, tensor<64x128xf16>) outs(%43 : tensor<16x128xf32>) -> tensor<16x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 5 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 4 : i32, ssbuffer.crossCoreDeps = [5 : i32, 1 : i32], ssbuffer.transfer_id = 5 : i32} ins(%48 : tensor<16x128xf32>) outs(%alloc_11 : memref<16x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 5 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 3
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 4 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
          %49 = arith.muli %29, %c16384 {ssbuffer.block_id = 6 : i32} : index
          %50 = arith.addi %24, %49 {ssbuffer.block_id = 6 : i32} : index
          %51 = arith.addi %50, %15 {ssbuffer.block_id = 6 : i32} : index
          %reinterpret_cast_24 = memref.reinterpret_cast %arg5 to offset: [%51], sizes: [16, 128], strides: [16384, 1] {ssbuffer.block_id = 6 : i32} : memref<?xbf16> to memref<16x128xbf16, strided<[16384, 1], offset: ?>>
          %alloc_25 = memref.alloc() {ssbuffer.block_id = 6 : i32} : memref<16x128xbf16>
          %52 = arith.addi %15, %c128 {ssbuffer.block_id = 6 : i32} : index
          %53 = arith.maxsi %15, %c256 {ssbuffer.block_id = 6 : i32} : index
          %54 = arith.minsi %52, %53 {ssbuffer.block_id = 6 : i32} : index
          %55 = arith.subi %54, %15 {ssbuffer.block_id = 6 : i32} : index
          %56 = arith.minsi %55, %c128 {ssbuffer.block_id = 6 : i32} : index
          %57 = arith.maxsi %56, %c0 {ssbuffer.block_id = 6 : i32} : index
          %58 = arith.cmpi slt, %57, %c128 {ssbuffer.block_id = 6 : i32} : index
          %59 = arith.ori %37, %58 {ssbuffer.block_id = 6 : i32} : i1
          scf.if %59 {
            linalg.fill {ssbuffer.block_id = 6 : i32} ins(%cst_5 : bf16) outs(%alloc_25 : memref<16x128xbf16>)
          } {hivm.unlikely_condition, ssbuffer.block_id = 6 : i32}
          %subview_26 = memref.subview %reinterpret_cast_24[0, 0] [%36, %57] [1, 1] {ssbuffer.block_id = 6 : i32} : memref<16x128xbf16, strided<[16384, 1], offset: ?>> to memref<?x?xbf16, strided<[16384, 1], offset: ?>>
          %subview_27 = memref.subview %alloc_25[0, 0] [%36, %57] [1, 1] {ssbuffer.block_id = 6 : i32} : memref<16x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
          memref.copy %subview_26, %subview_27 {ssbuffer.block_id = 6 : i32} : memref<?x?xbf16, strided<[16384, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
          %60 = bufferization.to_tensor %alloc_25 restrict writable {ssbuffer.block_id = 6 : i32} : memref<16x128xbf16> to tensor<16x128xbf16>
          %reinterpret_cast_28 = memref.reinterpret_cast %arg2 to offset: [%39], sizes: [16, 64], strides: [6144, 1] {ssbuffer.block_id = 6 : i32} : memref<?xbf16> to memref<16x64xbf16, strided<[6144, 1], offset: ?>>
          %alloc_29 = memref.alloc() {ssbuffer.block_id = 6 : i32} : memref<16x64xbf16>
          scf.if %37 {
            linalg.fill {ssbuffer.block_id = 6 : i32} ins(%cst_5 : bf16) outs(%alloc_29 : memref<16x64xbf16>)
          } {hivm.unlikely_condition, ssbuffer.block_id = 6 : i32}
          %subview_30 = memref.subview %reinterpret_cast_28[0, 0] [%36, 64] [1, 1] {ssbuffer.block_id = 6 : i32} : memref<16x64xbf16, strided<[6144, 1], offset: ?>> to memref<?x64xbf16, strided<[6144, 1], offset: ?>>
          %subview_31 = memref.subview %alloc_29[0, 0] [%36, 64] [1, 1] {ssbuffer.block_id = 6 : i32} : memref<16x64xbf16> to memref<?x64xbf16, strided<[64, 1]>>
          memref.copy %subview_30, %subview_31 {ssbuffer.block_id = 6 : i32} : memref<?x64xbf16, strided<[6144, 1], offset: ?>> to memref<?x64xbf16, strided<[64, 1]>>
          %61 = bufferization.to_tensor %alloc_29 restrict writable {ssbuffer.block_id = 6 : i32} : memref<16x64xbf16> to tensor<16x64xbf16>
          %62 = tensor.empty() {ssbuffer.block_id = 6 : i32} : tensor<64x16xbf16>
          %transposed = linalg.transpose ins(%61 : tensor<16x64xbf16>) outs(%62 : tensor<64x16xbf16>) permutation = [1, 0]  {implicit_load_permute, ssbuffer.block_id = 6 : i32}
          %63 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 6 : i32, ssbuffer.loop_carried_l0c} ins(%transposed, %60 : tensor<64x16xbf16>, tensor<16x128xbf16>) outs(%3 : tensor<64x128xf32>) -> tensor<64x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 6 : i32, ssbuffer.transfer_id = 6 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 6 : i32, ssbuffer.crossCoreDeps = [6 : i32, 1 : i32], ssbuffer.transfer_id = 6 : i32} ins(%63 : tensor<64x128xf32>) outs(%alloc_12 : memref<64x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 6 : i32, ssbuffer.transfer_id = 6 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 4
          %64 = arith.addi %19, %c64 {ssbuffer.block_id = 6 : i32} : index
          %65 = arith.addi %64, %38 {ssbuffer.block_id = 6 : i32} : index
          %reinterpret_cast_32 = memref.reinterpret_cast %arg2 to offset: [%65], sizes: [16, 64], strides: [6144, 1] {ssbuffer.block_id = 6 : i32} : memref<?xbf16> to memref<16x64xbf16, strided<[6144, 1], offset: ?>>
          %alloc_33 = memref.alloc() {ssbuffer.block_id = 6 : i32} : memref<16x64xbf16>
          linalg.fill {ssbuffer.block_id = 6 : i32} ins(%cst_5 : bf16) outs(%alloc_33 : memref<16x64xbf16>)
          %subview_34 = memref.subview %reinterpret_cast_32[0, 0] [%36, 32] [1, 1] {ssbuffer.block_id = 6 : i32} : memref<16x64xbf16, strided<[6144, 1], offset: ?>> to memref<?x32xbf16, strided<[6144, 1], offset: ?>>
          %subview_35 = memref.subview %alloc_33[0, 0] [%36, 32] [1, 1] {ssbuffer.block_id = 6 : i32} : memref<16x64xbf16> to memref<?x32xbf16, strided<[64, 1]>>
          memref.copy %subview_34, %subview_35 {ssbuffer.block_id = 6 : i32} : memref<?x32xbf16, strided<[6144, 1], offset: ?>> to memref<?x32xbf16, strided<[64, 1]>>
          %66 = bufferization.to_tensor %alloc_33 restrict writable {ssbuffer.block_id = 6 : i32} : memref<16x64xbf16> to tensor<16x64xbf16>
          %transposed_36 = linalg.transpose ins(%66 : tensor<16x64xbf16>) outs(%62 : tensor<64x16xbf16>) permutation = [1, 0]  {implicit_load_permute, ssbuffer.block_id = 6 : i32}
          %67 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 6 : i32, ssbuffer.loop_carried_l0c} ins(%transposed_36, %60 : tensor<64x16xbf16>, tensor<16x128xbf16>) outs(%3 : tensor<64x128xf32>) -> tensor<64x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 6 : i32, ssbuffer.transfer_id = 7 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 5
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 6 : i32, ssbuffer.crossCoreDeps = [7 : i32, 1 : i32], ssbuffer.transfer_id = 7 : i32} ins(%67 : tensor<64x128xf32>) outs(%alloc_13 : memref<64x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 6 : i32, ssbuffer.transfer_id = 7 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 5
          %reinterpret_cast_37 = memref.reinterpret_cast %arg4 to offset: [%39], sizes: [16, 64], strides: [6144, 1] {ssbuffer.block_id = 8 : i32} : memref<?xf16> to memref<16x64xf16, strided<[6144, 1], offset: ?>>
          %alloc_38 = memref.alloc() {ssbuffer.block_id = 8 : i32} : memref<16x64xf16>
          scf.if %37 {
            linalg.fill {ssbuffer.block_id = 8 : i32} ins(%cst_6 : f16) outs(%alloc_38 : memref<16x64xf16>)
          } {hivm.unlikely_condition, ssbuffer.block_id = 8 : i32}
          %subview_39 = memref.subview %reinterpret_cast_37[0, 0] [%36, 64] [1, 1] {ssbuffer.block_id = 8 : i32} : memref<16x64xf16, strided<[6144, 1], offset: ?>> to memref<?x64xf16, strided<[6144, 1], offset: ?>>
          %subview_40 = memref.subview %alloc_38[0, 0] [%36, 64] [1, 1] {ssbuffer.block_id = 8 : i32} : memref<16x64xf16> to memref<?x64xf16, strided<[64, 1]>>
          memref.copy %subview_39, %subview_40 {ssbuffer.block_id = 8 : i32} : memref<?x64xf16, strided<[6144, 1], offset: ?>> to memref<?x64xf16, strided<[64, 1]>>
          %68 = bufferization.to_tensor %alloc_38 restrict writable {ssbuffer.block_id = 8 : i32} : memref<16x64xf16> to tensor<16x64xf16>
          %69 = tensor.empty() {ssbuffer.block_id = 8 : i32} : tensor<64x16xf16>
          %transposed_41 = linalg.transpose ins(%68 : tensor<16x64xf16>) outs(%69 : tensor<64x16xf16>) permutation = [1, 0]  {implicit_load_permute, ssbuffer.block_id = 8 : i32}
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 8 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 2
          %70 = hivm.hir.convert_layout %alloc_10 output_shape [16, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 8 : i32, ssbuffer.crossCoreDeps = [2 : i32, 0 : i32], ssbuffer.transfer_id = 2 : i32} : (memref<8x1x16x16xf16, #hivm.address_space<cbuf>>) -> memref<16x128xf16, #hivm.address_space<cbuf>>
          %memspacecast_42 = memref.memory_space_cast %70 {ssbuffer.block_id = 8 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x128xf16, #hivm.address_space<cbuf>> to memref<16x128xf16>
          %71 = bufferization.to_tensor %memspacecast_42 restrict writable {ssbuffer.block_id = 8 : i32, ssbuffer.transfer_id = 2 : i32} : memref<16x128xf16> to tensor<16x128xf16>
          %72 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 8 : i32, ssbuffer.loop_carried_l0c} ins(%transposed_41, %71 : tensor<64x16xf16>, tensor<16x128xf16>) outs(%3 : tensor<64x128xf32>) -> tensor<64x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 8 : i32, ssbuffer.transfer_id = 8 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 6
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 8 : i32, ssbuffer.crossCoreDeps = [8 : i32, 1 : i32], ssbuffer.transfer_id = 8 : i32} ins(%72 : tensor<64x128xf32>) outs(%alloc_14 : memref<64x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 8 : i32, ssbuffer.transfer_id = 8 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 6
          %reinterpret_cast_43 = memref.reinterpret_cast %arg4 to offset: [%65], sizes: [16, 64], strides: [6144, 1] {ssbuffer.block_id = 8 : i32} : memref<?xf16> to memref<16x64xf16, strided<[6144, 1], offset: ?>>
          %alloc_44 = memref.alloc() {ssbuffer.block_id = 8 : i32} : memref<16x64xf16>
          linalg.fill {ssbuffer.block_id = 8 : i32} ins(%cst_6 : f16) outs(%alloc_44 : memref<16x64xf16>)
          %subview_45 = memref.subview %reinterpret_cast_43[0, 0] [%36, 32] [1, 1] {ssbuffer.block_id = 8 : i32} : memref<16x64xf16, strided<[6144, 1], offset: ?>> to memref<?x32xf16, strided<[6144, 1], offset: ?>>
          %subview_46 = memref.subview %alloc_44[0, 0] [%36, 32] [1, 1] {ssbuffer.block_id = 8 : i32} : memref<16x64xf16> to memref<?x32xf16, strided<[64, 1]>>
          memref.copy %subview_45, %subview_46 {ssbuffer.block_id = 8 : i32} : memref<?x32xf16, strided<[6144, 1], offset: ?>> to memref<?x32xf16, strided<[64, 1]>>
          %73 = bufferization.to_tensor %alloc_44 restrict writable {ssbuffer.block_id = 8 : i32} : memref<16x64xf16> to tensor<16x64xf16>
          %transposed_47 = linalg.transpose ins(%73 : tensor<16x64xf16>) outs(%69 : tensor<64x16xf16>) permutation = [1, 0]  {implicit_load_permute, ssbuffer.block_id = 8 : i32}
          %74 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 8 : i32, ssbuffer.loop_carried_l0c} ins(%transposed_47, %71 : tensor<64x16xf16>, tensor<16x128xf16>) outs(%3 : tensor<64x128xf32>) -> tensor<64x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 8 : i32, ssbuffer.transfer_id = 9 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 7
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 8 : i32, ssbuffer.crossCoreDeps = [9 : i32, 1 : i32], ssbuffer.transfer_id = 9 : i32} ins(%74 : tensor<64x128xf32>) outs(%alloc_15 : memref<64x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 8 : i32, ssbuffer.transfer_id = 9 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 7
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 8 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 2
        } {ssbuffer.block_id = 32 : i32, ssbuffer.loop_depth = 1 : i32, ssbuffer.main_loop = 0 : i32}
      } else {
        %23 = arith.subi %13, %c1_i32 {ssbuffer.block_id = 13 : i32} : i32
        %alloc = memref.alloc() {ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 3 : i32} : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 3 : i32} : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_9 = memref.alloc() {ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 4 : i32} : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_9 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 4 : i32} : memref<16x8x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_10 = memref.alloc() {ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 10 : i32} : memref<128x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_10 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<10>, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 10 : i32} : memref<128x128xf32, #hivm.address_space<ub>>
        %alloc_11 = memref.alloc() {ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 11 : i32} : memref<128x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_11 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 11 : i32} : memref<128x128xf32, #hivm.address_space<ub>>
        scf.for %arg17 = %c0_i32 to %13 step %c1_i32  : i32 {
          %24 = arith.subi %23, %arg17 {ssbuffer.block_id = 15 : i32} : i32
          %25 = arith.muli %24, %c16_i32 {ssbuffer.block_id = 15 : i32} : i32
          %26 = arith.index_cast %25 {ssbuffer.block_id = 15 : i32} : i32 to index
          %27 = arith.muli %26, %c6144 {ssbuffer.block_id = 15 : i32} : index
          %28 = arith.addi %19, %27 {ssbuffer.block_id = 15 : i32} : index
          %reinterpret_cast_12 = memref.reinterpret_cast %arg3 to offset: [%28], sizes: [16, 128], strides: [6144, 1] {ssbuffer.block_id = 15 : i32} : memref<?xf16> to memref<16x128xf16, strided<[6144, 1], offset: ?>>
          %alloc_13 = memref.alloc() {ssbuffer.block_id = 15 : i32} : memref<16x128xf16>
          %29 = arith.addi %26, %c16 {ssbuffer.block_id = 15 : i32} : index
          %30 = arith.index_cast %11 {ssbuffer.block_id = 15 : i32} : i32 to index
          %31 = arith.maxsi %26, %30 {ssbuffer.block_id = 15 : i32} : index
          %32 = arith.minsi %29, %31 {ssbuffer.block_id = 15 : i32} : index
          %33 = arith.subi %32, %26 {ssbuffer.block_id = 15 : i32} : index
          %34 = arith.minsi %33, %c16 {ssbuffer.block_id = 15 : i32} : index
          %35 = arith.maxsi %34, %c0 {ssbuffer.block_id = 15 : i32} : index
          linalg.fill {ssbuffer.block_id = 15 : i32} ins(%cst_6 : f16) outs(%alloc_13 : memref<16x128xf16>)
          %subview = memref.subview %reinterpret_cast_12[0, 0] [%35, 96] [1, 1] {ssbuffer.block_id = 15 : i32} : memref<16x128xf16, strided<[6144, 1], offset: ?>> to memref<?x96xf16, strided<[6144, 1], offset: ?>>
          %subview_14 = memref.subview %alloc_13[0, 0] [%35, 96] [1, 1] {ssbuffer.block_id = 15 : i32} : memref<16x128xf16> to memref<?x96xf16, strided<[128, 1]>>
          memref.copy %subview, %subview_14 {ssbuffer.block_id = 15 : i32} : memref<?x96xf16, strided<[6144, 1], offset: ?>> to memref<?x96xf16, strided<[128, 1]>>
          %36 = bufferization.to_tensor %alloc_13 restrict writable {ssbuffer.block_id = 15 : i32} : memref<16x128xf16> to tensor<16x128xf16>
          %reinterpret_cast_15 = memref.reinterpret_cast %arg4 to offset: [%28], sizes: [16, 128], strides: [6144, 1] {ssbuffer.block_id = 15 : i32} : memref<?xf16> to memref<16x128xf16, strided<[6144, 1], offset: ?>>
          %alloc_16 = memref.alloc() {ssbuffer.block_id = 15 : i32} : memref<16x128xf16>
          linalg.fill {ssbuffer.block_id = 15 : i32} ins(%cst_6 : f16) outs(%alloc_16 : memref<16x128xf16>)
          %subview_17 = memref.subview %reinterpret_cast_15[0, 0] [%35, 96] [1, 1] {ssbuffer.block_id = 15 : i32} : memref<16x128xf16, strided<[6144, 1], offset: ?>> to memref<?x96xf16, strided<[6144, 1], offset: ?>>
          %subview_18 = memref.subview %alloc_16[0, 0] [%35, 96] [1, 1] {ssbuffer.block_id = 15 : i32} : memref<16x128xf16> to memref<?x96xf16, strided<[128, 1]>>
          memref.copy %subview_17, %subview_18 {ssbuffer.block_id = 15 : i32} : memref<?x96xf16, strided<[6144, 1], offset: ?>> to memref<?x96xf16, strided<[128, 1]>>
          %37 = bufferization.to_tensor %alloc_16 restrict writable {ssbuffer.block_id = 15 : i32} : memref<16x128xf16> to tensor<16x128xf16>
          %38 = tensor.empty() {ssbuffer.block_id = 15 : i32} : tensor<128x16xf16>
          %transposed = linalg.transpose ins(%37 : tensor<16x128xf16>) outs(%38 : tensor<128x16xf16>) permutation = [1, 0]  {ssbuffer.block_id = 15 : i32}
          %39 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 15 : i32, ssbuffer.loop_carried_l0c} ins(%transposed, %36 : tensor<128x16xf16>, tensor<16x128xf16>) outs(%5 : tensor<128x128xf32>) -> tensor<128x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 15 : i32, ssbuffer.transfer_id = 10 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 15 : i32, ssbuffer.crossCoreDeps = [10 : i32, 1 : i32], ssbuffer.transfer_id = 10 : i32} ins(%39 : tensor<128x128xf32>) outs(%alloc_10 : memref<128x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 15 : i32, ssbuffer.transfer_id = 10 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 3
          %40 = tensor.empty() {ssbuffer.block_id = 17 : i32} : tensor<128x128xf32>
          %41 = linalg.fill {ssbuffer.block_id = 17 : i32} ins(%cst_7 : f32) outs(%40 : tensor<128x128xf32>) -> tensor<128x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 3 : i32}[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
          %42 = hivm.hir.convert_layout %alloc output_shape [128, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 17 : i32, ssbuffer.crossCoreDeps = [3 : i32, 0 : i32], ssbuffer.transfer_id = 3 : i32} : (memref<16x8x16x8xf32, #hivm.address_space<cbuf>>) -> memref<128x128xf32, #hivm.address_space<cbuf>>
          %memspacecast = memref.memory_space_cast %42 {ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 3 : i32} : memref<128x128xf32, #hivm.address_space<cbuf>> to memref<128x128xf32>
          %43 = bufferization.to_tensor %memspacecast restrict writable {ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 3 : i32} : memref<128x128xf32> to tensor<128x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 4 : i32}[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
          %44 = hivm.hir.convert_layout %alloc_9 output_shape [128, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 17 : i32, ssbuffer.crossCoreDeps = [4 : i32, 0 : i32], ssbuffer.transfer_id = 4 : i32} : (memref<16x8x16x8xf32, #hivm.address_space<cbuf>>) -> memref<128x128xf32, #hivm.address_space<cbuf>>
          %memspacecast_19 = memref.memory_space_cast %44 {ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 4 : i32} : memref<128x128xf32, #hivm.address_space<cbuf>> to memref<128x128xf32>
          %45 = bufferization.to_tensor %memspacecast_19 restrict writable {ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 4 : i32} : memref<128x128xf32> to tensor<128x128xf32>
          %46 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 17 : i32, ssbuffer.loop_carried_l0c} ins(%45, %43 : tensor<128x128xf32>, tensor<128x128xf32>) outs(%41 : tensor<128x128xf32>) -> tensor<128x128xf32>
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 11 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 17 : i32, ssbuffer.crossCoreDeps = [11 : i32, 1 : i32], ssbuffer.transfer_id = 11 : i32} ins(%46 : tensor<128x128xf32>) outs(%alloc_11 : memref<128x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 11 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 4
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 3 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 17 : i32, ssbuffer.transfer_id = 4 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
        } {ssbuffer.block_id = 34 : i32, ssbuffer.loop_depth = 1 : i32, ssbuffer.main_loop = 1 : i32}
        hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 34 : i32, ssbuffer.transfer_id = 12 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_MTE3>] flag = 8
      } {ssbuffer.block_id = 36 : i32}
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 9 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 7
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 8 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 6
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 7 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 5
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 6 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 36 : i32, ssbuffer.transfer_id = 5 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3
      scope.return
    } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return
  }
}
