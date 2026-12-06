// RUN: triton-opt --add-control-flow-condition %s | FileCheck %s --implicit-check-not=scf.for

// Regression test for the chunk_fwd_kernel_o kernel: AddControlFlowCondition
// must turn the main scf.for loops of both cores into scf.while loops, with
// the loop counters carried as iter_args and consumed by scf.condition.

// CHECK-LABEL: func.func @chunk_fwd_kernel_o_npu_kernel
// The normal preload scheme keeps one scf.while per core.
// CHECK: scf.while
// CHECK: scf.condition
// CHECK: scf.while
// CHECK: scf.condition

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization, ssbuffer.inter_core_buf_count = 2 : i32, ssbuffer.intra_buf_count = 3 : i32, ssbuffer.load_store_buf_count = 1 : i32, ssbuffer.merge_small_block_first_run_done = true} {
  func.func @chunk_fwd_kernel_o_npu_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg8: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg9: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg10: f32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %c32_i64 = arith.constant {ssbuffer.block_id = 1 : i32} 32 : i64
    %c16384_i64 = arith.constant {ssbuffer.block_id = 1 : i32} 16384 : i64
    %cst = arith.constant {ssbuffer.block_id = 10 : i32} dense<[4, 4, 16, 16]> : tensor<4xi64>
    %cst_0 = arith.constant {ssbuffer.block_id = 10 : i32} dense<[64, 4, 16]> : tensor<3xi64>
    %c64_i32 = arith.constant {ssbuffer.block_id = 8 : i32} 64 : i32
    %c128_i32 = arith.constant {ssbuffer.block_id = 8 : i32} 128 : i32
    %c1_i32 = arith.constant {ssbuffer.block_id = 8 : i32} 1 : i32
    %c32_i32 = arith.constant {ssbuffer.block_id = 8 : i32} 32 : i32
    %c0 = arith.constant {ssbuffer.block_id = 8 : i32} 0 : index
    %c1 = arith.constant {ssbuffer.block_id = 8 : i32} 1 : index
    %c4096 = arith.constant {ssbuffer.block_id = 8 : i32} 4096 : index
    %c64 = arith.constant {ssbuffer.block_id = 8 : i32} 64 : index
    %cst_1 = arith.constant {ssbuffer.block_id = 8 : i32} 0.000000e+00 : bf16
    %c128 = arith.constant {ssbuffer.block_id = 8 : i32} 128 : index
    %cst_2 = arith.constant {ssbuffer.block_id = 8 : i32} 0.000000e+00 : f32
    %c63_i32 = arith.constant {ssbuffer.block_id = 8 : i32} 63 : i32
    %cst_3 = arith.constant {ssbuffer.block_id = 8 : i32} 0xFF800000 : f32
    %c0_i32 = arith.constant {ssbuffer.block_id = 1 : i32} 0 : i32
    scope.scope : () -> () {
      %0 = tensor.empty() {ssbuffer.block_id = 8 : i32} : tensor<64x128xf32>
      %1 = tensor.empty() {ssbuffer.block_id = 8 : i32} : tensor<64x64xf32>
      %2 = linalg.fill {ssbuffer.block_id = 8 : i32} ins(%cst_2 : f32) outs(%1 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %3 = linalg.fill {ssbuffer.block_id = 8 : i32} ins(%cst_3 : f32) outs(%1 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %4 = arith.divsi %arg16, %c32_i32 {ssbuffer.block_id = 8 : i32} : i32
      %5 = arith.remsi %arg16, %c32_i32 {ssbuffer.block_id = 8 : i32} : i32
      %6 = arith.index_cast %4 {ssbuffer.block_id = 8 : i32} : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg8 to offset: [%6], sizes: [1], strides: [1] {ssbuffer.block_id = 8 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %7 = memref.load %reinterpret_cast[%c0] {ssbuffer.block_id = 8 : i32} : memref<1xi64, strided<[1], offset: ?>>
      %8 = arith.trunci %7 {ssbuffer.block_id = 8 : i32} : i64 to i32
      %9 = arith.addi %6, %c1 {ssbuffer.block_id = 8 : i32} : index
      %reinterpret_cast_4 = memref.reinterpret_cast %arg8 to offset: [%9], sizes: [1], strides: [1] {ssbuffer.block_id = 8 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %10 = memref.load %reinterpret_cast_4[%c0] {ssbuffer.block_id = 8 : i32} : memref<1xi64, strided<[1], offset: ?>>
      %11 = arith.trunci %10 {ssbuffer.block_id = 8 : i32} : i64 to i32
      %12 = arith.subi %11, %8 {ssbuffer.block_id = 8 : i32} : i32
      %13 = arith.addi %12, %c63_i32 {ssbuffer.block_id = 8 : i32} : i32
      %14 = arith.divsi %13, %c64_i32 {ssbuffer.block_id = 8 : i32} : i32
      %15 = arith.muli %8, %c32_i32 {ssbuffer.block_id = 8 : i32} : i32
      %16 = arith.addi %15, %5 {ssbuffer.block_id = 8 : i32} : i32
      %17 = arith.muli %16, %c128_i32 {ssbuffer.block_id = 8 : i32} : i32
      %18 = arith.index_cast %17 {ssbuffer.block_id = 8 : i32} : i32 to index
      %19 = arith.muli %arg15, %c128_i32 {ssbuffer.block_id = 8 : i32} : i32
      %20 = arith.index_cast %19 {ssbuffer.block_id = 8 : i32} : i32 to index
      %21 = tensor.empty() {ssbuffer.block_id = 8 : i32} : tensor<64xi32>
      %22 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%21 : tensor<64xi32>) attrs =  {ssbuffer.block_id = 8 : i32, tt.from_make_range, tt.make_range_offset = 0 : index, tt.make_range_size = 64 : index} {
      ^bb0(%out: i32):
        %30 = linalg.index 0 : index
        %31 = arith.index_cast %30 : index to i32
        linalg.yield %31 : i32
      } -> tensor<64xi32>
      %23 = arith.index_cast %8 {ssbuffer.block_id = 8 : i32} : i32 to index
      %24 = arith.muli %5, %arg11 {ssbuffer.block_id = 8 : i32} : i32
      %25 = arith.index_cast %24 {ssbuffer.block_id = 8 : i32} : i32 to index
      %26 = arith.addi %23, %25 {ssbuffer.block_id = 8 : i32} : index
      %27 = arith.sitofp %22 {ssbuffer.block_id = 8 : i32} : tensor<64xi32> to tensor<64xf32>
      %broadcasted = linalg.broadcast ins(%27 : tensor<64xf32>) outs(%1 : tensor<64x64xf32>) dimensions = [1]  {ssbuffer.block_id = 8 : i32}
      %broadcasted_5 = linalg.broadcast ins(%27 : tensor<64xf32>) outs(%1 : tensor<64x64xf32>) dimensions = [0]  {ssbuffer.block_id = 8 : i32}
      %28 = arith.cmpf oge, %broadcasted, %broadcasted_5 {ssbuffer.block_id = 8 : i32} : tensor<64x64xf32>
      %29 = linalg.fill {ssbuffer.block_id = 8 : i32} ins(%arg10 : f32) outs(%0 : tensor<64x128xf32>) -> tensor<64x128xf32>
      %alloc = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32} : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>
      %alloc_6 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32} : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %alloc_6 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32} : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32} : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>
      %alloc_7 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      %alloc_8 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_8 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_7 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 1
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 5
      %alloc_9 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      %alloc_10 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_10 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_9 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 6
      %alloc_11 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      %alloc_12 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_12 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_11 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
      %alloc_13 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
      %memspacecast = memref.memory_space_cast %alloc_13 : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
      %alloc_14 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
      %memspacecast_15 = memref.memory_space_cast %alloc_14 : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
      %alloc_16 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
      %memspacecast_17 = memref.memory_space_cast %alloc_16 : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
      %alloc_18 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
      %memspacecast_19 = memref.memory_space_cast %alloc_18 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
      %alloc_20 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
      %memspacecast_21 = memref.memory_space_cast %alloc_20 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
      %alloc_22 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
      %memspacecast_23 = memref.memory_space_cast %alloc_22 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
      scf.for %arg18 = %c0_i32 to %14 step %c1_i32  : i32 {
        %30 = arith.divsi %arg18, %c1_i32 {ssbuffer.block_id = 9 : i32, ssbuffer.transfer_id = 1 : i32} : i32
        %c2_i32 = arith.constant {ssbuffer.block_id = 9 : i32, ssbuffer.transfer_id = 1 : i32} 2 : i32
        %31 = arith.remsi %30, %c2_i32 {ssbuffer.block_id = 9 : i32, ssbuffer.transfer_id = 1 : i32} : i32
        %c0_i32_24 = arith.constant {ssbuffer.block_id = 9 : i32, ssbuffer.transfer_id = 1 : i32} 0 : i32
        %32 = arith.cmpi eq, %31, %c0_i32_24 {ssbuffer.block_id = 9 : i32, ssbuffer.transfer_id = 1 : i32} : i32
        %33 = arith.muli %arg18, %c64_i32 {ssbuffer.block_id = 9 : i32} : i32
        %34 = arith.index_cast %33 {ssbuffer.block_id = 9 : i32} : i32 to index
        %35 = arith.index_cast %12 {ssbuffer.block_id = 9 : i32} : i32 to index
        %36 = arith.addi %26, %34 {ssbuffer.block_id = 9 : i32} : index
        %reinterpret_cast_25 = memref.reinterpret_cast %arg6 to offset: [%36], sizes: [64], strides: [1] {ssbuffer.block_id = 9 : i32} : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
        %alloc_26 = memref.alloc() {ssbuffer.block_id = 9 : i32} : memref<64xf32>
        %37 = arith.addi %34, %c64 {ssbuffer.block_id = 9 : i32} : index
        %38 = arith.maxsi %34, %35 {ssbuffer.block_id = 9 : i32} : index
        %39 = arith.minsi %37, %38 {ssbuffer.block_id = 9 : i32} : index
        %40 = arith.subi %39, %34 {ssbuffer.block_id = 9 : i32} : index
        %41 = arith.cmpi slt, %40, %c64 {ssbuffer.block_id = 9 : i32} : index
        scf.if %41 {
          linalg.fill {ssbuffer.block_id = 9 : i32} ins(%cst_2 : f32) outs(%alloc_26 : memref<64xf32>)
        } {hivm.unlikely_condition, ssbuffer.block_id = 9 : i32}
        %subview = memref.subview %reinterpret_cast_25[0] [%40] [1] {ssbuffer.block_id = 9 : i32} : memref<64xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
        %subview_27 = memref.subview %alloc_26[0] [%40] [1] {ssbuffer.block_id = 9 : i32} : memref<64xf32> to memref<?xf32, strided<[1]>>
        memref.copy %subview, %subview_27 {ssbuffer.block_id = 9 : i32} : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
        %42 = bufferization.to_tensor %alloc_26 restrict writable {ssbuffer.block_id = 9 : i32} : memref<64xf32> to tensor<64xf32>
        %c3_i32 = arith.constant {ssbuffer.block_id = 9 : i32} 3 : i32
        %43 = arith.remsi %arg18, %c3_i32 {ssbuffer.block_id = 9 : i32} : i32
        %c1_i32_28 = arith.constant {ssbuffer.block_id = 9 : i32} 1 : i32
        %44 = arith.cmpi eq, %43, %c1_i32_28 {ssbuffer.block_id = 9 : i32} : i32
        %45 = arith.select %44, %memspacecast_21, %memspacecast_19 {ssbuffer.block_id = 9 : i32} : memref<64xf32>
        %c2_i32_29 = arith.constant {ssbuffer.block_id = 9 : i32} 2 : i32
        %46 = arith.cmpi eq, %43, %c2_i32_29 {ssbuffer.block_id = 9 : i32} : i32
        %47 = arith.select %46, %memspacecast_23, %45 {ssbuffer.block_id = 9 : i32} : memref<64xf32>
        %48 = math.exp %42 {ssbuffer.block_id = 9 : i32} : tensor<64xf32>
        %broadcasted_30 = linalg.broadcast ins(%42 : tensor<64xf32>) outs(%1 : tensor<64x64xf32>) dimensions = [1]  {ssbuffer.block_id = 9 : i32}
        %broadcasted_31 = linalg.broadcast ins(%42 : tensor<64xf32>) outs(%1 : tensor<64x64xf32>) dimensions = [0]  {ssbuffer.block_id = 9 : i32}
        %49 = arith.subf %broadcasted_30, %broadcasted_31 {ssbuffer.block_id = 9 : i32} : tensor<64x64xf32>
        %50 = arith.cmpf ole, %49, %2 {ssbuffer.block_id = 9 : i32} : tensor<64x64xf32>
        %51 = arith.select %50, %49, %3 {ssbuffer.block_id = 9 : i32} : tensor<64x64xi1>, tensor<64x64xf32>
        %c3_i32_32 = arith.constant {ssbuffer.block_id = 9 : i32} 3 : i32
        %52 = arith.remsi %arg18, %c3_i32_32 {ssbuffer.block_id = 9 : i32} : i32
        %c1_i32_33 = arith.constant {ssbuffer.block_id = 9 : i32} 1 : i32
        %53 = arith.cmpi eq, %52, %c1_i32_33 {ssbuffer.block_id = 9 : i32} : i32
        %54 = arith.select %53, %memspacecast_15, %memspacecast {ssbuffer.block_id = 9 : i32} : memref<64x64xf32>
        %c2_i32_34 = arith.constant {ssbuffer.block_id = 9 : i32} 2 : i32
        %55 = arith.cmpi eq, %52, %c2_i32_34 {ssbuffer.block_id = 9 : i32} : i32
        %56 = arith.select %55, %memspacecast_17, %54 {ssbuffer.block_id = 9 : i32} : memref<64x64xf32>
        %57 = math.exp %51 {ssbuffer.block_id = 9 : i32} : tensor<64x64xf32>
        bufferization.materialize_in_destination %57 in restrict writable %56 {ssbuffer.block_id = 9 : i32, ssbuffer.intraDeps = [0 : i32, 1 : i32]} : (tensor<64x64xf32>, memref<64x64xf32>) -> ()
        bufferization.materialize_in_destination %48 in restrict writable %47 {ssbuffer.block_id = 9 : i32, ssbuffer.intraDeps = [1 : i32, 1 : i32]} : (tensor<64xf32>, memref<64xf32>) -> ()
        %c3_i32_35 = arith.constant {ssbuffer.block_id = 10 : i32} 3 : i32
        %58 = arith.remsi %arg18, %c3_i32_35 {ssbuffer.block_id = 10 : i32} : i32
        %c0_i32_36 = arith.constant {ssbuffer.block_id = 10 : i32} 0 : i32
        %59 = arith.cmpi eq, %58, %c0_i32_36 {ssbuffer.block_id = 10 : i32} : i32
        %60 = scf.if %59 -> (tensor<64x64xf32>) {
          %93 = bufferization.to_tensor %memspacecast restrict writable : memref<64x64xf32> to tensor<64x64xf32>
          scf.yield %93 : tensor<64x64xf32>
        } else {
          %c1_i32_43 = arith.constant {ssbuffer.block_id = 10 : i32} 1 : i32
          %93 = arith.cmpi eq, %58, %c1_i32_43 {ssbuffer.block_id = 10 : i32} : i32
          %94 = scf.if %93 -> (tensor<64x64xf32>) {
            %95 = bufferization.to_tensor %memspacecast_15 restrict writable : memref<64x64xf32> to tensor<64x64xf32>
            scf.yield %95 : tensor<64x64xf32>
          } else {
            %95 = bufferization.to_tensor %memspacecast_17 restrict writable : memref<64x64xf32> to tensor<64x64xf32>
            scf.yield %95 : tensor<64x64xf32>
          }
          scf.yield %94 : tensor<64x64xf32>
        } {ssbuffer.block_id = 10 : i32, ssbuffer.intraDeps = [0 : i32, 0 : i32], ssbuffer.intra_buffer}
        scf.if %32 {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 1
        } else {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 5
        } {ssbuffer.block_id = 10 : i32, ssbuffer.cross_buffer = 1 : i32}
        %61 = scf.if %32 -> (tensor<64x64xf32>) {
          %memspacecast_43 = memref.memory_space_cast %alloc_7 {ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
          %93 = bufferization.to_tensor %memspacecast_43 restrict writable {ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32> to tensor<64x64xf32>
          scf.yield %93 : tensor<64x64xf32>
        } else {
          %memspacecast_43 = memref.memory_space_cast %alloc_8 {ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
          %93 = bufferization.to_tensor %memspacecast_43 restrict writable {ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32> to tensor<64x64xf32>
          scf.yield %93 : tensor<64x64xf32>
        } {ssbuffer.block_id = 10 : i32, ssbuffer.crossCoreDeps = [1 : i32, 0 : i32], ssbuffer.cross_buffer = 1 : i32, ssbuffer.transfer_id = 1 : i32}
        %62 = arith.mulf %61, %60 {ssbuffer.block_id = 10 : i32} : tensor<64x64xf32>
        %63 = arith.select %28, %62, %2 {ssbuffer.block_id = 10 : i32} : tensor<64x64xi1>, tensor<64x64xf32>
        %64 = arith.truncf %63 {ssbuffer.block_id = 10 : i32} : tensor<64x64xf32> to tensor<64x64xbf16>
        %reshape = tensor.reshape %64(%cst_0) {ssbuffer.block_id = 10 : i32} : (tensor<64x64xbf16>, tensor<3xi64>) -> tensor<64x4x16xbf16>
        %65 = tensor.empty() {ssbuffer.block_id = 10 : i32} : tensor<4x64x16xbf16>
        %transposed = linalg.transpose ins(%reshape : tensor<64x4x16xbf16>) outs(%65 : tensor<4x64x16xbf16>) permutation = [1, 0, 2]  {ssbuffer.block_id = 10 : i32}
        %reshape_37 = tensor.reshape %transposed(%cst) {ssbuffer.block_id = 10 : i32} : (tensor<4x64x16xbf16>, tensor<4xi64>) -> tensor<4x4x16x16xbf16>
        scf.if %32 {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
        } else {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 4
        } {ssbuffer.block_id = 10 : i32, ssbuffer.cross_buffer = 1 : i32}
        scf.if %32 {
          hivm.hir.copy ins(%reshape_37 : tensor<4x4x16x16xbf16>) outs(%alloc : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 10 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32], ssbuffer.transfer_id = 0 : i32}
        } else {
          hivm.hir.copy ins(%reshape_37 : tensor<4x4x16x16xbf16>) outs(%alloc_6 : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>) {ssbuffer.block_id = 10 : i32, ssbuffer.crossCoreDeps = [0 : i32, 1 : i32], ssbuffer.transfer_id = 0 : i32}
        } {ssbuffer.block_id = 10 : i32, ssbuffer.cross_buffer = 1 : i32, ssbuffer.transfer_id = 0 : i32}
        scf.if %32 {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        } else {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 4
        } {ssbuffer.block_id = 10 : i32, ssbuffer.cross_buffer = 1 : i32}
        scf.if %32 {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 1
        } else {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 10 : i32, ssbuffer.transfer_id = 1 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 5
        } {ssbuffer.block_id = 10 : i32, ssbuffer.cross_buffer = 1 : i32}
        %c3_i32_38 = arith.constant {ssbuffer.block_id = 12 : i32} 3 : i32
        %66 = arith.remsi %arg18, %c3_i32_38 {ssbuffer.block_id = 12 : i32} : i32
        %c0_i32_39 = arith.constant {ssbuffer.block_id = 12 : i32} 0 : i32
        %67 = arith.cmpi eq, %66, %c0_i32_39 {ssbuffer.block_id = 12 : i32} : i32
        %68 = scf.if %67 -> (tensor<64xf32>) {
          %93 = bufferization.to_tensor %memspacecast_19 restrict writable : memref<64xf32> to tensor<64xf32>
          scf.yield %93 : tensor<64xf32>
        } else {
          %c1_i32_43 = arith.constant {ssbuffer.block_id = 12 : i32} 1 : i32
          %93 = arith.cmpi eq, %66, %c1_i32_43 {ssbuffer.block_id = 12 : i32} : i32
          %94 = scf.if %93 -> (tensor<64xf32>) {
            %95 = bufferization.to_tensor %memspacecast_21 restrict writable : memref<64xf32> to tensor<64xf32>
            scf.yield %95 : tensor<64xf32>
          } else {
            %95 = bufferization.to_tensor %memspacecast_23 restrict writable : memref<64xf32> to tensor<64xf32>
            scf.yield %95 : tensor<64xf32>
          }
          scf.yield %94 : tensor<64xf32>
        } {ssbuffer.block_id = 12 : i32, ssbuffer.intraDeps = [1 : i32, 0 : i32], ssbuffer.intra_buffer}
        scf.if %32 {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 3 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 3
        } else {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 3 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 7
        } {ssbuffer.block_id = 12 : i32, ssbuffer.cross_buffer = 1 : i32}
        %69 = scf.if %32 -> (tensor<64x128xf32>) {
          %memspacecast_43 = memref.memory_space_cast %alloc_11 {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %93 = bufferization.to_tensor %memspacecast_43 restrict writable {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32> to tensor<64x128xf32>
          scf.yield %93 : tensor<64x128xf32>
        } else {
          %memspacecast_43 = memref.memory_space_cast %alloc_12 {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %93 = bufferization.to_tensor %memspacecast_43 restrict writable {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32> to tensor<64x128xf32>
          scf.yield %93 : tensor<64x128xf32>
        } {ssbuffer.block_id = 12 : i32, ssbuffer.crossCoreDeps = [3 : i32, 0 : i32], ssbuffer.cross_buffer = 1 : i32, ssbuffer.transfer_id = 3 : i32}
        scf.if %32 {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        } else {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 6
        } {ssbuffer.block_id = 12 : i32, ssbuffer.cross_buffer = 1 : i32}
        %70 = scf.if %32 -> (tensor<64x128xf32>) {
          %memspacecast_43 = memref.memory_space_cast %alloc_9 {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %93 = bufferization.to_tensor %memspacecast_43 restrict writable {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32> to tensor<64x128xf32>
          scf.yield %93 : tensor<64x128xf32>
        } else {
          %memspacecast_43 = memref.memory_space_cast %alloc_10 {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %93 = bufferization.to_tensor %memspacecast_43 restrict writable {ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32> to tensor<64x128xf32>
          scf.yield %93 : tensor<64x128xf32>
        } {ssbuffer.block_id = 12 : i32, ssbuffer.crossCoreDeps = [2 : i32, 0 : i32], ssbuffer.cross_buffer = 1 : i32, ssbuffer.transfer_id = 2 : i32}
        %71 = arith.muli %arg18, %c64_i32 {ssbuffer.block_id = 12 : i32} : i32
        %72 = arith.index_cast %71 {ssbuffer.block_id = 12 : i32} : i32 to index
        %73 = arith.index_cast %12 {ssbuffer.block_id = 12 : i32} : i32 to index
        %74 = arith.maxsi %71, %c0_i32 {ssbuffer.block_id = 12 : i32} : i32
        %75 = arith.index_cast %74 {ssbuffer.block_id = 12 : i32} : i32 to index
        %76 = arith.muli %75, %c4096 {ssbuffer.block_id = 12 : i32} : index
        %77 = arith.addi %18, %76 {ssbuffer.block_id = 12 : i32} : index
        %78 = arith.cmpi sge, %72, %c0 {ssbuffer.block_id = 12 : i32} : index
        %79 = arith.subi %73, %75 {ssbuffer.block_id = 12 : i32} : index
        %80 = arith.maxsi %79, %c0 {ssbuffer.block_id = 12 : i32} : index
        %81 = arith.minsi %80, %c64 {ssbuffer.block_id = 12 : i32} : index
        %82 = arith.select %78, %81, %c0 {ssbuffer.block_id = 12 : i32} : index
        %83 = arith.maxsi %19, %c0_i32 {ssbuffer.block_id = 12 : i32} : i32
        %84 = arith.index_cast %83 {ssbuffer.block_id = 12 : i32} : i32 to index
        %85 = arith.cmpi ult, %20, %c128 {ssbuffer.block_id = 12 : i32} : index
        %86 = arith.select %85, %c128, %c0 {ssbuffer.block_id = 12 : i32} : index
        %broadcasted_40 = linalg.broadcast ins(%68 : tensor<64xf32>) outs(%0 : tensor<64x128xf32>) dimensions = [1]  {ssbuffer.block_id = 12 : i32}
        %87 = arith.addi %77, %84 {ssbuffer.block_id = 12 : i32} : index
        %reinterpret_cast_41 = memref.reinterpret_cast %arg7 to offset: [%87], sizes: [64, 128], strides: [4096, 1] {ssbuffer.block_id = 12 : i32} : memref<?xbf16> to memref<64x128xbf16, strided<[4096, 1], offset: ?>>
        %subview_42 = memref.subview %reinterpret_cast_41[0, 0] [%82, %86] [1, 1] {ssbuffer.block_id = 12 : i32} : memref<64x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
        %88 = arith.mulf %70, %broadcasted_40 {ssbuffer.block_id = 12 : i32} : tensor<64x128xf32>
        %89 = arith.mulf %88, %29 {ssbuffer.block_id = 12 : i32} : tensor<64x128xf32>
        %90 = arith.mulf %69, %29 {ssbuffer.block_id = 12 : i32} : tensor<64x128xf32>
        %91 = arith.addf %89, %90 {ssbuffer.block_id = 12 : i32} : tensor<64x128xf32>
        %92 = arith.truncf %91 {ssbuffer.block_id = 12 : i32} : tensor<64x128xf32> to tensor<64x128xbf16>
        %extracted_slice = tensor.extract_slice %92[0, 0] [%82, %86] [1, 1] {ssbuffer.block_id = 12 : i32} : tensor<64x128xbf16> to tensor<?x?xbf16>
        bufferization.materialize_in_destination %extracted_slice in writable %subview_42 {ssbuffer.block_id = 12 : i32} : (tensor<?x?xbf16>, memref<?x?xbf16, strided<[4096, 1], offset: ?>>) -> ()
        scf.if %32 {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2
        } else {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 2 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 6
        } {ssbuffer.block_id = 12 : i32, ssbuffer.cross_buffer = 1 : i32}
        scf.if %32 {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 3 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
        } else {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 12 : i32, ssbuffer.transfer_id = 3 : i32}[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
        } {ssbuffer.block_id = 12 : i32, ssbuffer.cross_buffer = 1 : i32}
      } {ssbuffer.block_id = 13 : i32, ssbuffer.loop_depth = 1 : i32, ssbuffer.main_loop = 0 : i32}
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32}[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 4
      scope.return
    } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    scope.scope : () -> () {
      %0 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<64x128xf32>
      %1 = linalg.fill {ssbuffer.block_id = 1 : i32} ins(%cst_2 : f32) outs(%0 : tensor<64x128xf32>) -> tensor<64x128xf32>
      %2 = tensor.empty() {ssbuffer.block_id = 1 : i32} : tensor<64x64xf32>
      %3 = linalg.fill {ssbuffer.block_id = 1 : i32} ins(%cst_2 : f32) outs(%2 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %4 = arith.divsi %arg16, %c32_i32 {ssbuffer.block_id = 1 : i32} : i32
      %5 = arith.remsi %arg16, %c32_i32 {ssbuffer.block_id = 1 : i32} : i32
      %6 = arith.index_cast %4 {ssbuffer.block_id = 1 : i32} : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg8 to offset: [%6], sizes: [1], strides: [1] {ssbuffer.block_id = 1 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %7 = memref.load %reinterpret_cast[%c0] {ssbuffer.block_id = 1 : i32} : memref<1xi64, strided<[1], offset: ?>>
      %8 = arith.trunci %7 {ssbuffer.block_id = 1 : i32} : i64 to i32
      %9 = arith.addi %6, %c1 {ssbuffer.block_id = 1 : i32} : index
      %reinterpret_cast_4 = memref.reinterpret_cast %arg8 to offset: [%9], sizes: [1], strides: [1] {ssbuffer.block_id = 1 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %10 = memref.load %reinterpret_cast_4[%c0] {ssbuffer.block_id = 1 : i32} : memref<1xi64, strided<[1], offset: ?>>
      %11 = arith.trunci %10 {ssbuffer.block_id = 1 : i32} : i64 to i32
      %12 = arith.subi %11, %8 {ssbuffer.block_id = 1 : i32} : i32
      %reinterpret_cast_5 = memref.reinterpret_cast %arg9 to offset: [%6], sizes: [1], strides: [1] {ssbuffer.block_id = 1 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %13 = memref.load %reinterpret_cast_5[%c0] {ssbuffer.block_id = 1 : i32} : memref<1xi64, strided<[1], offset: ?>>
      %14 = arith.muli %8, %c32_i32 {ssbuffer.block_id = 1 : i32} : i32
      %15 = arith.addi %14, %5 {ssbuffer.block_id = 1 : i32} : i32
      %16 = arith.muli %15, %c128_i32 {ssbuffer.block_id = 1 : i32} : i32
      %17 = arith.index_cast %16 {ssbuffer.block_id = 1 : i32} : i32 to index
      %18 = arith.extsi %5 {ssbuffer.block_id = 1 : i32} : i32 to i64
      %19 = arith.muli %arg15, %c128_i32 {ssbuffer.block_id = 1 : i32} : i32
      %20 = arith.index_cast %19 {ssbuffer.block_id = 1 : i32} : i32 to index
      %21 = arith.divsi %arg16, %c32_i32 {ssbuffer.block_id = 8 : i32} : i32
      %22 = arith.index_cast %21 {ssbuffer.block_id = 8 : i32} : i32 to index
      %reinterpret_cast_6 = memref.reinterpret_cast %arg8 to offset: [%22], sizes: [1], strides: [1] {ssbuffer.block_id = 8 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %23 = memref.load %reinterpret_cast_6[%c0] {ssbuffer.block_id = 8 : i32} : memref<1xi64, strided<[1], offset: ?>>
      %24 = arith.trunci %23 {ssbuffer.block_id = 8 : i32} : i64 to i32
      %25 = arith.addi %22, %c1 {ssbuffer.block_id = 8 : i32} : index
      %reinterpret_cast_7 = memref.reinterpret_cast %arg8 to offset: [%25], sizes: [1], strides: [1] {ssbuffer.block_id = 8 : i32} : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %26 = memref.load %reinterpret_cast_7[%c0] {ssbuffer.block_id = 8 : i32} : memref<1xi64, strided<[1], offset: ?>>
      %27 = arith.trunci %26 {ssbuffer.block_id = 8 : i32} : i64 to i32
      %28 = arith.subi %27, %24 {ssbuffer.block_id = 8 : i32} : i32
      %29 = arith.addi %28, %c63_i32 {ssbuffer.block_id = 8 : i32} : i32
      %30 = arith.divsi %29, %c64_i32 {ssbuffer.block_id = 8 : i32} : i32
      %alloc = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32} : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>
      %alloc_8 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32} : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %alloc_8 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32} : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32} : memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
      hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 4
      %alloc_9 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      %alloc_10 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_10 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_9 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      %alloc_11 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      %alloc_12 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_12 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_11 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      %alloc_13 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      %alloc_14 = memref.alloc() {ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_14 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_13 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32} : memref<64x128xf32, #hivm.address_space<ub>>
      scf.for %arg18 = %c0_i32 to %30 step %c1_i32  : i32 {
        %31 = arith.divsi %arg18, %c1_i32 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32} : i32
        %c2_i32 = arith.constant {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32} 2 : i32
        %32 = arith.remsi %31, %c2_i32 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32} : i32
        %c0_i32_15 = arith.constant {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32} 0 : i32
        %33 = arith.cmpi eq, %32, %c0_i32_15 {ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32} : i32
        %34 = arith.extsi %arg18 {ssbuffer.block_id = 3 : i32} : i32 to i64
        %35 = arith.addi %13, %34 {ssbuffer.block_id = 3 : i32} : i64
        %36 = arith.muli %35, %c32_i64 {ssbuffer.block_id = 3 : i32} : i64
        %37 = arith.addi %36, %18 {ssbuffer.block_id = 3 : i32} : i64
        %38 = arith.muli %37, %c16384_i64 {ssbuffer.block_id = 3 : i32} : i64
        %39 = arith.index_cast %38 {ssbuffer.block_id = 3 : i32} : i64 to index
        %40 = arith.muli %arg18, %c64_i32 {ssbuffer.block_id = 3 : i32} : i32
        %41 = arith.index_cast %40 {ssbuffer.block_id = 3 : i32} : i32 to index
        %42 = arith.index_cast %12 {ssbuffer.block_id = 3 : i32} : i32 to index
        %43 = arith.maxsi %40, %c0_i32 {ssbuffer.block_id = 3 : i32} : i32
        %44 = arith.index_cast %43 {ssbuffer.block_id = 3 : i32} : i32 to index
        %45 = arith.muli %44, %c4096 {ssbuffer.block_id = 3 : i32} : index
        %46 = arith.addi %17, %45 {ssbuffer.block_id = 3 : i32} : index
        %reinterpret_cast_16 = memref.reinterpret_cast %arg2 to offset: [%46], sizes: [64, 128], strides: [4096, 1] {ssbuffer.block_id = 3 : i32} : memref<?xbf16> to memref<64x128xbf16, strided<[4096, 1], offset: ?>>
        %alloc_17 = memref.alloc() {ssbuffer.block_id = 3 : i32} : memref<64x128xbf16>
        %47 = arith.cmpi sge, %41, %c0 {ssbuffer.block_id = 3 : i32} : index
        %48 = arith.subi %42, %44 {ssbuffer.block_id = 3 : i32} : index
        %49 = arith.maxsi %48, %c0 {ssbuffer.block_id = 3 : i32} : index
        %50 = arith.minsi %49, %c64 {ssbuffer.block_id = 3 : i32} : index
        %51 = arith.select %47, %50, %c0 {ssbuffer.block_id = 3 : i32} : index
        %52 = arith.cmpi slt, %51, %c64 {ssbuffer.block_id = 3 : i32} : index
        scf.if %52 {
          linalg.fill {ssbuffer.block_id = 3 : i32} ins(%cst_1 : bf16) outs(%alloc_17 : memref<64x128xbf16>)
        } {hivm.unlikely_condition, ssbuffer.block_id = 3 : i32}
        %subview = memref.subview %reinterpret_cast_16[0, 0] [%51, 128] [1, 1] {ssbuffer.block_id = 3 : i32} : memref<64x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x128xbf16, strided<[4096, 1], offset: ?>>
        %subview_18 = memref.subview %alloc_17[0, 0] [%51, 128] [1, 1] {ssbuffer.block_id = 3 : i32} : memref<64x128xbf16> to memref<?x128xbf16, strided<[128, 1]>>
        memref.copy %subview, %subview_18 {ssbuffer.block_id = 3 : i32} : memref<?x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x128xbf16, strided<[128, 1]>>
        %53 = bufferization.to_tensor %alloc_17 restrict writable {ssbuffer.block_id = 3 : i32} : memref<64x128xbf16> to tensor<64x128xbf16>
        %54 = arith.maxsi %19, %c0_i32 {ssbuffer.block_id = 3 : i32} : i32
        %55 = arith.index_cast %54 {ssbuffer.block_id = 3 : i32} : i32 to index
        %56 = arith.addi %39, %55 {ssbuffer.block_id = 3 : i32} : index
        %reinterpret_cast_19 = memref.reinterpret_cast %arg5 to offset: [%56], sizes: [128, 128], strides: [128, 1] {ssbuffer.block_id = 3 : i32} : memref<?xbf16> to memref<128x128xbf16, strided<[128, 1], offset: ?>>
        %alloc_20 = memref.alloc() {ssbuffer.block_id = 3 : i32} : memref<128x128xbf16>
        %57 = arith.cmpi ult, %20, %c128 {ssbuffer.block_id = 3 : i32} : index
        %58 = arith.select %57, %c128, %c0 {ssbuffer.block_id = 3 : i32} : index
        %59 = arith.cmpi slt, %58, %c128 {ssbuffer.block_id = 3 : i32} : index
        scf.if %59 {
          linalg.fill {ssbuffer.block_id = 3 : i32} ins(%cst_1 : bf16) outs(%alloc_20 : memref<128x128xbf16>)
        } {hivm.unlikely_condition, ssbuffer.block_id = 3 : i32}
        %subview_21 = memref.subview %reinterpret_cast_19[0, 0] [128, %58] [1, 1] {ssbuffer.block_id = 3 : i32} : memref<128x128xbf16, strided<[128, 1], offset: ?>> to memref<128x?xbf16, strided<[128, 1], offset: ?>>
        %subview_22 = memref.subview %alloc_20[0, 0] [128, %58] [1, 1] {ssbuffer.block_id = 3 : i32} : memref<128x128xbf16> to memref<128x?xbf16, strided<[128, 1]>>
        memref.copy %subview_21, %subview_22 {ssbuffer.block_id = 3 : i32} : memref<128x?xbf16, strided<[128, 1], offset: ?>> to memref<128x?xbf16, strided<[128, 1]>>
        %60 = bufferization.to_tensor %alloc_20 restrict writable {ssbuffer.block_id = 3 : i32} : memref<128x128xbf16> to tensor<128x128xbf16>
        %61 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 3 : i32, ssbuffer.loop_carried_l0c} ins(%53, %60 : tensor<64x128xbf16>, tensor<128x128xbf16>) outs(%1 : tensor<64x128xf32>) -> tensor<64x128xf32>
        scf.if %33 {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 2
        } else {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 6
        } {ssbuffer.block_id = 3 : i32, ssbuffer.cross_buffer = 1 : i32}
        scf.if %33 {
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 3 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32], ssbuffer.transfer_id = 2 : i32} ins(%61 : tensor<64x128xf32>) outs(%alloc_11 : memref<64x128xf32, #hivm.address_space<ub>>)
        } else {
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 3 : i32, ssbuffer.crossCoreDeps = [2 : i32, 1 : i32], ssbuffer.transfer_id = 2 : i32} ins(%61 : tensor<64x128xf32>) outs(%alloc_12 : memref<64x128xf32, #hivm.address_space<ub>>)
        } {ssbuffer.block_id = 3 : i32, ssbuffer.cross_buffer = 1 : i32, ssbuffer.transfer_id = 2 : i32}
        scf.if %33 {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 2
        } else {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 3 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 6
        } {ssbuffer.block_id = 3 : i32, ssbuffer.cross_buffer = 1 : i32}
        %reinterpret_cast_23 = memref.reinterpret_cast %arg3 to offset: [%46], sizes: [64, 128], strides: [4096, 1] {ssbuffer.block_id = 5 : i32} : memref<?xbf16> to memref<64x128xbf16, strided<[4096, 1], offset: ?>>
        %alloc_24 = memref.alloc() {ssbuffer.block_id = 5 : i32} : memref<64x128xbf16>
        scf.if %52 {
          linalg.fill {ssbuffer.block_id = 5 : i32} ins(%cst_1 : bf16) outs(%alloc_24 : memref<64x128xbf16>)
        } {hivm.unlikely_condition, ssbuffer.block_id = 5 : i32}
        %subview_25 = memref.subview %reinterpret_cast_23[0, 0] [%51, 128] [1, 1] {ssbuffer.block_id = 5 : i32} : memref<64x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x128xbf16, strided<[4096, 1], offset: ?>>
        %subview_26 = memref.subview %alloc_24[0, 0] [%51, 128] [1, 1] {ssbuffer.block_id = 5 : i32} : memref<64x128xbf16> to memref<?x128xbf16, strided<[128, 1]>>
        memref.copy %subview_25, %subview_26 {ssbuffer.block_id = 5 : i32} : memref<?x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x128xbf16, strided<[128, 1]>>
        %62 = bufferization.to_tensor %alloc_24 restrict writable {ssbuffer.block_id = 5 : i32} : memref<64x128xbf16> to tensor<64x128xbf16>
        %63 = tensor.empty() {ssbuffer.block_id = 5 : i32} : tensor<128x64xbf16>
        %transposed = linalg.transpose ins(%62 : tensor<64x128xbf16>) outs(%63 : tensor<128x64xbf16>) permutation = [1, 0]  {implicit_load_permute, ssbuffer.block_id = 5 : i32}
        %64 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 5 : i32, ssbuffer.loop_carried_l0c} ins(%53, %transposed : tensor<64x128xbf16>, tensor<128x64xbf16>) outs(%3 : tensor<64x64xf32>) -> tensor<64x64xf32>
        scf.if %33 {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 5 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 1
        } else {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 5 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 5
        } {ssbuffer.block_id = 5 : i32, ssbuffer.cross_buffer = 1 : i32}
        scf.if %33 {
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 5 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32], ssbuffer.transfer_id = 1 : i32} ins(%64 : tensor<64x64xf32>) outs(%alloc_9 : memref<64x64xf32, #hivm.address_space<ub>>)
        } else {
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 5 : i32, ssbuffer.crossCoreDeps = [1 : i32, 1 : i32], ssbuffer.transfer_id = 1 : i32} ins(%64 : tensor<64x64xf32>) outs(%alloc_10 : memref<64x64xf32, #hivm.address_space<ub>>)
        } {ssbuffer.block_id = 5 : i32, ssbuffer.cross_buffer = 1 : i32, ssbuffer.transfer_id = 1 : i32}
        scf.if %33 {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 5 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 1
        } else {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 5 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 5
        } {ssbuffer.block_id = 5 : i32, ssbuffer.cross_buffer = 1 : i32}
        %65 = arith.addi %46, %55 {ssbuffer.block_id = 7 : i32} : index
        %reinterpret_cast_27 = memref.reinterpret_cast %arg4 to offset: [%65], sizes: [64, 128], strides: [4096, 1] {ssbuffer.block_id = 7 : i32} : memref<?xbf16> to memref<64x128xbf16, strided<[4096, 1], offset: ?>>
        %alloc_28 = memref.alloc() {ssbuffer.block_id = 7 : i32} : memref<64x128xbf16>
        %66 = arith.ori %52, %59 {ssbuffer.block_id = 7 : i32} : i1
        scf.if %66 {
          linalg.fill {ssbuffer.block_id = 7 : i32} ins(%cst_1 : bf16) outs(%alloc_28 : memref<64x128xbf16>)
        } {hivm.unlikely_condition, ssbuffer.block_id = 7 : i32}
        %subview_29 = memref.subview %reinterpret_cast_27[0, 0] [%51, %58] [1, 1] {ssbuffer.block_id = 7 : i32} : memref<64x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
        %subview_30 = memref.subview %alloc_28[0, 0] [%51, %58] [1, 1] {ssbuffer.block_id = 7 : i32} : memref<64x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
        memref.copy %subview_29, %subview_30 {ssbuffer.block_id = 7 : i32} : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
        %67 = bufferization.to_tensor %alloc_28 restrict writable {ssbuffer.block_id = 7 : i32} : memref<64x128xbf16> to tensor<64x128xbf16>
        scf.if %33 {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        } else {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 4
        } {ssbuffer.block_id = 7 : i32, ssbuffer.cross_buffer = 1 : i32}
        %68 = scf.if %33 -> (tensor<64x64xbf16>) {
          %70 = hivm.hir.convert_layout %alloc output_shape [64, 64] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32} : (memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<64x64xbf16, #hivm.address_space<cbuf>>
          %memspacecast = memref.memory_space_cast %70 {ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32} : memref<64x64xbf16, #hivm.address_space<cbuf>> to memref<64x64xbf16>
          %71 = bufferization.to_tensor %memspacecast restrict writable {ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32} : memref<64x64xbf16> to tensor<64x64xbf16>
          scf.yield %71 : tensor<64x64xbf16>
        } else {
          %70 = hivm.hir.convert_layout %alloc_8 output_shape [64, 64] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32} : (memref<4x4x16x16xbf16, #hivm.address_space<cbuf>>) -> memref<64x64xbf16, #hivm.address_space<cbuf>>
          %memspacecast = memref.memory_space_cast %70 {ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32} : memref<64x64xbf16, #hivm.address_space<cbuf>> to memref<64x64xbf16>
          %71 = bufferization.to_tensor %memspacecast restrict writable {ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32} : memref<64x64xbf16> to tensor<64x64xbf16>
          scf.yield %71 : tensor<64x64xbf16>
        } {ssbuffer.block_id = 7 : i32, ssbuffer.crossCoreDeps = [0 : i32, 0 : i32], ssbuffer.cross_buffer = 1 : i32, ssbuffer.transfer_id = 0 : i32}
        %69 = linalg.matmul {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], input_precision = "ieee", ssbuffer.block_id = 7 : i32, ssbuffer.loop_carried_l0c} ins(%68, %67 : tensor<64x64xbf16>, tensor<64x128xbf16>) outs(%1 : tensor<64x128xf32>) -> tensor<64x128xf32>
        scf.if %33 {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 3 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3
        } else {
          hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 3 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 7
        } {ssbuffer.block_id = 7 : i32, ssbuffer.cross_buffer = 1 : i32}
        scf.if %33 {
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 7 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32], ssbuffer.transfer_id = 3 : i32} ins(%69 : tensor<64x128xf32>) outs(%alloc_13 : memref<64x128xf32, #hivm.address_space<ub>>)
        } else {
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, ssbuffer.block_id = 7 : i32, ssbuffer.crossCoreDeps = [3 : i32, 1 : i32], ssbuffer.transfer_id = 3 : i32} ins(%69 : tensor<64x128xf32>) outs(%alloc_14 : memref<64x128xf32, #hivm.address_space<ub>>)
        } {ssbuffer.block_id = 7 : i32, ssbuffer.cross_buffer = 1 : i32, ssbuffer.transfer_id = 3 : i32}
        scf.if %33 {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 3 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 3
        } else {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 3 : i32}[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 7
        } {ssbuffer.block_id = 7 : i32, ssbuffer.cross_buffer = 1 : i32}
        scf.if %33 {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
        } else {
          hivm.hir.sync_block_set {ssbuffer.analyze_flag_id, ssbuffer.block_id = 7 : i32, ssbuffer.transfer_id = 0 : i32}[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 4
        } {ssbuffer.block_id = 7 : i32, ssbuffer.cross_buffer = 1 : i32}
      } {ssbuffer.block_id = 13 : i32, ssbuffer.loop_depth = 1 : i32, ssbuffer.main_loop = 0 : i32}
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 3 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 7
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 2
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 2 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 6
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 1
      hivm.hir.sync_block_wait {ssbuffer.analyze_flag_id, ssbuffer.block_id = 13 : i32, ssbuffer.transfer_id = 1 : i32}[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 5
      scope.return
    } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return
  }
}
