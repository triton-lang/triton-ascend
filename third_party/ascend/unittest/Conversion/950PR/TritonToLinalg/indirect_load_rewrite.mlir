// RUN: triton-opt %s --triton-to-unstructure='compile-on-910-95=true compile-mode=simd_simt_template' \
// RUN:                --triton-to-linalg='compile-on-910-95=true compile-mode=simd_simt_template' --split-input-file \
// RUN: | FileCheck %s
// RUN: triton-opt %s --mlir-print-ir-after-all \
// RUN:                --triton-to-unstructure='compile-on-910-95=true compile-mode=simd_simt_template' \
// RUN:                --triton-to-linalg='compile-on-910-95=true compile-mode=simd_simt_template' --split-input-file 2>&1 \
// RUN: | FileCheck %s --check-prefix=SLS-INSPECT

// The static stride-4 AddPtr below is deliberately inspected but cannot be
// converted to an indirect load.  The trace locks down the original greedy
// protocol: mark it after the Chunk/SLS stage, retain the mark through T2L's
// in-place CSE/Canonicalizer cleanup, then lower it through memref.copy.
// SLS-INSPECT: IR Dump After {{.*}}LayoutMemoryCompatibilityPass{{.*}}
// SLS-INSPECT: tt.func public @addptr_stride4_1d
// SLS-INSPECT: tt.load {{.*}} {InspectedByStridedLoadStoreRewrite}
// SLS-INSPECT: IR Dump After CSE
// SLS-INSPECT: tt.func public @addptr_stride4_1d
// SLS-INSPECT: tt.load {{.*}} {InspectedByStridedLoadStoreRewrite}
// SLS-INSPECT: IR Dump After Canonicalizer
// SLS-INSPECT: tt.func public @addptr_stride4_1d
// SLS-INSPECT: tt.load {{.*}} {InspectedByStridedLoadStoreRewrite}
// SLS-INSPECT: IR Dump After TritonToLinalg
// SLS-INSPECT: func.func @addptr_stride4_1d
// SLS-INSPECT-NOT: call @triton_indirect_load
// SLS-INSPECT: memref.copy

// The masked stride-4 variant follows the indirect branch.  Keep this trace
// separate from the inspect/no-rewrite case above so both greedy outcomes are
// covered at the Graph compatibility boundary.
// SLS-INSPECT: IR Dump After {{.*}}LayoutMemoryCompatibilityPass{{.*}}
// SLS-INSPECT: tt.func public @addptr_stride4_masked_single_tile
// SLS-INSPECT: ascend.indirect_load {{.*}} {RewrittenByStridedLoadStoreRewrite, isVolatile = false}
// SLS-INSPECT: IR Dump After TritonToLinalg
// SLS-INSPECT: func.func @addptr_stride4_masked_single_tile
// SLS-INSPECT: call @triton_indirect_load

// V1 rank-1 miss (AddPtr, static power-of-two stride 4):
// tt.addptr(splat ptr, arange*4) -> should stay on the reinterpret_cast/memref.copy path.
// CHECK-LABEL: func.func @addptr_stride4_1d
// CHECK-NOT: call @triton_indirect_load
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_stride4_1d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c4 = arith.constant dense<4> : tensor<256xi32>
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %1 = arith.muli %0, %c4 : tensor<256xi32>
    %2 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %4 = tt.load %3 : tensor<256x!tt.ptr<f32>>
    %5 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %6 = tt.addptr %5, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    tt.store %6, %4 : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// V1 rank-1 hit (AddPtr, static power-of-two stride 4, masked single tile):
// The structured strided-copy route would create a dynamic boundary size that
// can become zero for over-launched programs. Route to indirect_load instead.
// CHECK-LABEL: func.func @addptr_stride4_masked_single_tile
// CHECK-SAME: parallel_mode = "mix_simd_simt"
// CHECK: call @triton_indirect_load(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = false} : (memref<?xf16>, tensor<1024xi64>, tensor<1024xi1>, tensor<1024xf16>) -> tensor<1024xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_stride4_masked_single_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                                                    %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %zero = arith.constant dense<0.000000e+00> : tensor<1024xf16>
    %one = arith.constant dense<1.000000e+00> : tensor<1024xf16>
    %c4 = arith.constant dense<4> : tensor<1024xi32>
    %bound = arith.constant dense<1024> : tensor<1024xi32>
    %c1024_i32 = arith.constant 1024 : i32
    %pid = tt.get_program_id x : i32
    %tile_base = arith.muli %pid, %c1024_i32 : i32
    %range = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %base_splat = tt.splat %tile_base : i32 -> tensor<1024xi32>
    %idx = arith.addi %base_splat, %range : tensor<1024xi32>
    %mask = arith.cmpi slt, %idx, %bound : tensor<1024xi32>
    %src_offsets = arith.muli %idx, %c4 : tensor<1024xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %src_ptr = tt.addptr %src_base, %src_offsets : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %val = tt.load %src_ptr, %mask, %zero : tensor<1024x!tt.ptr<f16>>
    %out = arith.addf %val, %one : tensor<1024xf16>
    %dst_base = tt.splat %arg1 : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_base, %idx : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    tt.store %dst_ptr, %out, %mask : tensor<1024x!tt.ptr<f16>>
    tt.return
  }
}

// -----
// V1 guard (AddPtr, static power-of-two stride 4, masked single tile):
// This otherwise indirect-eligible load was already handled by
// ImplicitPermute.  SLS must leave it on the normal memref.copy lowering path.
// CHECK-LABEL: func.func @addptr_stride4_masked_implicit_permute_handled
// CHECK-NOT: call @triton_indirect_load
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_stride4_masked_implicit_permute_handled(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                                                                 %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %zero = arith.constant dense<0.000000e+00> : tensor<1024xf16>
    %one = arith.constant dense<1.000000e+00> : tensor<1024xf16>
    %c4 = arith.constant dense<4> : tensor<1024xi32>
    %bound = arith.constant dense<1024> : tensor<1024xi32>
    %c1024_i32 = arith.constant 1024 : i32
    %pid = tt.get_program_id x : i32
    %tile_base = arith.muli %pid, %c1024_i32 : i32
    %range = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %base_splat = tt.splat %tile_base : i32 -> tensor<1024xi32>
    %idx = arith.addi %base_splat, %range : tensor<1024xi32>
    %mask = arith.cmpi slt, %idx, %bound : tensor<1024xi32>
    %src_offsets = arith.muli %idx, %c4 : tensor<1024xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %src_ptr = tt.addptr %src_base, %src_offsets : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %val = tt.load %src_ptr, %mask, %zero {ImplicitPermuteHandled} : tensor<1024x!tt.ptr<f16>>
    %out = arith.addf %val, %one : tensor<1024xf16>
    %dst_base = tt.splat %arg1 : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_base, %idx : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    tt.store %dst_ptr, %out, %mask : tensor<1024x!tt.ptr<f16>>
    tt.return
  }
}

// -----
// V1 rank-1 hit (AddPtr, static non-power-of-two stride 3):
// tt.addptr(splat ptr, arange*3) -> should become triton_stride_load call.
// CHECK-LABEL: func.func @addptr_stride3_1d
// CHECK-NOT: call @triton_indirect_load
// CHECK: call @triton_stride_load
// CHECK-SAME: : (memref<?xf32>, i64, f32, i64, i64) -> tensor<256xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_stride3_1d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c3 = arith.constant dense<3> : tensor<256xi32>
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %1 = arith.muli %0, %c3 : tensor<256xi32>
    %2 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %4 = tt.load %3 : tensor<256x!tt.ptr<f32>>
    %5 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %6 = tt.addptr %5, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    tt.store %6, %4 : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// V1 rank-1 miss (AddPtr, dynamic stride):
// Runtime stride may be 1 or power-of-two, so keep the structured SIMD path.
// CHECK-LABEL: func.func @addptr_dynamic_stride_1d
// CHECK-NOT: call @triton_indirect_load
// CHECK-NOT: call @triton_stride_load
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_dynamic_stride_1d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                           %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                           %stride: i32) {
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %stride_splat = tt.splat %stride : i32 -> tensor<256xi32>
    %1 = arith.muli %0, %stride_splat : tensor<256xi32>
    %2 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %4 = tt.load %3 : tensor<256x!tt.ptr<f32>>
    %5 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %6 = tt.addptr %5, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    tt.store %6, %4 : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// V2 rank-1 miss (AddPtr store, scalar base AddPtr + dynamic stride):
// Runtime stride may be 1 or power-of-two, so keep the structured SIMD path.
// CHECK-LABEL: func.func @addptr_dynamic_stride_store_scalar_base
// CHECK-NOT: call @triton_indirect_store
// CHECK-NOT: call @triton_stride_store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_dynamic_stride_store_scalar_base(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                                          %base_offset: i64,
                                                          %stride: i64) {
    %cst = arith.constant dense<1.000000e+00> : tensor<32xf32>
    %range_i32 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %range_i64 = arith.extsi %range_i32 : tensor<32xi32> to tensor<32xi64>
    %stride_splat = tt.splat %stride : i64 -> tensor<32xi64>
    %offsets = arith.muli %range_i64, %stride_splat : tensor<32xi64>
    %scalar_base = tt.addptr %arg0, %base_offset : !tt.ptr<f32>, i64
    %base = tt.splat %scalar_base : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %offsets : tensor<32x!tt.ptr<f32>>, tensor<32xi64>
    tt.store %ptr, %cst : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// V1 rank-2 hit (AddPtr, static non-power-of-two stride 3):
// CHECK-LABEL: func.func @addptr_stride3_2d
// CHECK-NOT: call @triton_indirect_load
// CHECK: call @triton_stride_load
// CHECK-SAME: : (memref<?xf32>, i64, f32, i64, i64, i64, i64) -> tensor<4x8xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_stride3_2d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %m = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %m_exp = tt.expand_dims %m {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %m_b = tt.broadcast %m_exp : tensor<4x1xi32> -> tensor<4x8xi32>
    %n = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %n_exp = tt.expand_dims %n {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %n_b = tt.broadcast %n_exp : tensor<1x8xi32> -> tensor<4x8xi32>
    %c96 = arith.constant dense<96> : tensor<4x8xi32>
    %c3 = arith.constant dense<3> : tensor<4x8xi32>
    %row = arith.muli %m_b, %c96 : tensor<4x8xi32>
    %col = arith.muli %n_b, %c3 : tensor<4x8xi32>
    %offset = arith.addi %row, %col : tensor<4x8xi32>
    %src = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %ptr = tt.addptr %src, %offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %val = tt.load %ptr : tensor<4x8x!tt.ptr<f32>>
    %c8 = arith.constant dense<8> : tensor<4x8xi32>
    %out_row = arith.muli %m_b, %c8 : tensor<4x8xi32>
    %out_offset = arith.addi %out_row, %n_b : tensor<4x8xi32>
    %dst = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>>
    %out_ptr = tt.addptr %dst, %out_offset : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    tt.store %out_ptr, %val : tensor<4x8x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// V1 miss (AddPtr, 1D, stride == 1):
// arange + splat (no muli > 1) -> NOT rewritten, normal strided memref.copy
// CHECK-LABEL: func.func @addptr_stride1_1d
// CHECK-NOT: call @triton_indirect_load
// CHECK: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_stride1_1d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %3 = tt.load %2 : tensor<256x!tt.ptr<f32>>
    %4 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %5 = tt.addptr %4, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    tt.store %5, %3 : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// V2 hit (AddPtr Store, 1D, static non-power-of-two stride 3):
// tt.store(tt.addptr(splat ptr, arange*3), value) -> tt.stride_store -> call @triton_stride_store
// CHECK-LABEL: func.func @addptr_store_stride3_1d
// CHECK-NOT: call @triton_indirect_store
// CHECK: call @triton_stride_store(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (memref<?xf32>, tensor<256xf32>, i64, i64, i64) -> ()
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_store_stride3_1d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                          %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c3 = arith.constant dense<3> : tensor<256xi32>
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %1 = arith.muli %0, %c3 : tensor<256xi32>
    %2 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %3 = tt.addptr %2, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %4 = tt.load %3 : tensor<256x!tt.ptr<f32>>
    %5 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %6 = tt.addptr %5, %1 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    tt.store %6, %4 : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// V2 miss (AddPtr Store, stride == 1):
// CHECK-LABEL: func.func @addptr_store_stride1_1d
// CHECK-NOT: call @triton_indirect_store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @addptr_store_stride1_1d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                          %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %3 = tt.load %2 : tensor<256x!tt.ptr<f32>>
    %4 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %5 = tt.addptr %4, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    tt.store %5, %3 : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_without_prior_same_ptr_store
// CHECK: call @triton_indirect_load(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = false} : (memref<?xi32>, tensor<128xi64>, tensor<128xi1>, tensor<128xi32>) -> tensor<128xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_without_prior_same_ptr_store(%arg0: !tt.ptr<i32>,
                                                             %arg1: !tt.ptr<i32>) {
    %zero = arith.constant dense<0> : tensor<128xi32>
    %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %mask = arith.cmpi sge, %range, %zero : tensor<128xi32>
    %src_splat = tt.splat %arg0 : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    %dst_splat = tt.splat %arg1 : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    %value = tt.load %src_ptr, %mask, %zero {MixCompileDiscreteMask} : tensor<128x!tt.ptr<i32>>
    tt.store %dst_ptr, %value, %mask {MixCompileDiscreteMask} : tensor<128x!tt.ptr<i32>>
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_after_prior_same_ptr_store
// CHECK: call @triton_indirect_load(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = true} : (memref<?xi32>, tensor<128xi64>, tensor<128xi1>, tensor<128xi32>) -> tensor<128xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_after_prior_same_ptr_store(%arg0: !tt.ptr<i32>,
                                                           %arg1: !tt.ptr<i32>) {
    %one = arith.constant dense<1> : tensor<128xi32>
    %zero = arith.constant dense<0> : tensor<128xi32>
    %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %mask = arith.cmpi sge, %range, %zero : tensor<128xi32>
    %src_splat = tt.splat %arg0 : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    %dst_splat = tt.splat %arg1 : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    tt.store %src_ptr, %one, %mask {MixCompileDiscreteMask} : tensor<128x!tt.ptr<i32>>
    %value = tt.load %src_ptr, %mask, %zero {MixCompileDiscreteMask} : tensor<128x!tt.ptr<i32>>
    tt.store %dst_ptr, %value, %mask {MixCompileDiscreteMask} : tensor<128x!tt.ptr<i32>>
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_unknown_root_int_to_ptr
// CHECK: %[[ADDRESS:.*]] = arith.constant 1024 : i64
// CHECK: %[[BASE:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]]) [%{{.*}}] : memref<?xi32>
// CHECK: call @triton_indirect_load(%[[BASE]], %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = true} : (memref<?xi32>, tensor<128xi64>, tensor<128xi1>, tensor<128xi32>) -> tensor<128xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_unknown_root_int_to_ptr(%arg0: !tt.ptr<i32>) {
    %base_i64 = arith.constant 1024 : i64
    %base = tt.int_to_ptr %base_i64 : i64 -> !tt.ptr<i32>
    %zero = arith.constant dense<0> : tensor<128xi32>
    %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %mask = arith.cmpi sge, %range, %zero : tensor<128xi32>
    %src_splat = tt.splat %base : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    %dst_splat = tt.splat %arg0 : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    %value = tt.load %src_ptr, %mask, %zero {MixCompileDiscreteMask} : tensor<128x!tt.ptr<i32>>
    tt.store %dst_ptr, %value, %mask {MixCompileDiscreteMask} : tensor<128x!tt.ptr<i32>>
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_store_in_preceding_scf_if
// CHECK: call @triton_indirect_load(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = true} : (memref<?xi32>, tensor<16xi64>, tensor<16xi1>, tensor<16xi32>) -> tensor<16xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_store_in_preceding_scf_if(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                                          %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                                          %cond1: i1,
                                                          %cond2: i1) {
    %zero = arith.constant dense<0> : tensor<16xi32>
    %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %c3 = arith.constant dense<3> : tensor<16xi32>
    %offsets = arith.muli %range, %c3 : tensor<16xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_base, %offsets : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %mask = arith.cmpi sge, %range, %zero : tensor<16xi32>
    %dst_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %dst_ptr = tt.addptr %dst_base, %range : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    scf.if %cond1 {
      %one = arith.constant dense<1> : tensor<16xi32>
      tt.store %src_ptr, %one, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
    }
    %value = scf.if %cond2 -> tensor<16xi32> {
      %loaded = tt.load %src_ptr, %mask, %zero {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
      scf.yield %loaded : tensor<16xi32>
    } else {
      scf.yield %zero : tensor<16xi32>
    }
    tt.store %dst_ptr, %value, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_no_store_in_preceding_scf_if
// CHECK: call @triton_indirect_load(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = false} : (memref<?xi32>, tensor<16xi64>, tensor<16xi1>, tensor<16xi32>) -> tensor<16xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_no_store_in_preceding_scf_if(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                                              %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                                              %cond1: i1,
                                                              %cond2: i1) {
    %zero = arith.constant dense<0> : tensor<16xi32>
    %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %c3 = arith.constant dense<3> : tensor<16xi32>
    %offsets = arith.muli %range, %c3 : tensor<16xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_base, %offsets : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %mask = arith.cmpi sge, %range, %zero : tensor<16xi32>
    %other_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %other_ptr = tt.addptr %other_base, %range : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %dst_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %dst_ptr = tt.addptr %dst_base, %range : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    scf.if %cond1 {
      %one = arith.constant dense<1> : tensor<16xi32>
      tt.store %other_ptr, %one, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
    }
    %value = scf.if %cond2 -> tensor<16xi32> {
      %loaded = tt.load %src_ptr, %mask, %zero {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
      scf.yield %loaded : tensor<16xi32>
    } else {
      scf.yield %zero : tensor<16xi32>
    }
    tt.store %dst_ptr, %value, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_store_in_preceding_scf_for
// CHECK: call @triton_indirect_load(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = true} : (memref<?xi32>, tensor<16xi64>, tensor<16xi1>, tensor<16xi32>) -> tensor<16xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_store_in_preceding_scf_for(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                                           %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                                           %trip: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %zero = arith.constant dense<0> : tensor<16xi32>
    %one = arith.constant dense<1> : tensor<16xi32>
    %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_base, %range : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %dst_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %dst_ptr = tt.addptr %dst_base, %range : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %mask = arith.cmpi sge, %range, %zero : tensor<16xi32>
    scf.for %i = %c0_i32 to %trip step %c1_i32 : i32 {
      tt.store %src_ptr, %one, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
    }
    scf.for %j = %c0_i32 to %trip step %c1_i32 : i32 {
      %loaded = tt.load %src_ptr, %mask, %zero {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
      tt.store %dst_ptr, %loaded, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
    }
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_nested_loop_carried_store
// CHECK: call @triton_indirect_load(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = true} : (memref<?xi32>, tensor<16xi64>, tensor<16xi1>, tensor<16xi32>) -> tensor<16xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_nested_loop_carried_store(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                                          %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                                                          %outer: i32,
                                                          %inner: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %zero = arith.constant dense<0> : tensor<16xi32>
    %one = arith.constant dense<1> : tensor<16xi32>
    %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %src_base = tt.splat %arg0 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %src_ptr = tt.addptr %src_base, %range : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %dst_base = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %dst_ptr = tt.addptr %dst_base, %range : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %mask = arith.cmpi sge, %range, %zero : tensor<16xi32>
    scf.for %i = %c0_i32 to %outer step %c1_i32 : i32 {
      scf.for %j = %c0_i32 to %inner step %c1_i32 : i32 {
        %loaded = tt.load %src_ptr, %mask, %zero {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
        tt.store %src_ptr, %one, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
        tt.store %dst_ptr, %loaded, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<i32>>
      }
    }
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_ignores_loop_store_to_different_memref_root
// CHECK: call @triton_indirect_load_0(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {isVolatile = false} : (memref<?xf32>, tensor<16xi64>, tensor<16xi1>, tensor<16xf32>) -> tensor<16xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_ignores_loop_store_to_different_memref_root(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                                                            %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                                                            %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                                                            %trip: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %zero = arith.constant dense<0> : tensor<16xi32>
    %zero_f = arith.constant dense<0.000000e+00> : tensor<16xf32>
    %c3 = arith.constant dense<3> : tensor<16xi32>
    %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %mask = arith.cmpi sge, %range, %zero : tensor<16xi32>
    %gm_base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %gm_ptr = tt.addptr %gm_base, %range : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %src_base = tt.splat %arg1 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %src_offsets = arith.muli %range, %c3 : tensor<16xi32>
    %src_ptr = tt.addptr %src_base, %src_offsets : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %dst_base = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_base, %range : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    scf.for %i = %c0_i32 to %trip step %c1_i32 : i32 {
      %local = tt.load %gm_ptr, %mask, %zero_f {MixCompileDiscreteMask} : tensor<16x!tt.ptr<f32>>
      tt.assert %mask, "mask must be true" : tensor<16xi1>
      %indirect = tt.load %src_ptr, %mask, %zero_f {MixCompileDiscreteMask} : tensor<16x!tt.ptr<f32>>
      %sum = arith.addf %local, %indirect : tensor<16xf32>
      tt.store %gm_ptr, %sum, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<f32>>
      tt.store %dst_ptr, %indirect, %mask {MixCompileDiscreteMask} : tensor<16x!tt.ptr<f32>>
    }
    tt.return
  }
}

// -----
// CHECK-LABEL: func.func @indirect_load_broadcast_loop_carried_different_root
// CHECK: call @triton_indirect_load{{.*}}(%{{.*}}, %{{.*}}) {isVolatile = false} : (memref<?xf32>, tensor<4x8xi64>) -> tensor<4x8xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @indirect_load_broadcast_loop_carried_different_root(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                                                      %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                                                                      %trip: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %row_stride = arith.constant dense<8> : tensor<4x1xi32>
    %advance = arith.constant dense<32> : tensor<4x8xi32>
    %zero = arith.constant dense<0.000000e+00> : tensor<4x8xf32>
    %mask = arith.constant dense<true> : tensor<4x8xi1>
    %rows = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %rows_2d = tt.expand_dims %rows {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %row_offsets = arith.muli %rows_2d, %row_stride : tensor<4x1xi32>
    %cols = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %cols_2d = tt.expand_dims %cols {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %col_offsets = tt.broadcast %cols_2d : tensor<1x8xi32> -> tensor<4x8xi32>
    %src_base_1d = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %src_base = tt.expand_dims %src_base_1d {axis = 1 : i32} : tensor<4x!tt.ptr<f32>> -> tensor<4x1x!tt.ptr<f32>>
    %src_rows = tt.addptr %src_base, %row_offsets : tensor<4x1x!tt.ptr<f32>>, tensor<4x1xi32>
    %src_broadcast = tt.broadcast %src_rows : tensor<4x1x!tt.ptr<f32>> -> tensor<4x8x!tt.ptr<f32>>
    %src_ptr = tt.addptr %src_broadcast, %col_offsets : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %dst_base_1d = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %dst_base = tt.expand_dims %dst_base_1d {axis = 1 : i32} : tensor<4x!tt.ptr<f32>> -> tensor<4x1x!tt.ptr<f32>>
    %dst_rows = tt.addptr %dst_base, %row_offsets : tensor<4x1x!tt.ptr<f32>>, tensor<4x1xi32>
    %dst_broadcast = tt.broadcast %dst_rows : tensor<4x1x!tt.ptr<f32>> -> tensor<4x8x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst_broadcast, %col_offsets : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %result:2 = scf.for %i = %c0_i32 to %trip step %c1_i32
        iter_args(%src_iter = %src_ptr, %dst_iter = %dst_ptr)
        -> (tensor<4x8x!tt.ptr<f32>>, tensor<4x8x!tt.ptr<f32>>) : i32 {
      %value = tt.load %src_iter, %mask, %zero {MixCompileDiscreteMask} : tensor<4x8x!tt.ptr<f32>>
      tt.store %dst_iter, %value, %mask : tensor<4x8x!tt.ptr<f32>>
      %src_next = tt.addptr %src_iter, %advance : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
      %dst_next = tt.addptr %dst_iter, %advance : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
      scf.yield %src_next, %dst_next : tensor<4x8x!tt.ptr<f32>>, tensor<4x8x!tt.ptr<f32>>
    }
    tt.return
  }
}
