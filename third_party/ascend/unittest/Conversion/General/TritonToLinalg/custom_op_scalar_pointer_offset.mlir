// RUN: triton-opt --triton-to-linalg --verify-each --split-input-file %s | FileCheck %s
// RUN: triton-opt '--triton-to-linalg=global-kernel=false named-ops=true compile-on-910-95=true compile-mode=simd_simt_template' --verify-each --split-input-file %s | FileCheck %s

// Case 1: Exact #3991 repro — scalar pointer with a dynamic nonzero offset
// passed into aclshmem_consume_token, then loaded with an additional offset.
// The nonzero pre-offset must be folded into a zero-offset memref<?xbf16>
// pointer_cast carrier so the custom op result preserves it.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @consume_scalar_dynamic_offset_load(
      %base: !tt.ptr<bf16>, %out: !tt.ptr<bf16>, %token: i32, %slot: i64) {
    %p = tt.addptr %base, %slot : !tt.ptr<bf16>, i64
    %q = hivm.hir.custom {
        gm_addr_args_indices = array<i32>,
        hivm.is_distributed,
        hivm.pipe = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        no_side_effect,
        symbol = "aclshmem_consume_token_bfloat16_ptr_1d"
    } "dist.aclshmem_consume_token_bfloat16_ptr_1d"
      ins(%p, %token : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %c256 = arith.constant dense<256> : tensor<256xi32>
    %r = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %j = arith.addi %r, %c256 : tensor<256xi32>
    %s = tt.splat %q : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>>
    %src = tt.addptr %s, %j : tensor<256x!tt.ptr<bf16>>, tensor<256xi32>
    %v = tt.load %src : tensor<256x!tt.ptr<bf16>>
    %dst_s = tt.splat %out : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>>
    %dst = tt.addptr %dst_s, %r : tensor<256x!tt.ptr<bf16>>, tensor<256xi32>
    tt.store %dst, %v : tensor<256x!tt.ptr<bf16>>
    tt.return
  }
}

// CHECK-LABEL: func.func @consume_scalar_dynamic_offset_load(
// CHECK-SAME: %[[BASE:arg[0-9]+]]: memref<?xbf16>
// CHECK-SAME: %[[TOKEN:arg[0-9]+]]: i32
// CHECK-SAME: %[[SLOT:arg[0-9]+]]: i64
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[SLOT_IDX:.*]] = arith.index_cast %[[SLOT]] : i64 to index
// CHECK-DAG: %[[BASE_PTR:.*]] = memref.extract_aligned_pointer_as_index %[[BASE]] : memref<?xbf16> -> index
// CHECK: %[[BYTE_OFF:.*]] = arith.muli %[[SLOT_IDX]], %[[C2]] : index
// CHECK: %[[ADDR_IDX:.*]] = arith.addi %[[BASE_PTR]], %[[BYTE_OFF]] : index
// CHECK: %[[ADDR_I64:.*]] = arith.index_cast %[[ADDR_IDX]] : index to i64
// CHECK: %[[PC:.*]] = hivm.hir.pointer_cast(%[[ADDR_I64]]) [%{{.*}}] : memref<?xbf16>
// CHECK: annotation.mark %[[PC]] {address_space = #hivm.address_space<gm>} : memref<?xbf16>
// CHECK: %[[CONSUMED:.*]] = hivm.hir.custom {{.*}} "dist.aclshmem_consume_token_bfloat16_ptr_1d" ins(%[[PC]], %[[TOKEN]] : memref<?xbf16>, i32) -> memref<?xbf16>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[CONSUMED]] to offset: [256], sizes: [256], strides: [1] : memref<?xbf16> to memref<256xbf16, strided<[1], offset: 256>>
// CHECK: memref.copy %[[VIEW]], %{{.*}} : memref<256xbf16, strided<[1], offset: 256>> to memref<256xbf16>
// CHECK: return

// -----

// Case 2: A2/A3 target, constant nonzero pre-offset + downstream tt.store.
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @consume_scalar_const_offset_store(
      %src: !tt.ptr<f32>, %out: !tt.ptr<f32>, %token: i32) {
    %c16 = arith.constant 16 : i32
    %p = tt.addptr %out, %c16 : !tt.ptr<f32>, i32
    %q = hivm.hir.custom {
        hivm.is_distributed,
        hivm.pipe = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "aclshmem_consume_token_float_ptr_1d"
    } "dist.aclshmem_consume_token_float_ptr_1d"
      ins(%p, %token : !tt.ptr<f32>, i32) -> !tt.ptr<f32>
    %c32 = arith.constant dense<32> : tensor<32xi32>
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %src_s = tt.splat %src : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %src_p = tt.addptr %src_s, %r : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %v = tt.load %src_p : tensor<32x!tt.ptr<f32>>
    %j = arith.addi %r, %c32 : tensor<32xi32>
    %dst_s = tt.splat %q : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %dst = tt.addptr %dst_s, %j : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    tt.store %dst, %v : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-LABEL: func.func @consume_scalar_const_offset_store(
// CHECK-SAME: %{{arg[0-9]+}}: memref<?xf32>
// CHECK-SAME: %[[OUT:arg[0-9]+]]: memref<?xf32>
// CHECK-SAME: %[[TOKEN:arg[0-9]+]]: i32
// CHECK-DAG: %[[C64:.*]] = arith.constant 64 : index
// CHECK-DAG: %[[OUT_PTR:.*]] = memref.extract_aligned_pointer_as_index %[[OUT]] : memref<?xf32> -> index
// CHECK: %[[ADDR_IDX:.*]] = arith.addi %[[OUT_PTR]], %[[C64]] : index
// CHECK: %[[ADDR_I64:.*]] = arith.index_cast %[[ADDR_IDX]] : index to i64
// CHECK: %[[PC:.*]] = hivm.hir.pointer_cast(%[[ADDR_I64]]) [%{{.*}}] : memref<?xf32>
// CHECK: annotation.mark %[[PC]] {address_space = #hivm.address_space<gm>} : memref<?xf32>
// CHECK: %[[CONSUMED:.*]] = hivm.hir.custom {{.*}} "dist.aclshmem_consume_token_float_ptr_1d" ins(%[[PC]], %[[TOKEN]] : memref<?xf32>, i32) -> memref<?xf32>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[CONSUMED]] to offset: [32], sizes: [32], strides: [1] : memref<?xf32> to memref<32xf32, strided<[1], offset: 32>>
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable %[[VIEW]]
// CHECK: return

// -----

// Case 3: Chained tt.addptr before consume_token + direct scalar tt.load and
// scalar tt.store on the returned pointer.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @consume_scalar_chained_addptr_scalar_load_store(
      %base: !tt.ptr<i32>, %token: i32, %s1: i32, %s2: i32) {
    %p1 = tt.addptr %base, %s1 : !tt.ptr<i32>, i32
    %p2 = tt.addptr %p1, %s2 : !tt.ptr<i32>, i32
    %q = hivm.hir.custom {
        hivm.is_distributed,
        hivm.pipe = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "aclshmem_consume_token_int32_ptr_1d"
    } "dist.aclshmem_consume_token_int32_ptr_1d"
      ins(%p2, %token : !tt.ptr<i32>, i32) -> !tt.ptr<i32>
    %val = tt.load %q : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %inc = arith.addi %val, %c1 : i32
    tt.store %q, %inc : !tt.ptr<i32>
    tt.return
  }
}

// CHECK-LABEL: func.func @consume_scalar_chained_addptr_scalar_load_store(
// CHECK-SAME: %[[BASE:arg[0-9]+]]: memref<?xi32>
// CHECK-SAME: %[[TOKEN:arg[0-9]+]]: i32
// CHECK: %[[BASE_PTR:.*]] = memref.extract_aligned_pointer_as_index %[[BASE]] : memref<?xi32> -> index
// CHECK: %[[ADDR_IDX:.*]] = arith.addi %[[BASE_PTR]], %{{.*}} : index
// CHECK: %[[ADDR_I64:.*]] = arith.index_cast %[[ADDR_IDX]] : index to i64
// CHECK: %[[PC:.*]] = hivm.hir.pointer_cast(%[[ADDR_I64]]) [%{{.*}}] : memref<?xi32>
// CHECK: annotation.mark %[[PC]] {address_space = #hivm.address_space<gm>} : memref<?xi32>
// CHECK: %[[CONSUMED:.*]] = hivm.hir.custom {{.*}} "dist.aclshmem_consume_token_int32_ptr_1d" ins(%[[PC]], %[[TOKEN]] : memref<?xi32>, i32) -> memref<?xi32>
// CHECK: memref.load %[[CONSUMED]][%{{.*}}] : memref<?xi32>
// CHECK: %[[STORE_VIEW:.*]] = memref.reinterpret_cast %[[CONSUMED]] to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable %[[STORE_VIEW]]
// CHECK: return

// -----

// Case 4: Chained consume_token ops — both pre-offsets are preserved.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @consume_scalar_chained_custom_ops(
      %base: !tt.ptr<bf16>, %out: !tt.ptr<bf16>,
      %t1: i32, %t2: i32, %s1: i64, %s2: i64) {
    %p1 = tt.addptr %base, %s1 : !tt.ptr<bf16>, i64
    %q1 = hivm.hir.custom {
        hivm.is_distributed,
        hivm.pipe = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "aclshmem_consume_token_bfloat16_ptr_1d"
    } "dist.aclshmem_consume_token_bfloat16_ptr_1d"
      ins(%p1, %t1 : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %p2 = tt.addptr %q1, %s2 : !tt.ptr<bf16>, i64
    %q2 = hivm.hir.custom {
        hivm.is_distributed,
        hivm.pipe = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "aclshmem_consume_token_bfloat16_ptr_1d"
    } "dist.aclshmem_consume_token_bfloat16_ptr_1d"
      ins(%p2, %t2 : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %c8 = arith.constant dense<8> : tensor<8xi32>
    %r = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %j = arith.addi %r, %c8 : tensor<8xi32>
    %s = tt.splat %q2 : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %src = tt.addptr %s, %j : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %v = tt.load %src : tensor<8x!tt.ptr<bf16>>
    %dst_s = tt.splat %out : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %dst = tt.addptr %dst_s, %r : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    tt.store %dst, %v : tensor<8x!tt.ptr<bf16>>
    tt.return
  }
}

// CHECK-LABEL: func.func @consume_scalar_chained_custom_ops(
// CHECK-SAME: %[[BASE:arg[0-9]+]]: memref<?xbf16>
// CHECK: %[[BASE_PTR:.*]] = memref.extract_aligned_pointer_as_index %[[BASE]] : memref<?xbf16> -> index
// CHECK: %[[PC1:.*]] = hivm.hir.pointer_cast(%{{.*}}) [%{{.*}}] : memref<?xbf16>
// CHECK: %[[Q1:.*]] = hivm.hir.custom {{.*}} ins(%[[PC1]], %{{.*}} : memref<?xbf16>, i32) -> memref<?xbf16>
// CHECK: %[[Q1_PTR:.*]] = memref.extract_aligned_pointer_as_index %[[Q1]] : memref<?xbf16> -> index
// CHECK: %[[PC2:.*]] = hivm.hir.pointer_cast(%{{.*}}) [%{{.*}}] : memref<?xbf16>
// CHECK: %[[Q2:.*]] = hivm.hir.custom {{.*}} ins(%[[PC2]], %{{.*}} : memref<?xbf16>, i32) -> memref<?xbf16>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[Q2]] to offset: [8], sizes: [8], strides: [1] : memref<?xbf16> to memref<8xbf16, strided<[1], offset: 8>>
// CHECK: memref.copy %[[VIEW]], %{{.*}} : memref<8xbf16, strided<[1], offset: 8>> to memref<8xbf16>
// CHECK: return

// -----

// Case 5: Zero-offset and nonzero-offset calls in the same function keep
// identical -> memref<?xbf16> result types, and the zero-offset call does not
// emit a redundant pointer_cast.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @consume_scalar_zero_and_nonzero_same_func(
      %base: !tt.ptr<bf16>, %out: !tt.ptr<bf16>,
      %t1: i32, %t2: i32, %slot: i64) {
    %q0 = hivm.hir.custom {
        hivm.is_distributed,
        hivm.pipe = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "aclshmem_consume_token_bfloat16_ptr_1d"
    } "dist.aclshmem_consume_token_bfloat16_ptr_1d"
      ins(%base, %t1 : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %p1 = tt.addptr %base, %slot : !tt.ptr<bf16>, i64
    %q1 = hivm.hir.custom {
        hivm.is_distributed,
        hivm.pipe = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "aclshmem_consume_token_bfloat16_ptr_1d"
    } "dist.aclshmem_consume_token_bfloat16_ptr_1d"
      ins(%p1, %t2 : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %v0 = tt.load %q0 : !tt.ptr<bf16>
    %v1 = tt.load %q1 : !tt.ptr<bf16>
    %sum = arith.addf %v0, %v1 : bf16
    tt.store %out, %sum : !tt.ptr<bf16>
    tt.return
  }
}

// CHECK-LABEL: func.func @consume_scalar_zero_and_nonzero_same_func(
// CHECK-SAME: %[[BASE:arg[0-9]+]]: memref<?xbf16>
// CHECK-SAME: %[[T1:arg[0-9]+]]: i32
// CHECK-SAME: %[[T2:arg[0-9]+]]: i32
// CHECK-NOT: hivm.hir.pointer_cast
// CHECK: %[[Q0:.*]] = hivm.hir.custom {{.*}} ins(%[[BASE]], %[[T1]] : memref<?xbf16>, i32) -> memref<?xbf16>
// CHECK: %[[PC:.*]] = hivm.hir.pointer_cast(%{{.*}}) [%{{.*}}] : memref<?xbf16>
// CHECK: %[[Q1:.*]] = hivm.hir.custom {{.*}} ins(%[[PC]], %[[T2]] : memref<?xbf16>, i32) -> memref<?xbf16>
// CHECK: memref.load %[[Q0]]
// CHECK: memref.load %[[Q1]]
// CHECK: return

// -----

// Case 6: tt.int_to_ptr + tt.addptr -> consume_token folds the byte offset
// directly onto the raw i64 address without extract_aligned_pointer_as_index
// or extract_strided_metadata.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @consume_scalar_inttoptr_offset(
      %raw_addr: i64, %out: !tt.ptr<bf16>, %token: i32, %slot: i64) {
    %ptr = tt.int_to_ptr %raw_addr : i64 -> !tt.ptr<bf16>
    %p = tt.addptr %ptr, %slot : !tt.ptr<bf16>, i64
    %q = hivm.hir.custom {
        hivm.is_distributed,
        hivm.pipe = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "aclshmem_consume_token_bfloat16_ptr_1d"
    } "dist.aclshmem_consume_token_bfloat16_ptr_1d"
      ins(%p, %token : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %s = tt.splat %q : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
    %src = tt.addptr %s, %r : tensor<16x!tt.ptr<bf16>>, tensor<16xi32>
    %v = tt.load %src : tensor<16x!tt.ptr<bf16>>
    %dst_s = tt.splat %out : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
    %dst = tt.addptr %dst_s, %r : tensor<16x!tt.ptr<bf16>>, tensor<16xi32>
    tt.store %dst, %v : tensor<16x!tt.ptr<bf16>>
    tt.return
  }
}

// CHECK-LABEL: func.func @consume_scalar_inttoptr_offset(
// CHECK-SAME: %[[RAW_ADDR:arg[0-9]+]]: i64
// CHECK-SAME: %[[SLOT:arg[0-9]+]]: i64
// CHECK-NOT: memref.extract_aligned_pointer_as_index
// CHECK-NOT: memref.extract_strided_metadata
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[RAW_IDX:.*]] = arith.index_cast %[[RAW_ADDR]] : i64 to index
// CHECK-DAG: %[[SLOT_IDX:.*]] = arith.index_cast %[[SLOT]] : i64 to index
// CHECK: %[[BYTE_OFF:.*]] = arith.muli %[[SLOT_IDX]], %[[C2]] : index
// CHECK: %[[ADDR_IDX:.*]] = arith.addi %[[RAW_IDX]], %[[BYTE_OFF]] : index
// CHECK: %[[ADDR_I64:.*]] = arith.index_cast %[[ADDR_IDX]] : index to i64
// CHECK: %[[PC:.*]] = hivm.hir.pointer_cast(%[[ADDR_I64]]) [%{{.*}}] : memref<?xbf16>
// CHECK: annotation.mark %[[PC]] {address_space = #hivm.address_space<gm>} : memref<?xbf16>
// CHECK: %[[Q:.*]] = hivm.hir.custom {{.*}} ins(%[[PC]], %{{.*}} : memref<?xbf16>, i32) -> memref<?xbf16>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[Q]] to offset: [0], sizes: [16], strides: [1] : memref<?xbf16> to memref<16xbf16, strided<[1]>>
// CHECK: memref.copy %[[VIEW]], %{{.*}} : memref<16xbf16, strided<[1]>> to memref<16xbf16>
// CHECK: return

// -----

// Case 7: hivm.hir.custom_macro returning a scalar pointer rebases its
// nonzero-offset scalar pointer input identically.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @consume_scalar_custom_macro_offset(
      %base: !tt.ptr<bf16>, %out: !tt.ptr<bf16>, %token: i32, %slot: i64) {
    %p = tt.addptr %base, %slot : !tt.ptr<bf16>, i64
    %q = hivm.hir.custom_macro {
        hivm.is_distributed,
        hivm.pipe_in = #hivm.pipe<PIPE_S>,
        hivm.pipe_out = #hivm.pipe<PIPE_S>,
        hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "aclshmem_consume_token_macro_bf16"
    } "dist.aclshmem_consume_token_macro_bf16"
      ins(%p, %token : !tt.ptr<bf16>, i32) -> !tt.ptr<bf16>
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %s = tt.splat %q : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
    %src = tt.addptr %s, %r : tensor<16x!tt.ptr<bf16>>, tensor<16xi32>
    %v = tt.load %src : tensor<16x!tt.ptr<bf16>>
    %dst_s = tt.splat %out : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
    %dst = tt.addptr %dst_s, %r : tensor<16x!tt.ptr<bf16>>, tensor<16xi32>
    tt.store %dst, %v : tensor<16x!tt.ptr<bf16>>
    tt.return
  }
}

// CHECK-LABEL: func.func @consume_scalar_custom_macro_offset(
// CHECK-SAME: %[[BASE:arg[0-9]+]]: memref<?xbf16>
// CHECK: %[[BASE_PTR:.*]] = memref.extract_aligned_pointer_as_index %[[BASE]] : memref<?xbf16> -> index
// CHECK: %[[PC:.*]] = hivm.hir.pointer_cast(%{{.*}}) [%{{.*}}] : memref<?xbf16>
// CHECK: annotation.mark %[[PC]] {address_space = #hivm.address_space<gm>} : memref<?xbf16>
// CHECK: %[[Q:.*]] = hivm.hir.custom_macro {{.*}} ins(%[[PC]], %{{.*}} : memref<?xbf16>, i32) -> memref<?xbf16>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[Q]] to offset: [0], sizes: [16], strides: [1] : memref<?xbf16> to memref<16xbf16, strided<[1]>>
// CHECK: memref.copy %[[VIEW]], %{{.*}} : memref<16xbf16, strided<[1]>> to memref<16xbf16>
// CHECK: return
