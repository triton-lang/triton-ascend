// RUN: triton-opt --triton-memory-access --triton-to-linalg=named-ops=True --split-input-file %s | FileCheck %s --implicit-check-not='tt.int_to_ptr' --check-prefixes=FINAL,CHECK
// RUN: triton-opt --triton-memory-access --split-input-file %s | FileCheck %s --implicit-check-not='tt.int_to_ptr' --check-prefixes=MEM,CHECK
// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --split-input-file %s | FileCheck %s --implicit-check-not='tt.int_to_ptr' --check-prefixes=MEM,CHECK
// RUN: triton-opt '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' --triton-to-linalg=compile-on-910-95=true --split-input-file %s | FileCheck %s --implicit-check-not='tt.int_to_ptr' --check-prefixes=FINAL,CHECK

// The scalar byte offset 1 and lane offsets 63 + 4*i address i32 elements 16+i.
// MEM-LABEL: tt.func public @widen_tensor_offset(
// FINAL-LABEL: func.func @widen_tensor_offset(
// CHECK-SAME: %[[SRC:[a-zA-Z0-9_]+]]: memref<?xi8> {tt.divisibility
// CHECK-SAME: %[[DST:[a-zA-Z0-9_]+]]: memref<?xi32>
// CHECK: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %[[SRC]]
// CHECK: %[[ADDRESS:.*]] = arith.index_cast %[[BASE]] : index to i64
// FINAL: %[[CAPACITY:.*]] = arith.constant 24 : index
// FINAL: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]]) [%[[CAPACITY]]] : memref<?xi32>
// MEM: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]]) {{.*}} : memref<?xi32>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [16], sizes: [8], strides: [1]
// CHECK: memref.copy %[[VIEW]], %[[BUFFER:[a-zA-Z0-9_]+]] : memref<8xi32, strided<[1], offset: 16>> to memref<8xi32>
// CHECK: %[[VALUES:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [0], sizes: [8], strides: [1]
// CHECK: bufferization.materialize_in_destination %[[VALUES]] in writable %[[OUT]]
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @widen_tensor_offset(
      %src: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %dst: !tt.ptr<i32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %four = arith.constant dense<4> : tensor<8xi32>
    %scaled = arith.muli %range, %four : tensor<8xi32>
    %bias = arith.constant dense<63> : tensor<8xi32>
    %offsets = arith.addi %scaled, %bias : tensor<8xi32>
    %one = arith.constant 1 : i32
    %shifted = tt.addptr %src, %one : !tt.ptr<i8>, i32
    %srcs = tt.splat %shifted : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
    %byte_ptrs = tt.addptr %srcs, %offsets : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
    %i32_ptrs = tt.bitcast %byte_ptrs : tensor<8x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i32>>
    %values = tt.load %i32_ptrs : tensor<8x!tt.ptr<i32>>
    %dsts = tt.splat %dst : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %dst_ptrs = tt.addptr %dsts, %range : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %dst_ptrs, %values : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}

// -----

// MEM-LABEL: tt.func public @widen_scalar_multi_addptr(
// FINAL-LABEL: func.func @widen_scalar_multi_addptr(
// CHECK-SAME: %[[VALUES:[a-zA-Z0-9_]+]]: memref<?xbf16>
// CHECK-SAME: %[[CACHE:[a-zA-Z0-9_]+]]: memref<?xi8>
// CHECK-SAME: %[[BLOCK:[a-zA-Z0-9_]+]]: i64, %[[POS:[a-zA-Z0-9_]+]]: i64, %[[STRIDE:[a-zA-Z0-9_]+]]: i64
// CHECK-DAG: %[[STEP:.*]] = arith.constant 576 : i64
// CHECK-DAG: %[[TWO:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[FIELD:.*]] = arith.constant 448 : index
// CHECK-DAG: %[[BLOCK_BYTES:.*]] = arith.muli %[[BLOCK]], %[[STRIDE]] : i64
// CHECK-DAG: %[[TOKEN_BYTES:.*]] = arith.muli %[[POS]], %[[STEP]] : i64
// CHECK-DAG: %[[BLOCK_INDEX:.*]] = arith.index_cast %[[BLOCK_BYTES]] : i64 to index
// CHECK-DAG: %[[TOKEN_INDEX:.*]] = arith.index_cast %[[TOKEN_BYTES]] : i64 to index
// CHECK: %[[SUM:.*]] = arith.addi %[[BLOCK_INDEX]], %[[TOKEN_INDEX]] : index
// CHECK: %[[BYTES:.*]] = arith.addi %[[SUM]], %[[FIELD]] : index
// CHECK: %[[WORDS:.*]] = arith.divsi %[[BYTES]], %[[TWO]] : index
// CHECK: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %[[CACHE]]
// CHECK: %[[ADDR:.*]] = arith.index_cast %[[BASE]] : index to i64
// CHECK: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[ADDR]]) {{.*}} : memref<?xbf16>
// CHECK: %[[DST_VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [%[[WORDS]]], sizes: [8], strides: [1]
// CHECK: %[[SRC_VIEW:.*]] = memref.reinterpret_cast %[[VALUES]] to offset: [0], sizes: [8], strides: [1]
// CHECK: memref.copy %[[SRC_VIEW]], %[[BUFFER:[a-zA-Z0-9_]+]]
// CHECK: %[[LOADED:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: bufferization.materialize_in_destination %[[LOADED]] in writable %[[DST_VIEW]]
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @widen_scalar_multi_addptr(
      %values: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %cache: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %block: i64,
      %position: i64,
      %block_stride: i64 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %c576_i64 = arith.constant 576 : i64
    %c448_i64 = arith.constant 448 : i64
    %block_offset = arith.muli %block, %block_stride : i64
    %block_base = tt.addptr %cache, %block_offset : !tt.ptr<i8>, i64
    %token_offset = arith.muli %position, %c576_i64 : i64
    %token_base = tt.addptr %block_base, %token_offset : !tt.ptr<i8>, i64
    %rope_bytes = tt.addptr %token_base, %c448_i64 : !tt.ptr<i8>, i64
    %rope_bf16 = tt.bitcast %rope_bytes : !tt.ptr<i8> -> !tt.ptr<bf16>
    %rope_bases = tt.splat %rope_bf16 : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %rope_ptrs = tt.addptr %rope_bases, %range : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %value_bases = tt.splat %values : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %value_ptrs = tt.addptr %value_bases, %range : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %loaded = tt.load %value_ptrs : tensor<8x!tt.ptr<bf16>>
    tt.store %rope_ptrs, %loaded : tensor<8x!tt.ptr<bf16>>
    tt.return
  }
}

// -----

// MEM-LABEL: tt.func public @widen_pointer_inside_loop(
// FINAL-LABEL: func.func @widen_pointer_inside_loop(
// CHECK-SAME: %[[SRC:[a-zA-Z0-9_]+]]: memref<?xi8> {tt.divisibility
// CHECK-SAME: %[[DST:[a-zA-Z0-9_]+]]: memref<?xbf16>
// CHECK-SAME: %[[COUNT:[a-zA-Z0-9_]+]]: i64
// CHECK-DAG: %[[STEP:.*]] = arith.constant 576 : i64
// CHECK-DAG: %[[TWO:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[FIELD:.*]] = arith.constant 448 : index
// CHECK: scf.for %[[POS:[a-zA-Z0-9_]+]] = {{.*}} to %[[COUNT]] step
// CHECK: %[[TOKEN_BYTES:.*]] = arith.muli %[[POS]], %[[STEP]] : i64
// CHECK: %[[TOKEN_INDEX:.*]] = arith.index_cast %[[TOKEN_BYTES]] : i64 to index
// CHECK: %[[BYTES:.*]] = arith.addi %[[TOKEN_INDEX]], %[[FIELD]] : index
// CHECK: %[[WORDS:.*]] = arith.divsi %[[BYTES]], %[[TWO]] : index
// CHECK: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %[[SRC]]
// CHECK: %[[ADDR:.*]] = arith.index_cast %[[BASE]] : index to i64
// CHECK: %[[PTR:.*]] = hivm.hir.pointer_cast(%[[ADDR]]) {{.*}} : memref<?xbf16>
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[PTR]] to offset: [%[[WORDS]]], sizes: [8], strides: [1]
// CHECK: memref.copy %[[VIEW]], %[[BUFFER:[a-zA-Z0-9_]+]]
// CHECK: %[[VALUES:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [0], sizes: [8], strides: [1]
// CHECK: bufferization.materialize_in_destination %[[VALUES]] in writable %[[OUT]]
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @widen_pointer_inside_loop(
      %src: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %dst: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %count: i64) attributes {noinline = false} {
    %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c576_i64 = arith.constant 576 : i64
    %c448_i64 = arith.constant 448 : i64
    scf.for %position = %c0_i64 to %count step %c1_i64 : i64 {
      %token_offset = arith.muli %position, %c576_i64 : i64
      %token_base = tt.addptr %src, %token_offset : !tt.ptr<i8>, i64
      %rope_bytes = tt.addptr %token_base, %c448_i64 : !tt.ptr<i8>, i64
      %rope_bf16 = tt.bitcast %rope_bytes : !tt.ptr<i8> -> !tt.ptr<bf16>
      %rope_bases = tt.splat %rope_bf16 : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
      %rope_ptrs = tt.addptr %rope_bases, %range : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
      %values = tt.load %rope_ptrs : tensor<8x!tt.ptr<bf16>>
      %dsts = tt.splat %dst : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
      %dst_ptrs = tt.addptr %dsts, %range : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
      tt.store %dst_ptrs, %values : tensor<8x!tt.ptr<bf16>>
    }
    tt.return
  }
}

// -----

// A caller-supplied even origin remains usable as a dynamic memref offset.
// MEM-LABEL: tt.func public @widen_dynamic_origin(
// FINAL-LABEL: func.func @widen_dynamic_origin(
// CHECK-SAME: %[[SRC:[a-zA-Z0-9_]+]]: memref<?xi16>
// CHECK-SAME: %[[DST:[a-zA-Z0-9_]+]]: memref<?xi32>
// CHECK-SAME: %[[START:[a-zA-Z0-9_]+]]: i32
// CHECK-DAG: %[[TWO:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[ORIGIN:.*]] = arith.index_cast %[[START]] : i32 to index
// CHECK: %[[WORDS:.*]] = arith.divsi %[[ORIGIN]], %[[TWO]] : index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [%[[WORDS]]], sizes: [8], strides: [1]
// CHECK: memref.copy %[[VIEW]], %[[BUFFER:[a-zA-Z0-9_]+]]
// CHECK: %[[VALUES:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [0], sizes: [8], strides: [1]
// CHECK: bufferization.materialize_in_destination %[[VALUES]] in writable %[[OUT]]
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @widen_dynamic_origin(%src: !tt.ptr<i16>, %dst: !tt.ptr<i32>,
                                       %start: i32) attributes {noinline = false} {
    %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %two = arith.constant dense<2> : tensor<8xi32>
    %scaled = arith.muli %range, %two : tensor<8xi32>
    %shifted = tt.addptr %src, %start : !tt.ptr<i16>, i32
    %srcs = tt.splat %shifted : !tt.ptr<i16> -> tensor<8x!tt.ptr<i16>>
    %ptrs = tt.addptr %srcs, %scaled : tensor<8x!tt.ptr<i16>>, tensor<8xi32>
    %wide = tt.bitcast %ptrs : tensor<8x!tt.ptr<i16>> -> tensor<8x!tt.ptr<i32>>
    %values = tt.load %wide : tensor<8x!tt.ptr<i32>>
    %dsts = tt.splat %dst : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %out = tt.addptr %dsts, %range : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %out, %values : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
