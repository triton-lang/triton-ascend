// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s --check-prefixes=ROOT,ALIAS,STORE

// The base displacement is already in bytes. Only the logical offset added
// after the cast may be divided by eight; both hint locations must preserve it.
// ROOT-LABEL: func.func @packed_byte_base(
// ROOT-DAG: %[[EIGHT:.*]] = arith.constant 8 : index
// ROOT-DAG: %[[BIT_TILE:.*]] = arith.constant 128 : i64
// ROOT: %[[BYTE_START:.*]] = arith.index_cast {{.*}} : i64 to index
// ROOT: %[[BYTE_VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [%[[BYTE_START]]], sizes: [1], strides: [1]
// ROOT: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %[[BYTE_VIEW]]
// ROOT: %{{.*}}, %[[BASE_OFFSET:.*]], %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[BYTE_VIEW]]
// ROOT: %[[BYTE_ADDRESS:.*]] = arith.addi %[[BASE]], %[[BASE_OFFSET]] : index
// ROOT: %[[ADDRESS:.*]] = arith.index_cast %[[BYTE_ADDRESS]] : index to i64
// ROOT: %[[BITS:.*]] = arith.muli {{.*}}, %[[BIT_TILE]] : i64
// ROOT: %[[BIT_INDEX:.*]] = arith.index_cast %[[BITS]] : i64 to index
// ROOT: %[[BYTE_TILE:.*]] = arith.divsi %[[BIT_INDEX]], %[[EIGHT]] : index
// ROOT: %[[GM:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]])
// ROOT: memref.reinterpret_cast %[[GM]] to offset: [%[[BYTE_TILE]]], sizes: [2, 16], strides: [16, 1]
// ROOT: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_byte_base(%src: !tt.ptr<i8>, %byte_offset: i64, %tile: i64) -> tensor<2x128xi1> {
    %base = tt.addptr %src, %byte_offset : !tt.ptr<i8>, i64
    %bits = tt.bitcast %base : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %c128 = arith.constant 128 : i64
    %bit_offset = arith.muli %tile, %c128 : i64
    %shifted = tt.addptr %bits, %bit_offset : !tt.ptr<i1>, i64
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 2 : i64
    %cols = arith.constant 128 : i64
    %ptr = tt.make_tensor_ptr %shifted, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x128xi1>>
    %keep = tt.load %ptr {packed_bool} : !tt.ptr<tensor<2x128xi1>>
    tt.return %keep : tensor<2x128xi1>
  }
}

// -----

// ALIAS-LABEL: func.func @packed_byte_base_marked_alias(
// ALIAS-DAG: %[[EIGHT:.*]] = arith.constant 8 : index
// ALIAS-DAG: %[[BIT_TILE:.*]] = arith.constant 128 : i64
// ALIAS: %[[BYTE_START:.*]] = arith.index_cast {{.*}} : i64 to index
// ALIAS: %[[BYTE_VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [%[[BYTE_START]]], sizes: [1], strides: [1]
// ALIAS: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %[[BYTE_VIEW]]
// ALIAS: %{{.*}}, %[[BASE_OFFSET:.*]], %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[BYTE_VIEW]]
// ALIAS: %[[BYTE_ADDRESS:.*]] = arith.addi %[[BASE]], %[[BASE_OFFSET]] : index
// ALIAS: %[[ADDRESS:.*]] = arith.index_cast %[[BYTE_ADDRESS]] : index to i64
// ALIAS: %[[BITS:.*]] = arith.muli {{.*}}, %[[BIT_TILE]] : i64
// ALIAS: %[[BIT_INDEX:.*]] = arith.index_cast %[[BITS]] : i64 to index
// ALIAS: %[[BYTE_TILE:.*]] = arith.divsi %[[BIT_INDEX]], %[[EIGHT]] : index
// ALIAS: %[[GM:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]])
// ALIAS: memref.reinterpret_cast %[[GM]] to offset: [%[[BYTE_TILE]]], sizes: [2, 16], strides: [16, 1]
// ALIAS: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_byte_base_marked_alias(%src: !tt.ptr<i8>, %byte_offset: i64, %tile: i64) -> tensor<2x128xi1> {
    %base = tt.addptr %src, %byte_offset : !tt.ptr<i8>, i64
    %bits = tt.bitcast %base : !tt.ptr<i8> -> !tt.ptr<i1>
    %c128 = arith.constant 128 : i64
    %bit_offset = arith.muli %tile, %c128 : i64
    %shifted = tt.addptr %bits, %bit_offset : !tt.ptr<i1>, i64
    annotation.mark %shifted {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 2 : i64
    %cols = arith.constant 128 : i64
    %ptr = tt.make_tensor_ptr %shifted, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x128xi1>>
    %keep = tt.load %ptr {packed_bool} : !tt.ptr<tensor<2x128xi1>>
    tt.return %keep : tensor<2x128xi1>
  }
}

// -----

// Stores must preserve the same physical-byte versus logical-bit boundary.
// STORE-LABEL: func.func @packed_byte_base_store(
// STORE-DAG: %[[EIGHT:.*]] = arith.constant 8 : index
// STORE-DAG: %[[BIT_TILE:.*]] = arith.constant 128 : i64
// STORE: %[[BYTE_START:.*]] = arith.index_cast {{.*}} : i64 to index
// STORE: %[[BYTE_VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [%[[BYTE_START]]], sizes: [1], strides: [1]
// STORE: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %[[BYTE_VIEW]]
// STORE: %{{.*}}, %[[BASE_OFFSET:.*]], %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[BYTE_VIEW]]
// STORE: %[[BYTE_ADDRESS:.*]] = arith.addi %[[BASE]], %[[BASE_OFFSET]] : index
// STORE: %[[ADDRESS:.*]] = arith.index_cast %[[BYTE_ADDRESS]] : index to i64
// STORE: %[[BITS:.*]] = arith.muli {{.*}}, %[[BIT_TILE]] : i64
// STORE: %[[BIT_INDEX:.*]] = arith.index_cast %[[BITS]] : i64 to index
// STORE: %[[BYTE_TILE:.*]] = arith.floordivsi %[[BIT_INDEX]], %[[EIGHT]] : index
// STORE: %[[GM:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]])
// STORE: memref.reinterpret_cast %[[GM]] to offset: [%[[BYTE_TILE]]], sizes: [2, 16], strides: [16, 1]
// STORE: bufferization.materialize_in_destination
// STORE: memref.copy
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_byte_base_store(%dst: !tt.ptr<i8>, %byte_offset: i64, %tile: i64) {
    // Produce the predicate inside the kernel; the public ABI carries pointers.
    %zero_i64 = arith.constant 0 : i64
    %condition = arith.cmpi sge, %tile, %zero_i64 : i64
    %value = tt.splat %condition : i1 -> tensor<2x128xi1>
    %base = tt.addptr %dst, %byte_offset : !tt.ptr<i8>, i64
    %bits = tt.bitcast %base : !tt.ptr<i8> -> !tt.ptr<i1>
    %c128 = arith.constant 128 : i64
    %bit_offset = arith.muli %tile, %c128 : i64
    %shifted = tt.addptr %bits, %bit_offset : !tt.ptr<i1>, i64
    annotation.mark %shifted {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 2 : i64
    %cols = arith.constant 128 : i64
    %ptr = tt.make_tensor_ptr %shifted, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<2x128xi1>>
    tt.store %ptr, %value {packed_bool} : !tt.ptr<tensor<2x128xi1>>
    tt.return
  }
}
