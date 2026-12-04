// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s --implicit-check-not=hfusion.elemwise_binary

// CHECK-LABEL: func.func @packed_store_full
// CHECK-SAME: %[[GM_BASE:[^: ]+]]: memref<?xi8> {tt.tensor_kind = 1 : i32}
// CHECK: %[[KEEP:.*]] = arith.cmpi sgt, {{.*}} : tensor<4x128xi32>
// 4x128 logical bools occupy 4x16 bytes in GM, not the padded 4x32 UB window.
// CHECK: %[[GM:.*]] = memref.reinterpret_cast %[[GM_BASE]] to offset: [{{.*}}], sizes: [4, 16], strides: [16, 1]
// CHECK-SAME: : memref<?xi8> to memref<4x16xi8, strided<[16, 1], offset: ?>>
// CHECK: %[[STORAGE:.*]] = memref.alloc() {alignment = 32 : i64, packed_bool_storage} : memref<128xi8, #hivm.address_space<ub>>
// CHECK-DAG: %[[BYTE_ROWS:.*]] = memref.view %[[STORAGE]]{{.*}} to memref<4x32xi8, #hivm.address_space<ub>>
// CHECK-DAG: %[[PAYLOAD:.*]] = memref.subview %[[BYTE_ROWS]][0, 0] [4, 16] [1, 1]{{.*}} to memref<4x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
// CHECK-DAG: %[[BIT_ROWS:.*]] = memref.view %[[STORAGE]]{{.*}} to memref<4x256xi1, #hivm.address_space<ub>>
// CHECK-DAG: %[[LOGICAL:.*]] = memref.subview %[[BIT_ROWS]][0, 0] [4, 128] [1, 1]{{.*}} to memref<4x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
// CHECK: bufferization.materialize_in_destination %[[KEEP]] in writable %[[LOGICAL]]
// CHECK-SAME: : (tensor<4x128xi1>, memref<4x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>) -> ()
// CHECK: memref.copy %[[PAYLOAD]], %[[GM]]
// CHECK-SAME: : memref<4x16xi8, strided<[32, 1]>, #hivm.address_space<ub>> to memref<4x16xi8, strided<[16, 1], offset: ?>>
// CHECK-NOT: create_sync_block_lock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_full(%dst: !tt.ptr<i8>, %input: tensor<4x128xi32>) {
    %threshold = arith.constant dense<0> : tensor<4x128xi32>
    %values = arith.cmpi sgt, %input, %threshold : tensor<4x128xi32>
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 128 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    tt.store %ptr, %values {packed_bool} : !tt.ptr<tensor<4x128xi1>>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @packed_store_partial
// CHECK-SAME: hivm.packed_bool_disable_subblock
// CHECK-NOT: disableDCache
// CHECK-DAG: %[[LAST:.*]] = arith.constant 14 : index
// CHECK-DAG: %[[KEEP_BITS:.*]] = arith.constant 63 : i8
// CHECK-DAG: %[[KEEP_OLD:.*]] = arith.constant -64 : i8
// CHECK: bufferization.materialize_in_destination
// CHECK-SAME: in writable
// CHECK: hivm.hir.create_sync_block_lock
// CHECK: hivm.hir.sync_block_lock
// CHECK: memref.copy
// The first 14 bytes are complete. Merge only the low six bits of byte 14.
// CHECK: scf.for %[[ROW:.*]] =
// CHECK: %[[NEW:.*]] = memref.load %[[BUF:[a-zA-Z0-9_]+]][%[[ROW]], %[[LAST]]] : memref<4x16xi8, strided<[32, 1]>
// CHECK: %[[NEW_BITS:.*]] = arith.andi %[[NEW]], %[[KEEP_BITS]] : i8
// CHECK: %[[OLD:.*]] = memref.load %{{.*}}[%[[ROW]], %[[LAST]]] : memref<4x32xi8
// CHECK: %[[OLD_BITS:.*]] = arith.andi %[[OLD]], %[[KEEP_OLD]] : i8
// CHECK: %[[BYTE:.*]] = arith.ori %[[NEW_BITS]], %[[OLD_BITS]] : i8
// CHECK: memref.store %[[BYTE]], %[[BUF]][%[[ROW]], %[[LAST]]]
// CHECK-NOT: memref.store
// CHECK: memref.copy
// CHECK: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_partial(%dst: !tt.ptr<i8>, %input: tensor<4x128xi32>) {
    %threshold = arith.constant dense<0> : tensor<4x128xi32>
    %values = arith.cmpi sgt, %input, %threshold : tensor<4x128xi32>
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 118 : i64
    %pitch = arith.constant 128 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%pitch, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    tt.store %ptr, %values {boundaryCheck = array<i32: 0, 1>, packed_bool} : !tt.ptr<tensor<4x128xi1>>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @packed_store_dynamic
// CHECK: bufferization.materialize_in_destination
// CHECK: arith.remui
// CHECK: scf.if
// CHECK: hivm.hir.sync_block_lock
// CHECK: memref.copy
// CHECK: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_dynamic(%dst: !tt.ptr<i8>, %input: tensor<4x512xi32>, %valid: i64) {
    %threshold = arith.constant dense<0> : tensor<4x512xi32>
    %values = arith.cmpi sgt, %input, %threshold : tensor<4x512xi32>
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %pitch = arith.constant 512 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %valid], [%pitch, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x512xi1>>
    tt.store %ptr, %values {boundaryCheck = array<i32: 0, 1>, packed_bool} : !tt.ptr<tensor<4x512xi1>>
    tt.return
  }
}

// -----

// CHECK-LABEL: func.func @packed_store_shared_byte
// CHECK: hivm.hir.sync_block_lock
// CHECK: memref.copy
// CHECK: %[[NEW:.*]] = memref.load %[[BUF:[a-zA-Z0-9_]+]][%[[IDX:.*]]] : memref<8xi8
// CHECK: %[[MASKED:.*]] = arith.andi %[[NEW]], {{.*}} : i8
// CHECK: %[[OLD:.*]] = memref.load %{{.*}}[%[[IDX]]] : memref<32xi8
// CHECK: %[[SAVED:.*]] = arith.andi %[[OLD]], {{.*}} : i8
// CHECK: %[[MERGED:.*]] = arith.ori %[[MASKED]], %[[SAVED]] : i8
// CHECK: memref.store %[[MERGED]], %[[BUF]][%[[IDX]]]
// CHECK: memref.copy
// CHECK: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_shared_byte(%dst: !tt.ptr<i8>, %start: i32) {
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %one = arith.constant 1 : i32
    %end = arith.addi %start, %one : i32
    %lo = tt.splat %start : i32 -> tensor<64xi32>
    %hi = tt.splat %end : i32 -> tensor<64xi32>
    %lower = arith.cmpi sge, %range, %lo : tensor<64xi32>
    %upper = arith.cmpi slt, %range, %hi : tensor<64xi32>
    %mask = arith.andi %lower, %upper : tensor<64xi1>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %values = arith.constant dense<true> : tensor<64xi1>
    tt.store %ptr, %values, %mask {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return
  }
}

// -----

// A runtime index outside [0,64) must leave the entire GM buffer unchanged.
// CHECK-LABEL: func.func @packed_store_equality_bounds
// CHECK: arith.addi
// CHECK: arith.maxsi
// CHECK: arith.minsi
// CHECK: scf.if
// CHECK: hivm.hir.sync_block_lock
// CHECK: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_equality_bounds(%dst: !tt.ptr<i8>, %index: i32) {
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %cols = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %target = tt.splat %index : i32 -> tensor<64xi32>
    %valid = arith.cmpi eq, %cols, %target : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptrs = tt.addptr %base, %cols : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %values = arith.constant dense<true> : tensor<64xi1>
    tt.store %ptrs, %values, %valid {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return
  }
}

// -----

// Distinct stores allocate distinct private storage buffers.
// CHECK-LABEL: func.func @packed_store_ids
// CHECK: memref.alloc() {alignment = 32 : i64, packed_bool_storage}
// CHECK: bufferization.materialize_in_destination
// CHECK: memref.alloc() {alignment = 32 : i64, packed_bool_storage}
// CHECK: bufferization.materialize_in_destination
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_ids(%dst: !tt.ptr<i8>, %dst2: !tt.ptr<i8>, %input: tensor<4x128xi32>) {
    %threshold = arith.constant dense<0> : tensor<4x128xi32>
    %values = arith.cmpi sgt, %input, %threshold : tensor<4x128xi32>
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 128 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    tt.store %ptr, %values {packed_bool} : !tt.ptr<tensor<4x128xi1>>
    %bits2 = tt.bitcast %dst2 : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits2 {packed_bool} : !tt.ptr<i1>
    %ptr2 = tt.make_tensor_ptr %bits2, [%rows, %cols], [%cols, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    tt.store %ptr2, %values {packed_bool} : !tt.ptr<tensor<4x128xi1>>
    tt.return
  }
}

// -----

// No active rows. Do not copy the producer to UB just to discard it.
// CHECK-LABEL: func.func @packed_store_empty_rows
// CHECK-NOT: packed_bool_disable_subblock
// CHECK-NOT: memref.alloc
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK-NOT: memref.copy
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_empty_rows(%dst: !tt.ptr<i8>, %input: tensor<4x64xi32>) {
    %threshold = arith.constant dense<0> : tensor<4x64xi32>
    %values = arith.cmpi sgt, %input, %threshold : tensor<4x64xi32>
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %stride = arith.constant dense<64> : tensor<4xi32>
    %offset = arith.muli %r, %stride : tensor<4xi32>
    %m = tt.expand_dims %offset {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %n = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %rows = tt.broadcast %m : tensor<4x1xi32> -> tensor<4x64xi32>
    %cols = tt.broadcast %n : tensor<1x64xi32> -> tensor<4x64xi32>
    %indices = arith.addi %rows, %cols : tensor<4x64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<4x64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %indices : tensor<4x64x!tt.ptr<i1>>, tensor<4x64xi32>
    %zero = arith.constant dense<0> : tensor<4xi32>
    %valid = arith.cmpi slt, %r, %zero : tensor<4xi32>
    %row_mask = tt.expand_dims %valid {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %mask = tt.broadcast %row_mask : tensor<4x1xi1> -> tensor<4x64xi1>
    tt.store %ptr, %values, %mask {packed_bool} : tensor<4x64x!tt.ptr<i1>>
    tt.return
  }
}

// -----

// The shifted block starts at the column limit. No scalar RMW or lock.
// CHECK-LABEL: func.func @packed_store_empty_columns
// CHECK-NOT: packed_bool_disable_subblock
// CHECK-NOT: memref.alloc
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK-NOT: create_sync_block_lock
// CHECK-NOT: memref.store
// CHECK-NOT: memref.copy
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_empty_columns(%dst: !tt.ptr<i8>, %input: tensor<4x64xi32>) {
    %threshold = arith.constant dense<0> : tensor<4x64xi32>
    %values = arith.cmpi sgt, %input, %threshold : tensor<4x64xi32>
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %start = arith.constant 61 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 61 : i64
    %stride = arith.constant 64 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%stride, %one], [%zero, %start] {order = array<i32: 1, 0>} : <tensor<4x64xi1>>
    tt.store %ptr, %values {boundaryCheck = array<i32: 1>, packed_bool} : !tt.ptr<tensor<4x64xi1>>
    tt.return
  }
}
