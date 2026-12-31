// RUN: triton-opt %s -normalize-packed-bool-pointer-joins -verify-each -split-input-file | FileCheck %s --check-prefix=JOIN
// RUN: triton-opt %s -normalize-packed-bool-pointer-joins -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s
// RUN: triton-opt %s -triton-to-unstructure="compile-on-910-95=true compile-mode=simd" -normalize-packed-bool-pointer-joins -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s
// RUN: triton-opt %s -triton-control-flow-opt -triton-to-unstructure="compile-on-910-95=true compile-mode=simd" -normalize-packed-bool-pointer-joins -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @packed_load_omitted
// CHECK: memref.alloc
// CHECK: memref.copy
// CHECK: bufferization.to_tensor
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_load_omitted(%src: !tt.ptr<i8>, %k: i32) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %limit = tt.splat %k : i32 -> tensor<64xi32>
    %valid = arith.cmpi slt, %range, %limit : tensor<64xi32>
    %keep = tt.load %ptr, %valid {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_load_true
// CHECK: %[[TRUE_BYTE:.*]] = arith.constant -1 : i8
// CHECK-NOT: linalg.fill
// CHECK: memref.copy
// CHECK: linalg.fill ins(%[[TRUE_BYTE]] : i8)
// CHECK: %[[OLD:.*]] = memref.load %[[BYTES:[a-zA-Z0-9_]+]][%[[INDEX:[a-zA-Z0-9_]+]]]
// CHECK: %[[NEW:.*]] = arith.ori %[[OLD]], {{.*}} : i8
// CHECK: memref.store %[[NEW]], %[[BYTES]][%[[INDEX]]]
// CHECK: hivm.vec_only
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_load_true(%src: !tt.ptr<i8>, %k: i32) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %limit = tt.splat %k : i32 -> tensor<64xi32>
    %valid = arith.cmpi slt, %range, %limit : tensor<64xi32>
    %other = arith.constant dense<true> : tensor<64xi1>
    %keep = tt.load %ptr, %valid, %other {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// All rows are active. Fill byte 15 at each row's physical stride, and
// preserve the five active bits of byte 14. No empty row suffix is legal.
// CHECK-LABEL: func.func @packed_load_true_strided_column
// CHECK: memref.copy
// CHECK-NOT: linalg.fill
// CHECK: scf.for %[[ROW:.*]] = %c0 to %c32 step %c1
// CHECK: memref.store %c-1_i8, %[[BUF:[a-zA-Z0-9_]+]][%[[ROW]], %c15] : memref<32x16xi8, strided<[32, 1]>
// CHECK: scf.for %[[R:.*]] = %c0 to %c32 step %c1
// CHECK: %[[TAIL:.*]] = memref.load %[[BUF]][%[[R]], %c14]
// CHECK: %[[SET:.*]] = arith.ori %[[TAIL]], %c-32_i8 : i8
// CHECK: memref.store %[[SET]], %[[BUF]][%[[R]], %c14]
// CHECK: bufferization.to_tensor
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_load_true_strided_column(%src: !tt.ptr<i8>) -> tensor<32x128xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %r = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %stride = arith.constant dense<128> : tensor<32xi32>
    %row = arith.muli %r, %stride : tensor<32xi32>
    %r1 = tt.expand_dims %row {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %c0 = tt.expand_dims %c {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %rows = tt.broadcast %r1 : tensor<32x1xi32> -> tensor<32x128xi32>
    %cols = tt.broadcast %c0 : tensor<1x128xi32> -> tensor<32x128xi32>
    %offset = arith.addi %rows, %cols : tensor<32x128xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<32x128x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %offset : tensor<32x128x!tt.ptr<i1>>, tensor<32x128xi32>
    %upper = arith.constant dense<117> : tensor<1x128xi32>
    %valid = arith.cmpi slt, %c0, %upper : tensor<1x128xi32>
    %mask = tt.broadcast %valid : tensor<1x128xi1> -> tensor<32x128xi1>
    %other = arith.constant dense<true> : tensor<32x128xi1>
    %keep = tt.load %ptr, %mask, %other {packed_bool} : tensor<32x128x!tt.ptr<i1>>
    tt.return %keep : tensor<32x128xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_load_tensor
// CHECK: scf.if
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.shrui
// CHECK: memref.store
// CHECK: bufferization.to_tensor
// CHECK: arith.cmpi ne
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_load_tensor(%src: !tt.ptr<i8>, %k: i32, %other_input: tensor<64xi32>) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %limit = tt.splat %k : i32 -> tensor<64xi32>
    %valid = arith.cmpi slt, %range, %limit : tensor<64xi32>
    %other_zero = arith.constant dense<0> : tensor<64xi32>
    %other = arith.cmpi ne, %other_input, %other_zero : tensor<64xi32>
    %keep = tt.load %ptr, %valid, %other {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_load_holes
// CHECK: scf.if
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.shrui
// CHECK: memref.store
// CHECK: bufferization.to_tensor
// CHECK: arith.cmpi ne
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_load_holes(%src: !tt.ptr<i8>, %k: i32) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %limit = tt.splat %k : i32 -> tensor<64xi32>
    %valid = arith.cmpi slt, %range, %limit : tensor<64xi32>
    %one = arith.constant dense<1> : tensor<64xi32>
    %zero = arith.constant dense<0> : tensor<64xi32>
    %parity = arith.andi %range, %one : tensor<64xi32>
    %even = arith.cmpi eq, %parity, %zero : tensor<64xi32>
    %holes = arith.andi %valid, %even : tensor<64xi1>
    %keep = tt.load %ptr, %holes {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// An empty unaligned interval (e.g. [3, 3)) covers zero bytes, not one.
// CHECK-LABEL: func.func @packed_load_empty_interval
// CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %{{.*}}, %c0 : index
// CHECK: %[[WIDTH:.*]] = arith.select %[[EMPTY]], %c0, %{{.*}} : index
// CHECK: memref.reinterpret_cast {{.*}}sizes: [%[[WIDTH]]]
// CHECK: memref.copy
// CHECK: linalg.fill
// CHECK: bufferization.to_tensor
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_load_empty_interval(%src: !tt.ptr<i8>, %k: i32) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %lo = arith.constant dense<3> : tensor<64xi32>
    %hi = tt.splat %k : i32 -> tensor<64xi32>
    %after = arith.cmpi sge, %range, %lo : tensor<64xi32>
    %before = arith.cmpi slt, %range, %hi : tensor<64xi32>
    %valid = arith.andi %after, %before : tensor<64xi1>
    %other = arith.constant dense<true> : tensor<64xi1>
    %keep = tt.load %ptr, %valid, %other {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_load_interval
// CHECK: memref.alloc
// CHECK: memref.copy
// CHECK: %[[OLD:.*]] = memref.load %[[BYTES:[a-zA-Z0-9_]+]][%[[INDEX:[a-zA-Z0-9_]+]]]
// CHECK: %[[NEW:.*]] = arith.andi %[[OLD]], {{.*}} : i8
// CHECK: memref.store %[[NEW]], %[[BYTES]][%[[INDEX]]]
// CHECK: hivm.vec_only
// CHECK: bufferization.to_tensor
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_load_interval(%src: !tt.ptr<i8>, %k: i32, %l: i32) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %limit = tt.splat %k : i32 -> tensor<64xi32>
    %valid = arith.cmpi slt, %range, %limit : tensor<64xi32>
    %lower = tt.splat %l : i32 -> tensor<64xi32>
    %after = arith.cmpi sge, %range, %lower : tensor<64xi32>
    %interval = arith.andi %valid, %after : tensor<64xi1>
    %keep = tt.load %ptr, %interval {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_load_volatile
// CHECK: scf.if
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.shrui
// CHECK: memref.store
// CHECK: bufferization.to_tensor
// CHECK: arith.cmpi ne
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_load_volatile(%src: !tt.ptr<i8>, %k: i32) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %limit = tt.splat %k : i32 -> tensor<64xi32>
    %valid = arith.cmpi slt, %range, %limit : tensor<64xi32>
    %keep = tt.load %ptr, %valid {isVolatile = true, packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_scalar_true
// CHECK: %[[ONE:.*]] = arith.constant 1 : i8
// CHECK: bufferization.materialize_in_destination
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: scf.if
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.shrui
// CHECK: } else {
// CHECK-NEXT: scf.yield %[[ONE]] : i8
// CHECK: memref.store
// CHECK: bufferization.to_tensor
// CHECK: arith.cmpi ne
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_scalar_true(%src: !tt.ptr<i8>, %k: i32) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %limit = tt.splat %k : i32 -> tensor<64xi32>
    %valid = arith.cmpi slt, %range, %limit : tensor<64xi32>
    %true = arith.constant dense<true> : tensor<64xi1>
    %keep = tt.load %ptr, %valid, %true {isVolatile = true, packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// The canonical form may replace the source if by two selects. They must
// use the same condition and keep byte addresses separate from bit offsets.
// JOIN-LABEL: tt.func public @packed_if_bit_offsets
// JOIN: %[[CHOICE:.*]]:2 = scf.if {{.*}} -> (!tt.ptr<i1>, i64)
// JOIN: tt.addptr %[[CHOICE]]#0, %[[CHOICE]]#1 : !tt.ptr<i1>, i64
// CHECK-LABEL: func.func @packed_if_bit_offsets
// CHECK-DAG: %[[IF_THREE:.*]] = arith.constant 3 : i64
// CHECK-DAG: %[[IF_ELEVEN:.*]] = arith.constant 11 : i64
// CHECK: %[[IF_RA:.*]] = memref.extract_aligned_pointer_as_index
// CHECK: %[[IF_A:.*]] = arith.index_cast %[[IF_RA]] : index to i64
// CHECK: %[[IF_RB:.*]] = memref.extract_aligned_pointer_as_index
// CHECK: %[[IF_B:.*]] = arith.index_cast %[[IF_RB]] : index to i64
// CHECK: %[[IF_BASE:.*]] = arith.select %[[IF_COND:[^,]+]], %[[IF_A]], %[[IF_B]] : i64
// CHECK: %[[IF_BITS:.*]] = arith.select %[[IF_COND]], %[[IF_THREE]], %[[IF_ELEVEN]] : i64
// CHECK: %[[IF_ORIGIN:.*]] = arith.index_cast %[[IF_BITS]] : i64 to index
// CHECK: scf.for %[[IF_COL:[^ ]+]] =
// CHECK: %[[IF_BIT:.*]] = arith.addi %[[IF_ORIGIN]], %[[IF_COL]] : index
// CHECK: %[[IF_BYTE:.*]] = arith.floordivsi %[[IF_BIT]], {{.*}} : index
// CHECK: %[[IF_BYTE64:.*]] = arith.index_cast %[[IF_BYTE]] : index to i64
// CHECK: %[[IF_DELTA:.*]] = arith.muli %[[IF_BYTE64]], {{.*}} : i64
// CHECK: %[[IF_ADDRESS:.*]] = arith.addi %[[IF_BASE]], %[[IF_DELTA]] : i64
// CHECK: %[[IF_GM:.*]] = hivm.hir.pointer_cast(%[[IF_ADDRESS]])
// CHECK: %[[IF_READ:.*]] = memref.reinterpret_cast %[[IF_GM]]
// CHECK: memref.load %[[IF_READ]][
// CHECK: arith.shrui
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_if_bit_offsets(%src: !tt.ptr<i8>, %second: !tt.ptr<i8>, %choose: i1) -> tensor<64xi1> {
    %a = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    %b = tt.bitcast %second : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %a {packed_bool} : !tt.ptr<i1>
    annotation.mark %b {packed_bool} : !tt.ptr<i1>
    %three = arith.constant 3 : i32
    %eleven = arith.constant 11 : i32
    %selected = scf.if %choose -> !tt.ptr<i1> {
      %left = tt.addptr %a, %three : !tt.ptr<i1>, i32
      scf.yield %left : !tt.ptr<i1>
    } else {
      %right = tt.addptr %b, %eleven : !tt.ptr<i1>, i32
      scf.yield %right : !tt.ptr<i1>
    }
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %selected : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %keep = tt.load %ptr {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// The canonical form may replace the source if by two selects. They must
// use the same condition and keep byte addresses separate from bit offsets.
// JOIN-LABEL: tt.func public @packed_select_bit_offsets
// JOIN: %[[BASE:.*]] = arith.select %[[COND:[^,]+]], {{.*}} : !tt.ptr<i1>
// JOIN: %[[OFFSET:.*]] = arith.select %[[COND]], {{.*}} : i64
// JOIN: tt.addptr %[[BASE]], %[[OFFSET]] : !tt.ptr<i1>, i64
// CHECK-LABEL: func.func @packed_select_bit_offsets
// CHECK-DAG: %[[SEL_THREE:.*]] = arith.constant 3 : i64
// CHECK-DAG: %[[SEL_ELEVEN:.*]] = arith.constant 11 : i64
// CHECK: %[[SEL_RA:.*]] = memref.extract_aligned_pointer_as_index
// CHECK: %[[SEL_A:.*]] = arith.index_cast %[[SEL_RA]] : index to i64
// CHECK: %[[SEL_RB:.*]] = memref.extract_aligned_pointer_as_index
// CHECK: %[[SEL_B:.*]] = arith.index_cast %[[SEL_RB]] : index to i64
// CHECK: %[[SEL_BASE:.*]] = arith.select %[[SEL_COND:[^,]+]], %[[SEL_A]], %[[SEL_B]] : i64
// CHECK: %[[SEL_BITS:.*]] = arith.select %[[SEL_COND]], %[[SEL_THREE]], %[[SEL_ELEVEN]] : i64
// CHECK: %[[SEL_ORIGIN:.*]] = arith.index_cast %[[SEL_BITS]] : i64 to index
// CHECK: scf.for %[[SEL_COL:[^ ]+]] =
// CHECK: %[[SEL_BIT:.*]] = arith.addi %[[SEL_ORIGIN]], %[[SEL_COL]] : index
// CHECK: %[[SEL_BYTE:.*]] = arith.floordivsi %[[SEL_BIT]], {{.*}} : index
// CHECK: %[[SEL_BYTE64:.*]] = arith.index_cast %[[SEL_BYTE]] : index to i64
// CHECK: %[[SEL_DELTA:.*]] = arith.muli %[[SEL_BYTE64]], {{.*}} : i64
// CHECK: %[[SEL_ADDRESS:.*]] = arith.addi %[[SEL_BASE]], %[[SEL_DELTA]] : i64
// CHECK: %[[SEL_GM:.*]] = hivm.hir.pointer_cast(%[[SEL_ADDRESS]])
// CHECK: %[[SEL_READ:.*]] = memref.reinterpret_cast %[[SEL_GM]]
// CHECK: memref.load %[[SEL_READ]][
// CHECK: arith.shrui
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_select_bit_offsets(%src: !tt.ptr<i8>, %second: !tt.ptr<i8>, %choose: i1) -> tensor<64xi1> {
    %a = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    %b = tt.bitcast %second : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %a {packed_bool} : !tt.ptr<i1>
    annotation.mark %b {packed_bool} : !tt.ptr<i1>
    %three = arith.constant 3 : i32
    %eleven = arith.constant 11 : i32
    %left = tt.addptr %a, %three : !tt.ptr<i1>, i32
    %right = tt.addptr %b, %eleven : !tt.ptr<i1>, i32
    %selected = arith.select %choose, %left, %right : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %selected : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %keep = tt.load %ptr {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// Signed block bounds are checked on the scalar indices, without a mask tile.
// CHECK-LABEL: func.func @packed_signed_block_load
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: scf.for
// CHECK: scf.for
// CHECK: %[[ROW_OK:.*]] = arith.cmpi ult, {{.*}} : index
// CHECK: %[[COL_OK:.*]] = arith.cmpi ult, {{.*}} : index
// CHECK: %[[VALID:.*]] = arith.andi %[[ROW_OK]], %[[COL_OK]] : i1
// CHECK: scf.if %[[VALID]]
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.shrui
// CHECK: memref.store
// CHECK: bufferization.to_tensor
// CHECK: arith.cmpi ne
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_signed_block_load(%src: !tt.ptr<i8>, %row: i32, %col: i32) -> tensor<4x64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %rows = arith.constant 4 : i64
    %cols = arith.constant 75 : i64
    %pitch = arith.constant 80 : i64
    %one = arith.constant 1 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%pitch, %one], [%row, %col] {order = array<i32: 1, 0>} : <tensor<4x64xi1>>
    %keep = tt.load %ptr {boundaryCheck = array<i32: 0, 1>, packed_bool} : !tt.ptr<tensor<4x64xi1>>
    tt.return %keep : tensor<4x64xi1>
  }
}

// -----

// CHECK-LABEL: func.func @packed_signed_block_store
// CHECK-SAME: parallel_mode = "simd"
// CHECK: bufferization.materialize_in_destination
// CHECK: hivm.hir.sync_block_lock
// CHECK: arith.floordivsi
// CHECK: %[[STOREBYTE:.*]] = memref.reinterpret_cast {{.*}} sizes: [1], strides: [1]
// CHECK: memref.load %[[STOREBYTE]][%{{.*}}] {disableDCache = 0 : i32}
// CHECK: memref.store {{.*}}, %[[STOREBYTE]][%{{.*}}] {disableDCache = 0 : i32}
// CHECK: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_signed_block_store(%src: !tt.ptr<i8>, %row: i32, %col: i32, %input: tensor<4x64xi32>) {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %rows = arith.constant 4 : i64
    %cols = arith.constant 75 : i64
    %pitch = arith.constant 80 : i64
    %one = arith.constant 1 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%pitch, %one], [%row, %col] {order = array<i32: 1, 0>} : <tensor<4x64xi1>>
    %zero = arith.constant dense<0> : tensor<4x64xi32>
    %values = arith.cmpi ne, %input, %zero : tensor<4x64xi32>
    tt.store %ptr, %values {boundaryCheck = array<i32: 0, 1>, packed_bool} : !tt.ptr<tensor<4x64xi1>>
    tt.return
  }
}

// -----

// The annotation effects keep a genuine tensor-pointer scf.if until CFO.
// Both branches retain packed provenance and an affine unit-stride lane map.
// CHECK-LABEL: func.func @packed_tensor_if
// CHECK: arith.select
// CHECK: arith.select
// CHECK: scf.for
// CHECK: arith.floordivsi
// CHECK: hivm.hir.pointer_cast
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.shrui
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_tensor_if(%src: !tt.ptr<i8>, %second: !tt.ptr<i8>, %choose: i1) -> tensor<64xi1> {
    %a = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    %b = tt.bitcast %second : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %a {packed_bool} : !tt.ptr<i1>
    annotation.mark %b {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %three = arith.constant dense<3> : tensor<64xi32>
    %eleven = arith.constant dense<11> : tensor<64xi32>
    %left_offsets = arith.addi %range, %three : tensor<64xi32>
    %right_offsets = arith.addi %range, %eleven : tensor<64xi32>
    %a_tile = tt.splat %a : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %b_tile = tt.splat %b : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %selected = scf.if %choose -> tensor<64x!tt.ptr<i1>> {
      annotation.mark %a {packed_bool} : !tt.ptr<i1>
      %left = tt.addptr %a_tile, %left_offsets : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
      scf.yield %left : tensor<64x!tt.ptr<i1>>
    } else {
      annotation.mark %b {packed_bool} : !tt.ptr<i1>
      %right = tt.addptr %b_tile, %right_offsets : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
      scf.yield %right : tensor<64x!tt.ptr<i1>>
    }
    %keep = tt.load %selected {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// The ordinary pointer analysis retains the offsets but has no dense strides.
// CHECK-LABEL: func.func @packed_dense_pointer_reshape
// CHECK-SAME: hivm.packed_bool_disable_subblock
// CHECK: scf.for
// CHECK: scf.for
// CHECK: %[[ELEM:.*]] = tensor.extract
// CHECK: %[[BIT:.*]] = arith.index_cast %[[ELEM]]
// CHECK: arith.floordivsi %[[BIT]]
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.andi %[[BIT]]
// CHECK: arith.shrui
// CHECK: bufferization.to_tensor
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_dense_pointer_reshape(%src: !tt.ptr<i8>) -> tensor<8x64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<512x!tt.ptr<i1>>
    %flat = tt.addptr %base, %range : tensor<512x!tt.ptr<i1>>, tensor<512xi32>
    %ptr = tt.reshape %flat : tensor<512x!tt.ptr<i1>> -> tensor<8x64x!tt.ptr<i1>>
    %keep = tt.load %ptr {packed_bool} : tensor<8x64x!tt.ptr<i1>>
    tt.return %keep : tensor<8x64xi1>
  }
}

// -----

// Branch-local loads keep the bit origins inside the if. Divisibility must
// inspect both yields rather than relying on if-to-select canonicalization.
// CHECK-LABEL: func.func @packed_if_aligned_offsets
// CHECK-NOT: hivm.packed_bool_disable_subblock
// CHECK-NOT: disableDCache
// CHECK-NOT: scf.for
// CHECK: memref.copy
// CHECK-NOT: scf.for
// CHECK: bufferization.materialize_in_destination
// CHECK-NOT: scf.for
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_if_aligned_offsets(%src: !tt.ptr<i8>, %second: !tt.ptr<i8>, %side: !tt.ptr<i32>, %choose: i1) {
    %a = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    %b = tt.bitcast %second : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %a {packed_bool} : !tt.ptr<i1>
    annotation.mark %b {packed_bool} : !tt.ptr<i1>
    %left_offset = arith.constant 64 : i32
    %right_offset = arith.constant 128 : i32
    %eight = arith.constant 8 : i32
    %selected = scf.if %choose -> !tt.ptr<i1> {
      %left_input = tt.load %side : !tt.ptr<i32>
      %left_aligned = arith.muli %left_input, %eight : i32
      %left_start = arith.addi %left_aligned, %left_offset : i32
      tt.store %side, %left_offset : !tt.ptr<i32>
      %left = tt.addptr %a, %left_start : !tt.ptr<i1>, i32
      scf.yield %left : !tt.ptr<i1>
    } else {
      %right_input = tt.load %side : !tt.ptr<i32>
      %right_aligned = arith.muli %right_input, %eight : i32
      %right_start = arith.addi %right_aligned, %right_offset : i32
      tt.store %side, %right_offset : !tt.ptr<i32>
      %right = tt.addptr %b, %right_start : !tt.ptr<i1>, i32
      scf.yield %right : !tt.ptr<i1>
    }
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %selected : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %keep = tt.load %ptr {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.store %ptr, %keep {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return
  }
}

// -----

// Branch-local loads keep the bit origins inside the if. Divisibility must
// inspect both yields rather than relying on if-to-select canonicalization.
// CHECK-LABEL: func.func @packed_if_mixed_alignment
// CHECK-SAME: hivm.packed_bool_disable_subblock
// CHECK: scf.for
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_if_mixed_alignment(%src: !tt.ptr<i8>, %second: !tt.ptr<i8>, %side: !tt.ptr<i32>, %choose: i1) {
    %a = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    %b = tt.bitcast %second : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %a {packed_bool} : !tt.ptr<i1>
    annotation.mark %b {packed_bool} : !tt.ptr<i1>
    %left_offset = arith.constant 64 : i32
    %right_offset = arith.constant 129 : i32
    %eight = arith.constant 8 : i32
    %selected = scf.if %choose -> !tt.ptr<i1> {
      %left_input = tt.load %side : !tt.ptr<i32>
      %left_aligned = arith.muli %left_input, %eight : i32
      %left_start = arith.addi %left_aligned, %left_offset : i32
      tt.store %side, %left_offset : !tt.ptr<i32>
      %left = tt.addptr %a, %left_start : !tt.ptr<i1>, i32
      scf.yield %left : !tt.ptr<i1>
    } else {
      %right_input = tt.load %side : !tt.ptr<i32>
      %right_aligned = arith.muli %right_input, %eight : i32
      %right_start = arith.addi %right_aligned, %right_offset : i32
      tt.store %side, %right_offset : !tt.ptr<i32>
      %right = tt.addptr %b, %right_start : !tt.ptr<i1>, i32
      scf.yield %right : !tt.ptr<i1>
    }
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %selected : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %keep = tt.load %ptr {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.store %ptr, %keep {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return
  }
}

// -----

// Non-byte row pitches use the logical bit stride for each row.
// CHECK-LABEL: func.func @packed_bit_pitch
// CHECK-SAME: hivm.packed_bool_disable_subblock
// CHECK: %[[PITCH:.*]] = arith.constant 131 : index
// CHECK: scf.for %[[ROW:.*]] =
// CHECK: %[[START:.*]] = arith.muli %[[ROW]], %[[PITCH]]
// CHECK: scf.for
// CHECK: %[[POS:.*]] = arith.addi %[[START]]
// CHECK: arith.floordivsi %[[POS]]
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.andi %[[POS]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_bit_pitch(%src: !tt.ptr<i8>) -> tensor<4x128xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 128 : i64
    %pitch = arith.constant 131 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%pitch, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    %keep = tt.load %ptr {packed_bool} : !tt.ptr<tensor<4x128xi1>>
    tt.return %keep : tensor<4x128xi1>
  }
}

// -----

// Transpose integer offsets, retaining a common base. Successive lanes can
// revisit a GM byte. Order the uncached updates inside the same lock.
// CHECK-LABEL: func.func @packed_transposed_offsets
// CHECK-SAME: hivm.packed_bool_disable_subblock
// CHECK: linalg.transpose
// CHECK: hivm.hir.sync_block_lock
// CHECK: scf.for
// CHECK: scf.for
// CHECK: %[[LANE:.*]] = tensor.extract
// CHECK: %[[BIT:.*]] = arith.index_cast %[[LANE]]
// CHECK: arith.floordivsi %[[BIT]]
// CHECK: arith.andi %[[BIT]]
// CHECK: memref.load %[[BYTE:[a-zA-Z0-9_]+]]{{.*}} {disableDCache = 0 : i32}
// CHECK: arith.andi
// CHECK: arith.ori
// CHECK: memref.store {{.*}}, %[[BYTE]]{{.*}} {disableDCache = 0 : i32}
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_transposed_offsets(%dst: !tt.ptr<i8>, %input: tensor<4x128xi32>) {
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant dense<0> : tensor<4x128xi32>
    %val = arith.cmpi sgt, %input, %zero : tensor<4x128xi32>
    %range = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>
    %rows = tt.reshape %range : tensor<512xi32> -> tensor<128x4xi32>
    %off = tt.trans %rows {order = array<i32: 1, 0>} : tensor<128x4xi32> -> tensor<4x128xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<4x128x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %off : tensor<4x128x!tt.ptr<i1>>, tensor<4x128xi32>
    tt.store %ptr, %val {packed_bool} : tensor<4x128x!tt.ptr<i1>>
    tt.return
  }
}

// -----

// A dense pointer with holes in the mask must not use the whole-byte copy.
// CHECK-LABEL: func.func @packed_store_even
// CHECK-SAME: hivm.packed_bool_disable_subblock
// CHECK: hivm.hir.sync_block_lock
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK-NOT: disableDCache
// CHECK: %[[FLAG:.*]] = memref.load %{{.*}}[%[[I]]] : memref<64xi8, #hivm.address_space<ub>>
// CHECK-NEXT: %[[ACTIVE:.*]] = arith.cmpi ne, %[[FLAG]],
// CHECK-NEXT: scf.if %[[ACTIVE]] {
// CHECK: memref.load %[[DST:[a-zA-Z0-9_]+]]{{.*}} {disableDCache = 0 : i32}
// CHECK: arith.andi
// CHECK: arith.ori
// CHECK: memref.store {{.*}}, %[[DST]]{{.*}} {disableDCache = 0 : i32}
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: }
// CHECK: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_store_even(%dst: !tt.ptr<i8>, %input: tensor<64xi32>) {
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant dense<0> : tensor<64xi32>
    %one = arith.constant dense<1> : tensor<64xi32>
    %value = arith.cmpi sgt, %input, %zero : tensor<64xi32>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %parity = arith.andi %range, %one : tensor<64xi32>
    %mask = arith.cmpi eq, %parity, %zero : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    tt.store %ptr, %value, %mask {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return
  }
}

// -----

// An indirect address may be out of range on a disabled lane. Test the
// predicate at the logical indices before accessing the destination byte.
// CHECK-LABEL: func.func @packed_masked_scatter
// CHECK: hivm.hir.sync_block_lock
// CHECK: scf.for %[[R:[^ ]+]] =
// CHECK: scf.for %[[C:[^ ]+]] =
// CHECK: tensor.extract %{{.*}}[%[[R]], %[[C]]]
// CHECK-NOT: disableDCache
// CHECK: %[[EN:.*]] = memref.load %{{.*}}[%[[R]], %[[C]]]
// CHECK-NEXT: %[[COND:.*]] = arith.cmpi ne, %[[EN]],
// CHECK-NEXT: scf.if %[[COND]] {
// CHECK: arith.floordivsi
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: memref.store {{.*}} {disableDCache = 0 : i32}
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: }
// CHECK: hivm.hir.sync_block_unlock
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_masked_scatter(%dst: !tt.ptr<i8>, %input: tensor<4x128xi32>, %ids: tensor<4x128xi32>) {
    %bits = tt.bitcast %dst : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant dense<0> : tensor<4x128xi32>
    %val = arith.cmpi sgt, %input, %zero : tensor<4x128xi32>
    %mask = arith.cmpi ne, %input, %zero : tensor<4x128xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<4x128x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %ids : tensor<4x128x!tt.ptr<i1>>, tensor<4x128xi32>
    tt.store %ptr, %val, %mask {packed_bool} : tensor<4x128x!tt.ptr<i1>>
    tt.return
  }
}

// -----

// Only the second arm has a byte displacement. After extracting it, the
// newly created bitcast must still be recognized as a packed base.
// Carry the byte address and logical bit offset through the same if.
// JOIN-LABEL: tt.func public @packed_if_local_cast
// JOIN: %[[PAIR:.*]]:2 = scf.if {{.*}} -> (!tt.ptr<i1>, i64)
// JOIN: } {ScalarPointerCarrierBoundary}
// JOIN: tt.addptr %[[PAIR]]#0, %[[PAIR]]#1 : !tt.ptr<i1>, i64
// CHECK-LABEL: func.func @packed_if_local_cast
// CHECK: %[[PAIR:.*]]:2 = scf.if {{.*}} -> (i64, i64)
// CHECK: memref.extract_aligned_pointer_as_index
// CHECK: scf.yield {{.*}} : i64, i64
// CHECK: memref.extract_aligned_pointer_as_index
// CHECK: scf.yield {{.*}} : i64, i64
// CHECK: arith.index_cast %[[PAIR]]#1 : i64 to index
// CHECK: arith.addi %[[PAIR]]#0,
// CHECK: hivm.hir.pointer_cast
// CHECK: memref.load {{.*}} {disableDCache = 0 : i32}
// CHECK: arith.shrui
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_if_local_cast(%a: !tt.ptr<i8>, %b: !tt.ptr<i8>, %meta: !tt.ptr<i32>, %choose: i1, %bit: i32) -> tensor<64xi1> {
    %one = arith.constant 1 : i32
    %selected = scf.if %choose -> !tt.ptr<i1> {
      %bits = tt.bitcast %a : !tt.ptr<i8> -> !tt.ptr<i1>
      annotation.mark %bits {packed_bool} : !tt.ptr<i1>
      %p = tt.addptr %bits, %bit : !tt.ptr<i1>, i32
      scf.yield %p : !tt.ptr<i1>
    } else {
      %next = tt.addptr %meta, %one : !tt.ptr<i32>, i32
      %off = tt.load %next : !tt.ptr<i32>
      %raw = tt.addptr %b, %off : !tt.ptr<i8>, i32
      %bits = tt.bitcast %raw : !tt.ptr<i8> -> !tt.ptr<i1>
      annotation.mark %bits {packed_bool} : !tt.ptr<i1>
      %p = tt.addptr %bits, %bit : !tt.ptr<i1>, i32
      scf.yield %p : !tt.ptr<i1>
    }
    %lane = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %selected : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %lane : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %keep = tt.load %ptr {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}
