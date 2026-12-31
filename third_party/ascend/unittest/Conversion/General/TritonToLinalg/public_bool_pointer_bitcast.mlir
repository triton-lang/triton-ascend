// RUN: triton-opt %s --triton-memory-access --triton-to-linalg --canonicalize --cse --verify-each | FileCheck %s --implicit-check-not='!tt.ptr' --implicit-check-not=unrealized_conversion_cast

// Boolean elements occupy one byte. Casting the tensor of pointers after
// addptr must retain the argument base, nonzero origin and stride in bytes.
// CHECK-LABEL: func.func @bool_pointer_bitcast(
// CHECK-SAME: %[[SRC_ARG:[a-zA-Z0-9_]+]]: memref<?xi8> {tt.tensor_kind = 0 : i32}, %[[DST_ARG:[a-zA-Z0-9_]+]]: memref<?xi8> {tt.tensor_kind = 1 : i32}
// CHECK-DAG: %[[SRC:.*]] = memref.reinterpret_cast %[[SRC_ARG]] to offset: [3], sizes: [8], strides: [1] : memref<?xi8> to memref<8xi8, strided<[1], offset: 3>>
// CHECK-DAG: %[[DST:.*]] = memref.reinterpret_cast %[[DST_ARG]] to offset: [5], sizes: [8], strides: [1] : memref<?xi8> to memref<8xi8, strided<[1], offset: 5>>
// CHECK-DAG: memref.copy %[[SRC]], %[[TMP:[a-zA-Z0-9_]+]] {was_bool_to_int8 = true}
// CHECK: %[[READ:.*]] = bufferization.to_tensor %[[TMP]]
// CHECK: %[[BITS:.*]] = arith.cmpi ne, %[[READ]], {{.*}} : tensor<8xi8>
// CHECK: %[[BYTES:.*]] = arith.extui %[[BITS]] : tensor<8xi1> to tensor<8xi8>
// CHECK: bufferization.materialize_in_destination %[[BYTES]] in writable %[[DST]]
// CHECK: return
module {
  tt.func public @bool_pointer_bitcast(%src: !tt.ptr<i1>, %dst: !tt.ptr<i1>) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %three = arith.constant dense<3> : tensor<8xi32>
    %five = arith.constant dense<5> : tensor<8xi32>
    %zero = arith.constant dense<0> : tensor<8xi8>
    %src_offsets = arith.addi %r, %three : tensor<8xi32>
    %dst_offsets = arith.addi %r, %five : tensor<8xi32>
    %s = tt.splat %src : !tt.ptr<i1> -> tensor<8x!tt.ptr<i1>>
    %d = tt.splat %dst : !tt.ptr<i1> -> tensor<8x!tt.ptr<i1>>
    %sp = tt.addptr %s, %src_offsets : tensor<8x!tt.ptr<i1>>, tensor<8xi32>
    %dp = tt.addptr %d, %dst_offsets : tensor<8x!tt.ptr<i1>>, tensor<8xi32>
    %sb = tt.bitcast %sp : tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>
    %db = tt.bitcast %dp : tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>
    %v = tt.load %sb {was_bool_to_int8 = true} : tensor<8x!tt.ptr<i8>>
    %bool = arith.cmpi ne, %v, %zero : tensor<8xi8>
    %bytes = arith.extui %bool : tensor<8xi1> to tensor<8xi8>
    tt.store %db, %bytes : tensor<8x!tt.ptr<i8>>
    tt.return
  }

  // index_select retains a dynamic source dimension even with a constant
  // size operand. A base built from an address must cover all 64 * 128 bytes.
  // CHECK-LABEL: func.func @bool_index_select(
  // CHECK-SAME: %[[ADDRESS:[a-zA-Z0-9_]+]]: i64, %[[INDICES:[a-zA-Z0-9_]+]]: memref<?xi32>
  // CHECK-SAME: %[[DST:[a-zA-Z0-9_]+]]: memref<?xi8>
  // CHECK: %[[CAPACITY:.*]] = arith.constant 8192 : index
  // CHECK: %[[BASE:.*]] = hivm.hir.pointer_cast(%[[ADDRESS]]) [%[[CAPACITY]]] : memref<?xi8>
  // CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [0], sizes: [%{{.*}}, 128], strides: [128, 1]
  // CHECK: %[[ROW:.*]] = memref.subview %[[VIEW]][%{{.*}}, 0] [1, 128] [1, 1]
  // CHECK: memref.copy %[[ROW]], {{.*}} {was_bool_to_int8 = true}
  // CHECK: %[[SELECTED:.*]] = bufferization.to_tensor {{.*}} {index_select_simd, was_bool_to_int8 = true}
  // CHECK: %[[BYTE:.*]] = tensor.extract %[[SELECTED]][{{.*}}] : tensor<4x128xi8>
  // CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [%{{.*}}], sizes: [1], strides: [1]
  // CHECK: memref.store %[[BYTE]], %[[STAGING:[a-zA-Z0-9_]+]][
  // CHECK-NEXT: memref.copy %[[STAGING]], %[[OUT]]
  // CHECK: return
  tt.func public @bool_index_select(%address: i64, %indices: !tt.ptr<i32>, %dst: !tt.ptr<i1>) {
    %src = tt.int_to_ptr %address : i64 -> !tt.ptr<i1>
    %zero = arith.constant 0 : index
    %minus_one = arith.constant -1 : index
    %rows = arith.constant 64 : index
    %cols = arith.constant 128 : index
    %ir = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ib = tt.splat %indices : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %ir : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %index = tt.load %ip : tensor<4x!tt.ptr<i32>>
    %bytes = tt.bitcast %src : !tt.ptr<i1> -> !tt.ptr<i8>
    %value = ascend.index_select_simd %bytes, %index, 0, [%rows, %cols], [%minus_one, %zero], [-1, 128] {was_bool_to_int8 = true} : !tt.ptr<i8>, tensor<4xi32> -> tensor<4x128xi8>
    %range = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
    %offset = tt.reshape %range : tensor<512xi32> -> tensor<4x128xi32>
    %out = tt.splat %dst : !tt.ptr<i1> -> tensor<4x128x!tt.ptr<i1>>
    %ptr = tt.addptr %out, %offset : tensor<4x128x!tt.ptr<i1>>, tensor<4x128xi32>
    %byte_ptr = tt.bitcast %ptr : tensor<4x128x!tt.ptr<i1>> -> tensor<4x128x!tt.ptr<i8>>
    tt.store %byte_ptr, %value : tensor<4x128x!tt.ptr<i8>>
    tt.return
  }
}
