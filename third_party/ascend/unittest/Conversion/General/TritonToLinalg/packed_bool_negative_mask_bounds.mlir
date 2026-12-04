// RUN: triton-opt %s -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s
// RUN: triton-opt %s -triton-to-unstructure="compile-on-910-95=true compile-mode=simd" -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s
// RUN: triton-opt %s -triton-control-flow-opt -triton-to-unstructure="compile-on-910-95=true compile-mode=simd" -triton-to-linalg="compile-on-910-95=true" -verify-each -split-input-file | FileCheck %s

// Signed greater-or-equal bounds are intersected with the range by mask
// analysis. This remains a prefix load with an upper tail mask.
// CHECK-LABEL: func.func @packed_negative_column_bound
// CHECK: memref.copy
// CHECK: %[[BYTE:.*]] = memref.load %[[BUF:[a-zA-Z0-9_]+]][%c6]
// CHECK: %[[MASKED:.*]] = arith.andi %[[BYTE]], %c3_i8 : i8
// CHECK: memref.store %[[MASKED]], %[[BUF]][%c6]
// CHECK: bufferization.to_tensor
// CHECK-NOT: packed_bool_disable_subblock
// CHECK-NOT: disableDCache
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_negative_column_bound(%src: !tt.ptr<i8>) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %lower = arith.constant dense<-3> : tensor<64xi32>
    %upper = arith.constant dense<50> : tensor<64xi32>
    %after = arith.cmpi sge, %range, %lower : tensor<64xi32>
    %before = arith.cmpi slt, %range, %upper : tensor<64xi32>
    %valid = arith.andi %after, %before : tensor<64xi1>
    %other = arith.constant dense<false> : tensor<64xi1>
    %keep = tt.load %ptr, %valid, %other {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// Equality can retain a negative raw offset. Its intersection with the tile
// is empty; do not dispatch it to the raw-prefix-only lowering.
// CHECK-LABEL: func.func @packed_negative_equal_bound
// CHECK-NOT: memref.copy
// CHECK: linalg.fill
// CHECK-NOT: memref.copy
// CHECK: bufferization.to_tensor
// CHECK-NOT: memref.copy
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_negative_equal_bound(%src: !tt.ptr<i8>) -> tensor<64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<64x!tt.ptr<i1>>, tensor<64xi32>
    %index = arith.constant dense<-3> : tensor<64xi32>
    %valid = arith.cmpi eq, %range, %index : tensor<64xi32>
    %other = arith.constant dense<false> : tensor<64xi1>
    %keep = tt.load %ptr, %valid, %other {packed_bool} : tensor<64x!tt.ptr<i1>>
    tt.return %keep : tensor<64xi1>
  }
}

// -----

// A negative equality offset on a prefix axis also yields an empty rectangle.
// CHECK-LABEL: func.func @packed_negative_row_equal_bound
// CHECK-NOT: memref.copy
// CHECK: linalg.fill
// CHECK-NOT: memref.copy
// CHECK: bufferization.to_tensor
// CHECK-NOT: memref.copy
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @packed_negative_row_equal_bound(%src: !tt.ptr<i8>) -> tensor<4x64xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %c = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %r1 = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %c0 = tt.expand_dims %c {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %rows = tt.broadcast %r1 : tensor<4x1xi32> -> tensor<4x64xi32>
    %cols = tt.broadcast %c0 : tensor<1x64xi32> -> tensor<4x64xi32>
    %stride = arith.constant dense<64> : tensor<4x64xi32>
    %row_offset = arith.muli %rows, %stride : tensor<4x64xi32>
    %offset = arith.addi %row_offset, %cols : tensor<4x64xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<4x64x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %offset : tensor<4x64x!tt.ptr<i1>>, tensor<4x64xi32>
    %row_index = arith.constant dense<-1> : tensor<4xi32>
    %col_upper = arith.constant dense<50> : tensor<64xi32>
    %row_equal = arith.cmpi eq, %r, %row_index : tensor<4xi32>
    %col_before = arith.cmpi slt, %c, %col_upper : tensor<64xi32>
    %row_mask = tt.expand_dims %row_equal {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %col_mask = tt.expand_dims %col_before {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
    %row_valid = tt.broadcast %row_mask : tensor<4x1xi1> -> tensor<4x64xi1>
    %col_valid = tt.broadcast %col_mask : tensor<1x64xi1> -> tensor<4x64xi1>
    %valid = arith.andi %row_valid, %col_valid : tensor<4x64xi1>
    %other = arith.constant dense<false> : tensor<4x64xi1>
    %keep = tt.load %ptr, %valid, %other {packed_bool} : tensor<4x64x!tt.ptr<i1>>
    tt.return %keep : tensor<4x64xi1>
  }
}
