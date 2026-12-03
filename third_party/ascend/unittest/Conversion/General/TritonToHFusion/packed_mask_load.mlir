// RUN: triton-opt %s -triton-expand-packed-mask-load -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: @block_pointer
// CHECK: %[[BYTES:.*]] = tt.load %arg0 {{.*}} : !tt.ptr<tensor<32x16xi8>>
// CHECK: %[[BITS:.*]] = hfusion.packed_mask_view %[[BYTES]] : tensor<32x16xi8> -> tensor<32x128xi1>
// CHECK: tt.return %[[BITS]] : tensor<32x128xi1>
tt.func @block_pointer(%arg0: !tt.ptr<tensor<32x16xi8>>) -> tensor<32x128xi1> {
  %bits = "ascend.load_packed_mask"(%arg0) <{boundaryCheck = array<i32: 0, 1>, cache = 1 : i32, evict = 1 : i32, isVolatile = true, operandSegmentSizes = array<i32: 1, 0, 0>, padding = 1 : i32}> : (!tt.ptr<tensor<32x16xi8>>) -> tensor<32x128xi1>
  tt.return %bits : tensor<32x128xi1>
}

// -----

// CHECK-LABEL: @masked_pointer
// CHECK: %[[BYTES:.*]] = tt.load %arg0, %arg1, %{{.*}} : tensor<32x32x!tt.ptr<i8>>
// CHECK: hfusion.packed_mask_view %[[BYTES]] : tensor<32x32xi8> -> tensor<32x256xi1>
tt.func @masked_pointer(%arg0: tensor<32x32x!tt.ptr<i8>>, %arg1: tensor<32x32xi1>) -> tensor<32x256xi1> {
  %zero = arith.constant dense<0> : tensor<32x32xi8>
  %bits = "ascend.load_packed_mask"(%arg0, %arg1, %zero) <{boundaryCheck = array<i32>, cache = 1 : i32, evict = 1 : i32, isVolatile = false, operandSegmentSizes = array<i32: 1, 1, 1>}> : (tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi1>, tensor<32x32xi8>) -> tensor<32x256xi1>
  tt.return %bits : tensor<32x256xi1>
}

// -----

// CHECK-LABEL: @rank_one
// CHECK: tt.load %arg0
// CHECK: hfusion.packed_mask_view {{.*}} : tensor<16xi8> -> tensor<128xi1>
tt.func @rank_one(%arg0: !tt.ptr<tensor<16xi8>>) -> tensor<128xi1> {
  %bits = "ascend.load_packed_mask"(%arg0) <{boundaryCheck = array<i32>, cache = 1 : i32, evict = 1 : i32, isVolatile = false, operandSegmentSizes = array<i32: 1, 0, 0>}> : (!tt.ptr<tensor<16xi8>>) -> tensor<128xi1>
  tt.return %bits : tensor<128xi1>
}

// -----

// CHECK-LABEL: @rank_three
// CHECK: tt.load %arg0
// CHECK: hfusion.packed_mask_view {{.*}} : tensor<2x4x16xi8> -> tensor<2x4x128xi1>
tt.func @rank_three(%arg0: !tt.ptr<tensor<2x4x16xi8>>) -> tensor<2x4x128xi1> {
  %bits = "ascend.load_packed_mask"(%arg0) <{boundaryCheck = array<i32>, cache = 1 : i32, evict = 1 : i32, isVolatile = false, operandSegmentSizes = array<i32: 1, 0, 0>}> : (!tt.ptr<tensor<2x4x16xi8>>) -> tensor<2x4x128xi1>
  tt.return %bits : tensor<2x4x128xi1>
}

// -----

// CHECK-LABEL: @rank_four
// CHECK: tt.load %arg0
// CHECK: hfusion.packed_mask_view {{.*}} : tensor<2x2x4x32xi8> -> tensor<2x2x4x256xi1>
tt.func @rank_four(%arg0: !tt.ptr<tensor<2x2x4x32xi8>>) -> tensor<2x2x4x256xi1> {
  %bits = "ascend.load_packed_mask"(%arg0) <{boundaryCheck = array<i32>, cache = 1 : i32, evict = 1 : i32, isVolatile = false, operandSegmentSizes = array<i32: 1, 0, 0>}> : (!tt.ptr<tensor<2x2x4x32xi8>>) -> tensor<2x2x4x256xi1>
  tt.return %bits : tensor<2x2x4x256xi1>
}

// -----

// CHECK-LABEL: @masked_rank_three
// CHECK: tt.load %arg0, %arg1,
// CHECK: hfusion.packed_mask_view {{.*}} : tensor<2x4x16xi8> -> tensor<2x4x128xi1>
tt.func @masked_rank_three(%arg0: tensor<2x4x16x!tt.ptr<i8>>, %arg1: tensor<2x4x16xi1>) -> tensor<2x4x128xi1> {
  %zero = arith.constant dense<0> : tensor<2x4x16xi8>
  %bits = "ascend.load_packed_mask"(%arg0, %arg1, %zero) <{boundaryCheck = array<i32>, cache = 1 : i32, evict = 1 : i32, isVolatile = false, operandSegmentSizes = array<i32: 1, 1, 1>}> : (tensor<2x4x16x!tt.ptr<i8>>, tensor<2x4x16xi1>, tensor<2x4x16xi8>) -> tensor<2x4x128xi1>
  tt.return %bits : tensor<2x4x128xi1>
}

// -----

tt.func @invalid_scalar(%arg0: !tt.ptr<tensor<i8>>) -> tensor<i1> {
  // expected-error @+1 {{requires a static nonempty-rank i8 pointer tile}}
  %bits = "ascend.load_packed_mask"(%arg0) <{boundaryCheck = array<i32>, cache = 1 : i32, evict = 1 : i32, isVolatile = false, operandSegmentSizes = array<i32: 1, 0, 0>}> : (!tt.ptr<tensor<i8>>) -> tensor<i1>
  tt.return %bits : tensor<i1>
}
