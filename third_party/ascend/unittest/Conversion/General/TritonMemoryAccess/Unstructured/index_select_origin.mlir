// RUN: triton-opt %s --triton-convert-memory-access --split-input-file --verify-each | FileCheck %s
// RUN: triton-opt %s --triton-memory-access --split-input-file --verify-each | FileCheck %s

// Starting at src+8, rows 1 and 3 span elements 16..23 and 32..39.
// CHECK-LABEL: tt.func public @index_select_shifted(
// CHECK: memref.reinterpret_cast {{.*}} to offset: [8], sizes: [{{.*}}, 8], strides: [8, 1]
// CHECK: memref.subview
tt.func public @index_select_shifted(%src: !tt.ptr<f32>) -> tensor<2x8xf32> {
  %zero = arith.constant 0 : index
  %ignored = arith.constant -1 : index
  %rows = arith.constant 4 : index
  %cols = arith.constant 8 : index
  %eight = arith.constant 8 : i32
  %shifted = tt.addptr %src, %eight : !tt.ptr<f32>, i32
  %indices = arith.constant dense<[1, 3]> : tensor<2xi32>
  %result = ascend.index_select_simd %shifted, %indices, 0, [%rows, %cols], [%ignored, %zero], [-1, 8] : !tt.ptr<f32>, tensor<2xi32> -> tensor<2x8xf32>
  tt.return %result : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: tt.func public @index_select_dynamic(
// CHECK: memref.reinterpret_cast {{.*}} to offset: [%[[OFF:[a-zA-Z0-9_]+]]], sizes: [{{.*}}, 8], strides: [8, 1]
// CHECK: memref.subview
tt.func public @index_select_dynamic(%src: !tt.ptr<f32>, %eight: i32) -> tensor<2x8xf32> {
  %zero = arith.constant 0 : index
  %ignored = arith.constant -1 : index
  %rows = arith.constant 4 : index
  %cols = arith.constant 8 : index
  %shifted = tt.addptr %src, %eight : !tt.ptr<f32>, i32
  %indices = arith.constant dense<[1, 3]> : tensor<2xi32>
  %result = ascend.index_select_simd %shifted, %indices, 0, [%rows, %cols], [%ignored, %zero], [-1, 8] : !tt.ptr<f32>, tensor<2xi32> -> tensor<2x8xf32>
  tt.return %result : tensor<2x8xf32>
}
