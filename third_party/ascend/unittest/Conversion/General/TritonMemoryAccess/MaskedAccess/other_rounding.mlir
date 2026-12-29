// RUN: triton-opt %s --triton-convert-memory-access --verify-each | FileCheck %s
// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s

// For 1+2^-11 and n=0 the inactive lanes are respectively 1+2^-10 and 1.
// CHECK-LABEL: tt.func public @other_rounding(
// CHECK-DAG: arith.truncf %{{.*}} upward : f32 to f16
// CHECK-DAG: arith.truncf %{{.*}} downward : f32 to f16
tt.func public @other_rounding(%src: !tt.ptr<f16>, %n: i32, %f: f32) -> (tensor<8xf16>, tensor<8xf16>) {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %limits = tt.splat %n : i32 -> tensor<8xi32>
  %mask = arith.cmpi slt, %i, %limits : tensor<8xi32>
  %base = tt.splat %src : !tt.ptr<f16> -> tensor<8x!tt.ptr<f16>>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f16>>, tensor<8xi32>
  %v = tt.splat %f : f32 -> tensor<8xf32>
  %up = arith.truncf %v upward : tensor<8xf32> to tensor<8xf16>
  %down = arith.truncf %v downward : tensor<8xf32> to tensor<8xf16>
  %a = tt.load %ptr, %mask, %up : tensor<8x!tt.ptr<f16>>
  %b = tt.load %ptr, %mask, %down : tensor<8x!tt.ptr<f16>>
  tt.return %a, %b : tensor<8xf16>, tensor<8xf16>
}
