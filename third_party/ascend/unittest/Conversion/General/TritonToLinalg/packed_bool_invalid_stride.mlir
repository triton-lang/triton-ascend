// RUN: not triton-opt %s -triton-to-linalg="compile-on-910-95=true" 2>&1 | FileCheck %s
// CHECK: packed_bool prefix strides must be byte aligned
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @invalid_bit_pitch(%src: !tt.ptr<i8>) -> tensor<4x128xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %rows = arith.constant 4 : i64
    %cols = arith.constant 128 : i64
    %bad_stride = arith.constant 127 : i64
    %ptr = tt.make_tensor_ptr %bits, [%rows, %cols], [%bad_stride, %one], [%zero, %zero] {order = array<i32: 1, 0>} : <tensor<4x128xi1>>
    %keep = tt.load %ptr {packed_bool} : !tt.ptr<tensor<4x128xi1>>
    tt.return %keep : tensor<4x128xi1>
  }
}
