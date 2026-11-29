// RUN: not triton-opt --triton-to-unstructure %s 2>&1 | FileCheck %s
// RUN: not triton-opt --triton-to-linalg %s 2>&1 | FileCheck %s

// The byte displacement 65 + 4*i cannot be expressed in i32 elements.
// CHECK: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 65
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @tensor_nondivisible_i8_to_i32(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %dst: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %lanes = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %step = arith.constant dense<4> : tensor<32xi32>
    %start = arith.constant dense<65> : tensor<32xi32>
    %scaled = arith.muli %lanes, %step : tensor<32xi32>
    %offsets = arith.addi %scaled, %start : tensor<32xi32>
    %bases = tt.splat %src : !tt.ptr<i8> -> tensor<32x!tt.ptr<i8>>
    %before_cast = tt.addptr %bases, %offsets : tensor<32x!tt.ptr<i8>>, tensor<32xi32>
    %read = tt.bitcast %before_cast : tensor<32x!tt.ptr<i8>> -> tensor<32x!tt.ptr<i32>>
    %loaded = tt.load %read : tensor<32x!tt.ptr<i32>>
    %dst_bases = tt.splat %dst : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
    %write = tt.addptr %dst_bases, %lanes : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
    tt.store %write, %loaded : tensor<32x!tt.ptr<i32>>
    tt.return
  }
}
