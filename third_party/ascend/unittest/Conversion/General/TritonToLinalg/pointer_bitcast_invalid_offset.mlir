// RUN: not triton-opt --triton-memory-access %s 2>&1 | FileCheck %s --implicit-check-not="warning: cannot prove"
// RUN: not triton-opt --triton-memory-access --triton-to-linalg %s 2>&1 | FileCheck %s --implicit-check-not="warning: cannot prove"

// The origin of 65 + 4*i diagnoses the large range without enumerating it.
// CHECK: unaligned-lanes:1:1: error: 'tt.bitcast' op widening pointer bitcast requires offsets divisible by 4 in source elements, but found 65
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @tensor_nondivisible_i8_to_i32(%src: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %dst: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %lanes = tt.make_range {start = 0 : i32, end = 1048576 : i32} : tensor<1048576xi32>
    %step = arith.constant dense<4> : tensor<1048576xi32>
    %start = arith.constant dense<65> : tensor<1048576xi32>
    %scaled = arith.muli %lanes, %step : tensor<1048576xi32>
    %offsets = arith.addi %scaled, %start : tensor<1048576xi32>
    %bases = tt.splat %src : !tt.ptr<i8> -> tensor<1048576x!tt.ptr<i8>>
    %before_cast = tt.addptr %bases, %offsets : tensor<1048576x!tt.ptr<i8>>, tensor<1048576xi32>
    %read = tt.bitcast %before_cast : tensor<1048576x!tt.ptr<i8>> -> tensor<1048576x!tt.ptr<i32>> loc("unaligned-lanes":1:1)
    %loaded = tt.load %read : tensor<1048576x!tt.ptr<i32>>
    %dst_bases = tt.splat %dst : !tt.ptr<i32> -> tensor<1048576x!tt.ptr<i32>>
    %write = tt.addptr %dst_bases, %lanes : tensor<1048576x!tt.ptr<i32>>, tensor<1048576xi32>
    tt.store %write, %loaded : tensor<1048576x!tt.ptr<i32>>
    tt.return
  }
}
