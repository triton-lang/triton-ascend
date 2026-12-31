// RUN: not triton-opt %s -triton-to-linalg="compile-on-910-95=true" 2>&1 | FileCheck %s
// A transposed tensor of pointers has no common scalar base in PtrAnalysis.
// CHECK: packed_bool requires a common scalar pointer base
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @transposed_pointer_base(%src: !tt.ptr<i8>) -> tensor<4x128xi1> {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %range = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>
    %base = tt.splat %bits : !tt.ptr<i1> -> tensor<512x!tt.ptr<i1>>
    %ptr = tt.addptr %base, %range : tensor<512x!tt.ptr<i1>>, tensor<512xi32>
    %rows = tt.reshape %ptr : tensor<512x!tt.ptr<i1>> -> tensor<128x4x!tt.ptr<i1>>
    %trans = tt.trans %rows {order = array<i32: 1, 0>} : tensor<128x4x!tt.ptr<i1>> -> tensor<4x128x!tt.ptr<i1>>
    %keep = tt.load %trans {packed_bool} : tensor<4x128x!tt.ptr<i1>>
    tt.return %keep : tensor<4x128xi1>
  }
}
