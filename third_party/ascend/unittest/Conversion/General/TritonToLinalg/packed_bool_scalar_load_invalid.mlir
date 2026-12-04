// RUN: not triton-opt %s -triton-to-linalg="compile-on-910-95=true" 2>&1 | FileCheck %s
// CHECK: packed_bool requires a static nonempty-rank i1 tile with a byte-multiple last dimension
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func public @invalid_scalar_packed_load(%src: !tt.ptr<i8>) -> i1 {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %keep = tt.load %bits {packed_bool} : !tt.ptr<i1>
    tt.return %keep : i1
  }
}
