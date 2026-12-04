// RUN: not triton-opt %s -normalize-packed-bool-pointer-joins -triton-to-linalg="compile-on-910-95=true" -split-input-file 2>&1 | FileCheck %s

// CHECK: packed_bool cannot merge packed and ordinary pointer storage
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func @mixed_select(%src: !tt.ptr<i8>, %ordinary: !tt.ptr<i1>, %choose: i1) {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %selected = arith.select %choose, %bits, %ordinary : !tt.ptr<i1>
    tt.return
  }
}

// -----

// CHECK: packed_bool cannot merge packed and ordinary pointer storage
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  tt.func @mixed_if(%src: !tt.ptr<i8>, %ordinary: !tt.ptr<i1>, %choose: i1) {
    %bits = tt.bitcast %src : !tt.ptr<i8> -> !tt.ptr<i1>
    annotation.mark %bits {packed_bool} : !tt.ptr<i1>
    %selected = scf.if %choose -> !tt.ptr<i1> {
      scf.yield %bits : !tt.ptr<i1>
    } else {
      scf.yield %ordinary : !tt.ptr<i1>
    }
    tt.return
  }
}
