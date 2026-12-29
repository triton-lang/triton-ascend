// RUN: triton-opt %s --triton-convert-memory-access --verify-each 2>&1 | FileCheck %s --implicit-check-not="warning:"
// RUN: triton-opt %s --triton-memory-access --verify-each 2>&1 | FileCheck %s --implicit-check-not="warning:"

// CHECK: permute-duplicate:1:1: warning: cannot prove that all offsets
// CHECK: tt.func @permute_warning(
// --triton-memory-access and --triton-convert-memory-access should each
// warn once. The additional addptr makes ImplicitPermute inspect the cast.
tt.func @permute_warning(%src: !tt.ptr<i8>, %shift: i32) -> tensor<2xi32> {
  %i = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %p = tt.addptr %src, %shift : !tt.ptr<i8>, i32
  %wide = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32> loc("permute-duplicate":1:1)
  %s = tt.splat %wide : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
  %next = tt.addptr %s, %i : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
  %v = tt.load %next : tensor<2x!tt.ptr<i32>>
  tt.return %v : tensor<2xi32>
}
