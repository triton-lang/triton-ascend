// RUN: triton-opt --triton-to-linalg="named-ops=True" --split-input-file %s | FileCheck %s

// A real index input must be forwarded to BiShengIR: it is marked so that the
// index channel of the reduction is not regenerated from the reduction
// position.
// CHECK-LABEL: func.func @user_index_is_marked
// CHECK: annotation.mark %{{.*}} {UseIndexInput} : tensor<64xi32>
// CHECK: linalg.reduce ins(%{{.*}}, %{{.*}} : tensor<64xi32>, tensor<64xi32>)
func.func @user_index_is_marked(%x: tensor<64xi32>, %indices: tensor<64xi32>) -> (i32, i32) {
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i32
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<64xi32>, tensor<64xi32>) -> (i32, i32)
  return %r#0, %r#1 : i32, i32
}

// -----

// The index built by `tl.argmax` is the zero-based arange, i.e. the position
// inside the reduced dimension, so it must not be marked and BiShengIR stays
// free to regenerate it.
// CHECK-LABEL: func.func @synthesized_index_is_not_marked
// CHECK-NOT: annotation.mark
// CHECK: linalg.reduce
func.func @synthesized_index_is_not_marked(%x: tensor<64xi32>) -> (i32, i32) {
  %idx = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i32
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<64xi32>, tensor<64xi32>) -> (i32, i32)
  return %r#0, %r#1 : i32, i32
}

// -----

// An index that only differs by a non-zero start is not the trivial row-major
// index, so it is marked as well.
// CHECK-LABEL: func.func @shifted_arange_index_is_marked
// CHECK: annotation.mark %{{.*}} {UseIndexInput} : tensor<64xi32>
// CHECK: linalg.reduce
func.func @shifted_arange_index_is_marked(%x: tensor<64xi32>) -> (i32, i32) {
  %idx = tt.make_range {end = 128 : i32, start = 64 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i32
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<64xi32>, tensor<64xi32>) -> (i32, i32)
  return %r#0, %r#1 : i32, i32
}
