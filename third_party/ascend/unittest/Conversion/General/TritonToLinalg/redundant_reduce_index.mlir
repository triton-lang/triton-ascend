// RUN: split-file %s %t
// RUN: triton-opt --mark-redundant-reduce-index %t/indexed.mlir | FileCheck %t/indexed.mlir --check-prefix=MARK
// RUN: triton-opt --mark-redundant-reduce-index --triton-to-linalg --canonicalize --cse %t/indexed.mlir | FileCheck %t/indexed.mlir --check-prefix=LOWER
// RUN: triton-opt --mark-redundant-reduce-index --triton-to-linalg="compile-on-910-95=true" --canonicalize --cse %t/indexed.mlir | FileCheck %t/indexed.mlir --check-prefix=LOWER
// RUN: triton-opt --mark-redundant-reduce-index %t/not_indexed.mlir | FileCheck %t/not_indexed.mlir

//--- indexed.mlir

// Explicit tie breaking exercises ArgMaxConverter.
// MARK-LABEL: func.func @argmax
// MARK: tt.make_range {end = 16 : i32, start = 0 : i32}
// MARK: "tt.reduce"
// MARK: hivm.redundant_reduce_index
// LOWER-LABEL: func.func @argmax
// LOWER: %[[MAX:.*]]:2 = linalg.reduce
// LOWER-SAME: hivm.redundant_reduce_index
// LOWER-SAME: reduce_mode = "max_with_index"
// LOWER: %[[VALUE:.*]] = tensor.extract %[[MAX]]#0[]
// LOWER: %[[INDEX:.*]] = tensor.extract %[[MAX]]#1[]
// LOWER: {{^ *return}} %[[VALUE]], %[[INDEX]] : f32, i32
func.func @argmax(%values: tensor<16xf32>) -> (f32, i32) {
  %indices = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %li: i32, %rhs: f32, %ri: i32):
    %equal = arith.cmpf oeq, %lhs, %rhs : f32
    %left = arith.cmpi slt, %li, %ri : i32
    %tie = arith.andi %equal, %left : i1
    %greater = arith.cmpf ogt, %lhs, %rhs : f32
    %choose = arith.ori %greater, %tie : i1
    %value = arith.select %choose, %lhs, %rhs : f32
    %index = arith.select %choose, %li, %ri : i32
    tt.reduce.return %value, %index : f32, i32
  }) : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
  return %result#0, %result#1 : f32, i32
}

// A simple comparison exercises the extended ReduceConverter path.
// MARK-LABEL: func.func @argmin
// MARK: "tt.reduce"
// MARK: hivm.redundant_reduce_index
// LOWER-LABEL: func.func @argmin
// LOWER: %[[MIN:.*]]:2 = linalg.reduce
// LOWER-SAME: hivm.redundant_reduce_index
// LOWER-SAME: reduce_mode = "min_with_index"
// LOWER: %[[VALUE:.*]] = tensor.extract %[[MIN]]#0[]
// LOWER: %[[INDEX:.*]] = tensor.extract %[[MIN]]#1[]
// LOWER: {{^ *return}} %[[VALUE]], %[[INDEX]] : i32, i32
func.func @argmin(%values: tensor<16xi32>) -> (i32, i32) {
  %indices = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: i32, %li: i32, %rhs: i32, %ri: i32):
    %less = arith.cmpi slt, %lhs, %rhs : i32
    %value = arith.select %less, %lhs, %rhs : i32
    %index = arith.select %less, %li, %ri : i32
    tt.reduce.return %value, %index : i32, i32
  }) : (tensor<16xi32>, tensor<16xi32>) -> (i32, i32)
  return %result#0, %result#1 : i32, i32
}

// MARK-LABEL: func.func @nonzero_start
// MARK-NOT: hivm.redundant_reduce_index
// MARK: {{^ *return}}
// LOWER-LABEL: func.func @nonzero_start
// LOWER-NOT: hivm.redundant_reduce_index
// LOWER: {{^ *return}}
func.func @nonzero_start(%values: tensor<16xf32>) -> (f32, i32) {
  %indices = tt.make_range {end = 32 : i32, start = 16 : i32} : tensor<16xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %li: i32, %rhs: f32, %ri: i32):
    %greater = arith.cmpf ogt, %lhs, %rhs : f32
    %value = arith.select %greater, %lhs, %rhs : f32
    %index = arith.select %greater, %li, %ri : i32
    tt.reduce.return %value, %index : f32, i32
  }) : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
  return %result#0, %result#1 : f32, i32
}

// Only rank-one index inputs are in scope, even for a broadcasted range.
// MARK-LABEL: func.func @broadcast_index
// MARK-NOT: hivm.redundant_reduce_index
// MARK: {{^ *return}}
// LOWER-LABEL: func.func @broadcast_index
// LOWER-NOT: hivm.redundant_reduce_index
// LOWER: {{^ *return}}
func.func @broadcast_index(%values: tensor<2x16xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %expanded = tt.expand_dims %range {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %indices = tt.broadcast %expanded : tensor<1x16xi32> -> tensor<2x16xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 1 : i32}> ({
  ^bb0(%lhs: f32, %li: i32, %rhs: f32, %ri: i32):
    %greater = arith.cmpf ogt, %lhs, %rhs : f32
    %value = arith.select %greater, %lhs, %rhs : f32
    %index = arith.select %greater, %li, %ri : i32
    tt.reduce.return %value, %index : f32, i32
  }) : (tensor<2x16xf32>, tensor<2x16xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %result#0, %result#1 : tensor<2xf32>, tensor<2xi32>
}

// MARK-LABEL: func.func @external_index
// MARK-NOT: hivm.redundant_reduce_index
// MARK: {{^ *return}}
// LOWER-LABEL: func.func @external_index
// LOWER-NOT: hivm.redundant_reduce_index
// LOWER: {{^ *return}}
func.func @external_index(%values: tensor<16xf32>, %indices: tensor<16xi32>) -> (f32, i32) {
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %li: i32, %rhs: f32, %ri: i32):
    %greater = arith.cmpf ogt, %lhs, %rhs : f32
    %value = arith.select %greater, %lhs, %rhs : f32
    %index = arith.select %greater, %li, %ri : i32
    tt.reduce.return %value, %index : f32, i32
  }) : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
  return %result#0, %result#1 : f32, i32
}

// MARK-LABEL: func.func @transformed_index
// MARK-NOT: hivm.redundant_reduce_index
// MARK: {{^ *return}}
// LOWER-LABEL: func.func @transformed_index
// LOWER-NOT: hivm.redundant_reduce_index
// LOWER: {{^ *return}}
func.func @transformed_index(%values: tensor<16xf32>, %offset: tensor<16xi32>) -> (f32, i32) {
  %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %indices = arith.addi %range, %offset : tensor<16xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %li: i32, %rhs: f32, %ri: i32):
    %greater = arith.cmpf ogt, %lhs, %rhs : f32
    %value = arith.select %greater, %lhs, %rhs : f32
    %index = arith.select %greater, %li, %ri : i32
    tt.reduce.return %value, %index : f32, i32
  }) : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
  return %result#0, %result#1 : f32, i32
}

//--- not_indexed.mlir

// A range reduced as data is not an index input.
// CHECK-LABEL: func.func @sum_range
// CHECK-NOT: hivm.redundant_reduce_index
// CHECK: {{^ *return}}
func.func @sum_range() -> i32 {
  %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %result = "tt.reduce"(%range) <{axis = 0 : i32}> ({
  ^bb0(%lhs: i32, %rhs: i32):
    %sum = arith.addi %lhs, %rhs : i32
    tt.reduce.return %sum : i32
  }) : (tensor<16xi32>) -> i32
  return %result : i32
}

// Two operands alone do not imply an indexed reduction.
// CHECK-LABEL: func.func @pair_sum
// CHECK-NOT: hivm.redundant_reduce_index
// CHECK: {{^ *return}}
func.func @pair_sum(%values: tensor<16xf32>) -> (f32, i32) {
  %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %result:2 = "tt.reduce"(%values, %range) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %li: i32, %rhs: f32, %ri: i32):
    %value = arith.addf %lhs, %rhs : f32
    %sum = arith.addi %li, %ri : i32
    tt.reduce.return %value, %sum : f32, i32
  }) : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
  return %result#0, %result#1 : f32, i32
}
