// RUN: split-file %s %t
// RUN: triton-opt --mark-redundant-reduce-index %t/indexed.mlir | FileCheck %t/indexed.mlir --check-prefix=MARK
// RUN: triton-opt --mark-redundant-reduce-index --triton-to-linalg --canonicalize --cse %t/indexed.mlir | FileCheck %t/indexed.mlir --check-prefix=LOWER
// RUN: triton-opt --mark-redundant-reduce-index --triton-to-linalg="compile-on-910-95=true" --canonicalize --cse %t/indexed.mlir | FileCheck %t/indexed.mlir --check-prefix=LOWER
// RUN: triton-opt --mark-redundant-reduce-index %t/not_indexed.mlir | FileCheck %t/not_indexed.mlir

//--- indexed.mlir

// Explicit tie breaking with NaN-wins FP semantics exercises backend
// max_with_index lowering with redundant-index marking.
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
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %lhs, %rhs : f32
    %equal = arith.cmpf oeq, %lhs, %rhs : f32
    %lhs_isnan = arith.cmpf une, %lhs, %lhs : f32
    %rhs_isnan = arith.cmpf une, %rhs, %rhs : f32
    %not_rhs_isnan = arith.xori %rhs_isnan, %c1 : i1
    %lhs_wins_nan = arith.andi %lhs_isnan, %not_rhs_isnan : i1
    %mask_nan = arith.ori %greater, %lhs_wins_nan : i1
    %both_nan = arith.andi %lhs_isnan, %rhs_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %left = arith.cmpi slt, %li, %ri : i32
    %tie = arith.andi %equal_nan, %left : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %value = arith.select %choose, %lhs, %rhs : f32
    %index = arith.select %choose, %li, %ri : i32
    tt.reduce.return %value, %index : f32, i32
  }) : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
  return %result#0, %result#1 : f32, i32
}

// Explicit integer tie breaking exercises ArgMaxConverter directly.
// MARK-LABEL: func.func @argmax_i32
// MARK: tt.make_range {end = 16 : i32, start = 0 : i32}
// MARK: "tt.reduce"
// MARK: hivm.redundant_reduce_index
// LOWER-LABEL: func.func @argmax_i32
// LOWER: %[[MAX:.*]]:2 = linalg.reduce
// LOWER-SAME: hivm.redundant_reduce_index
// LOWER-SAME: reduce_mode = "max_with_index"
// LOWER: %[[VALUE:.*]] = tensor.extract %[[MAX]]#0[]
// LOWER: %[[INDEX:.*]] = tensor.extract %[[MAX]]#1[]
// LOWER: {{^ *return}} %[[VALUE]], %[[INDEX]] : i32, i32
func.func @argmax_i32(%values: tensor<16xi32>) -> (i32, i32) {
  %indices = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: i32, %li: i32, %rhs: i32, %ri: i32):
    %equal = arith.cmpi eq, %lhs, %rhs : i32
    %left = arith.cmpi slt, %li, %ri : i32
    %tie = arith.andi %equal, %left : i1
    %greater = arith.cmpi sgt, %lhs, %rhs : i32
    %choose = arith.ori %greater, %tie : i1
    %value = arith.select %choose, %lhs, %rhs : i32
    %index = arith.select %choose, %li, %ri : i32
    tt.reduce.return %value, %index : i32, i32
  }) : (tensor<16xi32>, tensor<16xi32>) -> (i32, i32)
  return %result#0, %result#1 : i32, i32
}

// Ordered FP argmax without explicit NaN-wins semantics must NOT be marked for
// backend reduce_with_index lowering and lowers through ordered scf.for.
// MARK-LABEL: func.func @argmax_ordered_f32
// MARK-NOT: hivm.redundant_reduce_index
// MARK: {{^ *return}}
// LOWER-LABEL: func.func @argmax_ordered_f32
// LOWER-NOT: hivm.redundant_reduce_index
// LOWER-NOT: reduce_mode
// LOWER: scf.for
// LOWER: {{^ *return}}
func.func @argmax_ordered_f32(%values: tensor<16xf32>) -> (f32, i32) {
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

// Unsigned integer source reductions fall back to ordered scf.for and must NOT
// be marked with hivm.redundant_reduce_index.
// MARK-LABEL: func.func @argmin_u64_not_marked
// MARK-NOT: hivm.redundant_reduce_index
// MARK: {{^ *return}}
// LOWER-LABEL: func.func @argmin_u64_not_marked
// LOWER-NOT: hivm.redundant_reduce_index
// LOWER-NOT: reduce_mode
// LOWER: scf.for
// LOWER: {{^ *return}}
func.func @argmin_u64_not_marked(%values: tensor<16xi64>) -> (i64, i32) {
  %indices = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: i64, %li: i32, %rhs: i64, %ri: i32):
    %equal = arith.cmpi eq, %lhs, %rhs : i64
    %left = arith.cmpi slt, %li, %ri : i32
    %tie = arith.andi %equal, %left : i1
    %less = arith.cmpi ult, %lhs, %rhs : i64
    %choose = arith.ori %less, %tie : i1
    %value = arith.select %choose, %lhs, %rhs : i64
    %index = arith.select %choose, %li, %ri : i32
    tt.reduce.return %value, %index : i64, i32
  }) : (tensor<16xi64>, tensor<16xi32>) -> (i64, i32)
  return %result#0, %result#1 : i64, i32
}

// Signed values with unsigned index tie-break remain backend-eligible and are
// marked with hivm.redundant_reduce_index.
// MARK-LABEL: func.func @argmax_s32_unsigned_idx
// MARK: "tt.reduce"
// MARK: hivm.redundant_reduce_index
// LOWER-LABEL: func.func @argmax_s32_unsigned_idx
// LOWER: %[[MAX:.*]]:2 = linalg.reduce
// LOWER-SAME: hivm.redundant_reduce_index
// LOWER-SAME: reduce_mode = "max_with_index"
// LOWER-SAME: unsigned_src = "false"
// LOWER: {{^ *return}}
func.func @argmax_s32_unsigned_idx(%values: tensor<16xi32>) -> (i32, i32) {
  %indices = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: i32, %li: i32, %rhs: i32, %ri: i32):
    %equal = arith.cmpi eq, %lhs, %rhs : i32
    %left = arith.cmpi ult, %li, %ri : i32
    %tie = arith.andi %equal, %left : i1
    %greater = arith.cmpi sgt, %lhs, %rhs : i32
    %choose = arith.ori %greater, %tie : i1
    %value = arith.select %choose, %lhs, %rhs : i32
    %index = arith.select %choose, %li, %ri : i32
    tt.reduce.return %value, %index : i32, i32
  }) : (tensor<16xi32>, tensor<16xi32>) -> (i32, i32)
  return %result#0, %result#1 : i32, i32
}

// Extent-1 reductions bypass backend reduce_with_index via direct extraction
// and must not be marked with hivm.redundant_reduce_index.
// MARK-LABEL: func.func @argmax_unit_axis_not_marked
// MARK-NOT: hivm.redundant_reduce_index
// MARK: {{^ *return}}
// LOWER-LABEL: func.func @argmax_unit_axis_not_marked
// LOWER-NOT: hivm.redundant_reduce_index
// LOWER-NOT: linalg.reduce
// LOWER: tensor.extract
// LOWER: {{^ *return}}
func.func @argmax_unit_axis_not_marked(%values: tensor<1xf32>) -> (f32, i32) {
  %indices = tt.make_range {end = 1 : i32, start = 0 : i32} : tensor<1xi32>
  %result:2 = "tt.reduce"(%values, %indices) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %li: i32, %rhs: f32, %ri: i32):
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %lhs, %rhs : f32
    %equal = arith.cmpf oeq, %lhs, %rhs : f32
    %lhs_isnan = arith.cmpf une, %lhs, %lhs : f32
    %rhs_isnan = arith.cmpf une, %rhs, %rhs : f32
    %not_rhs_isnan = arith.xori %rhs_isnan, %c1 : i1
    %lhs_wins_nan = arith.andi %lhs_isnan, %not_rhs_isnan : i1
    %mask_nan = arith.ori %greater, %lhs_wins_nan : i1
    %both_nan = arith.andi %lhs_isnan, %rhs_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %left = arith.cmpi slt, %li, %ri : i32
    %tie = arith.andi %equal_nan, %left : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %value = arith.select %choose, %lhs, %rhs : f32
    %index = arith.select %choose, %li, %ri : i32
    tt.reduce.return %value, %index : f32, i32
  }) : (tensor<1xf32>, tensor<1xi32>) -> (f32, i32)
  return %result#0, %result#1 : f32, i32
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
