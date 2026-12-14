// RUN: triton-opt --triton-to-linalg="named-ops=True" --split-input-file %s | FileCheck %s

// Folding sum(logits * one_hot) into the max_with_index value is only sound
// when:
//   1. Both the multiply and sum reduction carry fastmath<nnan,ninf,nsz> and
//      a +/-0.0 initializer (strict IEEE 754 evaluates NaN/±inf * 0.0 = NaN
//      and strict addf uses -0.0 initialization, which can differ in sign of
//      zero on [-0.0, +0.0]).
//   2. Either logits are unmasked or a statically proven -inf mask leaves at
//      least one unmasked lane in every reduced slice (preventing an
//      all-masked row from returning -inf instead of the tie-break lane's
//      original logit).
//   3. The reduced and compared index tensors trace 1-to-1 to a unique
//      tt.make_range along the reduced dimension without duplication.
//   4. The winning-index operand broadcasts max_with_index#1 strictly along
//      the reduced dimension while preserving every retained coordinate (e.g.
//      axis-0 vs axis-1 expansion on square tensors must NOT fold).

// Positive 1: unmasked logits with fastmath<nnan,ninf,nsz> and unique range
// folds the one-hot gather into max_with_index#0.
module {
  func.func @fold_one_hot_gather_fastmath_unmasked(%logits: tensor<2x4xf32>) -> tensor<2x1xf32> {
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %max:2 = "tt.reduce"(%logits, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x4xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x4xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x4xi1> to tensor<2x4xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x4xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @fold_one_hot_gather_fastmath_unmasked
// CHECK: %[[MAX:.*]]:2 = linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-NOT: arith.uitofp
// CHECK-NOT: arith.mulf
// CHECK-NOT: arith.cmpi eq
// CHECK-NOT: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]
// CHECK: tensor.expand_shape %[[MAX]]#0 {{\[\[}}0, 1{{\]\]}} output_shape [2, 1]

// -----

// Positive 2: static -inf mask proven to leave an unmasked lane in every row
// plus fastmath<nnan,ninf,nsz> safely folds the one-hot gather.
module {
  func.func @fold_one_hot_gather_fastmath_static_mask(%logits: tensor<2x4xf32>) -> tensor<2x1xf32> {
    %mask = arith.constant dense<[[true, false, true, true], [false, true, false, true]]> : tensor<2x4xi1>
    %neg_inf = arith.constant dense<0xFF800000> : tensor<2x4xf32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %masked = arith.select %mask, %logits, %neg_inf : tensor<2x4xi1>, tensor<2x4xf32>
    %max:2 = "tt.reduce"(%masked, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x4xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x4xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x4xi1> to tensor<2x4xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x4xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @fold_one_hot_gather_fastmath_static_mask
// CHECK: %[[MAX:.*]]:2 = linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-NOT: arith.uitofp
// CHECK-NOT: arith.mulf
// CHECK-NOT: arith.cmpi eq
// CHECK-NOT: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]
// CHECK: tensor.expand_shape %[[MAX]]#0 {{\[\[}}0, 1{{\]\]}} output_shape [2, 1]

// -----

// Negative 1: dynamic mask with -inf fill and strict IEEE arithmetic must keep
// the one-hot gather so all-masked rows return the original tie-break logit
// and masked NaNs still propagate NaN through NaN * 0.0.
module {
  func.func @no_fold_with_dynamic_mask_neg_inf_fill(%logits: tensor<2x4xf32>, %mask: tensor<2x4xi1>) -> tensor<2x1xf32> {
    %neg_inf = arith.constant dense<0xFF800000> : tensor<2x4xf32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %masked = arith.select %mask, %logits, %neg_inf : tensor<2x4xi1>, tensor<2x4xf32>
    %max:2 = "tt.reduce"(%masked, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x4xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x4xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x4xi1> to tensor<2x4xf32>
    %selected = arith.mulf %logits, %one_hot_f32 : tensor<2x4xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_with_dynamic_mask_neg_inf_fill
// CHECK: linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// Negative 2: reordered NaN-aware comparison (index slt before value ogt/oeq)
// accepted by the dataflow matcher must likewise preserve the one-hot gather
// under a dynamic mask.
module {
  func.func @no_fold_with_dynamic_mask_reordered_cmp(%logits: tensor<2x4xf32>, %mask: tensor<2x4xi1>) -> tensor<2x1xf32> {
    %neg_inf = arith.constant dense<0xFF800000> : tensor<2x4xf32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %masked = arith.select %mask, %logits, %neg_inf : tensor<2x4xi1>, tensor<2x4xf32>
    %max:2 = "tt.reduce"(%masked, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x4xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x4xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x4xi1> to tensor<2x4xf32>
    %selected = arith.mulf %logits, %one_hot_f32 : tensor<2x4xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_with_dynamic_mask_reordered_cmp
// CHECK: linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// Negative 3: unmasked logits under strict IEEE arithmetic (no fastmath flags)
// must NOT fold because nonfinite non-winning lanes produce NaN via x * 0.0
// and [-0.0, +0.0] yields +0.0 from the sum vs -0.0 from max_with_index.
module {
  func.func @no_fold_strict_unmasked(%logits: tensor<2x4xf32>) -> tensor<2x1xf32> {
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %max:2 = "tt.reduce"(%logits, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x4xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x4xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x4xi1> to tensor<2x4xf32>
    %selected = arith.mulf %logits, %one_hot_f32 : tensor<2x4xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_strict_unmasked
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// Negative 4: static mask containing an all-masked row must NOT fold even with
// fastmath<nnan,ninf,nsz>.
module {
  func.func @no_fold_with_all_masked_static_mask(%logits: tensor<2x4xf32>) -> tensor<2x1xf32> {
    %mask = arith.constant dense<[[true, true, true, true], [false, false, false, false]]> : tensor<2x4xi1>
    %neg_inf = arith.constant dense<0xFF800000> : tensor<2x4xf32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %masked = arith.select %mask, %logits, %neg_inf : tensor<2x4xi1>, tensor<2x4xf32>
    %max:2 = "tt.reduce"(%masked, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x4xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x4xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x4xi1> to tensor<2x4xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x4xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_with_all_masked_static_mask
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// Negative 5: a finite fill (0.0) can win the argmax (issue #2585): keep the
// one-hot gather even with fastmath<nnan,ninf,nsz>.
module {
  func.func @no_fold_with_zero_fill(%logits: tensor<2x4xf32>, %mask: tensor<2x4xi1>) -> tensor<2x1xf32> {
    %zero = arith.constant dense<0.000000e+00> : tensor<2x4xf32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %masked = arith.select %mask, %logits, %zero : tensor<2x4xi1>, tensor<2x4xf32>
    %max:2 = "tt.reduce"(%masked, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x4xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x4xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x4xi1> to tensor<2x4xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x4xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_with_zero_fill
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// Negative 6: a duplicated index maps several lanes to the same one-hot bit,
// so the gather sums multiple logits instead of returning only the max.
module {
  func.func @no_fold_with_duplicated_index(%logits: tensor<2x4xf32>) -> tensor<2x1xf32> {
    %c2 = arith.constant dense<2> : tensor<2x4xi32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %range = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %indices = arith.remsi %range, %c2 : tensor<2x4xi32>
    %max:2 = "tt.reduce"(%logits, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x4xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x4xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x4xi1> to tensor<2x4xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x4xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x4xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_with_duplicated_index
// CHECK: arith.remsi
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// Positive 3: square tensor<2x2xf32> axis-1 argmax with aligned axis-1
// winning-index expansion safely folds under fastmath<nnan,ninf,nsz>.
module {
  func.func @fold_one_hot_gather_fastmath_square_aligned(%logits: tensor<2x2xf32>) -> tensor<2x1xf32> {
    %arange = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x2xi32> -> tensor<2x2xi32>
    %max:2 = "tt.reduce"(%logits, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x2xf32>, tensor<2x2xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<2x1xi32> -> tensor<2x2xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x2xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x2xi1> to tensor<2x2xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x2xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @fold_one_hot_gather_fastmath_square_aligned
// CHECK: %[[MAX:.*]]:2 = linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-NOT: arith.uitofp
// CHECK-NOT: arith.mulf
// CHECK-NOT: arith.cmpi eq
// CHECK-NOT: linalg.reduce ins(%{{.*}} : tensor<2x2xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]
// CHECK: tensor.expand_shape %[[MAX]]#0 {{\[\[}}0, 1{{\]\]}} output_shape [2, 1]

// -----

// Negative 7: square tensor<2x2xf32> axis-1 argmax where max#1 is expanded
// along axis 0 instead of axis 1 broadcasts across rows rather than columns,
// so one_hot[i, j] = (max#1[j] == j), NOT (max#1[i] == j); must NOT fold.
module {
  func.func @no_fold_square_misaligned_winner_brc(%logits: tensor<2x2xf32>) -> tensor<2x1xf32> {
    %arange = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x2xi32> -> tensor<2x2xi32>
    %max:2 = "tt.reduce"(%logits, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x2xf32>, tensor<2x2xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<1x2xi32> -> tensor<2x2xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x2xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x2xi1> to tensor<2x2xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x2xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_square_misaligned_winner_brc
// CHECK: linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x2xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// Negative 8: same misaligned axis-0 winning-index broadcast with swapped
// arith.cmpi eq operands (%indices on LHS, %broadcasted_index on RHS).
module {
  func.func @no_fold_square_misaligned_winner_brc_swapped_eq(%logits: tensor<2x2xf32>) -> tensor<2x1xf32> {
    %arange = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x2xi32> -> tensor<2x2xi32>
    %max:2 = "tt.reduce"(%logits, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x2xf32>, tensor<2x2xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<1x2xi32> -> tensor<2x2xi32>
    %one_hot = arith.cmpi eq, %indices, %broadcasted_index : tensor<2x2xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x2xi1> to tensor<2x2xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x2xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_square_misaligned_winner_brc_swapped_eq
// CHECK: linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x2xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// Negative 9: same misaligned axis-0 winning-index broadcast with reordered
// NaN-aware predicate accepted by the dataflow matcher.
module {
  func.func @no_fold_square_misaligned_winner_brc_reordered_cmp(%logits: tensor<2x2xf32>) -> tensor<2x1xf32> {
    %arange = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x2xi32> -> tensor<2x2xi32>
    %max:2 = "tt.reduce"(%logits, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %c1 = arith.constant true
      %index_lt = arith.cmpi slt, %in_index, %init_index : i32
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %is_equal = arith.cmpf oeq, %in, %init : f32
      %in_isnan = arith.cmpf une, %in, %in : f32
      %init_isnan = arith.cmpf une, %init, %init : f32
      %not_init_isnan = arith.xori %init_isnan, %c1 : i1
      %in_wins_nan = arith.andi %in_isnan, %not_init_isnan : i1
      %mask_nan = arith.ori %is_greater, %in_wins_nan : i1
      %both_nan = arith.andi %in_isnan, %init_isnan : i1
      %equal_nan = arith.ori %is_equal, %both_nan : i1
      %tie = arith.andi %equal_nan, %index_lt : i1
      %choose = arith.ori %mask_nan, %tie : i1
      %new_value = arith.select %choose, %in, %init : f32
      %new_index = arith.select %choose, %in_index, %init_index : i32
      tt.reduce.return %new_value, %new_index : f32, i32
    }) : (tensor<2x2xf32>, tensor<2x2xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    %expanded_index = tt.expand_dims %max#1 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %broadcasted_index = tt.broadcast %expanded_index : tensor<1x2xi32> -> tensor<2x2xi32>
    %one_hot = arith.cmpi eq, %broadcasted_index, %indices : tensor<2x2xi32>
    %one_hot_f32 = arith.uitofp %one_hot : tensor<2x2xi1> to tensor<2x2xf32>
    %selected = arith.mulf %logits, %one_hot_f32 fastmath<nnan,ninf,nsz> : tensor<2x2xf32>
    %sum = "tt.reduce"(%selected) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %init: f32):
      %add = arith.addf %in, %init fastmath<nnan,ninf,nsz> : f32
      tt.reduce.return %add : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %result = tensor.expand_shape %sum [[0, 1]] output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}

// CHECK-LABEL: func.func @no_fold_square_misaligned_winner_brc_reordered_cmp
// CHECK: linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x2xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]
