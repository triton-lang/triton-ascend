// RUN: triton-opt --triton-to-linalg="named-ops=True" --split-input-file %s | FileCheck %s

// Folding sum(logits * one_hot) into the max_with_index value is only valid
// when argmax cannot pick a masked lane and the comparison index is a unique
// zero-based range. These tests pin the accepted (-inf fill, tt.make_range)
// and rejected (0 fill, duplicated index) forms.
//
// The fold assumes finite logits. If all candidates are -inf the folded result
// is -inf, while the one-hot gather returns the tie-break lane's original
// logit. Signed zero is not preserved (the fold can return -0.0 where the
// gather starts from +0.0), and NaN semantics are not covered.

module {
  func.func @fold_one_hot_gather_after_max_with_index(%logits: tensor<2x4xf32>, %mask: tensor<2x4xi1>) -> tensor<2x1xf32> {
    %neg_inf = arith.constant dense<0xFF800000> : tensor<2x4xf32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %masked = arith.select %mask, %logits, %neg_inf : tensor<2x4xi1>, tensor<2x4xf32>
    %max:2 = "tt.reduce"(%masked, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %new_value = arith.select %is_greater, %in, %init : f32
      %new_index = arith.select %is_greater, %in_index, %init_index : i32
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

// CHECK-LABEL: func.func @fold_one_hot_gather_after_max_with_index
// CHECK: %[[MAX:.*]]:2 = linalg.reduce
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-NOT: arith.uitofp
// CHECK-NOT: arith.mulf
// CHECK-NOT: arith.cmpi eq
// CHECK-NOT: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]
// CHECK: tensor.expand_shape %[[MAX]]#0 {{\[\[}}0, 1{{\]\]}} output_shape [2, 1]

// -----

// A finite fill can win the argmax (issue #2585): keep the one-hot gather.
module {
  func.func @no_fold_with_zero_fill(%logits: tensor<2x4xf32>, %mask: tensor<2x4xi1>) -> tensor<2x1xf32> {
    %zero = arith.constant dense<0.000000e+00> : tensor<2x4xf32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %indices = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %masked = arith.select %mask, %logits, %zero : tensor<2x4xi1>, tensor<2x4xf32>
    %max:2 = "tt.reduce"(%masked, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %new_value = arith.select %is_greater, %in, %init : f32
      %new_index = arith.select %is_greater, %in_index, %init_index : i32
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

// CHECK-LABEL: func.func @no_fold_with_zero_fill
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]

// -----

// A duplicated index maps several lanes to the same one-hot bit, so the
// gather sums multiple logits while the fold returns only the max.
module {
  func.func @no_fold_with_duplicated_index(%logits: tensor<2x4xf32>) -> tensor<2x1xf32> {
    %c2 = arith.constant dense<2> : tensor<2x4xi32>
    %arange = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %arange_2d = tt.expand_dims %arange {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %range = tt.broadcast %arange_2d : tensor<1x4xi32> -> tensor<2x4xi32>
    %indices = arith.remsi %range, %c2 : tensor<2x4xi32>
    %max:2 = "tt.reduce"(%logits, %indices) <{axis = 1 : i32}> ({
    ^bb0(%in: f32, %in_index: i32, %init: f32, %init_index: i32):
      %is_greater = arith.cmpf ogt, %in, %init : f32
      %new_value = arith.select %is_greater, %in, %init : f32
      %new_index = arith.select %is_greater, %in_index, %init_index : i32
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

// CHECK-LABEL: func.func @no_fold_with_duplicated_index
// CHECK: arith.remsi
// CHECK: arith.cmpi eq
// CHECK: arith.uitofp
// CHECK: arith.mulf
// CHECK: linalg.reduce ins(%{{.*}} : tensor<2x4xf32>) outs(%{{.*}} : tensor<2xf32>) dimensions = [1]
