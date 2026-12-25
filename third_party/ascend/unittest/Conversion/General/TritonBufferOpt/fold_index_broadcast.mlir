// RUN: triton-opt --triton-buffer-opt --split-input-file --verify-each %s | FileCheck %s

// Broadcast along dim 0: flat index row maps to row % 8 in the input.
// CHECK-LABEL: func.func @broadcast_dim0
// CHECK-SAME: (%[[SRC:.*]]: tensor<8xf32>, %[[ROW:.*]]: index)
// CHECK-NOT: linalg.broadcast
// CHECK-NOT: tensor.reshape
// CHECK-NOT: arith.constant dense<32>
// CHECK: %[[IDX:.*]] = arith.remui %[[ROW]], %{{.*}} : index
// CHECK: %[[VAL:.*]] = tensor.extract %[[SRC]][%[[IDX]]] {DiscreteMemAccess} : tensor<8xf32>
// CHECK: return %[[VAL]]
// CHECK-NOT: linalg.broadcast
// CHECK-NOT: tensor.reshape
module {
  func.func @broadcast_dim0(%src: tensor<8xf32>, %row: index) -> f32 {
    %shape = arith.constant dense<32> : tensor<1xi64>
    %empty = tensor.empty() : tensor<4x8xf32>
    %bcast = linalg.broadcast ins(%src : tensor<8xf32>) outs(%empty : tensor<4x8xf32>) dimensions = [0]
    %flat = tensor.reshape %bcast(%shape) : (tensor<4x8xf32>, tensor<1xi64>) -> tensor<32xf32>
    %val = tensor.extract %flat[%row] {DiscreteMemAccess} : tensor<32xf32>
    return %val : f32
  }
}

// -----

// Broadcast along dim 1: flat index row maps to row / 8 in the input.
// The divisor is the output inner dimension, not the input length.
// CHECK-LABEL: func.func @broadcast_dim1
// CHECK-SAME: (%[[SRC:.*]]: tensor<4xf32>, %[[ROW:.*]]: index)
// CHECK-NOT: linalg.broadcast
// CHECK-NOT: tensor.reshape
// CHECK-NOT: arith.constant dense<32>
// CHECK: %[[C8:.*]] = arith.constant 8 : index
// CHECK: %[[IDX:.*]] = arith.divui %[[ROW]], %[[C8]] : index
// CHECK: %[[VAL:.*]] = tensor.extract %[[SRC]][%[[IDX]]] {DiscreteMemAccess} : tensor<4xf32>
// CHECK: return %[[VAL]]
// CHECK-NOT: linalg.broadcast
// CHECK-NOT: tensor.reshape
module {
  func.func @broadcast_dim1(%src: tensor<4xf32>, %row: index) -> f32 {
    %shape = arith.constant dense<32> : tensor<1xi64>
    %empty = tensor.empty() : tensor<4x8xf32>
    %bcast = linalg.broadcast ins(%src : tensor<4xf32>) outs(%empty : tensor<4x8xf32>) dimensions = [1]
    %flat = tensor.reshape %bcast(%shape) : (tensor<4x8xf32>, tensor<1xi64>) -> tensor<32xf32>
    %val = tensor.extract %flat[%row] {DiscreteMemAccess} : tensor<32xf32>
    return %val : f32
  }
}

// -----

// A different consumer keeps both the broadcast and the reshape alive.
// CHECK-LABEL: func.func @keep_broadcast_for_other_user
// CHECK-SAME: (%[[SRC:.*]]: tensor<8xf32>, %[[ROW:.*]]: index)
// CHECK: %[[BCAST:.*]] = linalg.broadcast ins(%[[SRC]] : tensor<8xf32>) outs(%{{.*}} : tensor<4x8xf32>) dimensions = [0]
// CHECK: %[[FLAT:.*]] = tensor.reshape %[[BCAST]]
// CHECK: %[[IDX:.*]] = arith.remui %[[ROW]], %{{.*}} : index
// CHECK: %[[VAL:.*]] = tensor.extract %[[SRC]][%[[IDX]]] {DiscreteMemAccess} : tensor<8xf32>
// CHECK: tensor.dim %[[FLAT]], %{{.*}} : tensor<32xf32>
// CHECK: return %[[VAL]]
module {
  func.func @keep_broadcast_for_other_user(%src: tensor<8xf32>, %row: index) -> (f32, index) {
    %c0 = arith.constant 0 : index
    %shape = arith.constant dense<32> : tensor<1xi64>
    %empty = tensor.empty() : tensor<4x8xf32>
    %bcast = linalg.broadcast ins(%src : tensor<8xf32>) outs(%empty : tensor<4x8xf32>) dimensions = [0]
    %flat = tensor.reshape %bcast(%shape) : (tensor<4x8xf32>, tensor<1xi64>) -> tensor<32xf32>
    %val = tensor.extract %flat[%row] {DiscreteMemAccess} : tensor<32xf32>
    %dim = tensor.dim %flat, %c0 : tensor<32xf32>
    return %val, %dim : f32, index
  }
}

// -----

// The fold only applies to a rank-1 reshape result.
// CHECK-LABEL: func.func @non_1d_reshape
// CHECK: linalg.broadcast
// CHECK: tensor.reshape
// CHECK-NOT: arith.remui
// CHECK-NOT: arith.divui
// CHECK: tensor.extract %{{.*}}[%{{.*}}, %{{.*}}] : tensor<2x16xf32>
module {
  func.func @non_1d_reshape(%src: tensor<8xf32>, %shape: tensor<2xi64>, %row: index, %col: index) -> f32 {
    %empty = tensor.empty() : tensor<4x8xf32>
    %bcast = linalg.broadcast ins(%src : tensor<8xf32>) outs(%empty : tensor<4x8xf32>) dimensions = [0]
    %flat = tensor.reshape %bcast(%shape) : (tensor<4x8xf32>, tensor<2xi64>) -> tensor<2x16xf32>
    %val = tensor.extract %flat[%row, %col] : tensor<2x16xf32>
    return %val : f32
  }
}
