// RUN: %PYTHON %S/Inputs/rewrite_block_ptr_base_ops.py %s | FileCheck %s

// CHECK-LABEL: tt.func @consume(
// CHECK-SAME:  %[[BASE:[^:]+]]: !tt.ptr<f32>, %[[TOKEN:[^:]+]]: i32,
// CHECK-SAME:  %[[M:[^:]+]]: i64, %[[N:[^:]+]]: i64, %[[S0:[^:]+]]: i64, %[[S1:[^:]+]]: i64,
// CHECK-SAME:  %[[I:[^:]+]]: i32, %[[J:[^:]+]]: i32
// CHECK: %[[SCALAR:[^ ]+]] = "test.consume"(%[[BASE]], %[[TOKEN]]) : (!tt.ptr<f32>, i32) -> !tt.ptr<f32>
// CHECK: %[[READY:[^ ]+]] = "test.consume"(%[[SCALAR]], %[[TOKEN]]) {tag = "keep"} : (!tt.ptr<f32>, i32) -> !tt.ptr<f32>
// CHECK: %[[PTR:[^ ]+]] = tt.make_tensor_ptr %[[READY]], [%[[M]], %[[N]]], [%[[S0]], %[[S1]]], [%[[I]], %[[J]]] {order = array<i32: 1, 0>}
// CHECK: %[[TILE:[^ ]+]] = tt.load %[[PTR]] : !tt.ptr<tensor<4x8xf32>>
// CHECK: tt.return %[[TILE]] : tensor<4x8xf32>
tt.func @consume(%base: !tt.ptr<f32>, %token: i32, %m: i64, %n: i64,
                 %s0: i64, %s1: i64, %i: i32, %j: i32) -> tensor<4x8xf32> {
  %scalar = "test.consume"(%base, %token)
      : (!tt.ptr<f32>, i32) -> !tt.ptr<f32>
  %ptr = tt.make_tensor_ptr %scalar, [%m, %n], [%s0, %s1], [%i, %j]
      {order = array<i32: 1, 0>} : !tt.ptr<tensor<4x8xf32>>
  %ready = "test.consume"(%ptr, %token) {tag = "keep"}
      : (!tt.ptr<tensor<4x8xf32>>, i32) -> !tt.ptr<tensor<4x8xf32>>
  %tile = tt.load %ready : !tt.ptr<tensor<4x8xf32>>
  tt.return %tile : tensor<4x8xf32>
}

// CHECK-LABEL: tt.func @select(
// CHECK-SAME:  %[[LHS:[^:]+]]: !tt.ptr<f32>, %[[RHS:[^:]+]]: !tt.ptr<f32>, %[[COND:[^:]+]]: i1,
// CHECK-SAME:  %[[I:[^:]+]]: i32, %[[J:[^:]+]]: i32, %[[SIZE:[^:]+]]: i64, %[[STRIDE:[^:]+]]: i64, %[[TOKEN:[^:]+]]: i32
// CHECK-DAG: %[[LEFT:[^ ]+]] = tt.ptr_to_int %[[LHS]] :
// CHECK-DAG: %[[RIGHT:[^ ]+]] = tt.ptr_to_int %[[RHS]] :
// CHECK: %[[SELECT:[^ ]+]]:2 = scf.if %[[COND]] -> (i64, i32) {
// CHECK:   scf.yield %[[LEFT]], %[[I]] : i64, i32
// CHECK: } else {
// CHECK:   scf.yield %[[RIGHT]], %[[J]] : i64, i32
// CHECK: }
// CHECK: %[[BASE:[^ ]+]] = tt.int_to_ptr %[[SELECT]]#0
// CHECK: %[[READY:[^ ]+]] = "test.consume"(%[[BASE]], %[[TOKEN]])
// CHECK: %[[PTR:[^ ]+]] = tt.make_tensor_ptr %[[READY]], [%[[SIZE]]], [%[[STRIDE]]], [%[[SELECT]]#1]
// CHECK: %[[TILE:[^ ]+]] = tt.load %[[PTR]] : !tt.ptr<tensor<8xf32>>
// CHECK: tt.return %[[TILE]] : tensor<8xf32>
tt.func @select(%lhs: !tt.ptr<f32>, %rhs: !tt.ptr<f32>, %cond: i1,
                %i: i32, %j: i32, %size: i64, %stride: i64,
                %token: i32) -> tensor<8xf32> {
  %ptr = scf.if %cond -> (!tt.ptr<tensor<8xf32>>) {
    %a = tt.make_tensor_ptr %lhs, [%size], [%stride], [%i]
        {order = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    scf.yield %a : !tt.ptr<tensor<8xf32>>
  } else {
    %b = tt.make_tensor_ptr %rhs, [%size], [%stride], [%j]
        {order = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
    scf.yield %b : !tt.ptr<tensor<8xf32>>
  }
  %ready = "test.consume"(%ptr, %token)
      : (!tt.ptr<tensor<8xf32>>, i32) -> !tt.ptr<tensor<8xf32>>
  %tile = tt.load %ready : !tt.ptr<tensor<8xf32>>
  tt.return %tile : tensor<8xf32>
}

// CHECK-LABEL: tt.func @loop(
// CHECK-SAME:  %[[BASE:[^:]+]]: !tt.ptr<f32>, %[[SIZE:[^:]+]]: i64, %[[STRIDE:[^:]+]]: i64, %[[OFFSET:[^:]+]]: i32,
// CHECK-SAME:  %[[DELTA:[^:]+]]: i32, %[[TOKEN:[^:]+]]: i32, %[[N:[^:]+]]: index
// CHECK: %[[INIT:[^ ]+]] = tt.ptr_to_int %[[BASE]] :
// CHECK: %[[LOOP:[^ ]+]]:2 = scf.for {{.*}} to %[[N]] step {{.*}} iter_args(%[[ADDR:[^ ]+]] = %[[INIT]], %[[OFF:[^ ]+]] = %[[OFFSET]]) -> (i64, i32) {
// CHECK-DAG: %[[CURRENT:[^ ]+]] = tt.int_to_ptr %[[ADDR]] :
// CHECK-DAG: %[[NEXT:[^ ]+]] = arith.addi %[[OFF]], %[[DELTA]] : i32
// CHECK: %[[READY:[^ ]+]] = "test.consume"(%[[CURRENT]], %[[TOKEN]])
// CHECK: %[[NEW_ADDR:[^ ]+]] = tt.ptr_to_int %[[READY]] :
// CHECK: scf.yield %[[NEW_ADDR]], %[[NEXT]] : i64, i32
// CHECK: }
// CHECK: %[[FINAL:[^ ]+]] = tt.int_to_ptr %[[LOOP]]#0
// CHECK: %[[PTR:[^ ]+]] = tt.make_tensor_ptr %[[FINAL]], [%[[SIZE]]], [%[[STRIDE]]], [%[[LOOP]]#1]
// CHECK: %[[TILE:[^ ]+]] = tt.load %[[PTR]] : !tt.ptr<tensor<8xf32>>
// CHECK: tt.return %[[TILE]] : tensor<8xf32>
tt.func @loop(%base: !tt.ptr<f32>, %size: i64, %stride: i64, %offset: i32,
              %delta: i32, %token: i32, %n: index) -> tensor<8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = tt.make_tensor_ptr %base, [%size], [%stride], [%offset]
      {order = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
  %final = scf.for %i = %c0 to %n step %c1 iter_args(%p = %init)
      -> (!tt.ptr<tensor<8xf32>>) {
    %advanced = tt.advance %p, [%delta] : !tt.ptr<tensor<8xf32>>
    %ready = "test.consume"(%advanced, %token)
        : (!tt.ptr<tensor<8xf32>>, i32) -> !tt.ptr<tensor<8xf32>>
    scf.yield %ready : !tt.ptr<tensor<8xf32>>
  }
  %tile = tt.load %final : !tt.ptr<tensor<8xf32>>
  tt.return %tile : tensor<8xf32>
}
