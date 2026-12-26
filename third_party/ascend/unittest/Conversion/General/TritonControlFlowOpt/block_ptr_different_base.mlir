// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers %s | FileCheck %s

module {
  tt.func public @if_block_ptr_different_base(%base0: !tt.ptr<f32>, %base1: !tt.ptr<f32>, %cond: i1) -> !tt.ptr<tensor<16xf32>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %ptr0 = tt.make_tensor_ptr %base0, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
    %ptr1 = tt.make_tensor_ptr %base1, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
    %selected = scf.if %cond -> (!tt.ptr<tensor<16xf32>>) {
      %then_ptr = tt.advance %ptr0, [%c1_i32] : !tt.ptr<tensor<16xf32>>
      scf.yield %then_ptr : !tt.ptr<tensor<16xf32>>
    } else {
      %else_ptr = tt.advance %ptr1, [%c2_i32] : !tt.ptr<tensor<16xf32>>
      scf.yield %else_ptr : !tt.ptr<tensor<16xf32>>
    }
    tt.return %selected : !tt.ptr<tensor<16xf32>>
  }
}

// CHECK-LABEL: tt.func public @if_block_ptr_different_base(
// CHECK-SAME:  %[[BASE0:[^ ,]+]]: !tt.ptr<f32>, %[[BASE1:[^ ,]+]]: !tt.ptr<f32>, %[[COND:[^ ,]+]]: i1
// CHECK:       %[[BASE0_ADDR:.*]] = tt.ptr_to_int %[[BASE0]]
// CHECK:       %[[BASE1_ADDR:.*]] = tt.ptr_to_int %[[BASE1]]
// CHECK-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK-DAG:   %[[ONE:.*]] = arith.constant 1 : i32
// CHECK-DAG:   %[[TWO:.*]] = arith.constant 2 : i32
// CHECK-DAG:   %[[SIZE:.*]] = arith.constant 16 : i64
// CHECK-DAG:   %[[STRIDE:.*]] = arith.constant 1 : i64
// CHECK:       %[[SELECTED:[^ :]+]]:2 = scf.if %[[COND]] -> (i64, index) {
// CHECK:         %[[START:.*]] = arith.index_cast %[[ZERO]] : i32 to index
// CHECK:         %[[STEP:.*]] = arith.index_cast %[[ONE]] : i32 to index
// CHECK:         %[[THEN:.*]] = arith.addi %[[START]], %[[STEP]] : index
// CHECK:         scf.yield %[[BASE0_ADDR]], %[[THEN]] : i64, index
// CHECK:       } else {
// CHECK:         %[[START1:.*]] = arith.index_cast %[[ZERO]] : i32 to index
// CHECK:         %[[STEP1:.*]] = arith.index_cast %[[TWO]] : i32 to index
// CHECK:         %[[ELSE:.*]] = arith.addi %[[START1]], %[[STEP1]] : index
// CHECK:         scf.yield %[[BASE1_ADDR]], %[[ELSE]] : i64, index
// CHECK:       }
// CHECK:       %[[SELECTED_BASE:.*]] = tt.int_to_ptr %[[SELECTED]]#0
// CHECK: %[[LO:.*]] = arith.maxsi %[[SELECTED]]#1,
// CHECK: %[[R:.*]] = arith.minsi %[[LO]],
// CHECK: %[[LOCAL:.*]] = arith.index_cast %[[R]] : index to i32
// CHECK: %[[SHIFT:.*]] = arith.subi %[[SELECTED]]#1, %[[R]] : index
// CHECK: %[[D:.*]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK: %[[ADJUSTED:.*]] = tt.addptr %[[SELECTED_BASE]], %[[D]] :
// CHECK: %[[REBUILT:.*]] = tt.make_tensor_ptr %[[ADJUSTED]], [%{{.*}}], [%[[STRIDE]]], [%[[LOCAL]]]
// CHECK:       tt.return %[[REBUILT]] : !tt.ptr<tensor<16xf32>>
