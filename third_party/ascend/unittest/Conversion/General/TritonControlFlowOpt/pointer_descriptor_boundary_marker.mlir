// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers --split-input-file --verify-each %s | FileCheck %s --implicit-check-not=PointerDescriptor

module {
  tt.func public @block_ptr_loop_marker(%base: !tt.ptr<f32>, %upper: index) -> !tt.ptr<tensor<16xf32>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %initial = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf32>>
    %final = scf.for %iv = %c0 to %upper step %c1 iter_args(%ptr = %initial) -> (!tt.ptr<tensor<16xf32>>) {
      %next = tt.advance %ptr, [%c1_i32] : !tt.ptr<tensor<16xf32>>
      scf.yield %next : !tt.ptr<tensor<16xf32>>
    }
    tt.return %final : !tt.ptr<tensor<16xf32>>
  }
}

// CHECK-LABEL: tt.func public @block_ptr_loop_marker
// CHECK:       %[[FINAL:.*]] = scf.for {{.*}} iter_args(%[[OFF:[^ ]+]] = {{.*}}) -> (index)
// CHECK:       %[[NEXT:.*]] = arith.addi %[[OFF]], %{{.*}} : index
// CHECK:       scf.yield %[[NEXT]] : index
// CHECK: %[[LO:.*]] = arith.maxsi %[[FINAL]],
// CHECK: %[[R:.*]] = arith.minsi %[[LO]],
// CHECK: %[[LOCAL:.*]] = arith.index_cast %[[R]] : index to i32
// CHECK: %[[SHIFT:.*]] = arith.subi %[[FINAL]], %[[R]] : index
// CHECK: %[[D:.*]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK: %[[ADJUSTED:.*]] = tt.addptr %arg0, %[[D]] :
// CHECK: %[[FINAL_PTR:.*]] = tt.make_tensor_ptr %[[ADJUSTED]], [%{{.*}}], [%{{.*}}], [%[[LOCAL]]]
// CHECK: tt.return %[[FINAL_PTR]]

// -----

module {
  tt.func public @tensor_ptr_loop_marker(%base: !tt.ptr<f32>, %upper: index) -> tensor<4x!tt.ptr<f32>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = tt.splat %c0_i32 : i32 -> tensor<4xi32>
    %delta = tt.splat %c1_i32 : i32 -> tensor<4xi32>
    %base_tensor = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %initial = tt.addptr %base_tensor, %zero : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %final = scf.for %iv = %c0 to %upper step %c1 iter_args(%ptr = %initial) -> (tensor<4x!tt.ptr<f32>>) {
      %next = tt.addptr %ptr, %delta : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scf.yield %next : tensor<4x!tt.ptr<f32>>
    }
    tt.return %final : tensor<4x!tt.ptr<f32>>
  }
}

// CHECK-LABEL: tt.func public @tensor_ptr_loop_marker
// CHECK:       %[[FINAL:.*]] = scf.for {{.*}} iter_args(%[[OFF:[^ ]+]] = {{.*}}) -> (index)
// CHECK:       %[[NEXT:.*]] = arith.addi %[[OFF]], %{{.*}} : index
// CHECK:       scf.yield %[[NEXT]] : index
// CHECK:       %[[I:.*]] = arith.index_cast %[[FINAL]] : index to i64
// CHECK:       %[[D:.*]] = tt.splat %[[I]]
// CHECK:       tt.addptr %{{.*}}, %[[D]]

// -----

// Both roots see the same irregular initial offsets. The second branch
// must be able to discard the first increment even after its producer is
// replaced. Only the index delta crosses either branch.
// CHECK-LABEL: tt.func public @sibling_resets_increment
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[OLD:.*]] = arith.extsi %arg1 : tensor<4xi32> to tensor<4xi64>
// CHECK: %[[ONE:.*]] = scf.if %arg2 -> (index)
// CHECK: %[[TWO:.*]] = scf.if %arg3 -> (index)
// CHECK: scf.yield %[[ONE]] : index
// CHECK: } else {
// CHECK: scf.yield %[[ZERO]] : index
// CHECK: %[[D:.*]] = arith.index_cast %[[TWO]] : index to i64
// CHECK: %[[S:.*]] = tt.splat %[[D]]
// CHECK: %[[SUM:.*]] = arith.addi %[[OLD]], %[[S]] : tensor<4xi64>
// CHECK: %[[RESULT:.*]] = tt.addptr %{{.*}}, %[[SUM]]
// CHECK: tt.return %[[RESULT]]
tt.func public @sibling_resets_increment(%base: !tt.ptr<f32>, %idx: tensor<4xi32>, %c: i1, %d: i1) -> tensor<4x!tt.ptr<f32>> {
  %step = arith.constant dense<17> : tensor<4xi32>
  %b = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %p = tt.addptr %b, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %first = scf.if %c -> tensor<4x!tt.ptr<f32>> {
    %q = tt.addptr %p, %step : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    scf.yield %q : tensor<4x!tt.ptr<f32>>
  } else {
    scf.yield %p : tensor<4x!tt.ptr<f32>>
  }
  %second = scf.if %d -> tensor<4x!tt.ptr<f32>> {
    scf.yield %first : tensor<4x!tt.ptr<f32>>
  } else {
    scf.yield %p : tensor<4x!tt.ptr<f32>>
  }
  tt.return %second : tensor<4x!tt.ptr<f32>>
}

// -----

// A condition retained only in the before region must not become an extra
// result. The effective coordinate exceeds INT32_MAX on the first update.
// CHECK-LABEL: tt.func public @wide_while
// CHECK: %[[LIMIT:.*]] = arith.constant 2147483647 : i32
// CHECK: %[[INIT:.*]] = arith.index_cast %[[LIMIT]] : i32 to index
// CHECK: %[[RESULT:.*]] = scf.while (%[[BEFORE:.*]] = %[[INIT]], %[[FLAG:.*]] = %arg1) : (index, i1) -> index {
// CHECK: scf.condition(%[[FLAG]]) %[[BEFORE]] : index
// CHECK: } do {
// CHECK: ^bb0(%[[AFTER:.*]]: index):
// CHECK: %[[NEXT:.*]] = arith.addi %[[AFTER]], %{{.*}} : index
// CHECK: scf.yield %[[NEXT]], %{{.*}} : index, i1
// CHECK-NOT: arith.trunci
// CHECK: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[NEG:.*]] = arith.constant -8 : index
// CHECK: %[[LO:.*]] = arith.maxsi %[[RESULT]], %[[NEG]] : index
// CHECK: %[[R:.*]] = arith.minsi %[[LO]], %[[ZERO]] : index
// CHECK: %[[LOCAL:.*]] = arith.index_cast %[[R]] : index to i32
// CHECK: %[[SHIFT:.*]] = arith.subi %[[RESULT]], %[[R]] : index
// CHECK: %[[D:.*]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK: %[[START:.*]] = arith.maxsi %[[RESULT]], %[[ZERO]] : index
// CHECK: %[[PARENT:.*]] = arith.constant 2147483664 : index
// CHECK: %[[REMAIN:.*]] = arith.subi %[[PARENT]], %[[START]] : index
// CHECK: %[[POS:.*]] = arith.maxsi %[[REMAIN]], %[[ZERO]] : index
// CHECK: %[[B:.*]] = arith.constant 8 : index
// CHECK: %[[LEN:.*]] = arith.minsi %[[POS]], %[[B]] : index
// CHECK: %[[SIZE:.*]] = arith.index_cast %[[LEN]] : index to i64
// CHECK: %[[BASE:.*]] = tt.addptr %arg0, %[[D]] : !tt.ptr<f32>, i64
// CHECK: %[[BLOCK:.*]] = tt.make_tensor_ptr %[[BASE]], [%[[SIZE]]], [%{{.*}}], [%[[LOCAL]]]
// CHECK: tt.return %[[BLOCK]]
tt.func public @wide_while(%base: !tt.ptr<f32>, %cond: i1) -> !tt.ptr<tensor<8xf32>> {
  %n = arith.constant 2147483664 : i64
  %s = arith.constant 1 : i64
  %origin = arith.constant 2147483647 : i32
  %step = arith.constant 1 : i32
  %false = arith.constant false
  %init = tt.make_tensor_ptr %base, [%n], [%s], [%origin] {order = array<i32: 0>} : <tensor<8xf32>>
  %result = scf.while (%p = %init, %more = %cond) : (!tt.ptr<tensor<8xf32>>, i1) -> !tt.ptr<tensor<8xf32>> {
    scf.condition(%more) %p : !tt.ptr<tensor<8xf32>>
  } do {
  ^bb0(%arg: !tt.ptr<tensor<8xf32>>):
    %next = tt.advance %arg, [%step] : <tensor<8xf32>>
    scf.yield %next, %false : !tt.ptr<tensor<8xf32>>, i1
  }
  tt.return %result : !tt.ptr<tensor<8xf32>>
}
