// RUN: triton-opt %s --triton-decompose-pointers --triton-decompose-pointers --verify-each --split-input-file | FileCheck %s --implicit-check-not=tt.call --implicit-check-not=tt.advance

// Advancing back across INT32_MAX must use the original parent and the
// unprojected loop result, even if a device function separates the advances.
// CHECK-LABEL: tt.func public @reverse_advance
// CHECK-DAG: %[[BACK:.*]] = arith.constant -2147483648 : i32
// CHECK: %[[POS:.*]] = scf.for {{.*}} -> (index)
// CHECK: scf.yield {{.*}} : index
// CHECK: %[[STEP:.*]] = arith.index_cast %[[BACK]] : i32 to index
// CHECK: %[[X:.*]] = arith.addi %[[POS]], %[[STEP]] : index
// CHECK: %[[LOW:.*]] = arith.maxsi %[[X]],
// CHECK: %[[LOCAL:.*]] = arith.minsi %[[LOW]],
// CHECK: %[[R:.*]] = arith.index_cast %[[LOCAL]] : index to i32
// CHECK: %[[SHIFT:.*]] = arith.subi %[[X]], %[[LOCAL]] : index
// CHECK: %[[D:.*]] = arith.index_cast %[[SHIFT]] : index to i64
// CHECK: %[[START:.*]] = arith.maxsi %[[X]],
// CHECK: %[[P:.*]] = arith.index_cast %arg1 : i64 to index
// CHECK: arith.subi %[[P]], %[[START]] : index
// CHECK: %[[BASE:.*]] = tt.addptr %arg0, %[[D]]
// CHECK: %[[PTR:.*]] = tt.make_tensor_ptr %[[BASE]], {{.*}}, [%[[R]]]
// CHECK: tt.load %[[PTR]] {boundaryCheck = array<i32: 0>, padding = 1 : i32}
tt.func public @reverse_advance(%base: !tt.ptr<f32>, %parent: i64, %end: index) -> tensor<8xf32> {
  %start = arith.constant 2147483647 : i32
  %one = arith.constant 1 : i32
  %back = arith.constant -2147483648 : i32
  %stride = arith.constant 1 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %p = tt.make_tensor_ptr %base, [%parent], [%stride], [%start] {order = array<i32: 0>} : <tensor<8xf32>>
  %q = scf.for %i = %c0 to %end step %c1 iter_args(%ptr = %p) -> !tt.ptr<tensor<8xf32>> {
    %next = tt.advance %ptr, [%one] : <tensor<8xf32>>
    scf.yield %next : !tt.ptr<tensor<8xf32>>
  }
  %r = tt.call @back(%q, %back) : (!tt.ptr<tensor<8xf32>>, i32) -> !tt.ptr<tensor<8xf32>>
  %v = tt.load %r {boundaryCheck = array<i32: 0>, padding = 1 : i32} : !tt.ptr<tensor<8xf32>>
  tt.return %v : tensor<8xf32>
}
tt.func private @back(%ptr: !tt.ptr<tensor<8xf32>>, %delta: i32) -> !tt.ptr<tensor<8xf32>> {
  %r = tt.advance %ptr, [%delta] : <tensor<8xf32>>
  tt.return %r : !tt.ptr<tensor<8xf32>>
}
