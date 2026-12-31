// RUN: triton-opt --triton-decompose-pointers --verify-each %s | FileCheck %s
// RUN: triton-opt %s --triton-decompose-pointers --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefix=OPT

// OPT-LABEL: tt.func public @loop_constant_lhs(
// OPT-DAG: %[[TEN:.*]] = arith.constant 10 : index
// OPT-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// OPT: scf.for %[[I:[^ ]+]] =
// OPT: scf.for {{.*}} to %[[I]] step {{.*}} iter_args(%[[Y:[^ ]+]] = {{.*}}, %[[S:[^ ]+]] = {{.*}}) -> (index, index)
// OPT: tt.load {{.*}}isVolatile = true
// OPT: %[[NEXT:.*]] = arith.subi %[[TEN]], %[[Y]] : index
// OPT: %[[NEG:.*]] = arith.subi %[[ZERO]], %[[S]] : index
// OPT: scf.yield %[[NEXT]], %[[NEG]] : index, index

// Peeling the broadcast must preserve both the captured upper bound and 10 - y.
tt.func public @loop_constant_lhs(%base: !tt.ptr<f32>, %n: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %step = arith.constant 1 : i32
  %ten = arith.constant dense<10> : tensor<2x4xi32>
  %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %row = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %init = tt.broadcast %row : tensor<1x4xi32> -> tensor<2x4xi32>
  %outer:2 = scf.for %i = %zero to %n step %one iter_args(%x = %init, %p = %base) -> (tensor<2x4xi32>, !tt.ptr<f32>) {
    %inner = scf.for %j = %zero to %i step %one iter_args(%y = %x) -> (tensor<2x4xi32>) {
      %ptrs = tt.splat %p : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
      %addr = tt.addptr %ptrs, %y : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
      %value = tt.load %addr {isVolatile = true} : tensor<2x4x!tt.ptr<f32>>
      %next = arith.subi %ten, %y : tensor<2x4xi32>
      scf.yield %next : tensor<2x4xi32>
    }
    %next_ptr = tt.addptr %p, %step : !tt.ptr<f32>, i32
    scf.yield %inner, %next_ptr : tensor<2x4xi32>, !tt.ptr<f32>
  }
  tt.return
}

// CHECK-LABEL: tt.func public @loop_constant_lhs(
// CHECK-NOT: arith.constant dense<10>
// CHECK-DAG: %[[RANGE:[^ ]+]] = tt.make_range {{.*}} : tensor<4xi32>
// CHECK: scf.for %[[I:[^ ]+]] = {{.*}} iter_args({{.*}}%[[X:[^ ]+]] = %[[RANGE]]
// CHECK: %[[FIRST:.*]] = tensor.extract %[[X]][
// CHECK: %[[ORIGIN:.*]] = arith.index_cast %[[FIRST]] : i32 to index
// CHECK: %[[PITCH:.*]] = arith.subi %{{.*}}, %[[ORIGIN]] : index
// CHECK: %[[INNER:.*]]:2 = scf.for {{.*}} to %[[I]] step {{.*}} iter_args(%[[Y:[^ ]+]] = %[[ORIGIN]], %[[S:[^ ]+]] = %[[PITCH]]) -> (index, index)
// CHECK: tt.load {{.*}}isVolatile = true
// CHECK-NOT: arith.subi {{.*}} : tensor<4xi32>
// CHECK: %[[C10:.*]] = arith.constant 10 : index
// CHECK: %[[NEXT:.*]] = arith.subi %[[C10]], %[[Y]] : index
// CHECK: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[NEG:.*]] = arith.subi %[[ZERO]], %[[S]] : index
// CHECK: scf.yield %[[NEXT]], %[[NEG]] : index, index
// CHECK: arith.index_cast %[[INNER]]#0 : index to i32
// CHECK: arith.index_cast %[[INNER]]#1 : index to i32
// CHECK: %[[RESTORED:.*]] = arith.addi {{.*}} : tensor<4xi32>
// CHECK: scf.yield %[[RESTORED]], {{.*}} : tensor<4xi32>, i64
