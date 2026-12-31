// RUN: triton-opt %s --triton-decompose-pointers --verify-each -o %t.decomp
// RUN: FileCheck %s --check-prefix=DECOMP --input-file=%t.decomp --implicit-check-not=unrealized_conversion_cast
// RUN: triton-opt %t.decomp --triton-decompose-pointers --verify-each -o %t.replay
// RUN: diff %t.decomp %t.replay
// RUN: triton-opt %t.decomp --triton-optimize-memory-access --triton-canonicalize-memory-access --triton-convert-memory-access --verify-each -o %t.convert
// RUN: FileCheck %s --check-prefix=MEM --input-file=%t.convert --implicit-check-not='!tt.ptr' --implicit-check-not=unrealized_conversion_cast
// RUN: triton-opt %s --triton-memory-access --verify-each -o %t.combined
// RUN: diff %t.convert %t.combined

// Both arms and the enclosing scope keep the same outside scalar base.
// DECOMP-LABEL: tt.func @relative_scalar(
// DECOMP-SAME: %[[BASE:[^:]+]]: !tt.ptr<i32>
// DECOMP-NOT: tt.ptr_to_int
// DECOMP: %[[OUT:.*]] = scope.scope : () -> i64
// DECOMP: scf.if {{.*}} -> (i64)
// DECOMP: scf.yield {{.*}} : i64
// DECOMP: scf.yield {{.*}} : i64
// DECOMP: scope.return {{.*}} : i64
// DECOMP: } {test.keep}
// DECOMP: %[[PTR:.*]] = tt.addptr %[[BASE]], %[[OUT]] : !tt.ptr<i32>, i64
// DECOMP: tt.return %[[PTR]] : !tt.ptr<i32>
// MEM-LABEL: tt.func @relative_scalar(
// MEM: scope.scope : () -> i64
// MEM: scope.return {{.*}} : i64
// MEM: tt.return {{.*}} : memref<?xi32>
tt.func @relative_scalar(%base: !tt.ptr<i32>, %shift: i32, %take: i1) -> !tt.ptr<i32> {
  %result = scope.scope : () -> (!tt.ptr<i32>) {
    %p = scf.if %take -> (!tt.ptr<i32>) {
      %advanced = tt.addptr %base, %shift : !tt.ptr<i32>, i32
      scf.yield %advanced : !tt.ptr<i32>
    } else {
      scf.yield %base : !tt.ptr<i32>
    }
    scope.return %p : !tt.ptr<i32>
  } {test.keep}
  tt.return %result : !tt.ptr<i32>
}

// The before region takes two arguments. The condition and results carry
// three, including a scalar base at the previous tensor slot's position.
// The next iteration may select different allocations in different lanes.
// DECOMP-LABEL: tt.func @asymmetric_while(
// DECOMP: %[[OUT:.*]]:3 = scf.while {{.*}} : (tensor<4xi64>, i32) -> (i64, i32, tensor<4xi64>)
// DECOMP: scf.condition({{.*}}) {{.*}} : i64, i32, tensor<4xi64>
// DECOMP: } do {
// DECOMP: ^bb0({{.*}}: i64, {{.*}}: i32, %[[OLD:[^:]+]]: tensor<4xi64>):
// DECOMP: %[[NEXT:.*]] = arith.select {{.*}}, %[[OLD]], {{.*}} : tensor<4xi1>, tensor<4xi64>
// DECOMP: scf.yield %[[NEXT]], {{.*}} : tensor<4xi64>, i32
// DECOMP: %[[PTR:.*]] = tt.int_to_ptr %[[OUT]]#2 : tensor<4xi64> -> tensor<4x!tt.ptr<i32>>
// DECOMP: tt.print "exit" {{.*}} : %[[OUT]]#0 : i64
// DECOMP: tt.return %[[PTR]] : tensor<4x!tt.ptr<i32>>
// MEM-LABEL: tt.func @asymmetric_while(
// MEM: scf.while
// MEM: arith.select {{.*}} : tensor<4xi1>, tensor<4xi64>
// MEM: tt.print "exit" {{.*}} : {{.*}} : i64
// MEM: tt.return {{.*}} : tensor<4xi64>
tt.func @asymmetric_while(%base: !tt.ptr<i32>, %init: tensor<4x!tt.ptr<i32>>, %other: tensor<4x!tt.ptr<i32>>, %take: tensor<4xi1>, %n: i32) -> tensor<4x!tt.ptr<i32>> {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %result:3 = scf.while (%ptrs = %init, %i = %n)
      : (tensor<4x!tt.ptr<i32>>, i32) -> (!tt.ptr<i32>, i32, tensor<4x!tt.ptr<i32>>) {
    %more = arith.cmpi sgt, %i, %zero : i32
    %p = tt.addptr %base, %i : !tt.ptr<i32>, i32
    scf.condition(%more) %p, %i, %ptrs : !tt.ptr<i32>, i32, tensor<4x!tt.ptr<i32>>
  } do {
  ^bb0(%p: !tt.ptr<i32>, %i: i32, %ptrs: tensor<4x!tt.ptr<i32>>):
    %next = arith.select %take, %ptrs, %other : tensor<4xi1>, tensor<4x!tt.ptr<i32>>
    %dec = arith.subi %i, %one : i32
    scf.yield %next, %dec : tensor<4x!tt.ptr<i32>>, i32
  }
  tt.print "exit" {hex = false, isSigned = array<i32: 0>} : %result#0 : !tt.ptr<i32>
  tt.return %result#2 : tensor<4x!tt.ptr<i32>>
}
