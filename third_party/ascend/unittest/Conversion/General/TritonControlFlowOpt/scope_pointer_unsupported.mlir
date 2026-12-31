// RUN: triton-opt --triton-control-flow-opt %s -verify-each | FileCheck %s --check-prefix=FALLBACK
// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers %s -verify-each | FileCheck %s --check-prefix=DECOMP
// RUN: triton-opt --triton-memory-access %s -verify-each | FileCheck %s --check-prefix=MEM --implicit-check-not='!tt.ptr'

module {
  tt.func public @scope_internal_opaque_tensor_pointer(%lhs_base: !tt.ptr<f32>, %rhs_base: !tt.ptr<f32>, %cond: i1) -> tensor<4x!tt.ptr<f32>> {
    %lhs = tt.splat %lhs_base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %rhs = tt.splat %rhs_base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %condition = tt.splat %cond : i1 -> tensor<4xi1>
    %result = scope.scope : () -> (tensor<4x!tt.ptr<f32>>) {
      %opaque = arith.select %condition, %lhs, %rhs : tensor<4xi1>, tensor<4x!tt.ptr<f32>>
      scope.return %opaque : tensor<4x!tt.ptr<f32>>
    }
    tt.return %result : tensor<4x!tt.ptr<f32>>
  }
}

// FALLBACK-LABEL: tt.func public @scope_internal_opaque_tensor_pointer
// FALLBACK:       scope.scope
// FALLBACK-SAME:  tensor<4x!tt.ptr<f32>>
// FALLBACK:       arith.select
// FALLBACK:       tt.return

// The lane-wise base is defined in the scope. It must leave the region as
// addresses, even though no common allocation can be named outside.
// DECOMP-LABEL: tt.func public @scope_internal_opaque_tensor_pointer
// DECOMP: %[[END:.*]] = scope.scope : () -> tensor<4xi64>
// DECOMP: %[[ADDR:.*]] = arith.select {{.*}} : tensor<4xi1>, tensor<4xi64>
// DECOMP: scope.return %[[ADDR]] : tensor<4xi64>
// DECOMP: %[[PTR:.*]] = tt.int_to_ptr %[[END]] : tensor<4xi64> -> tensor<4x!tt.ptr<f32>>
// DECOMP: tt.return %[[PTR]] : tensor<4x!tt.ptr<f32>>
// MEM-LABEL: tt.func public @scope_internal_opaque_tensor_pointer
// MEM: %[[END:.*]] = scope.scope : () -> tensor<4xi64>
// MEM: scope.return {{.*}} : tensor<4xi64>
// MEM: tt.return %[[END]] : tensor<4xi64>
