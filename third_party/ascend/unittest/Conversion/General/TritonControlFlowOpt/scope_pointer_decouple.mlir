// RUN: triton-opt --triton-control-flow-opt --split-input-file %s -verify-each | FileCheck %s --check-prefix=CFO

module {
  tt.func public @scope_tensor_ptr_scalar_base(%base: !tt.ptr<f32>) -> tensor<4x!tt.ptr<f32>> {
    %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %base_tensor = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %result = scope.scope : () -> (tensor<4x!tt.ptr<f32>>) {
      %pointer = tt.addptr %base_tensor, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scope.return %pointer : tensor<4x!tt.ptr<f32>>
    }
    tt.return %result : tensor<4x!tt.ptr<f32>>
  }
}

// CFO-LABEL: tt.func public @scope_tensor_ptr_scalar_base
// CFO:       %[[SCOPE:.*]]:4 = scope.scope
// CFO-SAME:  -> (i64, i32, i32, tensor<4xi32>)
// CFO:         scope.return %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : i64, i32, i32, tensor<4xi32>
// CFO:       }
// CFO:       %[[POINTER:.*]] = tt.addptr
// CFO-SAME:  PointerDescriptorOffsetForm = "strided_1d"
// CFO-SAME:  PointerDescriptorRebuild
// CFO-SAME:  PointerDescriptorStructuredAxes = array<i32: 1>
// CFO:       tt.return %[[POINTER]] : tensor<4x!tt.ptr<f32>>

// -----

module {
  tt.func public @scope_tensor_ptr_external_opaque_base(%lhs_base: !tt.ptr<f32>, %rhs_base: !tt.ptr<f32>, %cond: i1) -> tensor<4x!tt.ptr<f32>> {
    %lhs = tt.splat %lhs_base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %rhs = tt.splat %rhs_base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %condition = tt.splat %cond : i1 -> tensor<4xi1>
    %opaque = arith.select %condition, %lhs, %rhs : tensor<4xi1>, tensor<4x!tt.ptr<f32>>
    %delta = arith.constant dense<3> : tensor<4xi32>
    %result = scope.scope : () -> (tensor<4x!tt.ptr<f32>>) {
      %pointer = tt.addptr %opaque, %delta : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      scope.return %pointer : tensor<4x!tt.ptr<f32>>
    }
    tt.return %result : tensor<4x!tt.ptr<f32>>
  }
}

// CFO-LABEL: tt.func public @scope_tensor_ptr_external_opaque_base
// CFO:       %[[OPAQUE:.*]] = arith.select
// CFO:       %[[SCOPE:.*]]:3 = scope.scope
// CFO-SAME:  -> (i32, i32, tensor<4xi32>)
// CFO:         scope.return
// CFO:       }
// CFO:       %[[REBUILT:.*]] = tt.addptr %[[OPAQUE]],
// CFO-SAME:  PointerDescriptorRebuild
// CFO-NOT:   PointerDescriptorOffsetForm
// CFO:       tt.return %[[REBUILT]] : tensor<4x!tt.ptr<f32>>
