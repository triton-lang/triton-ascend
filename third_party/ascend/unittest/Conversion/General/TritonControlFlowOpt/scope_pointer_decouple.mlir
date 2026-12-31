// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers --split-input-file %s -verify-each | FileCheck %s --check-prefix=CFO --implicit-check-not=PointerDescriptor

module {
  tt.func public @scope_block_ptr_result(%base: !tt.ptr<f16>, %delta: i32) -> !tt.ptr<tensor<32xf16>> {
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c0_i32 = arith.constant 0 : i32
    %result = scope.scope : () -> (!tt.ptr<tensor<32xf16>>) {
      %pointer = tt.make_tensor_ptr %base, [%c32_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<32xf16>>
      %next = tt.advance %pointer, [%delta] : !tt.ptr<tensor<32xf16>>
      scope.return %next : !tt.ptr<tensor<32xf16>>
    } {hivm.disable_auto_sync = true, hivm.tcore_type = #hivm.tcore_type<VECTOR>, noinline, scope_test_attr = "kept"}
    tt.return %result : !tt.ptr<tensor<32xf16>>
  }
}

// CFO-LABEL: tt.func public @scope_block_ptr_result
// CFO-SAME:  (%[[BASE:[^ ,]+]]: !tt.ptr<f16>, %[[DELTA:[^ ,]+]]: i32
// CFO:       %[[ADDR:.*]] = tt.ptr_to_int %[[BASE]]
// CFO-DAG:   %[[SIZE:.*]] = arith.constant 32 : i64
// CFO-DAG:   %[[STRIDE:.*]] = arith.constant 1 : i64
// CFO-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CFO:       %[[SCOPE:.*]]:4 = scope.scope : () -> (i64, i64, i64, index) {
// CFO:         %[[START:.*]] = arith.index_cast %[[ZERO]] : i32 to index
// CFO:         %[[STEP:.*]] = arith.index_cast %[[DELTA]] : i32 to index
// CFO:         %[[NEXT:.*]] = arith.addi %[[START]], %[[STEP]] : index
// CFO:         scope.return %[[ADDR]], %[[SIZE]], %[[STRIDE]], %[[NEXT]] : i64, i64, i64, index
// CFO:       } {hivm.disable_auto_sync = true, hivm.tcore_type = #hivm.tcore_type<VECTOR>, noinline, scope_test_attr = "kept"}
// CFO:       %[[PTR:.*]] = tt.int_to_ptr %[[SCOPE]]#0
// CFO: %[[LO:.*]] = arith.maxsi %[[SCOPE]]#3,
// CFO: %[[R:.*]] = arith.minsi %[[LO]],
// CFO: %[[LOCAL:.*]] = arith.index_cast %[[R]] : index to i32
// CFO: %[[SHIFT:.*]] = arith.subi %[[SCOPE]]#3, %[[R]] : index
// CFO: %[[D:.*]] = arith.index_cast %[[SHIFT]] : index to i64
// CFO: %[[D64:.*]] = arith.muli %[[D]], %[[SCOPE]]#2 : i64
// CFO: %[[PARENT:.*]] = arith.index_cast %[[SCOPE]]#1 : i64 to index
// CFO: %[[REMAIN:.*]] = arith.subi %[[PARENT]],
// CFO: %[[ADJUSTED:.*]] = tt.addptr %[[PTR]], %[[D64]] :
// CFO: %[[BLOCK:.*]] = tt.make_tensor_ptr %[[ADJUSTED]], [%{{.*}}], [%[[SCOPE]]#2], [%[[LOCAL]]]
// CFO:       tt.return %[[BLOCK]] : !tt.ptr<tensor<32xf16>>

// -----

module {
  tt.func public @scope_block_ptr_mixed_results(%base: !tt.ptr<f16>) -> !tt.ptr<tensor<16xf16>> {
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0_i32 = arith.constant 0 : i32
    %results:3 = scope.scope : () -> (i32, !tt.ptr<tensor<16xf16>>, tensor<4xi32>) {
      %ordinary = arith.constant 7 : i32
      %tensor = arith.constant dense<9> : tensor<4xi32>
      %pointer = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
      scope.return %ordinary, %pointer, %tensor : i32, !tt.ptr<tensor<16xf16>>, tensor<4xi32>
    }
    tt.return %results#1 : !tt.ptr<tensor<16xf16>>
  }
}

// CFO-LABEL: tt.func public @scope_block_ptr_mixed_results
// CFO-SAME:  (%[[BASE:[^ ,]+]]: !tt.ptr<f16>
// CFO:       %[[ADDR:.*]] = tt.ptr_to_int %[[BASE]]
// CFO-DAG:   %[[SIZE:.*]] = arith.constant 16 : i64
// CFO-DAG:   %[[STRIDE:.*]] = arith.constant 1 : i64
// CFO-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CFO:       %[[SCOPE:.*]]:6 = scope.scope : () -> (i32, i64, i64, i64, i32, tensor<4xi32>) {
// CFO:         %[[ORDINARY:.*]] = arith.constant 7 : i32
// CFO:         %[[TENSOR:.*]] = arith.constant dense<9> : tensor<4xi32>
// CFO-NOT: arith.index_cast
// CFO:         scope.return %[[ORDINARY]], %[[ADDR]], %[[SIZE]], %[[STRIDE]], %[[ZERO]], %[[TENSOR]] : i32, i64, i64, i64, i32, tensor<4xi32>
// CFO:       }
// CFO:       %[[PTR:.*]] = tt.int_to_ptr %[[SCOPE]]#1
// CFO:       %[[BLOCK:.*]] = tt.make_tensor_ptr %[[PTR]], [%[[SCOPE]]#2], [%[[SCOPE]]#3], [%[[SCOPE]]#4]
// CFO:       tt.return %[[BLOCK]] : !tt.ptr<tensor<16xf16>>

// -----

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
// CFO-SAME:  (%[[BASE:[^ ,]+]]: !tt.ptr<f32>)
// CFO-DAG:   %[[ZERO:.*]] = arith.constant 0 : index
// CFO-DAG:   %[[ADDR:.*]] = tt.ptr_to_int %[[BASE]]
// CFO:       %[[RANGE:.*]] = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
// CFO:       %[[SCOPE:.*]]:3 = scope.scope : () -> (i64, tensor<4xi64>, index) {
// CFO:         %[[WIDE:.*]] = arith.extsi %[[RANGE]] : tensor<4xi32> to tensor<4xi64>
// CFO:         scope.return %[[ADDR]], %[[WIDE]], %[[ZERO]] : i64, tensor<4xi64>, index
// CFO:       }
// CFO:       %[[REBUILT:.*]] = tt.int_to_ptr %[[SCOPE]]#0
// CFO:       %[[BASES:.*]] = tt.splat %[[REBUILT]] : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
// CFO:       %[[DELTA:.*]] = arith.index_cast %[[SCOPE]]#2 : index to i64
// CFO:       %[[SPLAT:.*]] = tt.splat %[[DELTA]] : i64 -> tensor<4xi64>
// CFO:       %[[OFFSETS:.*]] = arith.addi %[[SCOPE]]#1, %[[SPLAT]] : tensor<4xi64>
// CFO:       %[[PTR:.*]] = tt.addptr %[[BASES]], %[[OFFSETS]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CFO:       tt.return %[[PTR]] : tensor<4x!tt.ptr<f32>>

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
// CFO:       %[[EMPTY:.*]] = arith.constant dense<0> : tensor<4xi64>
// CFO:       %[[BASES:.*]] = arith.select
// CFO:       %[[SCOPE:.*]]:2 = scope.scope : () -> (tensor<4xi64>, index) {
// CFO:         %[[THREE:.*]] = arith.constant 3 : index
// CFO:         scope.return %[[EMPTY]], %[[THREE]] : tensor<4xi64>, index
// CFO:       }
// CFO:       %[[DELTA:.*]] = arith.index_cast %[[SCOPE]]#1 : index to i64
// CFO:       %[[SPLAT:.*]] = tt.splat %[[DELTA]] : i64 -> tensor<4xi64>
// CFO:       %[[OFFSETS:.*]] = arith.addi %[[SCOPE]]#0, %[[SPLAT]] : tensor<4xi64>
// CFO:       %[[PTR:.*]] = tt.addptr %[[BASES]], %[[OFFSETS]] : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
// CFO:       tt.return %[[PTR]] : tensor<4x!tt.ptr<f32>>

// -----

module {
  tt.func public @scope_contains_pointer_for(%base: !tt.ptr<f16>) -> !tt.ptr<tensor<16xf16>> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %result = scope.scope : () -> (!tt.ptr<tensor<16xf16>>) {
      %initial = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
      %final = scf.for %iv = %c0 to %c2 step %c1 iter_args(%pointer = %initial) -> (!tt.ptr<tensor<16xf16>>) {
        %next = tt.advance %pointer, [%c1_i32] : !tt.ptr<tensor<16xf16>>
        scf.yield %next : !tt.ptr<tensor<16xf16>>
      }
      scope.return %final : !tt.ptr<tensor<16xf16>>
    } {scope_test_attr = "outer"}
    tt.return %result : !tt.ptr<tensor<16xf16>>
  }
}

// CFO-LABEL: tt.func public @scope_contains_pointer_for
// CFO-SAME:  (%[[BASE:[^ ,]+]]: !tt.ptr<f16>
// CFO:       %[[ADDR:.*]] = tt.ptr_to_int %[[BASE]]
// CFO-DAG:   %[[SIZE:.*]] = arith.constant 16 : i64
// CFO-DAG:   %[[STRIDE:.*]] = arith.constant 1 : i64
// CFO-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CFO-DAG:   %[[ONE:.*]] = arith.constant 1 : i32
// CFO:       %[[SCOPE:.*]]:4 = scope.scope : () -> (i64, i64, i64, index) {
// CFO:         %[[START:.*]] = arith.index_cast %[[ZERO]] : i32 to index
// CFO:         %[[FINAL:.*]] = scf.for {{.*}} iter_args(%[[POS:[^ ]+]] = %[[START]]) -> (index) {
// CFO: %[[IN_LO:.*]] = arith.maxsi %[[POS]],
// CFO: %[[IN_R:.*]] = arith.minsi %[[IN_LO]],
// CFO: %[[IN_LOCAL:.*]] = arith.index_cast %[[IN_R]] : index to i32
// CFO: %[[IN_SHIFT:.*]] = arith.subi %[[POS]], %[[IN_R]] : index
// CFO: %[[IN_D:.*]] = arith.index_cast %[[IN_SHIFT]] : index to i64
// CFO: %[[IN_ADJUSTED:.*]] = tt.addptr %[[BASE]], %[[IN_D]] :
// CFO: %[[CURRENT:.*]] = tt.make_tensor_ptr %[[IN_ADJUSTED]], [%{{.*}}], [%[[STRIDE]]], [%[[IN_LOCAL]]]
// CFO:           %[[STEP:.*]] = arith.index_cast %[[ONE]] : i32 to index
// CFO:           %[[NEXT:.*]] = arith.addi %[[POS]], %[[STEP]] : index
// CFO:           scf.yield %[[NEXT]] : index
// CFO:         }
// CFO:         scope.return %[[ADDR]], %[[SIZE]], %[[STRIDE]], %[[FINAL]] : i64, i64, i64, index
// CFO:       } {scope_test_attr = "outer"}
// CFO:       %[[PTR:.*]] = tt.int_to_ptr %[[SCOPE]]#0
// CFO: %[[LO:.*]] = arith.maxsi %[[SCOPE]]#3,
// CFO: %[[R:.*]] = arith.minsi %[[LO]],
// CFO: %[[LOCAL:.*]] = arith.index_cast %[[R]] : index to i32
// CFO: %[[SHIFT:.*]] = arith.subi %[[SCOPE]]#3, %[[R]] : index
// CFO: %[[D:.*]] = arith.index_cast %[[SHIFT]] : index to i64
// CFO: %[[D64:.*]] = arith.muli %[[D]], %[[SCOPE]]#2 : i64
// CFO: %[[PARENT:.*]] = arith.index_cast %[[SCOPE]]#1 : i64 to index
// CFO: %[[REMAIN:.*]] = arith.subi %[[PARENT]],
// CFO: %[[ADJUSTED:.*]] = tt.addptr %[[PTR]], %[[D64]] :
// CFO: %[[BLOCK:.*]] = tt.make_tensor_ptr %[[ADJUSTED]], [%{{.*}}], [%[[SCOPE]]#2], [%[[LOCAL]]]
// CFO:       tt.return %[[BLOCK]] : !tt.ptr<tensor<16xf16>>

// -----

module {
  tt.func public @nested_scope_pointer_result(%base: !tt.ptr<f16>) -> !tt.ptr<tensor<16xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %outer = scope.scope : () -> (!tt.ptr<tensor<16xf16>>) {
      %inner = scope.scope : () -> (!tt.ptr<tensor<16xf16>>) {
        %pointer = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
        scope.return %pointer : !tt.ptr<tensor<16xf16>>
      } {scope_test_attr = "inner"}
      %next = tt.advance %inner, [%c1_i32] : !tt.ptr<tensor<16xf16>>
      scope.return %next : !tt.ptr<tensor<16xf16>>
    } {scope_test_attr = "outer"}
    tt.return %outer : !tt.ptr<tensor<16xf16>>
  }
}

// CFO-LABEL: tt.func public @nested_scope_pointer_result
// CFO-SAME:  (%[[BASE:[^ ,]+]]: !tt.ptr<f16>
// CFO:       %[[ADDR:.*]] = tt.ptr_to_int %[[BASE]]
// CFO-DAG:   %[[SIZE:.*]] = arith.constant 16 : i64
// CFO-DAG:   %[[STRIDE:.*]] = arith.constant 1 : i64
// CFO-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CFO-DAG:   %[[ONE:.*]] = arith.constant 1 : i32
// CFO:       %[[SCOPE:.*]]:4 = scope.scope : () -> (i64, i64, i64, index) {
// CFO:         %[[INNER:.*]]:4 = scope.scope : () -> (i64, i64, i64, index) {
// CFO:         %[[START:.*]] = arith.index_cast %[[ZERO]] : i32 to index
// CFO:         scope.return %[[ADDR]], %[[SIZE]], %[[STRIDE]], %[[START]] : i64, i64, i64, index
// CFO:         } {scope_test_attr = "inner"}
// CFO:         %[[STEP:.*]] = arith.index_cast %[[ONE]] : i32 to index
// CFO:         %[[NEXT:.*]] = arith.addi %[[INNER]]#3, %[[STEP]] : index
// CFO:         scope.return %[[INNER]]#0, %[[INNER]]#1, %[[INNER]]#2, %[[NEXT]] : i64, i64, i64, index
// CFO:       } {scope_test_attr = "outer"}
// CFO:       %[[PTR:.*]] = tt.int_to_ptr %[[SCOPE]]#0
// CFO: %[[LO:.*]] = arith.maxsi %[[SCOPE]]#3,
// CFO: %[[R:.*]] = arith.minsi %[[LO]],
// CFO: %[[LOCAL:.*]] = arith.index_cast %[[R]] : index to i32
// CFO: %[[SHIFT:.*]] = arith.subi %[[SCOPE]]#3, %[[R]] : index
// CFO: %[[D:.*]] = arith.index_cast %[[SHIFT]] : index to i64
// CFO: %[[D64:.*]] = arith.muli %[[D]], %[[SCOPE]]#2 : i64
// CFO: %[[PARENT:.*]] = arith.index_cast %[[SCOPE]]#1 : i64 to index
// CFO: %[[REMAIN:.*]] = arith.subi %[[PARENT]],
// CFO: %[[ADJUSTED:.*]] = tt.addptr %[[PTR]], %[[D64]] :
// CFO: %[[BLOCK:.*]] = tt.make_tensor_ptr %[[ADJUSTED]], [%{{.*}}], [%[[SCOPE]]#2], [%[[LOCAL]]]
// CFO:       tt.return %[[BLOCK]] : !tt.ptr<tensor<16xf16>>

// -----

module {
  tt.func public @resultless_scope_contains_pointer_if(%base: !tt.ptr<f16>, %cond: i1) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    scope.scope : () -> () {
      %initial = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
      %selected = scf.if %cond -> (!tt.ptr<tensor<16xf16>>) {
        %then = tt.advance %initial, [%c1_i32] : !tt.ptr<tensor<16xf16>>
        scf.yield %then : !tt.ptr<tensor<16xf16>>
      } else {
        %else = tt.advance %initial, [%c2_i32] : !tt.ptr<tensor<16xf16>>
        scf.yield %else : !tt.ptr<tensor<16xf16>>
      }
      %loaded = tt.load %selected : !tt.ptr<tensor<16xf16>>
      scope.return
    } {scope_test_attr = "resultless"}
    tt.return
  }
}

// CFO-LABEL: tt.func public @resultless_scope_contains_pointer_if
// CFO-SAME:  (%[[BASE:[^ ,]+]]: !tt.ptr<f16>, %[[COND:[^ ,]+]]: i1
// CFO-DAG:   %[[SIZE:.*]] = arith.constant 16 : i64
// CFO-DAG:   %[[STRIDE:.*]] = arith.constant 1 : i64
// CFO-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CFO-DAG:   %[[ONE:.*]] = arith.constant 1 : i32
// CFO-DAG:   %[[TWO:.*]] = arith.constant 2 : i32
// CFO:       scope.scope : () -> () {
// CFO:         %[[SELECTED:.*]] = scf.if %[[COND]] -> (index) {
// CFO:           %[[START:.*]] = arith.index_cast %[[ZERO]] : i32 to index
// CFO:           %[[STEP:.*]] = arith.index_cast %[[ONE]] : i32 to index
// CFO:           %[[THEN:.*]] = arith.addi %[[START]], %[[STEP]] : index
// CFO:           scf.yield %[[THEN]] : index
// CFO:         } else {
// CFO:           %[[START1:.*]] = arith.index_cast %[[ZERO]] : i32 to index
// CFO:           %[[STEP1:.*]] = arith.index_cast %[[TWO]] : i32 to index
// CFO:           %[[ELSE:.*]] = arith.addi %[[START1]], %[[STEP1]] : index
// CFO:           scf.yield %[[ELSE]] : index
// CFO:         }
// CFO: %[[IN_LO:.*]] = arith.maxsi %[[SELECTED]],
// CFO: %[[IN_R:.*]] = arith.minsi %[[IN_LO]],
// CFO: %[[IN_LOCAL:.*]] = arith.index_cast %[[IN_R]] : index to i32
// CFO: %[[IN_SHIFT:.*]] = arith.subi %[[SELECTED]], %[[IN_R]] : index
// CFO: %[[IN_D:.*]] = arith.index_cast %[[IN_SHIFT]] : index to i64
// CFO: %[[IN_ADJUSTED:.*]] = tt.addptr %[[BASE]], %[[IN_D]] :
// CFO: %[[BLOCK:.*]] = tt.make_tensor_ptr %[[IN_ADJUSTED]], [%{{.*}}], [%[[STRIDE]]], [%[[IN_LOCAL]]]
// CFO:         tt.load %[[BLOCK]]
// CFO:         scope.return
// CFO:       } {scope_test_attr = "resultless"}

// -----

module {
  tt.func public @scope_attributes_preserved(%base: !tt.ptr<f16>) -> !tt.ptr<tensor<16xf16>> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i64 = arith.constant 16 : i64
    %result = scope.scope : () -> (!tt.ptr<tensor<16xf16>>) {
      %pointer = tt.make_tensor_ptr %base, [%c16_i64], [%c1_i64], [%c0_i32] {order = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
      scope.return %pointer : !tt.ptr<tensor<16xf16>>
    } {hivm.disable_auto_sync = true, hivm.tcore_type = #hivm.tcore_type<VECTOR>, noinline, scope_test_attr = "all-preserved"}
    tt.return %result : !tt.ptr<tensor<16xf16>>
  }
}

// CFO-LABEL: tt.func public @scope_attributes_preserved
// CFO-SAME:  (%[[BASE:[^ ,]+]]: !tt.ptr<f16>
// CFO:       %[[ADDR:.*]] = tt.ptr_to_int %[[BASE]]
// CFO-DAG:   %[[SIZE:.*]] = arith.constant 16 : i64
// CFO-DAG:   %[[STRIDE:.*]] = arith.constant 1 : i64
// CFO-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CFO:       %[[SCOPE:.*]]:4 = scope.scope : () -> (i64, i64, i64, i32) {
// CFO-NOT: arith.index_cast
// CFO:         scope.return %[[ADDR]], %[[SIZE]], %[[STRIDE]], %[[ZERO]] : i64, i64, i64, i32
// CFO:       } {hivm.disable_auto_sync = true, hivm.tcore_type = #hivm.tcore_type<VECTOR>, noinline, scope_test_attr = "all-preserved"}
// CFO:       %[[PTR:.*]] = tt.int_to_ptr %[[SCOPE]]#0
// CFO:       %[[BLOCK:.*]] = tt.make_tensor_ptr %[[PTR]], [%[[SCOPE]]#1], [%[[SCOPE]]#2], [%[[SCOPE]]#3]
// CFO:       tt.return %[[BLOCK]] : !tt.ptr<tensor<16xf16>>
