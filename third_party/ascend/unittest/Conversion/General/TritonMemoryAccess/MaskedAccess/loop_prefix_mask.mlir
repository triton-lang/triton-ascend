// RUN: triton-opt --triton-control-flow-opt --triton-decompose-pointers --triton-memory-access --triton-to-linalg --split-input-file --verify-each %s | FileCheck %s --check-prefix=LINALG --implicit-check-not=unrealized_conversion_cast --implicit-check-not=indirect_load

// Growing limits must not reopen lanes closed by a preceding iteration.
// LINALG-LABEL: func.func @prefix_history
// LINALG: scf.for {{.*}} iter_args(%[[BOUND:.*]] = %{{.*}}, {{.*}}) -> (i32, tensor<16xf32>)
// LINALG: %[[NEXT:.*]] = arith.minsi %[[BOUND]], %{{.*}} : i32
// LINALG: %[[INDEX:.*]] = arith.index_cast %[[NEXT]] : i32 to index
// LINALG: %[[NONNEG:.*]] = arith.maxsi %[[INDEX]], %{{.*}} : index
// LINALG: %[[LENGTH:.*]] = arith.minsi %[[NONNEG]], %{{.*}} : index
// LINALG: %[[SRC:.*]] = memref.subview {{.*}}[0] [%[[LENGTH]]] [1]
// LINALG: %[[DST:.*]] = memref.subview {{.*}}[0] [%[[LENGTH]]] [1]
// LINALG: memref.copy %[[SRC]], %[[DST]]
// LINALG: scf.yield %[[NEXT]], {{.*}} : i32, tensor<16xf32>
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @prefix_history(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>,
                                %steps: i32, %initial: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %c12 = arith.constant 12 : i32
    %zeros = arith.constant dense<0.0> : tensor<16xf32>
    %lane = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %init_bound = tt.splat %initial : i32 -> tensor<16xi32>
    %init = arith.cmpi slt, %lane, %init_bound : tensor<16xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %result:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%mask = %init, %acc = %zeros) -> (tensor<16xi1>, tensor<16xf32>) : i32 {
      %odd = arith.andi %i, %c1 : i32
      %even = arith.cmpi eq, %odd, %c0 : i32
      %limit = arith.select %even, %c4, %c12 : i32
      %bound = tt.splat %limit : i32 -> tensor<16xi32>
      %current = arith.cmpi slt, %lane, %bound : tensor<16xi32>
      %next = arith.andi %current, %mask : tensor<16xi1>
      %value = tt.load %ptrs, %next, %zeros : tensor<16x!tt.ptr<f32>>
      %sum = arith.addf %acc, %value : tensor<16xf32>
      scf.yield %next, %sum : tensor<16xi1>, tensor<16xf32>
    }
    %output = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %output_ptrs = tt.addptr %output, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %output_ptrs, %result#1 : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// An invariant mask can still use its initial continuous range even when a
// while permutes the before/after slots.
// LINALG-LABEL: func.func @invariant_while_mask(
// LINALG: %[[INDEX:.*]] = arith.index_cast %arg5 : i32 to index
// LINALG: %[[NONNEG:.*]] = arith.maxsi %[[INDEX]], {{.*}} : index
// LINALG: %[[LEN:.*]] = arith.minsi %[[NONNEG]], {{.*}} : index
// LINALG: %[[LOOP:.*]]:2 = scf.while (%[[ITER:[^ ]+]] = {{[^,]+}}, %[[OLD:[^ ]+]] = {{[^)]+}}) : (i32, tensor<16xf32>) -> (i32, tensor<16xf32>)
// LINALG: scf.condition({{.*}}) %[[ITER]], %[[OLD]] : i32, tensor<16xf32>
// LINALG: } do {
// LINALG: ^bb0(%[[I:[^:]+]]: i32, %[[ACC:[^:]+]]: tensor<16xf32>):
// LINALG: %[[SRC:.*]] = memref.subview {{.*}}[0] [%[[LEN]]] [1]
// LINALG: %[[DST:.*]] = memref.subview {{.*}}[0] [%[[LEN]]] [1]
// LINALG: memref.copy %[[SRC]], %[[DST]]
// LINALG: %[[SUM:.*]] = arith.addf %[[ACC]],
// LINALG: %[[NEXT:.*]] = arith.addi %[[I]],
// LINALG: scf.yield %[[NEXT]], %[[SUM]] : i32, tensor<16xf32>
// LINALG: bufferization.materialize_in_destination %[[LOOP]]#1
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @invariant_while_mask(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>, %steps: i32, %limit: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zeros = arith.constant dense<0.0> : tensor<16xf32>
    %lane = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %bound = tt.splat %limit : i32 -> tensor<16xi32>
    %init = arith.cmpi slt, %lane, %bound : tensor<16xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %result:3 = scf.while (%i = %c0, %mask = %init, %acc = %zeros) : (i32, tensor<16xi1>, tensor<16xf32>) -> (tensor<16xi1>, i32, tensor<16xf32>) {
      %keep = arith.cmpi slt, %i, %steps : i32
      scf.condition(%keep) %mask, %i, %acc : tensor<16xi1>, i32, tensor<16xf32>
    } do {
    ^bb0(%mask: tensor<16xi1>, %i: i32, %acc: tensor<16xf32>):
      %value = tt.load %ptrs, %mask, %zeros : tensor<16x!tt.ptr<f32>>
      %sum = arith.addf %acc, %value : tensor<16xf32>
      %inc = arith.addi %i, %c1 : i32
      scf.yield %inc, %mask, %sum : i32, tensor<16xi1>, tensor<16xf32>
    }
    %output = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %output_ptrs = tt.addptr %output, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %output_ptrs, %result#2 : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Keep pre-update users and the loop result tied to their own boundaries.
// This also exercises an all-true initial mask and zero-trip result semantics.
// LINALG-LABEL: func.func @prefix_before_and_after(
// LINALG: %[[LOOP:.*]]:2 = scf.for {{.*}} iter_args(%[[BOUND:[^ ]+]] = {{[^,]+}}, %[[ACC:[^ ]+]] = {{[^)]+}}) -> (i32, tensor<16xf32>)
// LINALG: %[[IDX:.*]] = arith.index_cast %[[BOUND]] : i32 to index
// LINALG: %[[NONNEG:.*]] = arith.maxsi %[[IDX]], {{.*}} : index
// LINALG: %[[LEN:.*]] = arith.minsi %[[NONNEG]], {{.*}} : index
// LINALG: %[[SRC:.*]] = memref.subview {{.*}}[0] [%[[LEN]]] [1]
// LINALG: %[[DST:.*]] = memref.subview {{.*}}[0] [%[[LEN]]] [1]
// LINALG: memref.copy %[[SRC]], %[[DST]]
// LINALG: %[[SUM:.*]] = arith.addf %[[ACC]],
// LINALG: %[[NEXT:.*]] = arith.minsi %[[BOUND]], {{.*}} : i32
// LINALG: scf.yield %[[NEXT]], %[[SUM]] : i32, tensor<16xf32>
// LINALG: %[[B:.*]] = linalg.fill ins(%[[LOOP]]#0 : i32)
// LINALG: %[[MASK:.*]] = arith.cmpi slt, {{.*}}, %[[B]] : tensor<16xi32>
// LINALG: %[[FINAL:.*]] = arith.extui %[[MASK]] : tensor<16xi1> to tensor<16xi32>
// LINALG: bufferization.materialize_in_destination %[[FINAL]]
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @prefix_before_and_after(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>,
                                         %mask_out: !tt.ptr<i32>, %steps: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c15 = arith.constant 15 : i32
    %init = arith.constant dense<true> : tensor<16xi1>
    %zeros = arith.constant dense<0.0> : tensor<16xf32>
    %lane = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %result:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%mask = %init, %acc = %zeros) -> (tensor<16xi1>, tensor<16xf32>) : i32 {
      %value = tt.load %ptrs, %mask, %zeros : tensor<16x!tt.ptr<f32>>
      %sum = arith.addf %acc, %value : tensor<16xf32>
      %limit = arith.subi %c15, %i : i32
      %bound = tt.splat %limit : i32 -> tensor<16xi32>
      %current = arith.cmpi slt, %lane, %bound : tensor<16xi32>
      %next = arith.andi %mask, %current : tensor<16xi1>
      scf.yield %next, %sum : tensor<16xi1>, tensor<16xf32>
    }
    %output = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %output_ptrs = tt.addptr %output, %lane : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %output_ptrs, %result#1 : tensor<16x!tt.ptr<f32>>
    %mask_base = tt.splat %mask_out : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %mask_ptrs = tt.addptr %mask_base, %lane : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %final = arith.extui %result#0 : tensor<16xi1> to tensor<16xi32>
    tt.store %mask_ptrs, %final : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}
