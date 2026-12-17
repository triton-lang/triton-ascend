// RUN: triton-opt --discrete-mask-access-conversion --split-input-file --verify-each %s | FileCheck %s --check-prefix=PREFIX --implicit-check-not=sync_block_lock --implicit-check-not=SimdDiscreteMask
// RUN: triton-opt --discrete-mask-access-conversion --triton-to-unstructure --triton-to-linalg --split-input-file --verify-each %s | FileCheck %s --check-prefix=LINALG --implicit-check-not=sync_block_lock --implicit-check-not=indirect_store

// A prefix mask merged across scf.if must stay a continuous mask with
// effective bound select(cond, bound_a, bound_b); it must not degrade to
// the discrete locked full-block RMW store (issue #3927).
// PREFIX-LABEL: tt.func public @merged_prefix_mask_store
// PREFIX: %[[BOUND:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : i32
// PREFIX: %[[SPLAT:.*]] = tt.splat %[[BOUND]] : i32 -> tensor<4096xi32>
// PREFIX: %[[MASK:.*]] = arith.cmpi slt, %{{.*}}, %[[SPLAT]] : tensor<4096xi32>
// PREFIX: tt.store %{{.*}}, %{{.*}}, %[[MASK]] : tensor<4096x!tt.ptr<i64>>
// PREFIX: tt.return
// LINALG-LABEL: func.func @merged_prefix_mask_store
// LINALG: memref.subview
// LINALG: bufferization.materialize_in_destination
// LINALG: return
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @merged_prefix_mask_store(%out: !tt.ptr<i64>,
                                           %src: !tt.ptr<i32>,
                                           %cond: i1, %n_a: i32) {
    %lane = tt.make_range {start = 0 : i32, end = 4096 : i32} : tensor<4096xi32>
    %src_base = tt.splat %src : !tt.ptr<i32> -> tensor<4096x!tt.ptr<i32>>
    %src_ptrs = tt.addptr %src_base, %lane : tensor<4096x!tt.ptr<i32>>, tensor<4096xi32>
    %out_base = tt.splat %out : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %out_ptrs = tt.addptr %out_base, %lane : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
    %zeros = arith.constant dense<0> : tensor<4096xi32>
    %result:2 = scf.if %cond -> (tensor<4096xi1>, tensor<4096xi64>) {
      %bound_a = tt.splat %n_a : i32 -> tensor<4096xi32>
      %mask_a = arith.cmpi slt, %lane, %bound_a : tensor<4096xi32>
      %val_a = tt.load %src_ptrs, %mask_a, %zeros : tensor<4096x!tt.ptr<i32>>
      %ext_a = arith.extsi %val_a : tensor<4096xi32> to tensor<4096xi64>
      scf.yield %mask_a, %ext_a : tensor<4096xi1>, tensor<4096xi64>
    } else {
      %c2048 = arith.constant 2048 : i32
      %bound_b = tt.splat %c2048 : i32 -> tensor<4096xi32>
      %mask_b = arith.cmpi slt, %lane, %bound_b : tensor<4096xi32>
      %val_b = tt.load %src_ptrs, %mask_b, %zeros : tensor<4096x!tt.ptr<i32>>
      %ext_b = arith.extsi %val_b : tensor<4096xi32> to tensor<4096xi64>
      scf.yield %mask_b, %ext_b : tensor<4096xi1>, tensor<4096xi64>
    }
    tt.store %out_ptrs, %result#1, %result#0 : tensor<4096x!tt.ptr<i64>>
    tt.return
  }
}

// -----

// The issue's loop form: col = start + arange inside scf.for, the merged
// mask is col < n_a / col < N_B with a shared store after the scf.if.
// PREFIX-LABEL: tt.func public @merged_offset_prefix_mask_store
// PREFIX: %[[COL:.*]] = arith.addi %{{.*}}, %{{.*}} : tensor<4096xi32>
// PREFIX: %[[BOUND:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : i32
// PREFIX: %[[SPLAT:.*]] = tt.splat %[[BOUND]] : i32 -> tensor<4096xi32>
// PREFIX: %[[MASK:.*]] = arith.cmpi slt, %[[COL]], %[[SPLAT]] : tensor<4096xi32>
// PREFIX: tt.store %{{.*}}, %{{.*}}, %[[MASK]] : tensor<4096x!tt.ptr<i64>>
// PREFIX: tt.return
// LINALG-LABEL: func.func @merged_offset_prefix_mask_store
// LINALG: memref.subview
// LINALG: return
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  tt.func public @merged_offset_prefix_mask_store(%out: !tt.ptr<i64>,
                                                  %src: !tt.ptr<i32>,
                                                  %cond: i1, %n_a: i32,
                                                  %steps: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4096 = arith.constant 4096 : i32
    %lane = tt.make_range {start = 0 : i32, end = 4096 : i32} : tensor<4096xi32>
    %src_base = tt.splat %src : !tt.ptr<i32> -> tensor<4096x!tt.ptr<i32>>
    %out_base = tt.splat %out : !tt.ptr<i64> -> tensor<4096x!tt.ptr<i64>>
    %zeros = arith.constant dense<0> : tensor<4096xi32>
    scf.for %i = %c0 to %steps step %c1 : i32 {
      %start = arith.muli %i, %c4096 : i32
      %start_splat = tt.splat %start : i32 -> tensor<4096xi32>
      %col = arith.addi %start_splat, %lane : tensor<4096xi32>
      %src_ptrs = tt.addptr %src_base, %col : tensor<4096x!tt.ptr<i32>>, tensor<4096xi32>
      %out_ptrs = tt.addptr %out_base, %col : tensor<4096x!tt.ptr<i64>>, tensor<4096xi32>
      %result:2 = scf.if %cond -> (tensor<4096xi1>, tensor<4096xi64>) {
        %bound_a = tt.splat %n_a : i32 -> tensor<4096xi32>
        %mask_a = arith.cmpi slt, %col, %bound_a : tensor<4096xi32>
        %val_a = tt.load %src_ptrs, %mask_a, %zeros : tensor<4096x!tt.ptr<i32>>
        %ext_a = arith.extsi %val_a : tensor<4096xi32> to tensor<4096xi64>
        scf.yield %mask_a, %ext_a : tensor<4096xi1>, tensor<4096xi64>
      } else {
        %c8192 = arith.constant 8192 : i32
        %bound_b = tt.splat %c8192 : i32 -> tensor<4096xi32>
        %mask_b = arith.cmpi slt, %col, %bound_b : tensor<4096xi32>
        %val_b = tt.load %src_ptrs, %mask_b, %zeros : tensor<4096x!tt.ptr<i32>>
        %ext_b = arith.extsi %val_b : tensor<4096xi32> to tensor<4096xi64>
        scf.yield %mask_b, %ext_b : tensor<4096xi1>, tensor<4096xi64>
      }
      tt.store %out_ptrs, %result#1, %result#0 : tensor<4096x!tt.ptr<i64>>
    }
    tt.return
  }
}
