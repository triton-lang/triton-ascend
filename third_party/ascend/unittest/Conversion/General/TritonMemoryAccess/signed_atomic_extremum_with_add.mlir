// RUN: triton-opt %s --triton-memory-access --verify-each | FileCheck %s

// Different programs take the two branches. The i32 and f32 arguments can
// alias. A runtime lane mask forces the observed MAX onto the scalar CAS
// path, and the unused FADD must use compatible synchronization.
// CHECK-LABEL: tt.func public @signed_max_and_fadd
// CHECK: scf.for
// CHECK: %[[MASKED_MAX:.*]] = scf.if
// CHECK: %[[MAX_OLD:.*]] = scf.while
// CHECK: arith.maxsi
// CHECK: hfusion.atomic_cas
// CHECK: scf.yield %[[MAX_OLD]]
// CHECK: memref.store %[[MASKED_MAX]],
// CHECK: %[[LOCK:.*]] = hivm.hir.create_sync_block_lock {hivm.sync_block_lock_unordered}
// CHECK: hivm.hir.sync_block_lock {hivm.sync_block_lock_unordered} lock_var(%[[LOCK]]
// CHECK-NOT: memref.copy
// CHECK: hivm.hir.store
// CHECK-SAME: {already_sync} atomic = <add>
// CHECK: hivm.hir.sync_block_unlock {hivm.sync_block_lock_unordered} lock_var(%[[LOCK]]
// CHECK: tt.return
tt.func public @signed_max_and_fadd(%signed: !tt.ptr<i32>, %float: !tt.ptr<f32>,
                                   %old: !tt.ptr<i32>, %value: tensor<32xi32>,
                                   %addend: tensor<32xf32>, %mask: tensor<32xi1>,
                                   %is_extremum: i1) {
  %lanes = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  scf.if %is_extremum {
    %signed_base = tt.splat %signed : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
    %signed_ptrs = tt.addptr %signed_base, %lanes : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
    %observed = tt.atomic_rmw max, relaxed, gpu, %signed_ptrs, %value, %mask : (tensor<32x!tt.ptr<i32>>, tensor<32xi32>, tensor<32xi1>) -> tensor<32xi32>
    %old_base = tt.splat %old : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
    %old_ptrs = tt.addptr %old_base, %lanes : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
    tt.store %old_ptrs, %observed, %mask : tensor<32x!tt.ptr<i32>>
  } else {
    %float_base = tt.splat %float : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %float_ptrs = tt.addptr %float_base, %lanes : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %discarded = tt.atomic_rmw fadd, relaxed, gpu, %float_ptrs, %addend : (tensor<32x!tt.ptr<f32>>, tensor<32xf32>) -> tensor<32xf32>
  }
  tt.return
}

// CHECK-LABEL: tt.func public @signed_min_and_fadd
// CHECK: scf.for
// CHECK: %[[MASKED_MIN:.*]] = scf.if
// CHECK: %[[MIN_OLD:.*]] = scf.while
// CHECK: arith.minsi
// CHECK: hfusion.atomic_cas
// CHECK: scf.yield %[[MIN_OLD]]
// CHECK: memref.store %[[MASKED_MIN]],
// CHECK: %[[LOCK:.*]] = hivm.hir.create_sync_block_lock {hivm.sync_block_lock_unordered}
// CHECK: hivm.hir.sync_block_lock {hivm.sync_block_lock_unordered} lock_var(%[[LOCK]]
// CHECK-NOT: memref.copy
// CHECK: hivm.hir.store
// CHECK-SAME: {already_sync} atomic = <add>
// CHECK: hivm.hir.sync_block_unlock {hivm.sync_block_lock_unordered} lock_var(%[[LOCK]]
// CHECK: tt.return
tt.func public @signed_min_and_fadd(%signed: !tt.ptr<i32>, %float: !tt.ptr<f32>,
                                   %old: !tt.ptr<i32>, %value: tensor<32xi32>,
                                   %addend: tensor<32xf32>, %mask: tensor<32xi1>,
                                   %is_extremum: i1) {
  %lanes = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  scf.if %is_extremum {
    %signed_base = tt.splat %signed : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
    %signed_ptrs = tt.addptr %signed_base, %lanes : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
    %observed = tt.atomic_rmw min, relaxed, gpu, %signed_ptrs, %value, %mask : (tensor<32x!tt.ptr<i32>>, tensor<32xi32>, tensor<32xi1>) -> tensor<32xi32>
    %old_base = tt.splat %old : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
    %old_ptrs = tt.addptr %old_base, %lanes : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
    tt.store %old_ptrs, %observed, %mask : tensor<32x!tt.ptr<i32>>
  } else {
    %float_base = tt.splat %float : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %float_ptrs = tt.addptr %float_base, %lanes : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %discarded = tt.atomic_rmw fadd, relaxed, gpu, %float_ptrs, %addend : (tensor<32x!tt.ptr<f32>>, tensor<32xf32>) -> tensor<32xf32>
  }
  tt.return
}
