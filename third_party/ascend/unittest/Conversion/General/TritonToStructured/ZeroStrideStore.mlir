// RUN: triton-opt '--triton-to-structured' --verify-each --split-input-file %s | FileCheck %s
// RUN: triton-opt '--triton-to-structured=optimize-dynamic-offset=true' --verify-each --split-input-file %s | FileCheck %s

// Regression tests for non-singleton zero-stride stores and atomics in
// TritonToStructured. PtrState::createAddPtrOp drops zero-stride axes, which
// is valid for loads (restored via materializeImplicitBroadcast) but would
// mismatch the full-rank value/cmp operands on stores and atomics.

// Case 1 (issue #4046): 1D splat pointer with a broadcast value.
// Rebuilding the pointer dropped its axis to scalar !tt.ptr<i32> while the
// value remained tensor<8xi32>, failing tt.store verification.
module {
  tt.func public @copy_to_zero_stride(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>) {
    %src_ptr = tt.splat %src : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %one = tt.load %src_ptr : tensor<1x!tt.ptr<i32>>
    %value = tt.broadcast %one : tensor<1xi32> -> tensor<8xi32>
    %dst_ptr = tt.splat %dst : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    tt.store %dst_ptr, %value : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @copy_to_zero_stride(
// CHECK-SAME: %[[SRC:.*]]: !tt.ptr<i32>, %[[DST:.*]]: !tt.ptr<i32>)
// CHECK: %[[DST_PTR:.*]] = tt.splat %[[DST]] : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
// CHECK: tt.store %[[DST_PTR]], %{{.*}} : tensor<8x!tt.ptr<i32>>
// CHECK: tt.return

// -----

// Case 2: 2D masked partial zero-stride store whose pointer is an addptr
// (not a direct tt.broadcast), so StoreBroadcastConverter does not rewrite it
// and MaskAnalysis succeeds on the broadcast mask. StoreConverter must still
// keep the full-rank [8, 4] store intact.
module {
  tt.func public @masked_partial_zero_stride_store(
      %dst: !tt.ptr<i32>, %base_off: i32, %n: i32, %val: tensor<8x4xi32>) {
    %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %row = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %bcast = tt.broadcast %row : tensor<1x4xi32> -> tensor<8x4xi32>
    %base = tt.splat %base_off : i32 -> tensor<8x4xi32>
    %off = arith.addi %bcast, %base : tensor<8x4xi32>
    %ptr_splat = tt.splat %dst : !tt.ptr<i32> -> tensor<8x4x!tt.ptr<i32>>
    %ptr = tt.addptr %ptr_splat, %off : tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>
    %n_splat = tt.splat %n : i32 -> tensor<4xi32>
    %cmp = arith.cmpi slt, %range, %n_splat : tensor<4xi32>
    %cmp_row = tt.expand_dims %cmp {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
    %mask = tt.broadcast %cmp_row : tensor<1x4xi1> -> tensor<8x4xi1>
    tt.store %ptr, %val, %mask : tensor<8x4x!tt.ptr<i32>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @masked_partial_zero_stride_store(
// CHECK: tt.store %{{.*}}, %{{.*}}, %{{.*}} : tensor<8x4x!tt.ptr<i32>>
// CHECK: tt.return

// -----

// Case 3: 1D remainder offset sets shouldLinearize=true in PtrAnalysis while
// also introducing a zero-stride split axis ([0, 1] over [4, 4]). Keeping the
// original store avoids dropping the zero-stride axis to tensor<4x!tt.ptr<i32>>
// against a reshaped tensor<4x4xi32> value.
module {
  tt.func public @rem_zero_stride_store(%dst: !tt.ptr<i32>, %val: tensor<16xi32>) {
    %c4 = arith.constant dense<4> : tensor<16xi32>
    %range = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %rem = arith.remsi %range, %c4 : tensor<16xi32>
    %ptr_splat = tt.splat %dst : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %ptr = tt.addptr %ptr_splat, %rem : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    tt.store %ptr, %val : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @rem_zero_stride_store(
// CHECK: tt.store %{{.*}}, %{{.*}} : tensor<16x!tt.ptr<i32>>
// CHECK: tt.return

// -----

// Case 4: 2D store with strides [1, 0] reaches ImplicitPermute::StoreConverter
// where analyzePermute would otherwise permute [0, 1] -> [1, 0] and
// createAddPtrOp would drop the zero-stride axis to tensor<8x!tt.ptr<i32>>
// while materializeImplicitPermute produces tensor<4x8xi32>.
module {
  tt.func public @partial_zero_stride_store_implicit_permute(
      %dst: !tt.ptr<i32>, %base_off: i32, %val: tensor<8x4xi32>) {
    %range = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %col = tt.expand_dims %range {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %bcast = tt.broadcast %col : tensor<8x1xi32> -> tensor<8x4xi32>
    %base = tt.splat %base_off : i32 -> tensor<8x4xi32>
    %off = arith.addi %bcast, %base : tensor<8x4xi32>
    %ptr_splat = tt.splat %dst : !tt.ptr<i32> -> tensor<8x4x!tt.ptr<i32>>
    %ptr = tt.addptr %ptr_splat, %off : tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>
    tt.store %ptr, %val : tensor<8x4x!tt.ptr<i32>>
    tt.return
  }
}

// CHECK-LABEL: tt.func public @partial_zero_stride_store_implicit_permute(
// CHECK-NOT: tt.trans
// CHECK-NOT: ImplicitPermuteHandled
// CHECK: tt.store %{{.*}}, %{{.*}} : tensor<8x4x!tt.ptr<i32>>
// CHECK: tt.return

// -----

// Case 5: Same [1, 0] stride layout on tt.atomic_rmw reaches
// ImplicitPermute::AtomicRMWConverter and must not drop the zero-stride axis.
module {
  tt.func public @partial_zero_stride_atomic_rmw_implicit_permute(
      %dst: !tt.ptr<i32>, %base_off: i32, %val: tensor<8x4xi32>) -> tensor<8x4xi32> {
    %range = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %col = tt.expand_dims %range {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %bcast = tt.broadcast %col : tensor<8x1xi32> -> tensor<8x4xi32>
    %base = tt.splat %base_off : i32 -> tensor<8x4xi32>
    %off = arith.addi %bcast, %base : tensor<8x4xi32>
    %ptr_splat = tt.splat %dst : !tt.ptr<i32> -> tensor<8x4x!tt.ptr<i32>>
    %ptr = tt.addptr %ptr_splat, %off : tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>
    %old = tt.atomic_rmw add, acq_rel, gpu, %ptr, %val : (tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>) -> tensor<8x4xi32>
    tt.return %old : tensor<8x4xi32>
  }
}

// CHECK-LABEL: tt.func public @partial_zero_stride_atomic_rmw_implicit_permute(
// CHECK-NOT: tt.trans
// CHECK-NOT: ImplicitPermuteHandled
// CHECK: tt.atomic_rmw add, acq_rel, gpu, %{{.*}}, %{{.*}} : (tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>) -> tensor<8x4xi32>
// CHECK: tt.return

// -----

// Case 6: Same [1, 0] stride layout on tt.atomic_cas reaches
// ImplicitPermute::AtomicCASConverter and must not drop the zero-stride axis.
module {
  tt.func public @partial_zero_stride_atomic_cas_implicit_permute(
      %dst: !tt.ptr<i32>, %base_off: i32, %cmp: tensor<8x4xi32>, %val: tensor<8x4xi32>) -> tensor<8x4xi32> {
    %range = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %col = tt.expand_dims %range {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %bcast = tt.broadcast %col : tensor<8x1xi32> -> tensor<8x4xi32>
    %base = tt.splat %base_off : i32 -> tensor<8x4xi32>
    %off = arith.addi %bcast, %base : tensor<8x4xi32>
    %ptr_splat = tt.splat %dst : !tt.ptr<i32> -> tensor<8x4x!tt.ptr<i32>>
    %ptr = tt.addptr %ptr_splat, %off : tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>
    %old = tt.atomic_cas acq_rel, gpu, %ptr, %cmp, %val : (tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>, tensor<8x4xi32>) -> tensor<8x4xi32>
    tt.return %old : tensor<8x4xi32>
  }
}

// CHECK-LABEL: tt.func public @partial_zero_stride_atomic_cas_implicit_permute(
// CHECK-NOT: tt.trans
// CHECK-NOT: ImplicitPermuteHandled
// CHECK: tt.atomic_cas acq_rel, gpu, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<8x4x!tt.ptr<i32>>, tensor<8x4xi32>, tensor<8x4xi32>) -> tensor<8x4xi32>
// CHECK: tt.return

// -----

// Control: zero-stride loads still compress to a scalar load + splat.
module {
  tt.func public @zero_stride_load_still_compresses(%src: !tt.ptr<i32>) -> tensor<8xi32> {
    %src_ptr = tt.splat %src : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %val = tt.load %src_ptr : tensor<8x!tt.ptr<i32>>
    tt.return %val : tensor<8xi32>
  }
}

// CHECK-LABEL: tt.func public @zero_stride_load_still_compresses(
// CHECK: %[[VAL:.*]] = tt.load %{{.*}} : !tt.ptr<i32>
// CHECK: %[[SPLAT:.*]] = tt.splat %[[VAL]] : i32 -> tensor<8xi32>
// CHECK: tt.return %[[SPLAT]] : tensor<8xi32>
