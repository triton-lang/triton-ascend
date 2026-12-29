// RUN: triton-opt %s --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefixes=SINGLE,OPT
// RUN: cat %s %S/mixed_atomic_extrema.mlir | triton-opt --triton-optimize-memory-access --verify-each | FileCheck %s --check-prefix=OPT

// Even with unused results, the bit pattern stored by the pair is observable.
// SINGLE-LABEL: tt.func public @float_max(
// SINGLE: tt.atomic_rmw max, acq_rel, gpu, {{.*}} : (!tt.ptr<i32>, i32, i1) -> i32
// SINGLE: tt.atomic_rmw umin, acq_rel, gpu, {{.*}} : (!tt.ptr<i32>, i32, i1) -> i32
// SINGLE: tt.return
tt.func public @float_max(%p: !tt.ptr<f32>, %value: f32) {
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %a = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i32>, i32, i1) -> i32
  %b = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}

// A standalone unsigned update has side effects even when its result is dead.
// OPT-LABEL: tt.func public @standalone_umax
// OPT-DAG: %[[PTR:.*]] = tt.bitcast %arg0 : !tt.ptr<f32> -> !tt.ptr<i32>
// OPT-DAG: %[[BITS:.*]] = tt.bitcast %arg1 : f32 -> i32
// OPT: tt.atomic_rmw umax, acq_rel, gpu, %[[PTR]], %[[BITS]], %arg2 : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.return
tt.func public @standalone_umax(%p: !tt.ptr<f32>, %value: f32, %mask: i1) {
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %bits = tt.bitcast %value : f32 -> i32
  %old = tt.atomic_rmw umax, acq_rel, gpu, %ptr, %bits, %mask : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}

// Both predicates guard the signed integer update.
// OPT-LABEL: tt.func public @signed_min_with_two_predicates
// OPT-DAG: %[[PTR:.*]] = tt.bitcast %arg0 : !tt.ptr<f32> -> !tt.ptr<i32>
// OPT-DAG: %[[BITS:.*]] = tt.bitcast %arg1 : f32 -> i32
// OPT-DAG: %[[MASK:.*]] = arith.andi %arg2, %arg3 : i1
// OPT: tt.atomic_rmw min, acq_rel, gpu, %[[PTR]], %[[BITS]], %[[MASK]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.return
tt.func public @signed_min_with_two_predicates(%p: !tt.ptr<f32>, %value: f32, %a: i1, %b: i1) {
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %bits = tt.bitcast %value : f32 -> i32
  %mask = arith.andi %a, %b : i1
  %old = tt.atomic_rmw min, acq_rel, gpu, %ptr, %bits, %mask : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}

// OPT-LABEL: tt.func public @different_addresses
// OPT-DAG: %[[PTR:.*]] = tt.bitcast %arg0 : !tt.ptr<f32> -> !tt.ptr<i32>
// OPT-DAG: %[[OTHER:.*]] = tt.bitcast %arg2 : !tt.ptr<f32> -> !tt.ptr<i32>
// OPT-DAG: %[[BITS:.*]] = tt.bitcast %arg1 : f32 -> i32
// OPT: %[[SIGN:.*]] = arith.shrui %[[BITS]],
// OPT-DAG: %[[POS:.*]] = arith.cmpi eq, %[[SIGN]],
// OPT-DAG: %[[NEG:.*]] = arith.cmpi ne, %[[SIGN]],
// OPT: tt.atomic_rmw max, acq_rel, gpu, %[[PTR]], %[[BITS]], %[[POS]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.atomic_rmw umin, acq_rel, gpu, %[[OTHER]], %[[BITS]], %[[NEG]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.return
tt.func public @different_addresses(%p: !tt.ptr<f32>, %value: f32, %q: !tt.ptr<f32>) {
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %other = tt.bitcast %q : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %x = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i32>, i32, i1) -> i32
  %y = tt.atomic_rmw umin, acq_rel, gpu, %other, %bits, %neg : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}

// OPT-LABEL: tt.func public @different_masks
// OPT-DAG: %[[PTR:.*]] = tt.bitcast %arg0 : !tt.ptr<f32> -> !tt.ptr<i32>
// OPT-DAG: %[[BITS:.*]] = tt.bitcast %arg1 : f32 -> i32
// OPT: %[[SIGN:.*]] = arith.shrui %[[BITS]],
// OPT-DAG: %[[POS:.*]] = arith.cmpi eq, %[[SIGN]],
// OPT-DAG: %[[NEG:.*]] = arith.cmpi ne, %[[SIGN]],
// OPT-DAG: %[[POS_MASK:.*]] = arith.andi %arg2, %[[POS]] : i1
// OPT-DAG: %[[NEG_MASK:.*]] = arith.andi %arg3, %[[NEG]] : i1
// OPT: tt.atomic_rmw max, acq_rel, gpu, %[[PTR]], %[[BITS]], %[[POS_MASK]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.atomic_rmw umin, acq_rel, gpu, %[[PTR]], %[[BITS]], %[[NEG_MASK]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.return
tt.func public @different_masks(%p: !tt.ptr<f32>, %value: f32, %a: i1, %b: i1) {
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %pos_mask = arith.andi %a, %pos : i1
  %neg_mask = arith.andi %b, %neg : i1
  %x = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos_mask : (!tt.ptr<i32>, i32, i1) -> i32
  %y = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg_mask : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}

// OPT-LABEL: tt.func public @different_memory_orders
// OPT-DAG: %[[PTR:.*]] = tt.bitcast %arg0 : !tt.ptr<f32> -> !tt.ptr<i32>
// OPT-DAG: %[[BITS:.*]] = tt.bitcast %arg1 : f32 -> i32
// OPT: %[[SIGN:.*]] = arith.shrui %[[BITS]],
// OPT-DAG: %[[POS:.*]] = arith.cmpi eq, %[[SIGN]],
// OPT-DAG: %[[NEG:.*]] = arith.cmpi ne, %[[SIGN]],
// OPT: tt.atomic_rmw max, acq_rel, gpu, %[[PTR]], %[[BITS]], %[[POS]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.atomic_rmw umin, relaxed, gpu, %[[PTR]], %[[BITS]], %[[NEG]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: tt.return
tt.func public @different_memory_orders(%p: !tt.ptr<f32>, %value: f32) {
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %x = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i32>, i32, i1) -> i32
  %y = tt.atomic_rmw umin, relaxed, gpu, %ptr, %bits, %neg : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}

// Keep the sign partition, the explicit mask, and both observed old values.
// OPT-LABEL: tt.func public @masked_old_value(
// OPT-DAG: %[[POS:.*]] = arith.cmpi eq,
// OPT-DAG: %[[NEG:.*]] = arith.cmpi ne,
// OPT: %[[A:.*]] = arith.andi %[[POS]], %arg2
// OPT: %[[X:.*]] = tt.atomic_rmw min, acq_rel, gpu, {{.*}}, %[[A]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: %[[B:.*]] = arith.andi %arg2, %[[NEG]]
// OPT: %[[Y:.*]] = tt.atomic_rmw umax, acq_rel, gpu, {{.*}}, %[[B]] : (!tt.ptr<i32>, i32, i1) -> i32
// OPT: %[[OLD:.*]] = arith.select %[[POS]], %[[X]], %[[Y]] : i32
// OPT: %[[OUT:.*]] = tt.bitcast %[[OLD]] : i32 -> f32
// OPT: tt.return %[[OUT]] : f32
tt.func public @masked_old_value(%p: !tt.ptr<f32>, %value: f32, %enabled: i1) -> f32 {
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %a = arith.andi %pos, %enabled : i1
  %x = tt.atomic_rmw min, acq_rel, gpu, %ptr, %bits, %a : (!tt.ptr<i32>, i32, i1) -> i32
  %b = arith.andi %enabled, %neg : i1
  %y = tt.atomic_rmw umax, acq_rel, gpu, %ptr, %bits, %b : (!tt.ptr<i32>, i32, i1) -> i32
  %old = arith.select %pos, %x, %y : i32
  %result = tt.bitcast %old : i32 -> f32
  tt.return %result : f32
}

// OPT-LABEL: tt.func public @observed_integer(
// OPT: %[[INT:.*]] = tt.atomic_rmw max,
// OPT: tt.atomic_rmw umin,
// OPT: tt.return %[[INT]] : i32
tt.func public @observed_integer(%p: !tt.ptr<f32>, %value: f32) -> i32 {
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %a = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i32>, i32, i1) -> i32
  %b = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return %a : i32
}

// Compatible shapes on the bitcast do not imply exact atomic operand types.
// OPT-LABEL: tt.func public @different_shapes(
// OPT: tt.atomic_rmw max,
// OPT: tt.atomic_rmw umin,
// OPT: tt.return
tt.func public @different_shapes(%p: tensor<4x!tt.ptr<f32>>, %value: tensor<?xf32>) {
  %shift = arith.constant dense<31> : tensor<4xi32>
  %zero = arith.constant dense<0> : tensor<4xi32>
  %bits = tt.bitcast %value : tensor<?xf32> -> tensor<4xi32>
  %ptr = tt.bitcast %p : tensor<4x!tt.ptr<f32>> -> tensor<4x!tt.ptr<i32>>
  %sign = arith.shrui %bits, %shift : tensor<4xi32>
  %pos = arith.cmpi eq, %sign, %zero : tensor<4xi32>
  %neg = arith.cmpi ne, %sign, %zero : tensor<4xi32>
  %a = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>, tensor<4xi1>) -> tensor<4xi32>
  %b = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg : (tensor<4x!tt.ptr<i32>>, tensor<4xi32>, tensor<4xi1>) -> tensor<4xi32>
  tt.return
}

// OPT-LABEL: tt.func public @wrong_bit(
// OPT: tt.atomic_rmw max,
// OPT: tt.atomic_rmw umin,
// OPT: tt.return
tt.func public @wrong_bit(%p: !tt.ptr<f64>, %value: f64) {
  %shift = arith.constant 31 : i64
  %zero = arith.constant 0 : i64
  %bits = tt.bitcast %value : f64 -> i64
  %ptr = tt.bitcast %p : !tt.ptr<f64> -> !tt.ptr<i64>
  %sign = arith.shrui %bits, %shift : i64
  %pos = arith.cmpi eq, %sign, %zero : i64
  %neg = arith.cmpi ne, %sign, %zero : i64
  %a = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i64>, i64, i1) -> i64
  %b = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg : (!tt.ptr<i64>, i64, i1) -> i64
  tt.return
}

// OPT-LABEL: tt.func public @intervening_store(
// OPT: tt.atomic_rmw max,
// OPT: tt.store
// OPT: tt.atomic_rmw umin,
// OPT: tt.return
tt.func public @intervening_store(%p: !tt.ptr<f32>, %value: f32) {
  %shift = arith.constant 31 : i32
  %zero = arith.constant 0 : i32
  %bits = tt.bitcast %value : f32 -> i32
  %ptr = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
  %sign = arith.shrui %bits, %shift : i32
  %pos = arith.cmpi eq, %sign, %zero : i32
  %neg = arith.cmpi ne, %sign, %zero : i32
  %a = tt.atomic_rmw max, acq_rel, gpu, %ptr, %bits, %pos : (!tt.ptr<i32>, i32, i1) -> i32
  tt.store %p, %value : !tt.ptr<f32>
  %b = tt.atomic_rmw umin, acq_rel, gpu, %ptr, %bits, %neg : (!tt.ptr<i32>, i32, i1) -> i32
  tt.return
}
