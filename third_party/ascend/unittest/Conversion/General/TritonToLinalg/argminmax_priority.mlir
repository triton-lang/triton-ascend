// RUN: triton-opt --triton-to-linalg="named-ops=True" --split-input-file %s | FileCheck %s
// RUN: triton-opt --triton-to-linalg="named-ops=True compile-on-910-95=True" --split-input-file %s | FileCheck %s

// The original failure stores only the i8 value. Both accumulators must still
// be initialized before NPU IR drops the unused index result; because only the
// integer extremum value is returned, non-positional index inputs remain safe.
// CHECK-LABEL: func.func @max_i8_value_only
// CHECK-DAG: %[[V:.*]] = arith.constant -128 : i8
// CHECK-DAG: %[[I:.*]] = arith.constant 2147483647 : i32
// CHECK: %[[VINIT:.*]] = linalg.fill ins(%[[V]] : i8)
// CHECK: %[[IINIT:.*]] = linalg.fill ins(%[[I]] : i32)
// CHECK: linalg.reduce ins(
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i8>, tensor<i32>)
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "true"
// CHECK-SAME: unsigned_src = "false"
func.func @max_i8_value_only(%x: tensor<64xi8>, %indices: tensor<64xi32>) -> i8 {
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i8, %ia: i32, %b: i8, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i8
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i8
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i8
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i8, i32
  }) : (tensor<64xi8>, tensor<64xi32>) -> (i8, i32)
  return %r#0 : i8
}

// -----

// CHECK-LABEL: func.func @min_i16
// CHECK-DAG: %[[V:.*]] = arith.constant 32767 : i16
// CHECK-DAG: %[[I:.*]] = arith.constant 2147483647 : i32
// CHECK: %[[VINIT:.*]] = linalg.fill ins(%[[V]] : i16)
// CHECK: %[[IINIT:.*]] = linalg.fill ins(%[[I]] : i32)
// CHECK: linalg.reduce ins(
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i16>, tensor<i32>)
// CHECK-SAME: reduce_mode = "min_with_index"
// CHECK-SAME: tie_break_left = "true"
// CHECK-SAME: unsigned_src = "false"
func.func @min_i16(%x: tensor<64xi16>) -> (i16, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i16, %ia: i32, %b: i16, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i16
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi slt, %a, %b : i16
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i16
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i16, i32
  }) : (tensor<64xi16>, tensor<64xi32>) -> (i16, i32)
  return %r#0, %r#1 : i16, i32
}

// -----

// CHECK-LABEL: func.func @max_i64_i64_index
// CHECK-DAG: %[[V:.*]] = arith.constant -9223372036854775808 : i64
// CHECK-DAG: %[[I:.*]] = arith.constant 9223372036854775807 : i64
// CHECK: %[[VINIT:.*]] = linalg.fill ins(%[[V]] : i64)
// CHECK: %[[IINIT:.*]] = linalg.fill ins(%[[I]] : i64)
// CHECK: linalg.reduce ins(
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i64>, tensor<i64>)
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "true"
// CHECK-SAME: unsigned_src = "false"
func.func @max_i64_i64_index(%x: tensor<64xi64>) -> (i64, i64) {
  %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %indices = arith.extsi %range : tensor<64xi32> to tensor<64xi64>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i64, %ia: i64, %b: i64, %ib: i64):
    %equal = arith.cmpi eq, %a, %b : i64
    %index_better = arith.cmpi slt, %ia, %ib : i64
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i64
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i64
    %i = arith.select %choose, %ia, %ib : i64
    tt.reduce.return %v, %i : i64, i64
  }) : (tensor<64xi64>, tensor<64xi64>) -> (i64, i64)
  return %r#0, %r#1 : i64, i64
}

// -----

// Unsigned integer source extrema must fall back to the pair-preserving ordered
// loop rather than emitting backend reduce_with_index <minui/maxui> (which
// crashes in downstream BiShengIR lowering).
// CHECK-LABEL: func.func @min_u64
// CHECK-SAME: (%[[X:.*]]: tensor<64xi64>)
// CHECK-NOT: reduce_mode
// CHECK-NOT: linalg.reduce
// CHECK: %[[V0:.*]] = tensor.extract %[[X]][%[[C0:.*]]] : tensor<64xi64>
// CHECK: %[[I0:.*]] = tensor.extract %{{.*}}[%[[C0]]] : tensor<64xi32>
// CHECK: %[[LOOP:.*]]:2 = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (i64, i32)
// CHECK:   arith.cmpi ult, %[[AV]], %{{.*}} : i64
// CHECK:   arith.select %{{.*}}, %[[AV]], %{{.*}} : i64
// CHECK:   arith.select %{{.*}}, %[[AI]], %{{.*}} : i32
// CHECK: return %[[LOOP]]#0, %[[LOOP]]#1 : i64, i32
func.func @min_u64(%x: tensor<64xi64>) -> (i64, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i64, %ia: i32, %b: i64, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i64
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi ult, %a, %b : i64
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i64
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i64, i32
  }) : (tensor<64xi64>, tensor<64xi32>) -> (i64, i32)
  return %r#0, %r#1 : i64, i32
}

// -----

// CHECK-LABEL: func.func @max_u16
// CHECK-SAME: (%[[X:.*]]: tensor<64xi16>)
// CHECK-NOT: reduce_mode
// CHECK-NOT: linalg.reduce
// CHECK: %[[V0:.*]] = tensor.extract %[[X]][%[[C0:.*]]] : tensor<64xi16>
// CHECK: %[[I0:.*]] = tensor.extract %{{.*}}[%[[C0]]] : tensor<64xi32>
// CHECK: %[[LOOP:.*]]:2 = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (i16, i32)
// CHECK:   arith.cmpi ugt, %[[AV]], %{{.*}} : i16
// CHECK:   arith.select %{{.*}}, %[[AV]], %{{.*}} : i16
// CHECK:   arith.select %{{.*}}, %[[AI]], %{{.*}} : i32
// CHECK: return %[[LOOP]]#0, %[[LOOP]]#1 : i16, i32
func.func @max_u16(%x: tensor<64xi16>) -> (i16, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i16, %ia: i32, %b: i16, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i16
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi ugt, %a, %b : i16
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i16
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i16, i32
  }) : (tensor<64xi16>, tensor<64xi32>) -> (i16, i32)
  return %r#0, %r#1 : i16, i32
}

// -----

// Unsigned i32 rank-2 argmax with standard comparison order falls back cleanly
// to the ordered loop.
// CHECK-LABEL: func.func @max_u32_rank2
// CHECK-SAME: (%[[X:.*]]: tensor<2x4xi32>)
// CHECK-NOT: reduce_mode
// CHECK-NOT: linalg.reduce
// CHECK: %[[OUT:.*]]:2 = scf.for
// CHECK:   %[[INNER:.*]]:2 = scf.for
// CHECK:     arith.cmpi ugt,
// CHECK: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xi32>, tensor<2xi32>
func.func @max_u32_rank2(%x: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
  %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %indices = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %res:2 = "tt.reduce"(%x, %indices) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi ugt, %a, %b : i32
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
  return %res#0, %res#1 : tensor<2xi32>, tensor<2xi32>
}

// -----

// Reordered unsigned i32 argmax (index comparison before value ugt/eq) must
// also fall back to the ordered loop rather than crashing downstream.
// CHECK-LABEL: func.func @max_u32_reordered_cmp
// CHECK-SAME: (%[[X:.*]]: tensor<2x4xi32>)
// CHECK-NOT: reduce_mode
// CHECK-NOT: linalg.reduce
// CHECK: %[[OUT:.*]]:2 = scf.for
// CHECK:   %[[INNER:.*]]:2 = scf.for
// CHECK:     arith.cmpi ugt,
// CHECK: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xi32>, tensor<2xi32>
func.func @max_u32_reordered_cmp(%x: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
  %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %indices = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %res:2 = "tt.reduce"(%x, %indices) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %better = arith.cmpi ugt, %a, %b : i32
    %equal = arith.cmpi eq, %a, %b : i32
    %tie = arith.andi %equal, %index_better : i1
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
  return %res#0, %res#1 : tensor<2xi32>, tensor<2xi32>
}

// -----

// Signed source values with unsigned index tie-break (`isUnsignedSrc = false`,
// `isUnsignedIdx = true`) remain backend-eligible for max_with_index.
// CHECK-LABEL: func.func @max_s32_unsigned_idx
// CHECK: linalg.reduce ins(
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "true"
// CHECK-SAME: unsigned_src = "false"
func.func @max_s32_unsigned_idx(%x: tensor<64xi32>) -> (i32, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i32
    %index_better = arith.cmpi ult, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i32
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<64xi32>, tensor<64xi32>) -> (i32, i32)
  return %r#0, %r#1 : i32, i32
}

// -----

// Fast comparisons without tie-break must seed accumulators from real input
// element 0 rather than synthetic sentinels, so all-INT32_MIN inputs return an
// actual input index rather than INT32_MAX. With `sgt %a, %b` selecting the
// false arm (`%b`, `%ib` = incoming/rightmost) on ties under Triton's
// (*acc, *cur) convention, all-equal inputs select the rightmost index (63),
// matching tie_break_left = "false".
// CHECK-LABEL: func.func @fast_max_i32
// CHECK-SAME: (%[[X:.*]]: tensor<64xi32>)
// CHECK-NOT: 2147483647
// CHECK-NOT: -2147483648
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[V0:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<64xi32>
// CHECK: %[[VINIT:.*]] = tensor.from_elements %[[V0]] : tensor<i32>
// CHECK: %[[I0:.*]] = tensor.extract %[[IDX:.*]][%[[C0]]] : tensor<64xi32>
// CHECK: %[[IINIT:.*]] = tensor.from_elements %[[I0]] : tensor<i32>
// CHECK: linalg.reduce ins(%[[X]], %[[IDX]] : tensor<64xi32>, tensor<64xi32>)
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i32>, tensor<i32>)
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "false"
// CHECK: (%[[INV:.*]]: i32, %[[INI:.*]]: i32, %[[ACCV:.*]]: i32, %[[ACCI:.*]]: i32) {
// CHECK:   %[[GT:.*]] = arith.cmpi sgt, %[[ACCV]], %[[INV]] : i32
// CHECK:   arith.select %[[GT]], %[[ACCV]], %[[INV]] : i32
// CHECK:   arith.select %[[GT]], %[[ACCI]], %[[INI]] : i32
// CHECK:   linalg.yield
// CHECK: }
// CHECK: return
func.func @fast_max_i32(%x: tensor<64xi32>) -> (i32, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %choose = arith.cmpi sgt, %a, %b : i32
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<64xi32>, tensor<64xi32>) -> (i32, i32)
  return %r#0, %r#1 : i32, i32
}

// -----

// Dual fast comparison where the false arm retains the accumulator (`%a`,
// `%ia`) on ties: all-equal inputs keep the leftmost index (0), matching
// tie_break_left = "true".
// CHECK-LABEL: func.func @fast_max_i32_left
// CHECK-SAME: (%[[X:.*]]: tensor<64xi32>)
// CHECK-NOT: 2147483647
// CHECK-NOT: -2147483648
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[V0:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<64xi32>
// CHECK: %[[VINIT:.*]] = tensor.from_elements %[[V0]] : tensor<i32>
// CHECK: %[[I0:.*]] = tensor.extract %[[IDX:.*]][%[[C0]]] : tensor<64xi32>
// CHECK: %[[IINIT:.*]] = tensor.from_elements %[[I0]] : tensor<i32>
// CHECK: linalg.reduce ins(%[[X]], %[[IDX]] : tensor<64xi32>, tensor<64xi32>)
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i32>, tensor<i32>)
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "true"
// CHECK: (%[[INV:.*]]: i32, %[[INI:.*]]: i32, %[[ACCV:.*]]: i32, %[[ACCI:.*]]: i32) {
// CHECK:   %[[GT:.*]] = arith.cmpi sgt, %[[INV]], %[[ACCV]] : i32
// CHECK:   arith.select %[[GT]], %[[INV]], %[[ACCV]] : i32
// CHECK:   arith.select %[[GT]], %[[INI]], %[[ACCI]] : i32
// CHECK:   linalg.yield
// CHECK: }
// CHECK: return
func.func @fast_max_i32_left(%x: tensor<64xi32>) -> (i32, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %choose = arith.cmpi sgt, %b, %a : i32
    %v = arith.select %choose, %b, %a : i32
    %i = arith.select %choose, %ib, %ia : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<64xi32>, tensor<64xi32>) -> (i32, i32)
  return %r#0, %r#1 : i32, i32
}

// -----

// Rank>1 fast comparisons without tie-break seed accumulators from slice 0 along
// the reduction axis via tensor.extract_slice, and report tie_break_left =
// "false" when the false arm selects the incoming element.
// CHECK-LABEL: func.func @fast_max_i32_rank2
// CHECK-SAME: (%[[X:.*]]: tensor<2x4xi32>)
// CHECK-NOT: 2147483647
// CHECK-NOT: -2147483648
// CHECK: %[[VINIT:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xi32> to tensor<2xi32>
// CHECK: %[[IINIT:.*]] = tensor.extract_slice %[[IDX:.*]][0, 0] [2, 1] [1, 1] : tensor<2x4xi32> to tensor<2xi32>
// CHECK: linalg.reduce ins(%[[X]], %[[IDX]] : tensor<2x4xi32>, tensor<2x4xi32>)
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<2xi32>, tensor<2xi32>)
// CHECK-SAME: dimensions = [1]
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "false"
// CHECK: (%[[INV:.*]]: i32, %[[INI:.*]]: i32, %[[ACCV:.*]]: i32, %[[ACCI:.*]]: i32) {
// CHECK:   %[[GT:.*]] = arith.cmpi sgt, %[[ACCV]], %[[INV]] : i32
// CHECK:   arith.select %[[GT]], %[[ACCV]], %[[INV]] : i32
// CHECK:   arith.select %[[GT]], %[[ACCI]], %[[INI]] : i32
// CHECK:   linalg.yield
// CHECK: }
// CHECK: return
func.func @fast_max_i32_rank2(%x: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %indices = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %choose = arith.cmpi sgt, %a, %b : i32
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
  return %r#0, %r#1 : tensor<2xi32>, tensor<2xi32>
}

// -----

// Signed right tie-break (`sgt`) must initialize index accumulator to INT32_MIN.
// CHECK-LABEL: func.func @max_i8_right_sgt
// CHECK-DAG: %[[V:.*]] = arith.constant -128 : i8
// CHECK-DAG: %[[I:.*]] = arith.constant -2147483648 : i32
// CHECK: %[[VINIT:.*]] = linalg.fill ins(%[[V]] : i8)
// CHECK: %[[IINIT:.*]] = linalg.fill ins(%[[I]] : i32)
// CHECK: linalg.reduce ins(
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i8>, tensor<i32>)
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "false"
// CHECK-SAME: unsigned_src = "false"
// CHECK: return
func.func @max_i8_right_sgt(%x: tensor<64xi8>) -> (i8, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i8, %ia: i32, %b: i8, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i8
    %index_better = arith.cmpi sgt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i8
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i8
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i8, i32
  }) : (tensor<64xi8>, tensor<64xi32>) -> (i8, i32)
  return %r#0, %r#1 : i8, i32
}

// -----

// Unsigned left tie-break (`ult`) must initialize index accumulator to UINT32_MAX (-1).
// CHECK-LABEL: func.func @max_i8_left_ult
// CHECK-DAG: %[[V:.*]] = arith.constant -128 : i8
// CHECK-DAG: %[[I:.*]] = arith.constant -1 : i32
// CHECK: %[[VINIT:.*]] = linalg.fill ins(%[[V]] : i8)
// CHECK: %[[IINIT:.*]] = linalg.fill ins(%[[I]] : i32)
// CHECK: linalg.reduce ins(
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i8>, tensor<i32>)
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "true"
// CHECK-SAME: unsigned_src = "false"
// CHECK: return
func.func @max_i8_left_ult(%x: tensor<64xi8>) -> (i8, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i8, %ia: i32, %b: i8, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i8
    %index_better = arith.cmpi ult, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i8
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i8
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i8, i32
  }) : (tensor<64xi8>, tensor<64xi32>) -> (i8, i32)
  return %r#0, %r#1 : i8, i32
}

// -----

// Unsigned right tie-break (`ugt`) must initialize index accumulator to 0.
// CHECK-LABEL: func.func @max_i8_right_ugt
// CHECK-DAG: %[[V:.*]] = arith.constant -128 : i8
// CHECK-DAG: %[[I:.*]] = arith.constant 0 : i32
// CHECK: %[[VINIT:.*]] = linalg.fill ins(%[[V]] : i8)
// CHECK: %[[IINIT:.*]] = linalg.fill ins(%[[I]] : i32)
// CHECK: linalg.reduce ins(
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i8>, tensor<i32>)
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "false"
// CHECK-SAME: unsigned_src = "false"
// CHECK: return
func.func @max_i8_right_ugt(%x: tensor<64xi8>) -> (i8, i32) {
  %indices = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i8, %ia: i32, %b: i8, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i8
    %index_better = arith.cmpi ugt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i8
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i8
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i8, i32
  }) : (tensor<64xi8>, tensor<64xi32>) -> (i8, i32)
  return %r#0, %r#1 : i8, i32
}

// -----

// Reordered independent comparisons still classify as indexed reduction and must
// receive initialized value and index accumulators when only the integer value
// is used.
// CHECK-LABEL: func.func @max_i8_value_only_reordered
// CHECK-DAG: %[[V:.*]] = arith.constant -128 : i8
// CHECK-DAG: %[[I:.*]] = arith.constant 2147483647 : i32
// CHECK: %[[VINIT:.*]] = linalg.fill ins(%[[V]] : i8)
// CHECK: %[[IINIT:.*]] = linalg.fill ins(%[[I]] : i32)
// CHECK: linalg.reduce ins(
// CHECK-SAME: outs(%[[VINIT]], %[[IINIT]] : tensor<i8>, tensor<i32>)
// CHECK-SAME: reduce_mode = "max_with_index"
// CHECK-SAME: tie_break_left = "true"
// CHECK-SAME: unsigned_src = "false"
// CHECK: return
func.func @max_i8_value_only_reordered(%x: tensor<64xi8>, %indices: tensor<64xi32>) -> i8 {
  %r:2 = "tt.reduce"(%x, %indices) <{axis = 0 : i32}> ({
  ^bb0(%a: i8, %ia: i32, %b: i8, %ib: i32):
    %better = arith.cmpi sgt, %a, %b : i8
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %equal = arith.cmpi eq, %a, %b : i8
    %tie = arith.andi %equal, %index_better : i1
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i8
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i8, i32
  }) : (tensor<64xi8>, tensor<64xi32>) -> (i8, i32)
  return %r#0 : i8
}

// -----

// Two-result paired reduction with arbitrary caller-supplied integer labels
// must NOT emit `reduce_mode = "max_with_index"` (which discards non-positional
// labels during backend lowering). It lowers to a pair-preserving ordered
// nested scf.for loop retaining full dependency on `%labels` (so changing a
// winning label from 42 to 99 changes the observable second result).
// CHECK-LABEL: func.func @max_i32_arbitrary_labels_rank2
// CHECK-SAME: (%[[X:.*]]: tensor<2x4xi32>, %[[LABELS:.*]]: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
// CHECK-NOT: tt.reduce
// CHECK-NOT: linalg.reduce
// CHECK-NOT: reduce_mode
// CHECK: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OL:.*]] = %{{.*}}) -> (tensor<2xi32>, tensor<2xi32>)
// CHECK:   %[[V0:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// CHECK:   %[[L0:.*]] = tensor.extract %[[LABELS]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// CHECK:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AL:.*]] = %[[L0]]) -> (i32, i32)
// CHECK:     %[[CV:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// CHECK:     %[[CL:.*]] = tensor.extract %[[LABELS]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// CHECK:     %[[GT:.*]] = arith.cmpi sgt, %[[AV]], %[[CV]] : i32
// CHECK:     %[[LT:.*]] = arith.cmpi slt, %[[AL]], %[[CL]] : i32
// CHECK:     %[[EQ:.*]] = arith.cmpi eq, %[[AV]], %[[CV]] : i32
// CHECK:     %[[TIE:.*]] = arith.andi %[[EQ]], %[[LT]] : i1
// CHECK:     %[[CH:.*]] = arith.ori %[[GT]], %[[TIE]] : i1
// CHECK:     %[[NV:.*]] = arith.select %[[CH]], %[[AV]], %[[CV]] : i32
// CHECK:     %[[NL:.*]] = arith.select %[[CH]], %[[AL]], %[[CL]] : i32
// CHECK:     scf.yield %[[NV]], %[[NL]] : i32, i32
// CHECK:   %[[UV:.*]] = tensor.insert %[[INNER]]#0 into %[[OV]][%[[ROW]]] : tensor<2xi32>
// CHECK:   %[[UL:.*]] = tensor.insert %[[INNER]]#1 into %[[OL]][%[[ROW]]] : tensor<2xi32>
// CHECK:   scf.yield %[[UV]], %[[UL]] : tensor<2xi32>, tensor<2xi32>
// CHECK: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xi32>, tensor<2xi32>
func.func @max_i32_arbitrary_labels_rank2(%x: tensor<2x4xi32>, %labels: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
  %r:2 = "tt.reduce"(%x, %labels) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %better = arith.cmpi sgt, %a, %b : i32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %equal = arith.cmpi eq, %a, %b : i32
    %tie = arith.andi %equal, %index_better : i1
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
  return %r#0, %r#1 : tensor<2xi32>, tensor<2xi32>
}

// -----

// Equal-value tie-breaking with non-monotonic constant labels ([100, 10, 50, 20])
// must preserve explicit label comparison (`arith.cmpi slt`) in the ordered loop
// rather than substituting positional tie-breaking.
// CHECK-LABEL: func.func @max_i32_nonmonotonic_tie_labels_rank2
// CHECK-SAME: (%[[X:.*]]: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
// CHECK-NOT: tt.reduce
// CHECK-NOT: linalg.reduce
// CHECK-NOT: reduce_mode
// CHECK: %[[LABELS:.*]] = arith.constant dense<{{\[\[}}100, 10, 50, 20], [7, 99, 5, 3]]> : tensor<2x4xi32>
// CHECK: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OL:.*]] = %{{.*}}) -> (tensor<2xi32>, tensor<2xi32>)
// CHECK:   %[[V0:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// CHECK:   %[[L0:.*]] = tensor.extract %[[LABELS]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// CHECK:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AL:.*]] = %[[L0]]) -> (i32, i32)
// CHECK:     %[[CV:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// CHECK:     %[[CL:.*]] = tensor.extract %[[LABELS]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// CHECK:     %[[EQ:.*]] = arith.cmpi eq, %[[AV]], %[[CV]] : i32
// CHECK:     %[[LT:.*]] = arith.cmpi slt, %[[AL]], %[[CL]] : i32
// CHECK:     %[[TIE:.*]] = arith.andi %[[EQ]], %[[LT]] : i1
// CHECK:     %[[GT:.*]] = arith.cmpi sgt, %[[AV]], %[[CV]] : i32
// CHECK:     %[[CH:.*]] = arith.ori %[[GT]], %[[TIE]] : i1
// CHECK:     %[[NV:.*]] = arith.select %[[CH]], %[[AV]], %[[CV]] : i32
// CHECK:     %[[NL:.*]] = arith.select %[[CH]], %[[AL]], %[[CL]] : i32
// CHECK:     scf.yield %[[NV]], %[[NL]] : i32, i32
// CHECK:   %[[UV:.*]] = tensor.insert %[[INNER]]#0 into %[[OV]][%[[ROW]]] : tensor<2xi32>
// CHECK:   %[[UL:.*]] = tensor.insert %[[INNER]]#1 into %[[OL]][%[[ROW]]] : tensor<2xi32>
// CHECK:   scf.yield %[[UV]], %[[UL]] : tensor<2xi32>, tensor<2xi32>
// CHECK: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xi32>, tensor<2xi32>
func.func @max_i32_nonmonotonic_tie_labels_rank2(%x: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
  %labels = arith.constant dense<[[100, 10, 50, 20], [7, 99, 5, 3]]> : tensor<2x4xi32>
  %r:2 = "tt.reduce"(%x, %labels) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
    %equal = arith.cmpi eq, %a, %b : i32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpi sgt, %a, %b : i32
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : i32
    %i = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %v, %i : i32, i32
  }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
  return %r#0, %r#1 : tensor<2xi32>, tensor<2xi32>
}

// -----

// Dynamic retained-dimension indexed geometry (`tensor<2x?xi32>`) cannot be
// written directly on tt.reduce in lit tests because upstream
// `lib/Dialect/Triton/IR/Traits.cpp::verifyTensorSize` multiplies signed shape
// dims including `INT64_MIN`; it is covered in
// `third_party/ascend/unittest/Utils/IndexedReduceUtilsTest.cpp`.
