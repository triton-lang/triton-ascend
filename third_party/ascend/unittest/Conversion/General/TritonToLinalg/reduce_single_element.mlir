// RUN: split-file %s %t
// RUN: triton-opt --triton-to-linalg --split-input-file --verify-each %t/positive.mlir | FileCheck %t/positive.mlir --implicit-check-not=linalg.reduce --implicit-check-not=linalg.fill
// RUN: triton-opt --triton-to-linalg --split-input-file --verify-each %t/nonsingleton.mlir | FileCheck %t/nonsingleton.mlir --check-prefix=NONSINGLE --implicit-check-not=reduce_mode
// RUN: triton-opt --triton-to-linalg="compile-on-910-95=false" --split-input-file --verify-each %t/indexed_nan.mlir | FileCheck %t/indexed_nan.mlir --check-prefix=INDEXED --implicit-check-not=tt.reduce
// RUN: triton-opt --triton-to-linalg="compile-on-910-95=true" --split-input-file --verify-each %t/indexed_nan.mlir | FileCheck %t/indexed_nan.mlir --check-prefix=INDEXED --implicit-check-not=tt.reduce
// RUN: triton-opt --triton-to-linalg --split-input-file --verify-each %t/rejected_canonicalize.mlir | FileCheck %t/rejected_canonicalize.mlir --check-prefix=REJECT --implicit-check-not=tensor.collapse_shape
// RUN: triton-opt --triton-to-linalg="compile-on-910-95=false" --split-input-file --verify-each %t/target_flags.mlir | FileCheck %t/target_flags.mlir --check-prefix=OFF
// RUN: triton-opt --triton-to-linalg="compile-on-910-95=true" --split-input-file --verify-each %t/target_flags.mlir | FileCheck %t/target_flags.mlir --check-prefix=ON

//--- positive.mlir

// 1-input rank-1 all-unit reduction.
// CHECK-LABEL: func.func @reduce_single_unary_rank1
// CHECK-SAME: (%[[X:.*]]: tensor<1xf32>)
// CHECK-NOT: tt.reduce
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[RX:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<1xf32>
// CHECK: return %[[RX]] : f32
func.func @reduce_single_unary_rank1(%x: tensor<1xf32>) -> f32 {
  %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a0: f32, %b0: f32):
    %s0 = arith.addf %a0, %b0 : f32
    tt.reduce.return %s0 : f32
  }) : (tensor<1xf32>) -> f32
  return %0 : f32
}

// -----

// 2-input rank-1 reduction with non-i32 second operand (e.g. online softmax):
// must extract both operands instead of replacing result #1 with 0 : i32.
// CHECK-LABEL: func.func @reduce_single_pair_f32
// CHECK-SAME: (%[[X:.*]]: tensor<1xf32>, %[[Y:.*]]: tensor<1xf32>)
// CHECK-NOT: tt.reduce
// CHECK-NOT: linalg.reduce
// CHECK-NOT: arith.constant 0 : i32
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[RX:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<1xf32>
// CHECK: %[[RY:.*]] = tensor.extract %[[Y]][%[[C0]]] : tensor<1xf32>
// CHECK: return %[[RX]], %[[RY]] : f32, f32
func.func @reduce_single_pair_f32(%x: tensor<1xf32>, %y: tensor<1xf32>) -> (f32, f32) {
  %0:2 = "tt.reduce"(%x, %y) <{axis = 0 : i32}> ({
  ^bb0(%a0: f32, %a1: f32, %b0: f32, %b1: f32):
    %s0 = arith.addf %a0, %b0 : f32
    %s1 = arith.addf %a1, %b1 : f32
    tt.reduce.return %s0, %s1 : f32, f32
  }) : (tensor<1xf32>, tensor<1xf32>) -> (f32, f32)
  return %0#0, %0#1 : f32, f32
}

// -----

// 2-input rank-1 (f32, i32) reduction: must extract the actual second operand
// value rather than silently substituting constant 0 : i32.
// CHECK-LABEL: func.func @reduce_single_pair_i32
// CHECK-SAME: (%[[X:.*]]: tensor<1xf32>, %[[Y:.*]]: tensor<1xi32>)
// CHECK-NOT: tt.reduce
// CHECK-NOT: linalg.reduce
// CHECK-NOT: arith.constant 0 : i32
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[RX:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<1xf32>
// CHECK: %[[RY:.*]] = tensor.extract %[[Y]][%[[C0]]] : tensor<1xi32>
// CHECK: return %[[RX]], %[[RY]] : f32, i32
func.func @reduce_single_pair_i32(%x: tensor<1xf32>, %y: tensor<1xi32>) -> (f32, i32) {
  %0:2 = "tt.reduce"(%x, %y) <{axis = 0 : i32}> ({
  ^bb0(%a0: f32, %a1: i32, %b0: f32, %b1: i32):
    %s0 = arith.addf %a0, %b0 : f32
    %s1 = arith.addi %a1, %b1 : i32
    tt.reduce.return %s0, %s1 : f32, i32
  }) : (tensor<1xf32>, tensor<1xi32>) -> (f32, i32)
  return %0#0, %0#1 : f32, i32
}

// -----

// Rank-2 all-unit 2-input reduction: must collapse each operand with its own
// element type instead of creating an i32 linalg.fill for result #1.
// CHECK-LABEL: func.func @reduce_single_2d_pair_f32
// CHECK-SAME: (%[[X:.*]]: tensor<1x1xf32>, %[[Y:.*]]: tensor<1x1xf32>)
// CHECK-NOT: tt.reduce
// CHECK-NOT: linalg.reduce
// CHECK-NOT: linalg.fill
// CHECK-NOT: arith.constant 0 : i32
// CHECK: %[[RX:.*]] = tensor.collapse_shape %[[X]] {{\[\[}}0, 1{{\]\]}} : tensor<1x1xf32> into tensor<1xf32>
// CHECK: %[[RY:.*]] = tensor.collapse_shape %[[Y]] {{\[\[}}0, 1{{\]\]}} : tensor<1x1xf32> into tensor<1xf32>
// CHECK: return %[[RX]], %[[RY]] : tensor<1xf32>, tensor<1xf32>
func.func @reduce_single_2d_pair_f32(%x: tensor<1x1xf32>, %y: tensor<1x1xf32>) -> (tensor<1xf32>, tensor<1xf32>) {
  %0:2 = "tt.reduce"(%x, %y) <{axis = 0 : i32}> ({
  ^bb0(%a0: f32, %a1: f32, %b0: f32, %b1: f32):
    %s0 = arith.addf %a0, %b0 : f32
    %s1 = arith.addf %a1, %b1 : f32
    tt.reduce.return %s0, %s1 : f32, f32
  }) : (tensor<1x1xf32>, tensor<1x1xf32>) -> (tensor<1xf32>, tensor<1xf32>)
  return %0#0, %0#1 : tensor<1xf32>, tensor<1xf32>
}

// -----

// Multi-input (3-operand) all-unit rank-1 reduction: canonicalizes all operands.
// CHECK-LABEL: func.func @reduce_single_triple_f32
// CHECK-SAME: (%[[A:.*]]: tensor<1xf32>, %[[B:.*]]: tensor<1xf32>, %[[C:.*]]: tensor<1xf32>)
// CHECK-NOT: tt.reduce
// CHECK-NOT: linalg.reduce
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[RA:.*]] = tensor.extract %[[A]][%[[C0]]] : tensor<1xf32>
// CHECK: %[[RB:.*]] = tensor.extract %[[B]][%[[C0]]] : tensor<1xf32>
// CHECK: %[[RC:.*]] = tensor.extract %[[C]][%[[C0]]] : tensor<1xf32>
// CHECK: return %[[RA]], %[[RB]], %[[RC]] : f32, f32, f32
func.func @reduce_single_triple_f32(%a: tensor<1xf32>, %b: tensor<1xf32>, %c: tensor<1xf32>) -> (f32, f32, f32) {
  %0:3 = "tt.reduce"(%a, %b, %c) <{axis = 0 : i32}> ({
  ^bb0(%a0: f32, %b0: f32, %c0: f32, %a1: f32, %b1: f32, %c1: f32):
    %sa = arith.addf %a0, %a1 : f32
    %sb = arith.addf %b0, %b1 : f32
    %sc = arith.addf %c0, %c1 : f32
    tt.reduce.return %sa, %sb, %sc : f32, f32, f32
  }) : (tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> (f32, f32, f32)
  return %0#0, %0#1, %0#2 : f32, f32, f32
}

// -----

// Rank-3 mixed element-type (f32, i64, i32) all-unit reduction on nonzero axis:
// collapses every operand independently to its 2D result type.
// CHECK-LABEL: func.func @reduce_single_3d_mixed_triple_axis1
// CHECK-SAME: (%[[A:.*]]: tensor<1x1x1xf32>, %[[B:.*]]: tensor<1x1x1xi64>, %[[C:.*]]: tensor<1x1x1xi32>)
// CHECK-NOT: tt.reduce
// CHECK-NOT: linalg.reduce
// CHECK: %[[RA:.*]] = tensor.collapse_shape %[[A]] {{.*}} : tensor<1x1x1xf32> into tensor<1x1xf32>
// CHECK: %[[RB:.*]] = tensor.collapse_shape %[[B]] {{.*}} : tensor<1x1x1xi64> into tensor<1x1xi64>
// CHECK: %[[RC:.*]] = tensor.collapse_shape %[[C]] {{.*}} : tensor<1x1x1xi32> into tensor<1x1xi32>
// CHECK: return %[[RA]], %[[RB]], %[[RC]] : tensor<1x1xf32>, tensor<1x1xi64>, tensor<1x1xi32>
func.func @reduce_single_3d_mixed_triple_axis1(%a: tensor<1x1x1xf32>, %b: tensor<1x1x1xi64>, %c: tensor<1x1x1xi32>) -> (tensor<1x1xf32>, tensor<1x1xi64>, tensor<1x1xi32>) {
  %0:3 = "tt.reduce"(%a, %b, %c) <{axis = 1 : i32}> ({
  ^bb0(%a0: f32, %b0: i64, %c0: i32, %a1: f32, %b1: i64, %c1: i32):
    %sa = arith.addf %a0, %a1 : f32
    %sb = arith.addi %b0, %b1 : i64
    %sc = arith.addi %c0, %c1 : i32
    tt.reduce.return %sa, %sb, %sc : f32, i64, i32
  }) : (tensor<1x1x1xf32>, tensor<1x1x1xi64>, tensor<1x1x1xi32>) -> (tensor<1x1xf32>, tensor<1x1xi64>, tensor<1x1xi32>)
  return %0#0, %0#1, %0#2 : tensor<1x1xf32>, tensor<1x1xi64>, tensor<1x1xi32>
}

// -----

// Encoded rank-1 single-element i32 arith.andi reduction is skipped by ReduceSingleCanonicalizer
// (encoding guard) and handled via singleton scalar extraction in ReduceConverter without
// constructing a broken i1-style accumulator constant (1 : i32), preserving tensor encoding.
#blocked1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  // CHECK-LABEL: func.func @reduce_encoded_i32_andi_rank1
  // CHECK-SAME: (%[[X:.*]]: tensor<1xi32, #[[ENC:.*]]>)
  // CHECK-NOT: tt.reduce
  // CHECK-NOT: linalg.reduce
  // CHECK-NOT: linalg.fill
  // CHECK-NOT: arith.andi
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[RX:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<1xi32, #[[ENC]]>
  // CHECK: return %[[RX]] : i32
  func.func @reduce_encoded_i32_andi_rank1(%x: tensor<1xi32, #blocked1d>) -> i32 {
    %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a0: i32, %b0: i32):
      %s = arith.andi %a0, %b0 : i32
      tt.reduce.return %s : i32
    }) : (tensor<1xi32, #blocked1d>) -> i32
    return %0 : i32
  }

  // Encoded 2-input rank-1 singleton with 1 live op must extract both encoded
  // operands directly instead of entering single-result lowering or failing arity.
  // CHECK-LABEL: func.func @reduce_encoded_pair_single_op_rank1
  // CHECK-SAME: (%[[X:.*]]: tensor<1xi32, #[[ENC:.*]]>, %[[Y:.*]]: tensor<1xi32, #[[ENC]]>)
  // CHECK-NOT: tt.reduce
  // CHECK-NOT: linalg.reduce
  // CHECK-NOT: linalg.fill
  // CHECK-NOT: arith.addi
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[RX:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<1xi32, #[[ENC]]>
  // CHECK: %[[RY:.*]] = tensor.extract %[[Y]][%[[C0]]] : tensor<1xi32, #[[ENC]]>
  // CHECK: return %[[RX]], %[[RY]] : i32, i32
  func.func @reduce_encoded_pair_single_op_rank1(%x: tensor<1xi32, #blocked1d>, %y: tensor<1xi32, #blocked1d>) -> (i32, i32) {
    %0:2 = "tt.reduce"(%x, %y) <{axis = 0 : i32}> ({
    ^bb0(%a0: i32, %a1: i32, %b0: i32, %b1: i32):
      %sum = arith.addi %a0, %b0 : i32
      tt.reduce.return %sum, %sum : i32, i32
    }) : (tensor<1xi32, #blocked1d>, tensor<1xi32, #blocked1d>) -> (i32, i32)
    return %0#0, %0#1 : i32, i32
  }

  // Encoded 1-input rank-1 singleton with multiple live combine ops must extract
  // index 0 directly without calling the multi-op combine body (a + b + 1).
  // CHECK-LABEL: func.func @reduce_encoded_multi_op_rank1
  // CHECK-SAME: (%[[X:.*]]: tensor<1xi32, #[[ENC:.*]]>)
  // CHECK-NOT: tt.reduce
  // CHECK-NOT: arith.addi
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[RX:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<1xi32, #[[ENC]]>
  // CHECK: return %[[RX]] : i32
  func.func @reduce_encoded_multi_op_rank1(%x: tensor<1xi32, #blocked1d>) -> i32 {
    %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a0: i32, %b0: i32):
      %c1 = arith.constant 1 : i32
      %s0 = arith.addi %a0, %b0 : i32
      %s1 = arith.addi %s0, %c1 : i32
      tt.reduce.return %s1 : i32
    }) : (tensor<1xi32, #blocked1d>) -> i32
    return %0 : i32
  }

  // Encoded rank-1 singleton argmax must be extracted directly ahead of
  // Benefit(2) ArgMaxConverter so NaN inputs never select -inf accumulator.
  // CHECK-LABEL: func.func @reduce_encoded_argmax_rank1
  // CHECK-SAME: (%[[V:.*]]: tensor<1xf32, #[[ENC:.*]]>, %[[I:.*]]: tensor<1xi32, #[[ENC]]>)
  // CHECK-NOT: tt.reduce
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[RV:.*]] = tensor.extract %[[V]][%[[C0]]] : tensor<1xf32, #[[ENC]]>
  // CHECK: %[[RI:.*]] = tensor.extract %[[I]][%[[C0]]] : tensor<1xi32, #[[ENC]]>
  // CHECK: return %[[RV]], %[[RI]] : f32, i32
  func.func @reduce_encoded_argmax_rank1(%v: tensor<1xf32, #blocked1d>, %idx: tensor<1xi32, #blocked1d>) -> (f32, i32) {
    %0:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %equal = arith.cmpf oeq, %a, %b : f32
      %index_better = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %equal, %index_better : i1
      %better = arith.cmpf ogt, %a, %b : f32
      %choose = arith.ori %better, %tie : i1
      %ov = arith.select %choose, %a, %b : f32
      %oi = arith.select %choose, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<1xf32, #blocked1d>, tensor<1xi32, #blocked1d>) -> (f32, i32)
    return %0#0, %0#1 : f32, i32
  }

  // Encoded rank-1 singleton argmin must also extract both operands directly
  // ahead of Benefit(2) ArgMinConverter.
  // CHECK-LABEL: func.func @reduce_encoded_argmin_rank1
  // CHECK-SAME: (%[[V:.*]]: tensor<1xf32, #[[ENC:.*]]>, %[[I:.*]]: tensor<1xi32, #[[ENC]]>)
  // CHECK-NOT: tt.reduce
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[RV:.*]] = tensor.extract %[[V]][%[[C0]]] : tensor<1xf32, #[[ENC]]>
  // CHECK: %[[RI:.*]] = tensor.extract %[[I]][%[[C0]]] : tensor<1xi32, #[[ENC]]>
  // CHECK: return %[[RV]], %[[RI]] : f32, i32
  func.func @reduce_encoded_argmin_rank1(%v: tensor<1xf32, #blocked1d>, %idx: tensor<1xi32, #blocked1d>) -> (f32, i32) {
    %0:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %equal = arith.cmpf oeq, %a, %b : f32
      %index_better = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %equal, %index_better : i1
      %better = arith.cmpf olt, %a, %b : f32
      %choose = arith.ori %better, %tie : i1
      %ov = arith.select %choose, %a, %b : f32
      %oi = arith.select %choose, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<1xf32, #blocked1d>, tensor<1xi32, #blocked1d>) -> (f32, i32)
    return %0#0, %0#1 : f32, i32
  }
}

//--- nonsingleton.mlir

// Non-singleton i32 arith.andi reduction must initialize its accumulator with
// all-ones (-1 : i32) rather than 1 : i32 so high bits are preserved.
// NONSINGLE-LABEL: func.func @reduce_i32_andi_rank1_non_singleton
// NONSINGLE-SAME: (%[[X:.*]]: tensor<2xi32>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE: %[[ALLONES:.*]] = arith.constant -1 : i32
// NONSINGLE: %[[INIT:.*]] = linalg.fill ins(%[[ALLONES]] : i32)
// NONSINGLE: %[[RED:.*]] = linalg.reduce ins(%[[X]] : tensor<2xi32>) outs(%[[INIT]] : tensor<i32>) dimensions = [0]
// NONSINGLE:   arith.andi
// NONSINGLE: %[[RES:.*]] = tensor.extract %[[RED]][] : tensor<i32>
// NONSINGLE: return %[[RES]] : i32
func.func @reduce_i32_andi_rank1_non_singleton(%x: tensor<2xi32>) -> i32 {
  %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %s = arith.andi %a0, %b0 : i32
    tt.reduce.return %s : i32
  }) : (tensor<2xi32>) -> i32
  return %0 : i32
}

// -----

// Non-singleton 2-input arithmetic reduction with 1 live op routes via arity
// guard into the extended static rank-1 scalar loop instead of single-result lowering.
// NONSINGLE-LABEL: func.func @reduce_pair_one_live_op
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xi32>, %[[Y:.*]]: tensor<4xi32>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: reduce_mode
// NONSINGLE: %[[LOOP:.*]]:2 = scf.for
// NONSINGLE:   arith.addi
// NONSINGLE:   scf.yield
// NONSINGLE: return %[[LOOP]]#0, %[[LOOP]]#1 : i32, i32
func.func @reduce_pair_one_live_op(%x: tensor<4xi32>, %y: tensor<4xi32>) -> (i32, i32) {
  %0:2 = "tt.reduce"(%x, %y) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %a1: i32, %b0: i32, %b1: i32):
    %sum = arith.addi %a0, %b0 : i32
    tt.reduce.return %sum, %sum : i32, i32
  }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
  return %0#0, %0#1 : i32, i32
}

// -----

// Non-indexed 2-word addition reduction containing an unsigned-carry comparison
// must not be misclassified as an indexed min/max reduction and must use the
// scalar loop fallback without indexed-reduction metadata.
// NONSINGLE-LABEL: func.func @reduce_two_word_add_with_carry_uses_scalar_loop
// NONSINGLE-SAME: (%[[LO:.*]]: tensor<4xi32>, %[[HI:.*]]: tensor<4xi32>)
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE-NOT: reduce_mode
// NONSINGLE: %[[LOOP:.*]]:2 = scf.for
// NONSINGLE:   arith.addi
// NONSINGLE:   arith.cmpi ult
// NONSINGLE:   arith.extui
// NONSINGLE:   scf.yield
// NONSINGLE: return %[[LOOP]]#0, %[[LOOP]]#1 : i32, i32
func.func @reduce_two_word_add_with_carry_uses_scalar_loop(%loIn: tensor<4xi32>, %hiIn: tensor<4xi32>) -> (i32, i32) {
  %0:2 = "tt.reduce"(%loIn, %hiIn) <{axis = 0 : i32}> ({
  ^bb0(%lo0: i32, %hi0: i32, %lo1: i32, %hi1: i32):
    %lo = arith.addi %lo0, %lo1 : i32
    %carry = arith.cmpi ult, %lo, %lo0 : i32
    %carry32 = arith.extui %carry : i1 to i32
    %hi = arith.addi %hi0, %hi1 : i32
    %hiResult = arith.addi %hi, %carry32 : i32
    tt.reduce.return %lo, %hiResult : i32, i32
  }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
  return %0#0, %0#1 : i32, i32
}

// -----

// Multi-result tt.scan with 1 live op and a directly yielded external capture
// routes to ScanConverter::convertToTargetOpExtended and preserves %k safely.
// NONSINGLE-LABEL: func.func @scan_pair_external_capture
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xi32>, %[[Y:.*]]: tensor<4xi32>, %[[K:.*]]: i32)
// NONSINGLE-NOT: tt.scan
// NONSINGLE: scf.for
// NONSINGLE:   arith.addi
// NONSINGLE:   memref.store %[[K]],
// NONSINGLE: return
func.func @scan_pair_external_capture(%x: tensor<4xi32>, %y: tensor<4xi32>, %k: i32) -> (tensor<4xi32>, tensor<4xi32>) {
  %0:2 = "tt.scan"(%x, %y) <{axis = 0 : i32, reverse = false}> ({
  ^bb0(%a0: i32, %a1: i32, %b0: i32, %b1: i32):
    %sum = arith.addi %a0, %b0 : i32
    tt.scan.return %sum, %k : i32, i32
  }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
  return %0#0, %0#1 : tensor<4xi32>, tensor<4xi32>
}

// -----

// Paired (f32, f32) lexicographic payload reduction must NOT be classified as
// an indexed min/max; non-singleton rank-1 falls back to the scalar loop.
// NONSINGLE-LABEL: func.func @reduce_f32_pair_payload_uses_scalar_loop
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xf32>, %[[P:.*]]: tensor<4xf32>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[LOOP:.*]]:2 = scf.for
// NONSINGLE:   arith.cmpf ogt
// NONSINGLE:   arith.cmpf ogt
// NONSINGLE:   arith.cmpf oeq
// NONSINGLE:   scf.yield
// NONSINGLE: return %[[LOOP]]#0, %[[LOOP]]#1 : f32, f32
func.func @reduce_f32_pair_payload_uses_scalar_loop(%x: tensor<4xf32>, %p: tensor<4xf32>) -> (f32, f32) {
  %0:2 = "tt.reduce"(%x, %p) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %pa: f32, %b: f32, %pb: f32):
    %payload_gt = arith.cmpf ogt, %pa, %pb : f32
    %key_gt = arith.cmpf ogt, %a, %b : f32
    %key_eq = arith.cmpf oeq, %a, %b : f32
    %tie = arith.andi %payload_gt, %key_eq : i1
    %choose = arith.ori %key_gt, %tie : i1
    %kv = arith.select %choose, %a, %b : f32
    %pv = arith.select %choose, %pa, %pb : f32
    tt.reduce.return %kv, %pv : f32, f32
  }) : (tensor<4xf32>, tensor<4xf32>) -> (f32, f32)
  return %0#0, %0#1 : f32, f32
}

// -----

// Narrow i4 index operands in the canonical ArgMaxConverter operation order
// must fail indexed classification consistently across both ArgMinMaxConverter
// and ReduceConverter and lower via the scalar loop.
// NONSINGLE-LABEL: func.func @reduce_narrow_i4_index_uses_scalar_loop
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xf32>, %[[IDX:.*]]: tensor<4xi4>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[LOOP:.*]]:2 = scf.for
// NONSINGLE:   arith.cmpf oeq
// NONSINGLE:   arith.cmpi slt
// NONSINGLE:   arith.cmpf ogt
// NONSINGLE:   scf.yield
// NONSINGLE: return %[[LOOP]]#0, %[[LOOP]]#1 : f32, i4
func.func @reduce_narrow_i4_index_uses_scalar_loop(%x: tensor<4xf32>, %idx: tensor<4xi4>) -> (f32, i4) {
  %0:2 = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %ia: i4, %b: f32, %ib: i4):
    %equal = arith.cmpf oeq, %a, %b : f32
    %left = arith.cmpi slt, %ia, %ib : i4
    %tie = arith.andi %equal, %left : i1
    %better = arith.cmpf ogt, %a, %b : f32
    %choose = arith.ori %better, %tie : i1
    %v = arith.select %choose, %a, %b : f32
    %i = arith.select %choose, %ia, %ib : i4
    tt.reduce.return %v, %i : f32, i4
  }) : (tensor<4xf32>, tensor<4xi4>) -> (f32, i4)
  return %0#0, %0#1 : f32, i4
}

// -----

// Unordered floating-point predicates (ueq, ugt, ult) in value/equality arms
// must NOT be treated as signed/unsigned indexed reductions; fall back to scf.for.
// NONSINGLE-LABEL: func.func @reduce_unordered_ueq_argmax_uses_scalar_loop
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xf32>, %[[IDX:.*]]: tensor<4xi32>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[LOOP:.*]]:2 = scf.for
// NONSINGLE:   arith.cmpf ueq
// NONSINGLE:   scf.yield
// NONSINGLE: return %[[LOOP]]#0, %[[LOOP]]#1 : f32, i32
func.func @reduce_unordered_ueq_argmax_uses_scalar_loop(%x: tensor<4xf32>, %idx: tensor<4xi32>) -> (f32, i32) {
  %0:2 = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %a, %b : f32
    %equal = arith.cmpf ueq, %a, %b : f32
    %a_isnan = arith.cmpf une, %a, %a : f32
    %b_isnan = arith.cmpf une, %b, %b : f32
    %not_b_isnan = arith.xori %b_isnan, %c1 : i1
    %a_wins_nan = arith.andi %a_isnan, %not_b_isnan : i1
    %mask_nan = arith.ori %greater, %a_wins_nan : i1
    %both_nan = arith.andi %a_isnan, %b_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %idx_lt = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal_nan, %idx_lt : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %ov = arith.select %choose, %a, %b : f32
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<4xf32>, tensor<4xi32>) -> (f32, i32)
  return %0#0, %0#1 : f32, i32
}

// -----

// NONSINGLE-LABEL: func.func @reduce_unordered_ugt_uses_scalar_loop
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xf32>, %[[IDX:.*]]: tensor<4xi32>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[LOOP:.*]]:2 = scf.for
// NONSINGLE:   arith.cmpf ugt
// NONSINGLE:   scf.yield
// NONSINGLE: return %[[LOOP]]#0, %[[LOOP]]#1 : f32, i32
func.func @reduce_unordered_ugt_uses_scalar_loop(%x: tensor<4xf32>, %idx: tensor<4xi32>) -> (f32, i32) {
  %0:2 = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %better = arith.cmpf ugt, %a, %b : f32
    %v = arith.select %better, %a, %b : f32
    %i = arith.select %better, %ia, %ib : i32
    tt.reduce.return %v, %i : f32, i32
  }) : (tensor<4xf32>, tensor<4xi32>) -> (f32, i32)
  return %0#0, %0#1 : f32, i32
}

// -----

// NONSINGLE-LABEL: func.func @reduce_unordered_ult_uses_scalar_loop
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xf32>, %[[IDX:.*]]: tensor<4xi32>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[LOOP:.*]]:2 = scf.for
// NONSINGLE:   arith.cmpf ult
// NONSINGLE:   scf.yield
// NONSINGLE: return %[[LOOP]]#0, %[[LOOP]]#1 : f32, i32
func.func @reduce_unordered_ult_uses_scalar_loop(%x: tensor<4xf32>, %idx: tensor<4xi32>) -> (f32, i32) {
  %0:2 = "tt.reduce"(%x, %idx) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %better = arith.cmpf ult, %a, %b : f32
    %v = arith.select %better, %a, %b : f32
    %i = arith.select %better, %ia, %ib : i32
    tt.reduce.return %v, %i : f32, i32
  }) : (tensor<4xf32>, tensor<4xi32>) -> (f32, i32)
  return %0#0, %0#1 : f32, i32
}

// -----

// Order-sensitive 2-input fallback must follow Triton's combine_fn(*acc, *cur)
// convention: iterArgs map to args [0..N-1] and current element maps to [N..2N-1].
// Final canonicalization (ForOpIterArgsFolder) removes the forwarded second
// iter_arg and returns %[[INIT1]] directly, while non-commutative subi keeps
// %[[ACC0]] as LHS and %[[CUR0]] as RHS.
// NONSINGLE-LABEL: func.func @reduce_pair_order_sensitive
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xi32>, %[[Y:.*]]: tensor<4xi32>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[C0:.*]] = arith.constant 0 : index
// NONSINGLE: %[[INIT0:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi32>
// NONSINGLE: %[[INIT1:.*]] = tensor.extract %[[Y]][%[[C0]]] : tensor<4xi32>
// NONSINGLE: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC0:.*]] = %[[INIT0]]) -> (i32)
// NONSINGLE:   %[[CUR0:.*]] = tensor.extract %[[X]][{{.*}}] : tensor<4xi32>
// NONSINGLE:   %[[DIFF:.*]] = arith.subi %[[ACC0]], %[[CUR0]] : i32
// NONSINGLE:   scf.yield %[[DIFF]] : i32
// NONSINGLE: return %[[LOOP]], %[[INIT1]] : i32, i32
func.func @reduce_pair_order_sensitive(%x: tensor<4xi32>, %y: tensor<4xi32>) -> (i32, i32) {
  %0:2 = "tt.reduce"(%x, %y) <{axis = 0 : i32}> ({
  ^bb0(%acc0: i32, %acc1: i32, %cur0: i32, %cur1: i32):
    %diff = arith.subi %acc0, %cur0 : i32
    tt.reduce.return %diff, %acc1 : i32, i32
  }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
  return %0#0, %0#1 : i32, i32
}

// -----

// Arbitrary unary multi-operation rank-1 reductions must seed from element 0
// and iterate over [1..N-1] instead of initializing with tensor.empty().
// Use tensor<4xi32> (trip count 3) so SimplifyTrivialLoops preserves scf.for.
// NONSINGLE-LABEL: func.func @reduce_unary_multi_op_rank1
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xi32>)
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE-NOT: tensor.empty
// NONSINGLE: %[[C0:.*]] = arith.constant 0 : index
// NONSINGLE: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi32>
// NONSINGLE: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// NONSINGLE:   %[[CUR:.*]] = tensor.extract %[[X]][{{.*}}] : tensor<4xi32>
// NONSINGLE:   %[[S0:.*]] = arith.addi %[[ACC]], %[[CUR]] : i32
// NONSINGLE:   %[[S1:.*]] = arith.addi %[[S0]], %{{.*}} : i32
// NONSINGLE:   scf.yield %[[S1]] : i32
// NONSINGLE: return %[[LOOP]] : i32
func.func @reduce_unary_multi_op_rank1(%x: tensor<4xi32>) -> i32 {
  %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %c1 = arith.constant 1 : i32
    %s0 = arith.addi %a0, %b0 : i32
    %s1 = arith.addi %s0, %c1 : i32
    tt.reduce.return %s1 : i32
  }) : (tensor<4xi32>) -> i32
  return %0 : i32
}

// -----

// Cast-containing unary reduction whose live op operates on bitcast i32 values
// must NOT enter the single-op identity path (which would try to build an
// IntegerAttr on f32) and must route to the element-0 initialized scf.for fallback.
// NONSINGLE-LABEL: func.func @reduce_bitwise_and_f32
// NONSINGLE-SAME: (%[[X:.*]]: tensor<4xf32>) -> f32
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[C0:.*]] = arith.constant 0 : index
// NONSINGLE: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xf32>
// NONSINGLE: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (f32)
// NONSINGLE:   %[[CUR:.*]] = tensor.extract %[[X]][{{.*}}] : tensor<4xf32>
// NONSINGLE-DAG: arith.bitcast %[[ACC]] : f32 to i32
// NONSINGLE-DAG: arith.bitcast %[[CUR]] : f32 to i32
// NONSINGLE:   arith.andi {{.*}} : i32
// NONSINGLE:   arith.bitcast {{.*}} : i32 to f32
// NONSINGLE:   scf.yield
// NONSINGLE: return %[[LOOP]] : f32
func.func @reduce_bitwise_and_f32(%x: tensor<4xf32>) -> f32 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %ai = arith.bitcast %a : f32 to i32
    %bi = arith.bitcast %b : f32 to i32
    %bits = arith.andi %ai, %bi : i32
    %v = arith.bitcast %bits : i32 to f32
    tt.reduce.return %v : f32
  }) : (tensor<4xf32>) -> f32
  return %r : f32
}

// -----

// Valid float promotion/demotion casts (bf16 -> f32 -> addf -> truncf -> bf16)
// use strict -0.0 : bf16 identity (preserving -0.0 + -0.0 = -0.0 and
// -0.0 + +0.0 = +0.0) and stay on the fast linalg.fill + linalg.reduce path.
// NONSINGLE-LABEL: func.func @reduce_bf16_promoted_addf_rank2
// NONSINGLE-SAME: (%[[X:.*]]: tensor<2x4xbf16>) -> tensor<2xbf16>
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: scf.for
// NONSINGLE: %[[CST:.*]] = arith.constant -0.000000e+00 : bf16
// NONSINGLE: %[[FILL:.*]] = linalg.fill ins(%[[CST]] : bf16) outs(%{{.*}} : tensor<2xbf16>) -> tensor<2xbf16>
// NONSINGLE: %[[RED:.*]] = linalg.reduce ins(%[[X]] : tensor<2x4xbf16>) outs(%[[FILL]] : tensor<2xbf16>) dimensions = [1]
// NONSINGLE: return %[[RED]] : tensor<2xbf16>
func.func @reduce_bf16_promoted_addf_rank2(%x: tensor<2x4xbf16>) -> tensor<2xbf16> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %af = arith.extf %a : bf16 to f32
    %bf = arith.extf %b : bf16 to f32
    %sf = arith.addf %af, %bf : f32
    %s = arith.truncf %sf : f32 to bf16
    tt.reduce.return %s : bf16
  }) : (tensor<2x4xbf16>) -> tensor<2xbf16>
  return %r : tensor<2xbf16>
}

// -----

// Direct strict f32 addition must initialize with -0.0 : f32 so all-(-0.0)
// reductions preserve -0.0 while mixed (-0.0, +0.0) reductions produce +0.0.
// NONSINGLE-LABEL: func.func @reduce_addf_f32_strict_negzero
// NONSINGLE-SAME: (%[[X:.*]]: tensor<2x4xf32>) -> tensor<2xf32>
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: scf.for
// NONSINGLE: %[[CST:.*]] = arith.constant -0.000000e+00 : f32
// NONSINGLE: %[[FILL:.*]] = linalg.fill ins(%[[CST]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// NONSINGLE: %[[RED:.*]] = linalg.reduce ins(%[[X]] : tensor<2x4xf32>) outs(%[[FILL]] : tensor<2xf32>) dimensions = [1]
// NONSINGLE:   arith.addf %{{.*}}, %{{.*}} : f32
// NONSINGLE: return %[[RED]] : tensor<2xf32>
func.func @reduce_addf_f32_strict_negzero(%x: tensor<2x4xf32>) -> tensor<2xf32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b : f32
    tt.reduce.return %s : f32
  }) : (tensor<2x4xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// -----

// Fast-math fastmath<nsz> permits signed-zero relaxation, using +0.0 : f32
// while preserving fastmath<nsz> on the lowered arith.addf.
// NONSINGLE-LABEL: func.func @reduce_addf_f32_nsz_poszero
// NONSINGLE-SAME: (%[[X:.*]]: tensor<2x4xf32>) -> tensor<2xf32>
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: -0.000000e+00
// NONSINGLE: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
// NONSINGLE: %[[FILL:.*]] = linalg.fill ins(%[[CST]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// NONSINGLE: %[[RED:.*]] = linalg.reduce ins(%[[X]] : tensor<2x4xf32>) outs(%[[FILL]] : tensor<2xf32>) dimensions = [1]
// NONSINGLE:   arith.addf %{{.*}}, %{{.*}} fastmath<nsz> : f32
// NONSINGLE: return %[[RED]] : tensor<2xf32>
func.func @reduce_addf_f32_nsz_poszero(%x: tensor<2x4xf32>) -> tensor<2xf32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b fastmath<nsz> : f32
    tt.reduce.return %s : f32
  }) : (tensor<2x4xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// -----

// Promoted bf16 addition with fastmath<nsz> uses +0.0 : bf16.
// NONSINGLE-LABEL: func.func @reduce_bf16_promoted_addf_nsz_rank2
// NONSINGLE-SAME: (%[[X:.*]]: tensor<2x4xbf16>) -> tensor<2xbf16>
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: -0.000000e+00
// NONSINGLE: %[[CST:.*]] = arith.constant 0.000000e+00 : bf16
// NONSINGLE: %[[FILL:.*]] = linalg.fill ins(%[[CST]] : bf16) outs(%{{.*}} : tensor<2xbf16>) -> tensor<2xbf16>
// NONSINGLE: %[[RED:.*]] = linalg.reduce ins(%[[X]] : tensor<2x4xbf16>) outs(%[[FILL]] : tensor<2xbf16>) dimensions = [1]
// NONSINGLE: return %[[RED]] : tensor<2xbf16>
func.func @reduce_bf16_promoted_addf_nsz_rank2(%x: tensor<2x4xbf16>) -> tensor<2xbf16> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %af = arith.extf %a : bf16 to f32
    %bf = arith.extf %b : bf16 to f32
    %sf = arith.addf %af, %bf fastmath<nsz> : f32
    %s = arith.truncf %sf : f32 to bf16
    tt.reduce.return %s : bf16
  }) : (tensor<2x4xbf16>) -> tensor<2xbf16>
  return %r : tensor<2xbf16>
}

// -----

// NaN-propagating arith.maximumf has exact -inf identity (maximumf(-inf, NaN)
// = NaN) and stays on the fast linalg.fill + linalg.reduce path.
// NONSINGLE-LABEL: func.func @reduce_maximumf_f32_rank2
// NONSINGLE-SAME: (%[[X:.*]]: tensor<2x4xf32>) -> tensor<2xf32>
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: scf.for
// NONSINGLE: %[[NINF:.*]] = arith.constant 0xFF800000 : f32
// NONSINGLE: %[[FILL:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// NONSINGLE: %[[RED:.*]] = linalg.reduce ins(%[[X]] : tensor<2x4xf32>) outs(%[[FILL]] : tensor<2xf32>) dimensions = [1]
// NONSINGLE: return %[[RED]] : tensor<2xf32>
func.func @reduce_maximumf_f32_rank2(%x: tensor<2x4xf32>) -> tensor<2xf32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %m = arith.maximumf %a, %b : f32
    tt.reduce.return %m : f32
  }) : (tensor<2x4xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// -----

// Rank-2 cast-containing bitwise-AND over f32 bit patterns must NOT invoke the
// single-op integer identity path (which would try to build IntegerAttr on f32)
// and lowers via nested element-0 initialized scf.for loops.
// NONSINGLE-LABEL: func.func @reduce_bitwise_and_f32_rank2
// NONSINGLE-SAME: (%[[X:.*]]: tensor<2x4xf32>) -> tensor<2xf32>
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xf32>)
// NONSINGLE:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xf32>
// NONSINGLE:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (f32)
// NONSINGLE:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xf32>
// NONSINGLE-DAG: arith.bitcast %[[ACC]] : f32 to i32
// NONSINGLE-DAG: arith.bitcast %[[CUR]] : f32 to i32
// NONSINGLE:     arith.andi {{.*}} : i32
// NONSINGLE:     arith.bitcast {{.*}} : i32 to f32
// NONSINGLE:     scf.yield
// NONSINGLE:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xf32>
// NONSINGLE:   scf.yield %[[INS]] : tensor<2xf32>
// NONSINGLE: return %[[OUT]] : tensor<2xf32>
func.func @reduce_bitwise_and_f32_rank2(%x: tensor<2x4xf32>) -> tensor<2xf32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %ai = arith.bitcast %a : f32 to i32
    %bi = arith.bitcast %b : f32 to i32
    %bits = arith.andi %ai, %bi : i32
    %v = arith.bitcast %bits : i32 to f32
    tt.reduce.return %v : f32
  }) : (tensor<2x4xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// -----

// Rank-2 unary multi-operation reductions seed each row accumulator from
// element 0 and reduce [1..N-1] via nested scf.for loops instead of linalg.reduce.
// NONSINGLE-LABEL: func.func @reduce_unary_multi_op_rank2
// NONSINGLE-SAME: (%[[X:.*]]: tensor<2x4xi32>) -> tensor<2xi32>
// NONSINGLE-NOT: tt.reduce
// NONSINGLE-NOT: linalg.reduce
// NONSINGLE: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// NONSINGLE:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// NONSINGLE:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// NONSINGLE:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// NONSINGLE:     %[[S0:.*]] = arith.addi %[[ACC]], %[[CUR]] : i32
// NONSINGLE:     %[[S1:.*]] = arith.addi %[[S0]], %{{.*}} : i32
// NONSINGLE:     scf.yield %[[S1]] : i32
// NONSINGLE:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// NONSINGLE:   scf.yield %[[INS]] : tensor<2xi32>
// NONSINGLE: return %[[OUT]] : tensor<2xi32>
func.func @reduce_unary_multi_op_rank2(%x: tensor<2x4xi32>) -> tensor<2xi32> {
  %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a0: i32, %b0: i32):
    %c1 = arith.constant 1 : i32
    %s0 = arith.addi %a0, %b0 : i32
    %s1 = arith.addi %s0, %c1 : i32
    tt.reduce.return %s1 : i32
  }) : (tensor<2x4xi32>) -> tensor<2xi32>
  return %0 : tensor<2xi32>
}

//--- indexed_nan.mlir

// Non-singleton rank-2 NaN-aware argmax pattern (matching test_top2gating_argmax)
// with positional range indices retains indexed linalg.reduce lowering with
// max_with_index / left tie-break.
// INDEXED-LABEL: func.func @reduce_nan_aware_argmax_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf32>)
// INDEXED-NOT: scf.for
// INDEXED-DAG: %[[C_NINF:.*]] = arith.constant 0xFF800000 : f32
// INDEXED-DAG: %[[C_IMAX:.*]] = arith.constant 2147483647 : i32
// INDEXED: %[[VOUT:.*]] = linalg.fill ins(%[[C_NINF]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// INDEXED: %[[IOUT:.*]] = linalg.fill ins(%[[C_IMAX]] : i32) outs(%{{.*}} : tensor<2xi32>) -> tensor<2xi32>
// INDEXED: %[[RED:.*]]:2 = linalg.reduce ins(%[[V]], %{{.*}} : tensor<2x4xf32>, tensor<2x4xi32>)
// INDEXED-SAME: outs(%[[VOUT]], %[[IOUT]] : tensor<2xf32>, tensor<2xi32>)
// INDEXED-SAME: dimensions = [1]
// INDEXED-SAME: reduce_mode = "max_with_index"
// INDEXED-SAME: tie_break_left = "true"
// INDEXED-SAME: unsigned_src = "false"
// INDEXED: return %[[RED]]#0, %[[RED]]#1 : tensor<2xf32>, tensor<2xi32>
func.func @reduce_nan_aware_argmax_rank2(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %a, %b : f32
    %equal = arith.cmpf oeq, %a, %b : f32
    %a_isnan = arith.cmpf une, %a, %a : f32
    %b_isnan = arith.cmpf une, %b, %b : f32
    %not_b_isnan = arith.xori %b_isnan, %c1 : i1
    %a_wins_nan = arith.andi %a_isnan, %not_b_isnan : i1
    %mask_nan = arith.ori %greater, %a_wins_nan : i1
    %both_nan = arith.andi %a_isnan, %b_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %idx_lt = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal_nan, %idx_lt : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %ov = arith.select %choose, %a, %b : f32
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

// Non-singleton rank-2 NaN-aware argmin pattern (matching test_reduce_min_4_keepdim_True)
// with positional range indices retains indexed linalg.reduce lowering with
// min_with_index / left tie-break.
// INDEXED-LABEL: func.func @reduce_nan_aware_argmin_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf32>)
// INDEXED-NOT: scf.for
// INDEXED-DAG: %[[C_PINF:.*]] = arith.constant 0x7F800000 : f32
// INDEXED-DAG: %[[C_IMAX:.*]] = arith.constant 2147483647 : i32
// INDEXED: %[[VOUT:.*]] = linalg.fill ins(%[[C_PINF]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// INDEXED: %[[IOUT:.*]] = linalg.fill ins(%[[C_IMAX]] : i32) outs(%{{.*}} : tensor<2xi32>) -> tensor<2xi32>
// INDEXED: %[[RED:.*]]:2 = linalg.reduce ins(%[[V]], %{{.*}} : tensor<2x4xf32>, tensor<2x4xi32>)
// INDEXED-SAME: outs(%[[VOUT]], %[[IOUT]] : tensor<2xf32>, tensor<2xi32>)
// INDEXED-SAME: dimensions = [1]
// INDEXED-SAME: reduce_mode = "min_with_index"
// INDEXED-SAME: tie_break_left = "true"
// INDEXED-SAME: unsigned_src = "false"
// INDEXED: return %[[RED]]#0, %[[RED]]#1 : tensor<2xf32>, tensor<2xi32>
func.func @reduce_nan_aware_argmin_rank2(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %c1 = arith.constant true
    %less = arith.cmpf olt, %a, %b : f32
    %equal = arith.cmpf oeq, %a, %b : f32
    %a_isnan = arith.cmpf une, %a, %a : f32
    %b_isnan = arith.cmpf une, %b, %b : f32
    %not_b_isnan = arith.xori %b_isnan, %c1 : i1
    %a_wins_nan = arith.andi %a_isnan, %not_b_isnan : i1
    %mask_nan = arith.ori %less, %a_wins_nan : i1
    %both_nan = arith.andi %a_isnan, %b_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %idx_lt = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal_nan, %idx_lt : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %ov = arith.select %choose, %a, %b : f32
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

// Rank-1 f16 NaN-aware argmax with left tie-break matches ReduceR_With_Index
// and stays on the backend max_with_index path.
// INDEXED-LABEL: func.func @reduce_nan_aware_argmax_f16_rank1
// INDEXED-SAME: (%[[V:.*]]: tensor<4xf16>)
// INDEXED-NOT: scf.for
// INDEXED-DAG: %[[C_NINF:.*]] = arith.constant 0xFC00 : f16
// INDEXED-DAG: %[[C_IMAX:.*]] = arith.constant 2147483647 : i32
// INDEXED: %[[VOUT:.*]] = linalg.fill ins(%[[C_NINF]] : f16) outs(%{{.*}} : tensor<f16>) -> tensor<f16>
// INDEXED: %[[IOUT:.*]] = linalg.fill ins(%[[C_IMAX]] : i32) outs(%{{.*}} : tensor<i32>) -> tensor<i32>
// INDEXED: %[[RED:.*]]:2 = linalg.reduce ins(%[[V]], %{{.*}} : tensor<4xf16>, tensor<4xi32>)
// INDEXED-SAME: outs(%[[VOUT]], %[[IOUT]] : tensor<f16>, tensor<i32>)
// INDEXED-SAME: dimensions = [0]
// INDEXED-SAME: reduce_mode = "max_with_index"
// INDEXED-SAME: tie_break_left = "true"
// INDEXED-SAME: unsigned_src = "false"
// INDEXED: %[[RV:.*]] = tensor.extract %[[RED]]#0[] : tensor<f16>
// INDEXED: %[[RI:.*]] = tensor.extract %[[RED]]#1[] : tensor<i32>
// INDEXED: return %[[RV]], %[[RI]] : f16, i32
func.func @reduce_nan_aware_argmax_f16_rank1(%v: tensor<4xf16>) -> (f16, i32) {
  %idx = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
  ^bb0(%a: f16, %ia: i32, %b: f16, %ib: i32):
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %a, %b : f16
    %equal = arith.cmpf oeq, %a, %b : f16
    %a_isnan = arith.cmpf une, %a, %a : f16
    %b_isnan = arith.cmpf une, %b, %b : f16
    %not_b_isnan = arith.xori %b_isnan, %c1 : i1
    %a_wins_nan = arith.andi %a_isnan, %not_b_isnan : i1
    %mask_nan = arith.ori %greater, %a_wins_nan : i1
    %both_nan = arith.andi %a_isnan, %b_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %idx_lt = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal_nan, %idx_lt : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %ov = arith.select %choose, %a, %b : f16
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f16, i32
  }) : (tensor<4xf16>, tensor<4xi32>) -> (f16, i32)
  return %0#0, %0#1 : f16, i32
}

// -----

// Ordinary ordered FP argmax/argmin without explicit NaN-wins semantics must
// NOT lower through backend max_with_index (which discards the body and
// imposes NaN-wins semantics); it lowers through the pair-preserving ordered
// scf.for loop so [NaN@0, 9@1, 3@2, 2@3] reduces to (9, 1).
// INDEXED-LABEL: func.func @reduce_ordered_argmax_f32_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf32>)
// INDEXED-NOT: 0xFF800000
// INDEXED-NOT: 2147483647
// INDEXED-NOT: linalg.fill
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OI:.*]] = %{{.*}}) -> (tensor<2xf32>, tensor<2xi32>)
// INDEXED:   %[[V0:.*]] = tensor.extract %[[V]][%[[ROW]], %{{.*}}] : tensor<2x4xf32>
// INDEXED:   %[[I0:.*]] = tensor.extract %[[I:.*]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// INDEXED:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (f32, i32)
// INDEXED:     %[[CV:.*]] = tensor.extract %[[V]][%[[ROW]], %[[COL]]] : tensor<2x4xf32>
// INDEXED:     %[[CI:.*]] = tensor.extract %[[I]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// INDEXED:     %[[EQ:.*]] = arith.cmpf oeq, %[[AV]], %[[CV]] : f32
// INDEXED:     %[[LT:.*]] = arith.cmpi slt, %[[AI]], %[[CI]] : i32
// INDEXED:     %[[TIE:.*]] = arith.andi %[[EQ]], %[[LT]] : i1
// INDEXED:     %[[GT:.*]] = arith.cmpf ogt, %[[AV]], %[[CV]] : f32
// INDEXED:     %[[CH:.*]] = arith.ori %[[GT]], %[[TIE]] : i1
// INDEXED:     %[[NV:.*]] = arith.select %[[CH]], %[[AV]], %[[CV]] : f32
// INDEXED:     %[[NI:.*]] = arith.select %[[CH]], %[[AI]], %[[CI]] : i32
// INDEXED:     scf.yield %[[NV]], %[[NI]] : f32, i32
// INDEXED:   %[[UV:.*]] = tensor.insert %[[INNER]]#0 into %[[OV]][%[[ROW]]] : tensor<2xf32>
// INDEXED:   %[[UI:.*]] = tensor.insert %[[INNER]]#1 into %[[OI]][%[[ROW]]] : tensor<2xi32>
// INDEXED:   scf.yield %[[UV]], %[[UI]] : tensor<2xf32>, tensor<2xi32>
// INDEXED: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xf32>, tensor<2xi32>
func.func @reduce_ordered_argmax_f32_rank2(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %equal = arith.cmpf oeq, %a, %b : f32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpf ogt, %a, %b : f32
    %choose = arith.ori %better, %tie : i1
    %ov = arith.select %choose, %a, %b : f32
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

// INDEXED-LABEL: func.func @reduce_ordered_argmin_f32_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf32>)
// INDEXED-NOT: 0x7F800000
// INDEXED-NOT: 2147483647
// INDEXED-NOT: linalg.fill
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OI:.*]] = %{{.*}}) -> (tensor<2xf32>, tensor<2xi32>)
// INDEXED:   %[[V0:.*]] = tensor.extract %[[V]][%[[ROW]], %{{.*}}] : tensor<2x4xf32>
// INDEXED:   %[[I0:.*]] = tensor.extract %[[I:.*]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// INDEXED:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (f32, i32)
// INDEXED:     %[[CV:.*]] = tensor.extract %[[V]][%[[ROW]], %[[COL]]] : tensor<2x4xf32>
// INDEXED:     %[[CI:.*]] = tensor.extract %[[I]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// INDEXED:     %[[EQ:.*]] = arith.cmpf oeq, %[[AV]], %[[CV]] : f32
// INDEXED:     %[[LT:.*]] = arith.cmpi slt, %[[AI]], %[[CI]] : i32
// INDEXED:     %[[TIE:.*]] = arith.andi %[[EQ]], %[[LT]] : i1
// INDEXED:     %[[OLT:.*]] = arith.cmpf olt, %[[AV]], %[[CV]] : f32
// INDEXED:     %[[CH:.*]] = arith.ori %[[OLT]], %[[TIE]] : i1
// INDEXED:     %[[NV:.*]] = arith.select %[[CH]], %[[AV]], %[[CV]] : f32
// INDEXED:     %[[NI:.*]] = arith.select %[[CH]], %[[AI]], %[[CI]] : i32
// INDEXED:     scf.yield %[[NV]], %[[NI]] : f32, i32
// INDEXED:   %[[UV:.*]] = tensor.insert %[[INNER]]#0 into %[[OV]][%[[ROW]]] : tensor<2xf32>
// INDEXED:   %[[UI:.*]] = tensor.insert %[[INNER]]#1 into %[[OI]][%[[ROW]]] : tensor<2xi32>
// INDEXED:   scf.yield %[[UV]], %[[UI]] : tensor<2xf32>, tensor<2xi32>
// INDEXED: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xf32>, tensor<2xi32>
func.func @reduce_ordered_argmin_f32_rank2(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %equal = arith.cmpf oeq, %a, %b : f32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpf olt, %a, %b : f32
    %choose = arith.ori %better, %tie : i1
    %ov = arith.select %choose, %a, %b : f32
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

// Unit reduction-axis shapes (e.g. 2x1) extract slice 0 directly without
// linalg.reduce or scf.for, regardless of combiner NaN policy.
// INDEXED-LABEL: func.func @reduce_ordered_argmax_f32_2x1
// INDEXED-SAME: (%[[V:.*]]: tensor<2x1xf32>, %[[I:.*]]: tensor<2x1xi32>)
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: linalg.fill
// INDEXED-NOT: scf.for
// INDEXED-NOT: 0xFF800000
// INDEXED-NOT: 2147483647
// INDEXED: %[[RV:.*]] = tensor.extract_slice %[[V]][0, 0] [2, 1] [1, 1] : tensor<2x1xf32> to tensor<2xf32>
// INDEXED: %[[RI:.*]] = tensor.extract_slice %[[I]][0, 0] [2, 1] [1, 1] : tensor<2x1xi32> to tensor<2xi32>
// INDEXED: return %[[RV]], %[[RI]] : tensor<2xf32>, tensor<2xi32>
func.func @reduce_ordered_argmax_f32_2x1(%v: tensor<2x1xf32>, %idx: tensor<2x1xi32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %equal = arith.cmpf oeq, %a, %b : f32
    %index_better = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal, %index_better : i1
    %better = arith.cmpf ogt, %a, %b : f32
    %choose = arith.ori %better, %tie : i1
    %ov = arith.select %choose, %a, %b : f32
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<2x1xf32>, tensor<2x1xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

// Finite-only FP8 formats (e.g. f8E4M3FN) cannot represent +/-inf and are not
// supported by BiShengIR's fixed reduce_with_index templates; lower via the
// ordered scf.for loop using exact bitwise i8 comparisons so downstream
// HIVM-to-LLVM never emits invalid llvm.fcmp on i8-legalized FP8 values.
// INDEXED-LABEL: func.func @reduce_fp8_e4m3fn_argmax_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf8E4M3FN>)
// INDEXED-NOT: linalg.fill
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED-NOT: arith.cmpf
// INDEXED-NOT: 2147483647
// INDEXED: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OI:.*]] = %{{.*}}) -> (tensor<2xf8E4M3FN>, tensor<2xi32>)
// INDEXED:   %[[V0:.*]] = tensor.extract %[[V]][%[[ROW]], %{{.*}}] : tensor<2x4xf8E4M3FN>
// INDEXED:   %[[I0:.*]] = tensor.extract %[[I:.*]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// INDEXED:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (f8E4M3FN, i32)
// INDEXED:     arith.bitcast %[[AV]] : f8E4M3FN to i8
// INDEXED:     arith.cmpi sgt, %{{.*}}, %{{.*}} : i8
// INDEXED:     arith.select %{{.*}}, %[[AV]], %{{.*}} : f8E4M3FN
// INDEXED:     arith.select %{{.*}}, %[[AI]], %{{.*}} : i32
// INDEXED:     scf.yield
// INDEXED:   scf.yield
// INDEXED: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xf8E4M3FN>, tensor<2xi32>
func.func @reduce_fp8_e4m3fn_argmax_rank2(%v: tensor<2x4xf8E4M3FN>) -> (tensor<2xf8E4M3FN>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f8E4M3FN, %ia: i32, %b: f8E4M3FN, %ib: i32):
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %a, %b : f8E4M3FN
    %equal = arith.cmpf oeq, %a, %b : f8E4M3FN
    %a_isnan = arith.cmpf une, %a, %a : f8E4M3FN
    %b_isnan = arith.cmpf une, %b, %b : f8E4M3FN
    %not_b_isnan = arith.xori %b_isnan, %c1 : i1
    %a_wins_nan = arith.andi %a_isnan, %not_b_isnan : i1
    %mask_nan = arith.ori %greater, %a_wins_nan : i1
    %both_nan = arith.andi %a_isnan, %b_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %idx_lt = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal_nan, %idx_lt : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %ov = arith.select %choose, %a, %b : f8E4M3FN
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f8E4M3FN, i32
  }) : (tensor<2x4xf8E4M3FN>, tensor<2x4xi32>) -> (tensor<2xf8E4M3FN>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf8E4M3FN>, tensor<2xi32>
}

// -----

// f8E5M2 also lowers through the ordered loop with exact bitwise i8
// comparisons (handling +/-inf and NaN without emitting llvm.fcmp on i8).
// INDEXED-LABEL: func.func @reduce_fp8_e5m2_argmax_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf8E5M2>)
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED-NOT: arith.cmpf
// INDEXED: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OI:.*]] = %{{.*}}) -> (tensor<2xf8E5M2>, tensor<2xi32>)
// INDEXED:   %[[V0:.*]] = tensor.extract %[[V]][%[[ROW]], %{{.*}}] : tensor<2x4xf8E5M2>
// INDEXED:   %[[I0:.*]] = tensor.extract %[[I:.*]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// INDEXED:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (f8E5M2, i32)
// INDEXED:     arith.bitcast %[[AV]] : f8E5M2 to i8
// INDEXED:     arith.cmpi sgt, %{{.*}}, %{{.*}} : i8
// INDEXED:     arith.select %{{.*}}, %[[AV]], %{{.*}} : f8E5M2
// INDEXED:     arith.select %{{.*}}, %[[AI]], %{{.*}} : i32
// INDEXED:     scf.yield
// INDEXED:   scf.yield
// INDEXED: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xf8E5M2>, tensor<2xi32>
func.func @reduce_fp8_e5m2_argmax_rank2(%v: tensor<2x4xf8E5M2>) -> (tensor<2xf8E5M2>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f8E5M2, %ia: i32, %b: f8E5M2, %ib: i32):
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %a, %b : f8E5M2
    %equal = arith.cmpf oeq, %a, %b : f8E5M2
    %a_isnan = arith.cmpf une, %a, %a : f8E5M2
    %b_isnan = arith.cmpf une, %b, %b : f8E5M2
    %not_b_isnan = arith.xori %b_isnan, %c1 : i1
    %a_wins_nan = arith.andi %a_isnan, %not_b_isnan : i1
    %mask_nan = arith.ori %greater, %a_wins_nan : i1
    %both_nan = arith.andi %a_isnan, %b_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %idx_lt = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal_nan, %idx_lt : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %ov = arith.select %choose, %a, %b : f8E5M2
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f8E5M2, i32
  }) : (tensor<2x4xf8E5M2>, tensor<2x4xi32>) -> (tensor<2xf8E5M2>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf8E5M2>, tensor<2xi32>
}

// -----

// Nested scalar FP8 arith.cmpf inside scf.if regions within the reduce combiner
// must also be lowered via bitwise i8 comparisons (never leaving arith.cmpf on
// f8E4M3FN for HIVM-to-LLVM).
// INDEXED-LABEL: func.func @reduce_fp8_e4m3fn_nested_scf_if_argmax_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf8E4M3FN>)
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED-NOT: arith.cmpf
// INDEXED: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OI:.*]] = %{{.*}}) -> (tensor<2xf8E4M3FN>, tensor<2xi32>)
// INDEXED:   %[[V0:.*]] = tensor.extract %[[V]][%[[ROW]], %{{.*}}] : tensor<2x4xf8E4M3FN>
// INDEXED:   %[[I0:.*]] = tensor.extract %[[I:.*]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// INDEXED:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (f8E4M3FN, i32)
// INDEXED:     %[[CV:.*]] = tensor.extract %[[V]][%[[ROW]], %[[COL]]] : tensor<2x4xf8E4M3FN>
// INDEXED-NOT: arith.cmpf
// INDEXED:     arith.bitcast %[[AV]] : f8E4M3FN to i8
// INDEXED-NOT: arith.cmpf
// INDEXED:     scf.if %{{.*}} -> (i1) {
// INDEXED-NOT: arith.cmpf
// INDEXED:       scf.yield %{{.*}} : i1
// INDEXED:     } else {
// INDEXED-NOT: arith.cmpf
// INDEXED:       arith.bitcast %[[CV]] : f8E4M3FN to i8
// INDEXED-NOT: arith.cmpf
// INDEXED:       arith.cmpi sge, %{{.*}}, %{{.*}} : i8
// INDEXED-NOT: arith.cmpf
// INDEXED:       scf.yield %{{.*}} : i1
// INDEXED:     }
// INDEXED-NOT: arith.cmpf
// INDEXED:     arith.select %{{.*}}, %[[AV]], %[[CV]] : f8E4M3FN
// INDEXED:     arith.select %{{.*}}, %[[AI]], %{{.*}} : i32
// INDEXED-NOT: arith.cmpf
// INDEXED:     scf.yield
// INDEXED-NOT: arith.cmpf
// INDEXED:   scf.yield
// INDEXED-NOT: arith.cmpf
// INDEXED: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xf8E4M3FN>, tensor<2xi32>
func.func @reduce_fp8_e4m3fn_nested_scf_if_argmax_rank2(%v: tensor<2x4xf8E4M3FN>) -> (tensor<2xf8E4M3FN>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f8E4M3FN, %ia: i32, %b: f8E4M3FN, %ib: i32):
    %c1 = arith.constant true
    %a_isnan = arith.cmpf une, %a, %a : f8E4M3FN
    %choose = scf.if %a_isnan -> (i1) {
      scf.yield %c1 : i1
    } else {
      %ge = arith.cmpf oge, %a, %b : f8E4M3FN
      scf.yield %ge : i1
    }
    %ov = arith.select %choose, %a, %b : f8E4M3FN
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f8E4M3FN, i32
  }) : (tensor<2x4xf8E4M3FN>, tensor<2x4xi32>) -> (tensor<2xf8E4M3FN>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf8E4M3FN>, tensor<2xi32>
}

// -----

// Nested scalar f8E5M2 arith.cmpf inside scf.if regions within the reduce
// combiner must likewise lower via bitwise i8 comparisons.
// INDEXED-LABEL: func.func @reduce_fp8_e5m2_nested_scf_if_argmax_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf8E5M2>)
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED-NOT: arith.cmpf
// INDEXED: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OI:.*]] = %{{.*}}) -> (tensor<2xf8E5M2>, tensor<2xi32>)
// INDEXED:   %[[V0:.*]] = tensor.extract %[[V]][%[[ROW]], %{{.*}}] : tensor<2x4xf8E5M2>
// INDEXED:   %[[I0:.*]] = tensor.extract %[[I:.*]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// INDEXED:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (f8E5M2, i32)
// INDEXED:     %[[CV:.*]] = tensor.extract %[[V]][%[[ROW]], %[[COL]]] : tensor<2x4xf8E5M2>
// INDEXED-NOT: arith.cmpf
// INDEXED:     arith.bitcast %[[AV]] : f8E5M2 to i8
// INDEXED-NOT: arith.cmpf
// INDEXED:     scf.if %{{.*}} -> (i1) {
// INDEXED-NOT: arith.cmpf
// INDEXED:       scf.yield %{{.*}} : i1
// INDEXED:     } else {
// INDEXED-NOT: arith.cmpf
// INDEXED:       arith.bitcast %[[CV]] : f8E5M2 to i8
// INDEXED-NOT: arith.cmpf
// INDEXED:       arith.cmpi sge, %{{.*}}, %{{.*}} : i8
// INDEXED-NOT: arith.cmpf
// INDEXED:       scf.yield %{{.*}} : i1
// INDEXED:     }
// INDEXED-NOT: arith.cmpf
// INDEXED:     arith.select %{{.*}}, %[[AV]], %[[CV]] : f8E5M2
// INDEXED:     arith.select %{{.*}}, %[[AI]], %{{.*}} : i32
// INDEXED-NOT: arith.cmpf
// INDEXED:     scf.yield
// INDEXED-NOT: arith.cmpf
// INDEXED:   scf.yield
// INDEXED-NOT: arith.cmpf
// INDEXED: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xf8E5M2>, tensor<2xi32>
func.func @reduce_fp8_e5m2_nested_scf_if_argmax_rank2(%v: tensor<2x4xf8E5M2>) -> (tensor<2xf8E5M2>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f8E5M2, %ia: i32, %b: f8E5M2, %ib: i32):
    %c1 = arith.constant true
    %a_isnan = arith.cmpf une, %a, %a : f8E5M2
    %choose = scf.if %a_isnan -> (i1) {
      scf.yield %c1 : i1
    } else {
      %ge = arith.cmpf oge, %a, %b : f8E5M2
      scf.yield %ge : i1
    }
    %ov = arith.select %choose, %a, %b : f8E5M2
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f8E5M2, i32
  }) : (tensor<2x4xf8E5M2>, tensor<2x4xi32>) -> (tensor<2xf8E5M2>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf8E5M2>, tensor<2xi32>
}

// -----

// Regression pair part 1: strict ordered float comparison without tie-break
// (`arith.cmpf ogt`) with identical positional indices must lower through the
// ordered scf.for loop (NOT reduce_mode = "max_with_index", which discards the
// body and compiles identically to explicit NaN-wins in BiShengIR). Under
// accumulator-first order:
//   [NaN, 9.0, 3.0, 2.0] -> (9.0, 1)
//   [9.0, NaN, 3.0, 2.0] -> (3.0, 2)
//   [9.0, NaN, NaN, 2.0] -> (2.0, 3)
// INDEXED-LABEL: func.func @reduce_ordered_fast_argmax_f32_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf32>)
// INDEXED-NOT: 0xFF800000
// INDEXED-NOT: 2147483647
// INDEXED-NOT: linalg.fill
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OI:.*]] = %{{.*}}) -> (tensor<2xf32>, tensor<2xi32>)
// INDEXED:   %[[V0:.*]] = tensor.extract %[[V]][%[[ROW]], %{{.*}}] : tensor<2x4xf32>
// INDEXED:   %[[I0:.*]] = tensor.extract %[[I:.*]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// INDEXED:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (f32, i32)
// INDEXED:     %[[CV:.*]] = tensor.extract %[[V]][%[[ROW]], %[[COL]]] : tensor<2x4xf32>
// INDEXED:     %[[CI:.*]] = tensor.extract %[[I]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// INDEXED:     %[[GT:.*]] = arith.cmpf ogt, %[[AV]], %[[CV]] : f32
// INDEXED-NOT: arith.cmpf uno
// INDEXED-NOT: arith.cmpf ord
// INDEXED:     %[[NV:.*]] = arith.select %[[GT]], %[[AV]], %[[CV]] : f32
// INDEXED:     %[[NI:.*]] = arith.select %[[GT]], %[[AI]], %[[CI]] : i32
// INDEXED:     scf.yield %[[NV]], %[[NI]] : f32, i32
// INDEXED:   %[[UV:.*]] = tensor.insert %[[INNER]]#0 into %[[OV]][%[[ROW]]] : tensor<2xf32>
// INDEXED:   %[[UI:.*]] = tensor.insert %[[INNER]]#1 into %[[OI]][%[[ROW]]] : tensor<2xi32>
// INDEXED:   scf.yield %[[UV]], %[[UI]] : tensor<2xf32>, tensor<2xi32>
// INDEXED: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xf32>, tensor<2xi32>
func.func @reduce_ordered_fast_argmax_f32_rank2(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %better = arith.cmpf ogt, %a, %b : f32
    %ov = arith.select %better, %a, %b : f32
    %oi = arith.select %better, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

// Regression pair part 2: explicit NaN-wins comparison without tie-break
// (`ogt | (uno(a,a) & ord(b,b))`) with identical geometry and positional
// indices must also lower via ordered scf.for (preserving the distinct NaN
// predicate so downstream binaries differ from ordered `ogt` and produce
// exact results on lane-0 NaN, intermediate NaN, and multiple NaNs):
//   [NaN, 9.0, 3.0, 2.0] -> (NaN, 0)
//   [9.0, NaN, 3.0, 2.0] -> (NaN, 1)
//   [9.0, NaN, NaN, 2.0] -> (NaN, 2)
// INDEXED-LABEL: func.func @reduce_nan_wins_fast_argmax_f32_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf32>)
// INDEXED-NOT: 0xFF800000
// INDEXED-NOT: 2147483647
// INDEXED-NOT: linalg.fill
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED: %[[OUT:.*]]:2 = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[OV:.*]] = %{{.*}}, %[[OI:.*]] = %{{.*}}) -> (tensor<2xf32>, tensor<2xi32>)
// INDEXED:   %[[V0:.*]] = tensor.extract %[[V]][%[[ROW]], %{{.*}}] : tensor<2x4xf32>
// INDEXED:   %[[I0:.*]] = tensor.extract %[[I:.*]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// INDEXED:   %[[INNER:.*]]:2 = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[AV:.*]] = %[[V0]], %[[AI:.*]] = %[[I0]]) -> (f32, i32)
// INDEXED:     %[[CV:.*]] = tensor.extract %[[V]][%[[ROW]], %[[COL]]] : tensor<2x4xf32>
// INDEXED:     %[[CI:.*]] = tensor.extract %[[I]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// INDEXED:     %[[GT:.*]] = arith.cmpf ogt, %[[AV]], %[[CV]] : f32
// INDEXED:     %[[AN:.*]] = arith.cmpf uno, %[[AV]], %[[AV]] : f32
// INDEXED:     %[[BN:.*]] = arith.cmpf ord, %[[CV]], %[[CV]] : f32
// INDEXED:     %[[WIN:.*]] = arith.andi %[[AN]], %[[BN]] : i1
// INDEXED:     %[[BET:.*]] = arith.ori %[[GT]], %[[WIN]] : i1
// INDEXED:     %[[NV:.*]] = arith.select %[[BET]], %[[AV]], %[[CV]] : f32
// INDEXED:     %[[NI:.*]] = arith.select %[[BET]], %[[AI]], %[[CI]] : i32
// INDEXED:     scf.yield %[[NV]], %[[NI]] : f32, i32
// INDEXED:   %[[UV:.*]] = tensor.insert %[[INNER]]#0 into %[[OV]][%[[ROW]]] : tensor<2xf32>
// INDEXED:   %[[UI:.*]] = tensor.insert %[[INNER]]#1 into %[[OI]][%[[ROW]]] : tensor<2xi32>
// INDEXED:   scf.yield %[[UV]], %[[UI]] : tensor<2xf32>, tensor<2xi32>
// INDEXED: return %[[OUT]]#0, %[[OUT]]#1 : tensor<2xf32>, tensor<2xi32>
func.func @reduce_nan_wins_fast_argmax_f32_rank2(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %safe = arith.cmpf ogt, %a, %b : f32
    %an = arith.cmpf uno, %a, %a : f32
    %bn = arith.cmpf ord, %b, %b : f32
    %win = arith.andi %an, %bn : i1
    %better = arith.ori %safe, %win : i1
    %ov = arith.select %better, %a, %b : f32
    %oi = arith.select %better, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

// NaN-aware FP argmax with right tie-break (`sgt`) cannot use BiShengIR
// max_with_index_right (which lowers to `cmpf ole + maximumf` and mismatches
// NaN value/index pairs); lower via ordered scf.for.
// INDEXED-LABEL: func.func @reduce_nan_aware_argmax_f32_right_tie_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<2x4xf32>)
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED: scf.for
// INDEXED:   scf.for
// INDEXED:     arith.cmpi sgt
// INDEXED:     scf.yield
// INDEXED:   scf.yield
// INDEXED: return %{{.*}}#0, %{{.*}}#1 : tensor<2xf32>, tensor<2xi32>
func.func @reduce_nan_aware_argmax_f32_right_tie_rank2(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %a, %b : f32
    %equal = arith.cmpf oeq, %a, %b : f32
    %a_isnan = arith.cmpf une, %a, %a : f32
    %b_isnan = arith.cmpf une, %b, %b : f32
    %not_b_isnan = arith.xori %b_isnan, %c1 : i1
    %a_wins_nan = arith.andi %a_isnan, %not_b_isnan : i1
    %mask_nan = arith.ori %greater, %a_wins_nan : i1
    %both_nan = arith.andi %a_isnan, %b_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %idx_gt = arith.cmpi sgt, %ia, %ib : i32
    %tie = arith.andi %equal_nan, %idx_gt : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %ov = arith.select %choose, %a, %b : f32
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

// NaN-aware FP argmax along axis 0 (2D RA layout) cannot use BiShengIR
// ReduceRA_With_Index (vcmp_lt + vmax loses NaN index provenance); lower via
// ordered scf.for.
// INDEXED-LABEL: func.func @reduce_nan_aware_argmax_f32_axis0_rank2
// INDEXED-SAME: (%[[V:.*]]: tensor<4x2xf32>)
// INDEXED-NOT: linalg.reduce
// INDEXED-NOT: reduce_mode
// INDEXED: scf.for
// INDEXED:   scf.for
// INDEXED:     arith.cmpf ogt
// INDEXED:     scf.yield
// INDEXED:   scf.yield
// INDEXED: return %{{.*}}#0, %{{.*}}#1 : tensor<2xf32>, tensor<2xi32>
func.func @reduce_nan_aware_argmax_f32_axis0_rank2(%v: tensor<4x2xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %range = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %exp = tt.expand_dims %range {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %idx = tt.broadcast %exp : tensor<4x1xi32> -> tensor<4x2xi32>
  %0:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
    %c1 = arith.constant true
    %greater = arith.cmpf ogt, %a, %b : f32
    %equal = arith.cmpf oeq, %a, %b : f32
    %a_isnan = arith.cmpf une, %a, %a : f32
    %b_isnan = arith.cmpf une, %b, %b : f32
    %not_b_isnan = arith.xori %b_isnan, %c1 : i1
    %a_wins_nan = arith.andi %a_isnan, %not_b_isnan : i1
    %mask_nan = arith.ori %greater, %a_wins_nan : i1
    %both_nan = arith.andi %a_isnan, %b_isnan : i1
    %equal_nan = arith.ori %equal, %both_nan : i1
    %idx_lt = arith.cmpi slt, %ia, %ib : i32
    %tie = arith.andi %equal_nan, %idx_lt : i1
    %choose = arith.ori %mask_nan, %tie : i1
    %ov = arith.select %choose, %a, %b : f32
    %oi = arith.select %choose, %ia, %ib : i32
    tt.reduce.return %ov, %oi : f32, i32
  }) : (tensor<4x2xf32>, tensor<4x2xi32>) -> (tensor<2xf32>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

//--- rejected_canonicalize.mlir

// Dynamic tt.reduce geometry (dynamic retained dims and mixed static/dynamic
// operands) is tested in third_party/ascend/unittest/Utils/IndexedReduceUtilsTest.cpp
// because upstream lib/Dialect/Triton/IR/Traits.cpp::verifyTensorSize triggers
// signed overflow on ShapedType::kDynamic.

// Encoded rank-2 multi-input tensors (blocked -> ttg.slice result layout) must NOT
// lose encoding through ReduceSingleCanonicalizer's unencoded CollapseShapeOp.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  // REJECT-LABEL: func.func @reduce_encoded_layout_rejected
  // REJECT: "tt.reduce"
  // REJECT: tensor<1x1xf32, #blocked>
  // REJECT: #ttg.slice<{dim = 1, parent = #blocked}>
  // REJECT: return
  func.func @reduce_encoded_layout_rejected(
      %a: tensor<1x1xf32, #blocked>, %b: tensor<1x1xi64, #blocked>, %c: tensor<1x1xi32, #blocked>)
      -> (tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked}>>,
          tensor<1xi64, #ttg.slice<{dim = 1, parent = #blocked}>>,
          tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>) {
    %0:3 = "tt.reduce"(%a, %b, %c) <{axis = 1 : i32}> ({
    ^bb0(%a0: f32, %b0: i64, %c0: i32, %a1: f32, %b1: i64, %c1: i32):
      %sa = arith.addf %a0, %a1 : f32
      %sb = arith.addi %b0, %b1 : i64
      %sc = arith.addi %c0, %c1 : i32
      tt.reduce.return %sa, %sb, %sc : f32, i64, i32
    }) : (tensor<1x1xf32, #blocked>, tensor<1x1xi64, #blocked>, tensor<1x1xi32, #blocked>)
      -> (tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked}>>,
          tensor<1xi64, #ttg.slice<{dim = 1, parent = #blocked}>>,
          tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>)
    return %0#0, %0#1, %0#2
      : tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked}>>,
        tensor<1xi64, #ttg.slice<{dim = 1, parent = #blocked}>>,
        tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }

  // Encoded rank-2 indexed reduction must not strip #blocked / #ttg.slice
  // encodings by lowering into unencoded linalg.fill / linalg.reduce outs.
  // REJECT-LABEL: func.func @reduce_encoded_indexed_rank2_rejected
  // REJECT: "tt.reduce"
  // REJECT: tensor<2x4xf32, #blocked>
  // REJECT: #ttg.slice<{dim = 1, parent = #blocked}>
  // REJECT: return
  func.func @reduce_encoded_indexed_rank2_rejected(
      %v: tensor<2x4xf32, #blocked>, %idx: tensor<2x4xi32, #blocked>)
      -> (tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked}>>,
          tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked}>>) {
    %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %equal = arith.cmpf oeq, %a, %b : f32
      %index_better = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %equal, %index_better : i1
      %better = arith.cmpf ogt, %a, %b : f32
      %choose = arith.ori %better, %tie : i1
      %ov = arith.select %choose, %a, %b : f32
      %oi = arith.select %choose, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<2x4xf32, #blocked>, tensor<2x4xi32, #blocked>)
      -> (tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked}>>,
          tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked}>>)
    return %0#0, %0#1
      : tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked}>>,
        tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }

  // Unary single-op encoded rank-2 reduction directly exercises ReduceConverter::convertToTargetOp's
  // encoding guard and keeps tt.reduce plus both encodings intact.
  // REJECT-LABEL: func.func @reduce_encoded_unary_addi_rank2_rejected
  // REJECT: "tt.reduce"
  // REJECT: tensor<2x4xi32, #blocked>
  // REJECT: #ttg.slice<{dim = 1, parent = #blocked}>
  // REJECT: return
  func.func @reduce_encoded_unary_addi_rank2_rejected(
      %x: tensor<2x4xi32, #blocked>)
      -> tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked}>> {
    %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x4xi32, #blocked>) -> tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    return %0 : tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }
}

//--- target_flags.mlir

// Boolean XNOR (arith.cmpi eq) is unsupported by the single-op identity path
// and must route to the element-0 scf.for fallback under BOTH target flags
// instead of reaching llvm_unreachable when compile-on-910-95=true.
// OFF-LABEL: func.func @reduce_bool_xnor_rank1
// OFF-SAME: (%[[X:.*]]: tensor<4xi1>) -> i1
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF: %[[C0:.*]] = arith.constant 0 : index
// OFF: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi1>
// OFF: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i1)
// OFF:   %[[CUR:.*]] = tensor.extract %[[X]][{{.*}}] : tensor<4xi1>
// OFF:   %[[EQ:.*]] = arith.cmpi eq, %[[ACC]], %[[CUR]] : i1
// OFF:   scf.yield %[[EQ]] : i1
// OFF-NOT: linalg.reduce
// OFF: return %[[LOOP]] : i1
// ON-LABEL: func.func @reduce_bool_xnor_rank1
// ON-SAME: (%[[X:.*]]: tensor<4xi1>) -> i1
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON: %[[C0:.*]] = arith.constant 0 : index
// ON: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi1>
// ON: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i1)
// ON:   %[[CUR:.*]] = tensor.extract %[[X]][{{.*}}] : tensor<4xi1>
// ON:   %[[EQ:.*]] = arith.cmpi eq, %[[ACC]], %[[CUR]] : i1
// ON:   scf.yield %[[EQ]] : i1
// ON-NOT: linalg.reduce
// ON: return %[[LOOP]] : i1
func.func @reduce_bool_xnor_rank1(%x: tensor<4xi1>) -> i1 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: i1, %b: i1):
    %v = arith.cmpi eq, %a, %b : i1
    tt.reduce.return %v : i1
  }) : (tensor<4xi1>) -> i1
  return %r : i1
}

// -----

// Rank-2 unsupported unary reduction (Boolean XNOR) lowers via nested
// element-0 initialized scf.for loops under BOTH target flags without reaching
// linalg.reduce or llvm_unreachable.
// OFF-LABEL: func.func @reduce_bool_xnor_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xi1>) -> tensor<2xi1>
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi1>)
// OFF:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi1>
// OFF:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i1)
// OFF:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi1>
// OFF:     %[[EQ:.*]] = arith.cmpi eq, %[[ACC]], %[[CUR]] : i1
// OFF:     scf.yield %[[EQ]] : i1
// OFF:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi1>
// OFF:   scf.yield %[[INS]] : tensor<2xi1>
// OFF-NOT: linalg.reduce
// OFF: return %[[OUT]] : tensor<2xi1>
// ON-LABEL: func.func @reduce_bool_xnor_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xi1>) -> tensor<2xi1>
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi1>)
// ON:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi1>
// ON:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i1)
// ON:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi1>
// ON:     %[[EQ:.*]] = arith.cmpi eq, %[[ACC]], %[[CUR]] : i1
// ON:     scf.yield %[[EQ]] : i1
// ON:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi1>
// ON:   scf.yield %[[INS]] : tensor<2xi1>
// ON-NOT: linalg.reduce
// ON: return %[[OUT]] : tensor<2xi1>
func.func @reduce_bool_xnor_rank2(%x: tensor<2x4xi1>) -> tensor<2xi1> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: i1, %b: i1):
    %v = arith.cmpi eq, %a, %b : i1
    tt.reduce.return %v : i1
  }) : (tensor<2x4xi1>) -> tensor<2xi1>
  return %r : tensor<2xi1>
}

// -----

// Unary arith.subi has no additive/multiplicative identity, so static rank-1
// routes to the element-0 scf.for fallback under BOTH target flags (computing
// ((x0 - x1) - x2) - x3 instead of (((0 - x0) - x1) - x2) - x3).
// OFF-LABEL: func.func @reduce_unary_subi_rank1
// OFF-SAME: (%[[X:.*]]: tensor<4xi32>) -> i32
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF-NOT: arith.constant 0 : i32
// OFF: %[[C0:.*]] = arith.constant 0 : index
// OFF: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi32>
// OFF: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// OFF:   %[[CUR:.*]] = tensor.extract %[[X]][{{.*}}] : tensor<4xi32>
// OFF:   %[[DIFF:.*]] = arith.subi %[[ACC]], %[[CUR]] : i32
// OFF:   scf.yield %[[DIFF]] : i32
// OFF-NOT: linalg.reduce
// OFF: return %[[LOOP]] : i32
// ON-LABEL: func.func @reduce_unary_subi_rank1
// ON-SAME: (%[[X:.*]]: tensor<4xi32>) -> i32
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON-NOT: arith.constant 0 : i32
// ON: %[[C0:.*]] = arith.constant 0 : index
// ON: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi32>
// ON: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// ON:   %[[CUR:.*]] = tensor.extract %[[X]][{{.*}}] : tensor<4xi32>
// ON:   %[[DIFF:.*]] = arith.subi %[[ACC]], %[[CUR]] : i32
// ON:   scf.yield %[[DIFF]] : i32
// ON-NOT: linalg.reduce
// ON: return %[[LOOP]] : i32
func.func @reduce_unary_subi_rank1(%x: tensor<4xi32>) -> i32 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: i32, %b: i32):
    %d = arith.subi %a, %b : i32
    tt.reduce.return %d : i32
  }) : (tensor<4xi32>) -> i32
  return %r : i32
}

// -----

// Higher-rank reduction over a unit axis (tensor<2x1xi32>, axis=1) must
// extract the sole slice directly under BOTH target flags without invoking
// arith.subi against a synthetic zero (preserving [[7], [-3]] -> [7, -3]).
// OFF-LABEL: func.func @reduce_subi_unit_axis
// OFF-SAME: (%[[X:.*]]: tensor<2x1xi32>) -> tensor<2xi32>
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF-NOT: arith.subi
// OFF: %[[SLICE:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x1xi32> to tensor<2xi32>
// OFF: return %[[SLICE]] : tensor<2xi32>
// ON-LABEL: func.func @reduce_subi_unit_axis
// ON-SAME: (%[[X:.*]]: tensor<2x1xi32>) -> tensor<2xi32>
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON-NOT: arith.subi
// ON: %[[SLICE:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x1xi32> to tensor<2xi32>
// ON: return %[[SLICE]] : tensor<2xi32>
func.func @reduce_subi_unit_axis(%x: tensor<2x1xi32>) -> tensor<2xi32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %b: i32):
    %d = arith.subi %a, %b : i32
    tt.reduce.return %d : i32
  }) : (tensor<2x1xi32>) -> tensor<2xi32>
  return %r : tensor<2xi32>
}

// -----

// Rank-2 non-identity unary combiners (subi/divsi/remsi) cannot lower through
// BiShengIR linalg.reduce and lower via ordered element-0 initialized nested
// scf.for loops under BOTH target flags (preserving accumulator-first order
// with zero synthetic identity constant).
// OFF-LABEL: func.func @reduce_unary_subi_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xi32>) -> tensor<2xi32>
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF-NOT: arith.constant 0 : i32
// OFF: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// OFF:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// OFF:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// OFF:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// OFF:     %[[DIFF:.*]] = arith.subi %[[ACC]], %[[CUR]] : i32
// OFF:     scf.yield %[[DIFF]] : i32
// OFF:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// OFF:   scf.yield %[[INS]] : tensor<2xi32>
// OFF-NOT: linalg.reduce
// OFF: return %[[OUT]] : tensor<2xi32>
// ON-LABEL: func.func @reduce_unary_subi_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xi32>) -> tensor<2xi32>
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON-NOT: arith.constant 0 : i32
// ON: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// ON:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// ON:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// ON:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// ON:     %[[DIFF:.*]] = arith.subi %[[ACC]], %[[CUR]] : i32
// ON:     scf.yield %[[DIFF]] : i32
// ON:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// ON:   scf.yield %[[INS]] : tensor<2xi32>
// ON-NOT: linalg.reduce
// ON: return %[[OUT]] : tensor<2xi32>
func.func @reduce_unary_subi_rank2(%x: tensor<2x4xi32>) -> tensor<2xi32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %b: i32):
    %d = arith.subi %a, %b : i32
    tt.reduce.return %d : i32
  }) : (tensor<2x4xi32>) -> tensor<2xi32>
  return %r : tensor<2xi32>
}

// -----

// OFF-LABEL: func.func @reduce_unary_divsi_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xi32>) -> tensor<2xi32>
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// OFF:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// OFF:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// OFF:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// OFF:     %[[QUOT:.*]] = arith.divsi %[[ACC]], %[[CUR]] : i32
// OFF:     scf.yield %[[QUOT]] : i32
// OFF:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// OFF:   scf.yield %[[INS]] : tensor<2xi32>
// OFF-NOT: linalg.reduce
// OFF: return %[[OUT]] : tensor<2xi32>
// ON-LABEL: func.func @reduce_unary_divsi_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xi32>) -> tensor<2xi32>
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// ON:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// ON:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// ON:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// ON:     %[[QUOT:.*]] = arith.divsi %[[ACC]], %[[CUR]] : i32
// ON:     scf.yield %[[QUOT]] : i32
// ON:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// ON:   scf.yield %[[INS]] : tensor<2xi32>
// ON-NOT: linalg.reduce
// ON: return %[[OUT]] : tensor<2xi32>
func.func @reduce_unary_divsi_rank2(%x: tensor<2x4xi32>) -> tensor<2xi32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %b: i32):
    %q = arith.divsi %a, %b : i32
    tt.reduce.return %q : i32
  }) : (tensor<2x4xi32>) -> tensor<2xi32>
  return %r : tensor<2xi32>
}

// -----

// OFF-LABEL: func.func @reduce_unary_remsi_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xi32>) -> tensor<2xi32>
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// OFF:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// OFF:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// OFF:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// OFF:     %[[REM:.*]] = arith.remsi %[[ACC]], %[[CUR]] : i32
// OFF:     scf.yield %[[REM]] : i32
// OFF:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// OFF:   scf.yield %[[INS]] : tensor<2xi32>
// OFF-NOT: linalg.reduce
// OFF: return %[[OUT]] : tensor<2xi32>
// ON-LABEL: func.func @reduce_unary_remsi_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xi32>) -> tensor<2xi32>
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// ON:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// ON:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// ON:     %[[CUR:.*]] = tensor.extract %[[X]][%[[ROW]], %[[COL]]] : tensor<2x4xi32>
// ON:     %[[REM:.*]] = arith.remsi %[[ACC]], %[[CUR]] : i32
// ON:     scf.yield %[[REM]] : i32
// ON:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// ON:   scf.yield %[[INS]] : tensor<2xi32>
// ON-NOT: linalg.reduce
// ON: return %[[OUT]] : tensor<2xi32>
func.func @reduce_unary_remsi_rank2(%x: tensor<2x4xi32>) -> tensor<2xi32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: i32, %b: i32):
    %m = arith.remsi %a, %b : i32
    tt.reduce.return %m : i32
  }) : (tensor<2x4xi32>) -> tensor<2xi32>
  return %r : tensor<2xi32>
}

// -----

// Single-op combiner referencing an external capture (arith.andi %acc, %mask)
// is NOT identity-compatible and must route to element-0 scf.for under BOTH
// target flags instead of reconstructing AND(%in, %acc) or seeding with -1.
// OFF-LABEL: func.func @reduce_captured_mask
// OFF-SAME: (%[[X:.*]]: tensor<4xi32>, %[[MASK:.*]]: i32) -> i32
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF: %[[C0:.*]] = arith.constant 0 : index
// OFF: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi32>
// OFF: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// OFF:   %[[VAL:.*]] = arith.andi %[[ACC]], %[[MASK]] : i32
// OFF:   scf.yield %[[VAL]] : i32
// OFF-NOT: linalg.reduce
// OFF: return %[[LOOP]] : i32
// ON-LABEL: func.func @reduce_captured_mask
// ON-SAME: (%[[X:.*]]: tensor<4xi32>, %[[MASK:.*]]: i32) -> i32
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON: %[[C0:.*]] = arith.constant 0 : index
// ON: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi32>
// ON: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// ON:   %[[VAL:.*]] = arith.andi %[[ACC]], %[[MASK]] : i32
// ON:   scf.yield %[[VAL]] : i32
// ON-NOT: linalg.reduce
// ON: return %[[LOOP]] : i32
func.func @reduce_captured_mask(%x: tensor<4xi32>, %mask: i32) -> i32 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%acc: i32, %cur: i32):
    %v = arith.andi %acc, %mask : i32
    tt.reduce.return %v : i32
  }) : (tensor<4xi32>) -> i32
  return %r : i32
}

// -----

// Rank-2 external-capture combiner lowers via ordered element-0 initialized
// nested scf.for loops under BOTH target flags, preserving %mask directly.
// OFF-LABEL: func.func @reduce_captured_mask_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xi32>, %[[MASK:.*]]: i32) -> tensor<2xi32>
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// OFF:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// OFF:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// OFF:     %[[AND:.*]] = arith.andi %[[ACC]], %[[MASK]] : i32
// OFF:     scf.yield %[[AND]] : i32
// OFF:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// OFF:   scf.yield %[[INS]] : tensor<2xi32>
// OFF-NOT: linalg.reduce
// OFF: return %[[OUT]] : tensor<2xi32>
// ON-LABEL: func.func @reduce_captured_mask_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xi32>, %[[MASK:.*]]: i32) -> tensor<2xi32>
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON: %[[OUT:.*]] = scf.for %[[ROW:.*]] = {{.*}} iter_args(%[[TACC:.*]] = %{{.*}}) -> (tensor<2xi32>)
// ON:   %[[INIT:.*]] = tensor.extract %[[X]][%[[ROW]], %{{.*}}] : tensor<2x4xi32>
// ON:   %[[VAL:.*]] = scf.for %[[COL:.*]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// ON:     %[[AND:.*]] = arith.andi %[[ACC]], %[[MASK]] : i32
// ON:     scf.yield %[[AND]] : i32
// ON:   %[[INS:.*]] = tensor.insert %[[VAL]] into %[[TACC]][%[[ROW]]] : tensor<2xi32>
// ON:   scf.yield %[[INS]] : tensor<2xi32>
// ON-NOT: linalg.reduce
// ON: return %[[OUT]] : tensor<2xi32>
func.func @reduce_captured_mask_rank2(%x: tensor<2x4xi32>, %mask: i32) -> tensor<2xi32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%acc: i32, %cur: i32):
    %v = arith.andi %acc, %mask : i32
    tt.reduce.return %v : i32
  }) : (tensor<2x4xi32>) -> tensor<2xi32>
  return %r : tensor<2xi32>
}

// -----

// Duplicated-argument combiner (arith.addi %acc, %acc) is NOT identity-
// compatible and must route to element-0 scf.for under BOTH target flags.
// OFF-LABEL: func.func @reduce_duplicated_arg_rank1
// OFF-SAME: (%[[X:.*]]: tensor<4xi32>) -> i32
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF: %[[C0:.*]] = arith.constant 0 : index
// OFF: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi32>
// OFF: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// OFF:   %[[VAL:.*]] = arith.addi %[[ACC]], %[[ACC]] : i32
// OFF:   scf.yield %[[VAL]] : i32
// OFF-NOT: linalg.reduce
// OFF: return %[[LOOP]] : i32
// ON-LABEL: func.func @reduce_duplicated_arg_rank1
// ON-SAME: (%[[X:.*]]: tensor<4xi32>) -> i32
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON: %[[C0:.*]] = arith.constant 0 : index
// ON: %[[INIT:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xi32>
// ON: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (i32)
// ON:   %[[VAL:.*]] = arith.addi %[[ACC]], %[[ACC]] : i32
// ON:   scf.yield %[[VAL]] : i32
// ON-NOT: linalg.reduce
// ON: return %[[LOOP]] : i32
func.func @reduce_duplicated_arg_rank1(%x: tensor<4xi32>) -> i32 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%acc: i32, %cur: i32):
    %v = arith.addi %acc, %acc : i32
    tt.reduce.return %v : i32
  }) : (tensor<4xi32>) -> i32
  return %r : i32
}

// -----

// Direct and promoted arith.maxnumf / arith.minnumf across rank-1 and rank-2
// lower via NaN-scrubbed arith.maximumf/arith.minimumf + arith.andi all-NaN
// mask + first-element/first-slice fallback select, preserving all-NaN -> NaN,
// mixed-NaN -> numeric extremum, and ordinary finite rows under BOTH flags.
// OFF-LABEL: func.func @reduce_maxnumf_f32_rank1
// OFF-SAME: (%[[X:.*]]: tensor<4xf32>) -> f32
// OFF-NOT: tt.reduce
// OFF-DAG: %[[C0:.*]] = arith.constant 0 : index
// OFF-DAG: %[[TRUE:.*]] = arith.constant true
// OFF-DAG: %[[NINF:.*]] = arith.constant 0xFF800000 : f32
// OFF: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<4xf32>
// OFF: %[[INFTEN:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<4xf32>) -> tensor<4xf32>
// OFF: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<4xi1>, tensor<4xf32>
// OFF: %[[NUMINIT:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// OFF: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<4xf32>) outs(%[[NUMINIT]] : tensor<f32>) dimensions = [0]
// OFF:   arith.maximumf %{{.*}}, %{{.*}} : f32
// OFF: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<i1>) -> tensor<i1>
// OFF: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<4xi1>) outs(%[[NANINIT]] : tensor<i1>) dimensions = [0]
// OFF:   arith.andi %{{.*}}, %{{.*}} : i1
// OFF: %[[NUMSCALAR:.*]] = tensor.extract %[[NUMRED]][] : tensor<f32>
// OFF: %[[NANSCALAR:.*]] = tensor.extract %[[ALLNAN]][] : tensor<i1>
// OFF: %[[FIRST:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xf32>
// OFF: %[[RES:.*]] = arith.select %[[NANSCALAR]], %[[FIRST]], %[[NUMSCALAR]] : f32
// OFF: return %[[RES]] : f32
// ON-LABEL: func.func @reduce_maxnumf_f32_rank1
// ON-SAME: (%[[X:.*]]: tensor<4xf32>) -> f32
// ON-NOT: tt.reduce
// ON-DAG: %[[C0:.*]] = arith.constant 0 : index
// ON-DAG: %[[TRUE:.*]] = arith.constant true
// ON-DAG: %[[NINF:.*]] = arith.constant 0xFF800000 : f32
// ON: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<4xf32>
// ON: %[[INFTEN:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<4xf32>) -> tensor<4xf32>
// ON: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<4xi1>, tensor<4xf32>
// ON: %[[NUMINIT:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// ON: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<4xf32>) outs(%[[NUMINIT]] : tensor<f32>) dimensions = [0]
// ON:   arith.maximumf %{{.*}}, %{{.*}} : f32
// ON: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<i1>) -> tensor<i1>
// ON: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<4xi1>) outs(%[[NANINIT]] : tensor<i1>) dimensions = [0]
// ON:   arith.andi %{{.*}}, %{{.*}} : i1
// ON: %[[NUMSCALAR:.*]] = tensor.extract %[[NUMRED]][] : tensor<f32>
// ON: %[[NANSCALAR:.*]] = tensor.extract %[[ALLNAN]][] : tensor<i1>
// ON: %[[FIRST:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xf32>
// ON: %[[RES:.*]] = arith.select %[[NANSCALAR]], %[[FIRST]], %[[NUMSCALAR]] : f32
// ON: return %[[RES]] : f32
func.func @reduce_maxnumf_f32_rank1(%x: tensor<4xf32>) -> f32 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %m = arith.maxnumf %a, %b : f32
    tt.reduce.return %m : f32
  }) : (tensor<4xf32>) -> f32
  return %r : f32
}

// -----

// OFF-LABEL: func.func @reduce_minnumf_f32_rank1
// OFF-SAME: (%[[X:.*]]: tensor<4xf32>) -> f32
// OFF-NOT: tt.reduce
// OFF-DAG: %[[C0:.*]] = arith.constant 0 : index
// OFF-DAG: %[[TRUE:.*]] = arith.constant true
// OFF-DAG: %[[PINF:.*]] = arith.constant 0x7F800000 : f32
// OFF: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<4xf32>
// OFF: %[[INFTEN:.*]] = linalg.fill ins(%[[PINF]] : f32) outs(%{{.*}} : tensor<4xf32>) -> tensor<4xf32>
// OFF: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<4xi1>, tensor<4xf32>
// OFF: %[[NUMINIT:.*]] = linalg.fill ins(%[[PINF]] : f32) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// OFF: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<4xf32>) outs(%[[NUMINIT]] : tensor<f32>) dimensions = [0]
// OFF:   arith.minimumf %{{.*}}, %{{.*}} : f32
// OFF: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<i1>) -> tensor<i1>
// OFF: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<4xi1>) outs(%[[NANINIT]] : tensor<i1>) dimensions = [0]
// OFF:   arith.andi %{{.*}}, %{{.*}} : i1
// OFF: %[[NUMSCALAR:.*]] = tensor.extract %[[NUMRED]][] : tensor<f32>
// OFF: %[[NANSCALAR:.*]] = tensor.extract %[[ALLNAN]][] : tensor<i1>
// OFF: %[[FIRST:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xf32>
// OFF: %[[RES:.*]] = arith.select %[[NANSCALAR]], %[[FIRST]], %[[NUMSCALAR]] : f32
// OFF: return %[[RES]] : f32
// ON-LABEL: func.func @reduce_minnumf_f32_rank1
// ON-SAME: (%[[X:.*]]: tensor<4xf32>) -> f32
// ON-NOT: tt.reduce
// ON-DAG: %[[C0:.*]] = arith.constant 0 : index
// ON-DAG: %[[TRUE:.*]] = arith.constant true
// ON-DAG: %[[PINF:.*]] = arith.constant 0x7F800000 : f32
// ON: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<4xf32>
// ON: %[[INFTEN:.*]] = linalg.fill ins(%[[PINF]] : f32) outs(%{{.*}} : tensor<4xf32>) -> tensor<4xf32>
// ON: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<4xi1>, tensor<4xf32>
// ON: %[[NUMINIT:.*]] = linalg.fill ins(%[[PINF]] : f32) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// ON: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<4xf32>) outs(%[[NUMINIT]] : tensor<f32>) dimensions = [0]
// ON:   arith.minimumf %{{.*}}, %{{.*}} : f32
// ON: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<i1>) -> tensor<i1>
// ON: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<4xi1>) outs(%[[NANINIT]] : tensor<i1>) dimensions = [0]
// ON:   arith.andi %{{.*}}, %{{.*}} : i1
// ON: %[[NUMSCALAR:.*]] = tensor.extract %[[NUMRED]][] : tensor<f32>
// ON: %[[NANSCALAR:.*]] = tensor.extract %[[ALLNAN]][] : tensor<i1>
// ON: %[[FIRST:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xf32>
// ON: %[[RES:.*]] = arith.select %[[NANSCALAR]], %[[FIRST]], %[[NUMSCALAR]] : f32
// ON: return %[[RES]] : f32
func.func @reduce_minnumf_f32_rank1(%x: tensor<4xf32>) -> f32 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %m = arith.minnumf %a, %b : f32
    tt.reduce.return %m : f32
  }) : (tensor<4xf32>) -> f32
  return %r : f32
}

// -----

// Promoted bf16 -> f32 -> maxnumf/minnumf -> bf16 (rank-1) lowers cleanly via
// NaN-scrubbed maximumf/minimumf + all-NaN select, preserving both all-NaN ->
// NaN and mixed-NaN -> numeric extremum under both target flags.
// OFF-LABEL: func.func @reduce_bf16_promoted_maxnumf_rank1
// OFF-SAME: (%[[X:.*]]: tensor<4xbf16>) -> bf16
// OFF-NOT: tt.reduce
// OFF-DAG: %[[C0:.*]] = arith.constant 0 : index
// OFF-DAG: %[[TRUE:.*]] = arith.constant true
// OFF-DAG: %[[NINF:.*]] = arith.constant 0xFF80 : bf16
// OFF: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<4xbf16>
// OFF: %[[INFTEN:.*]] = linalg.fill ins(%[[NINF]] : bf16) outs(%{{.*}} : tensor<4xbf16>) -> tensor<4xbf16>
// OFF: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<4xi1>, tensor<4xbf16>
// OFF: %[[NUMINIT:.*]] = linalg.fill ins(%[[NINF]] : bf16) outs(%{{.*}} : tensor<bf16>) -> tensor<bf16>
// OFF: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<4xbf16>) outs(%[[NUMINIT]] : tensor<bf16>) dimensions = [0]
// OFF:   arith.maximumf %{{.*}}, %{{.*}} : bf16
// OFF: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<i1>) -> tensor<i1>
// OFF: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<4xi1>) outs(%[[NANINIT]] : tensor<i1>) dimensions = [0]
// OFF:   arith.andi %{{.*}}, %{{.*}} : i1
// OFF: %[[NUMSCALAR:.*]] = tensor.extract %[[NUMRED]][] : tensor<bf16>
// OFF: %[[NANSCALAR:.*]] = tensor.extract %[[ALLNAN]][] : tensor<i1>
// OFF: %[[FIRST:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xbf16>
// OFF: %[[RES:.*]] = arith.select %[[NANSCALAR]], %[[FIRST]], %[[NUMSCALAR]] : bf16
// OFF: return %[[RES]] : bf16
// ON-LABEL: func.func @reduce_bf16_promoted_maxnumf_rank1
// ON-SAME: (%[[X:.*]]: tensor<4xbf16>) -> bf16
// ON-NOT: tt.reduce
// ON-DAG: %[[C0:.*]] = arith.constant 0 : index
// ON-DAG: %[[TRUE:.*]] = arith.constant true
// ON-DAG: %[[NINF:.*]] = arith.constant 0xFF80 : bf16
// ON: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<4xbf16>
// ON: %[[INFTEN:.*]] = linalg.fill ins(%[[NINF]] : bf16) outs(%{{.*}} : tensor<4xbf16>) -> tensor<4xbf16>
// ON: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<4xi1>, tensor<4xbf16>
// ON: %[[NUMINIT:.*]] = linalg.fill ins(%[[NINF]] : bf16) outs(%{{.*}} : tensor<bf16>) -> tensor<bf16>
// ON: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<4xbf16>) outs(%[[NUMINIT]] : tensor<bf16>) dimensions = [0]
// ON:   arith.maximumf %{{.*}}, %{{.*}} : bf16
// ON: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<i1>) -> tensor<i1>
// ON: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<4xi1>) outs(%[[NANINIT]] : tensor<i1>) dimensions = [0]
// ON:   arith.andi %{{.*}}, %{{.*}} : i1
// ON: %[[NUMSCALAR:.*]] = tensor.extract %[[NUMRED]][] : tensor<bf16>
// ON: %[[NANSCALAR:.*]] = tensor.extract %[[ALLNAN]][] : tensor<i1>
// ON: %[[FIRST:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xbf16>
// ON: %[[RES:.*]] = arith.select %[[NANSCALAR]], %[[FIRST]], %[[NUMSCALAR]] : bf16
// ON: return %[[RES]] : bf16
func.func @reduce_bf16_promoted_maxnumf_rank1(%x: tensor<4xbf16>) -> bf16 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %af = arith.extf %a : bf16 to f32
    %bf = arith.extf %b : bf16 to f32
    %mf = arith.maxnumf %af, %bf : f32
    %m = arith.truncf %mf : f32 to bf16
    tt.reduce.return %m : bf16
  }) : (tensor<4xbf16>) -> bf16
  return %r : bf16
}

// -----

// OFF-LABEL: func.func @reduce_bf16_promoted_minnumf_rank1
// OFF-SAME: (%[[X:.*]]: tensor<4xbf16>) -> bf16
// OFF-NOT: tt.reduce
// OFF-DAG: %[[C0:.*]] = arith.constant 0 : index
// OFF-DAG: %[[TRUE:.*]] = arith.constant true
// OFF-DAG: %[[PINF:.*]] = arith.constant 0x7F80 : bf16
// OFF: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<4xbf16>
// OFF: %[[INFTEN:.*]] = linalg.fill ins(%[[PINF]] : bf16) outs(%{{.*}} : tensor<4xbf16>) -> tensor<4xbf16>
// OFF: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<4xi1>, tensor<4xbf16>
// OFF: %[[NUMINIT:.*]] = linalg.fill ins(%[[PINF]] : bf16) outs(%{{.*}} : tensor<bf16>) -> tensor<bf16>
// OFF: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<4xbf16>) outs(%[[NUMINIT]] : tensor<bf16>) dimensions = [0]
// OFF:   arith.minimumf %{{.*}}, %{{.*}} : bf16
// OFF: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<i1>) -> tensor<i1>
// OFF: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<4xi1>) outs(%[[NANINIT]] : tensor<i1>) dimensions = [0]
// OFF:   arith.andi %{{.*}}, %{{.*}} : i1
// OFF: %[[NUMSCALAR:.*]] = tensor.extract %[[NUMRED]][] : tensor<bf16>
// OFF: %[[NANSCALAR:.*]] = tensor.extract %[[ALLNAN]][] : tensor<i1>
// OFF: %[[FIRST:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xbf16>
// OFF: %[[RES:.*]] = arith.select %[[NANSCALAR]], %[[FIRST]], %[[NUMSCALAR]] : bf16
// OFF: return %[[RES]] : bf16
// ON-LABEL: func.func @reduce_bf16_promoted_minnumf_rank1
// ON-SAME: (%[[X:.*]]: tensor<4xbf16>) -> bf16
// ON-NOT: tt.reduce
// ON-DAG: %[[C0:.*]] = arith.constant 0 : index
// ON-DAG: %[[TRUE:.*]] = arith.constant true
// ON-DAG: %[[PINF:.*]] = arith.constant 0x7F80 : bf16
// ON: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<4xbf16>
// ON: %[[INFTEN:.*]] = linalg.fill ins(%[[PINF]] : bf16) outs(%{{.*}} : tensor<4xbf16>) -> tensor<4xbf16>
// ON: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<4xi1>, tensor<4xbf16>
// ON: %[[NUMINIT:.*]] = linalg.fill ins(%[[PINF]] : bf16) outs(%{{.*}} : tensor<bf16>) -> tensor<bf16>
// ON: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<4xbf16>) outs(%[[NUMINIT]] : tensor<bf16>) dimensions = [0]
// ON:   arith.minimumf %{{.*}}, %{{.*}} : bf16
// ON: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<i1>) -> tensor<i1>
// ON: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<4xi1>) outs(%[[NANINIT]] : tensor<i1>) dimensions = [0]
// ON:   arith.andi %{{.*}}, %{{.*}} : i1
// ON: %[[NUMSCALAR:.*]] = tensor.extract %[[NUMRED]][] : tensor<bf16>
// ON: %[[NANSCALAR:.*]] = tensor.extract %[[ALLNAN]][] : tensor<i1>
// ON: %[[FIRST:.*]] = tensor.extract %[[X]][%[[C0]]] : tensor<4xbf16>
// ON: %[[RES:.*]] = arith.select %[[NANSCALAR]], %[[FIRST]], %[[NUMSCALAR]] : bf16
// ON: return %[[RES]] : bf16
func.func @reduce_bf16_promoted_minnumf_rank1(%x: tensor<4xbf16>) -> bf16 {
  %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %af = arith.extf %a : bf16 to f32
    %bf = arith.extf %b : bf16 to f32
    %mf = arith.minnumf %af, %bf : f32
    %m = arith.truncf %mf : f32 to bf16
    tt.reduce.return %m : bf16
  }) : (tensor<4xbf16>) -> bf16
  return %r : bf16
}

// -----

// Higher-rank default Triton tl.max / tl.min (arith.maxnumf / arith.minnumf)
// must lower cleanly under BOTH target flags while preserving all-NaN -> NaN,
// mixed-NaN -> numeric extremum, and ordinary finite rows.
// OFF-LABEL: func.func @reduce_maxnumf_f32_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xf32>) -> tensor<2xf32>
// OFF-NOT: tt.reduce
// OFF-DAG: %[[TRUE:.*]] = arith.constant true
// OFF-DAG: %[[NINF:.*]] = arith.constant 0xFF800000 : f32
// OFF: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<2x4xf32>
// OFF: %[[INFTEN:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<2x4xf32>) -> tensor<2x4xf32>
// OFF: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<2x4xi1>, tensor<2x4xf32>
// OFF: %[[NUMINIT:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// OFF: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<2x4xf32>) outs(%[[NUMINIT]] : tensor<2xf32>) dimensions = [1]
// OFF:   arith.maximumf %{{.*}}, %{{.*}} : f32
// OFF: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<2xi1>) -> tensor<2xi1>
// OFF: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<2x4xi1>) outs(%[[NANINIT]] : tensor<2xi1>) dimensions = [1]
// OFF:   arith.andi %{{.*}}, %{{.*}} : i1
// OFF: %[[FIRST:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xf32> to tensor<2xf32>
// OFF: %[[RES:.*]] = arith.select %[[ALLNAN]], %[[FIRST]], %[[NUMRED]] : tensor<2xi1>, tensor<2xf32>
// OFF: return %[[RES]] : tensor<2xf32>
// ON-LABEL: func.func @reduce_maxnumf_f32_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xf32>) -> tensor<2xf32>
// ON-NOT: tt.reduce
// ON-DAG: %[[TRUE:.*]] = arith.constant true
// ON-DAG: %[[NINF:.*]] = arith.constant 0xFF800000 : f32
// ON: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<2x4xf32>
// ON: %[[INFTEN:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<2x4xf32>) -> tensor<2x4xf32>
// ON: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<2x4xi1>, tensor<2x4xf32>
// ON: %[[NUMINIT:.*]] = linalg.fill ins(%[[NINF]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// ON: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<2x4xf32>) outs(%[[NUMINIT]] : tensor<2xf32>) dimensions = [1]
// ON:   arith.maximumf %{{.*}}, %{{.*}} : f32
// ON: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<2xi1>) -> tensor<2xi1>
// ON: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<2x4xi1>) outs(%[[NANINIT]] : tensor<2xi1>) dimensions = [1]
// ON:   arith.andi %{{.*}}, %{{.*}} : i1
// ON: %[[FIRST:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xf32> to tensor<2xf32>
// ON: %[[RES:.*]] = arith.select %[[ALLNAN]], %[[FIRST]], %[[NUMRED]] : tensor<2xi1>, tensor<2xf32>
// ON: return %[[RES]] : tensor<2xf32>
func.func @reduce_maxnumf_f32_rank2(%x: tensor<2x4xf32>) -> tensor<2xf32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %m = arith.maxnumf %a, %b : f32
    tt.reduce.return %m : f32
  }) : (tensor<2x4xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// -----

// OFF-LABEL: func.func @reduce_minnumf_f32_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xf32>) -> tensor<2xf32>
// OFF-NOT: tt.reduce
// OFF-DAG: %[[TRUE:.*]] = arith.constant true
// OFF-DAG: %[[PINF:.*]] = arith.constant 0x7F800000 : f32
// OFF: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<2x4xf32>
// OFF: %[[INFTEN:.*]] = linalg.fill ins(%[[PINF]] : f32) outs(%{{.*}} : tensor<2x4xf32>) -> tensor<2x4xf32>
// OFF: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<2x4xi1>, tensor<2x4xf32>
// OFF: %[[NUMINIT:.*]] = linalg.fill ins(%[[PINF]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// OFF: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<2x4xf32>) outs(%[[NUMINIT]] : tensor<2xf32>) dimensions = [1]
// OFF:   arith.minimumf %{{.*}}, %{{.*}} : f32
// OFF: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<2xi1>) -> tensor<2xi1>
// OFF: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<2x4xi1>) outs(%[[NANINIT]] : tensor<2xi1>) dimensions = [1]
// OFF:   arith.andi %{{.*}}, %{{.*}} : i1
// OFF: %[[FIRST:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xf32> to tensor<2xf32>
// OFF: %[[RES:.*]] = arith.select %[[ALLNAN]], %[[FIRST]], %[[NUMRED]] : tensor<2xi1>, tensor<2xf32>
// OFF: return %[[RES]] : tensor<2xf32>
// ON-LABEL: func.func @reduce_minnumf_f32_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xf32>) -> tensor<2xf32>
// ON-NOT: tt.reduce
// ON-DAG: %[[TRUE:.*]] = arith.constant true
// ON-DAG: %[[PINF:.*]] = arith.constant 0x7F800000 : f32
// ON: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<2x4xf32>
// ON: %[[INFTEN:.*]] = linalg.fill ins(%[[PINF]] : f32) outs(%{{.*}} : tensor<2x4xf32>) -> tensor<2x4xf32>
// ON: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<2x4xi1>, tensor<2x4xf32>
// ON: %[[NUMINIT:.*]] = linalg.fill ins(%[[PINF]] : f32) outs(%{{.*}} : tensor<2xf32>) -> tensor<2xf32>
// ON: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<2x4xf32>) outs(%[[NUMINIT]] : tensor<2xf32>) dimensions = [1]
// ON:   arith.minimumf %{{.*}}, %{{.*}} : f32
// ON: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<2xi1>) -> tensor<2xi1>
// ON: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<2x4xi1>) outs(%[[NANINIT]] : tensor<2xi1>) dimensions = [1]
// ON:   arith.andi %{{.*}}, %{{.*}} : i1
// ON: %[[FIRST:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xf32> to tensor<2xf32>
// ON: %[[RES:.*]] = arith.select %[[ALLNAN]], %[[FIRST]], %[[NUMRED]] : tensor<2xi1>, tensor<2xf32>
// ON: return %[[RES]] : tensor<2xf32>
func.func @reduce_minnumf_f32_rank2(%x: tensor<2x4xf32>) -> tensor<2xf32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %m = arith.minnumf %a, %b : f32
    tt.reduce.return %m : f32
  }) : (tensor<2x4xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// -----

// OFF-LABEL: func.func @reduce_bf16_promoted_maxnumf_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xbf16>) -> tensor<2xbf16>
// OFF-NOT: tt.reduce
// OFF-DAG: %[[TRUE:.*]] = arith.constant true
// OFF-DAG: %[[NINF:.*]] = arith.constant 0xFF80 : bf16
// OFF: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<2x4xbf16>
// OFF: %[[INFTEN:.*]] = linalg.fill ins(%[[NINF]] : bf16) outs(%{{.*}} : tensor<2x4xbf16>) -> tensor<2x4xbf16>
// OFF: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<2x4xi1>, tensor<2x4xbf16>
// OFF: %[[NUMINIT:.*]] = linalg.fill ins(%[[NINF]] : bf16) outs(%{{.*}} : tensor<2xbf16>) -> tensor<2xbf16>
// OFF: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<2x4xbf16>) outs(%[[NUMINIT]] : tensor<2xbf16>) dimensions = [1]
// OFF:   arith.maximumf %{{.*}}, %{{.*}} : bf16
// OFF: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<2xi1>) -> tensor<2xi1>
// OFF: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<2x4xi1>) outs(%[[NANINIT]] : tensor<2xi1>) dimensions = [1]
// OFF:   arith.andi %{{.*}}, %{{.*}} : i1
// OFF: %[[FIRST:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xbf16> to tensor<2xbf16>
// OFF: %[[RES:.*]] = arith.select %[[ALLNAN]], %[[FIRST]], %[[NUMRED]] : tensor<2xi1>, tensor<2xbf16>
// OFF: return %[[RES]] : tensor<2xbf16>
// ON-LABEL: func.func @reduce_bf16_promoted_maxnumf_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xbf16>) -> tensor<2xbf16>
// ON-NOT: tt.reduce
// ON-DAG: %[[TRUE:.*]] = arith.constant true
// ON-DAG: %[[NINF:.*]] = arith.constant 0xFF80 : bf16
// ON: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<2x4xbf16>
// ON: %[[INFTEN:.*]] = linalg.fill ins(%[[NINF]] : bf16) outs(%{{.*}} : tensor<2x4xbf16>) -> tensor<2x4xbf16>
// ON: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<2x4xi1>, tensor<2x4xbf16>
// ON: %[[NUMINIT:.*]] = linalg.fill ins(%[[NINF]] : bf16) outs(%{{.*}} : tensor<2xbf16>) -> tensor<2xbf16>
// ON: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<2x4xbf16>) outs(%[[NUMINIT]] : tensor<2xbf16>) dimensions = [1]
// ON:   arith.maximumf %{{.*}}, %{{.*}} : bf16
// ON: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<2xi1>) -> tensor<2xi1>
// ON: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<2x4xi1>) outs(%[[NANINIT]] : tensor<2xi1>) dimensions = [1]
// ON:   arith.andi %{{.*}}, %{{.*}} : i1
// ON: %[[FIRST:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xbf16> to tensor<2xbf16>
// ON: %[[RES:.*]] = arith.select %[[ALLNAN]], %[[FIRST]], %[[NUMRED]] : tensor<2xi1>, tensor<2xbf16>
// ON: return %[[RES]] : tensor<2xbf16>
func.func @reduce_bf16_promoted_maxnumf_rank2(%x: tensor<2x4xbf16>) -> tensor<2xbf16> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %af = arith.extf %a : bf16 to f32
    %bf = arith.extf %b : bf16 to f32
    %mf = arith.maxnumf %af, %bf : f32
    %m = arith.truncf %mf : f32 to bf16
    tt.reduce.return %m : bf16
  }) : (tensor<2x4xbf16>) -> tensor<2xbf16>
  return %r : tensor<2xbf16>
}

// -----

// OFF-LABEL: func.func @reduce_bf16_promoted_minnumf_rank2
// OFF-SAME: (%[[X:.*]]: tensor<2x4xbf16>) -> tensor<2xbf16>
// OFF-NOT: tt.reduce
// OFF-DAG: %[[TRUE:.*]] = arith.constant true
// OFF-DAG: %[[PINF:.*]] = arith.constant 0x7F80 : bf16
// OFF: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<2x4xbf16>
// OFF: %[[INFTEN:.*]] = linalg.fill ins(%[[PINF]] : bf16) outs(%{{.*}} : tensor<2x4xbf16>) -> tensor<2x4xbf16>
// OFF: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<2x4xi1>, tensor<2x4xbf16>
// OFF: %[[NUMINIT:.*]] = linalg.fill ins(%[[PINF]] : bf16) outs(%{{.*}} : tensor<2xbf16>) -> tensor<2xbf16>
// OFF: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<2x4xbf16>) outs(%[[NUMINIT]] : tensor<2xbf16>) dimensions = [1]
// OFF:   arith.minimumf %{{.*}}, %{{.*}} : bf16
// OFF: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<2xi1>) -> tensor<2xi1>
// OFF: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<2x4xi1>) outs(%[[NANINIT]] : tensor<2xi1>) dimensions = [1]
// OFF:   arith.andi %{{.*}}, %{{.*}} : i1
// OFF: %[[FIRST:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xbf16> to tensor<2xbf16>
// OFF: %[[RES:.*]] = arith.select %[[ALLNAN]], %[[FIRST]], %[[NUMRED]] : tensor<2xi1>, tensor<2xbf16>
// OFF: return %[[RES]] : tensor<2xbf16>
// ON-LABEL: func.func @reduce_bf16_promoted_minnumf_rank2
// ON-SAME: (%[[X:.*]]: tensor<2x4xbf16>) -> tensor<2xbf16>
// ON-NOT: tt.reduce
// ON-DAG: %[[TRUE:.*]] = arith.constant true
// ON-DAG: %[[PINF:.*]] = arith.constant 0x7F80 : bf16
// ON: %[[ISNAN:.*]] = arith.cmpf une, %[[X]], %[[X]] : tensor<2x4xbf16>
// ON: %[[INFTEN:.*]] = linalg.fill ins(%[[PINF]] : bf16) outs(%{{.*}} : tensor<2x4xbf16>) -> tensor<2x4xbf16>
// ON: %[[CLEAN:.*]] = arith.select %[[ISNAN]], %[[INFTEN]], %[[X]] : tensor<2x4xi1>, tensor<2x4xbf16>
// ON: %[[NUMINIT:.*]] = linalg.fill ins(%[[PINF]] : bf16) outs(%{{.*}} : tensor<2xbf16>) -> tensor<2xbf16>
// ON: %[[NUMRED:.*]] = linalg.reduce ins(%[[CLEAN]] : tensor<2x4xbf16>) outs(%[[NUMINIT]] : tensor<2xbf16>) dimensions = [1]
// ON:   arith.minimumf %{{.*}}, %{{.*}} : bf16
// ON: %[[NANINIT:.*]] = linalg.fill ins(%[[TRUE]] : i1) outs(%{{.*}} : tensor<2xi1>) -> tensor<2xi1>
// ON: %[[ALLNAN:.*]] = linalg.reduce ins(%[[ISNAN]] : tensor<2x4xi1>) outs(%[[NANINIT]] : tensor<2xi1>) dimensions = [1]
// ON:   arith.andi %{{.*}}, %{{.*}} : i1
// ON: %[[FIRST:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x4xbf16> to tensor<2xbf16>
// ON: %[[RES:.*]] = arith.select %[[ALLNAN]], %[[FIRST]], %[[NUMRED]] : tensor<2xi1>, tensor<2xbf16>
// ON: return %[[RES]] : tensor<2xbf16>
func.func @reduce_bf16_promoted_minnumf_rank2(%x: tensor<2x4xbf16>) -> tensor<2xbf16> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %af = arith.extf %a : bf16 to f32
    %bf = arith.extf %b : bf16 to f32
    %mf = arith.minnumf %af, %bf : f32
    %m = arith.truncf %mf : f32 to bf16
    tt.reduce.return %m : bf16
  }) : (tensor<2x4xbf16>) -> tensor<2xbf16>
  return %r : tensor<2xbf16>
}

// -----

// Higher-rank unit-axis maxnumf extracts the sole slice directly under BOTH
// target flags without emitting any reduction.
// OFF-LABEL: func.func @reduce_maxnumf_f32_unit_axis
// OFF-SAME: (%[[X:.*]]: tensor<2x1xf32>) -> tensor<2xf32>
// OFF-NOT: tt.reduce
// OFF-NOT: linalg.reduce
// OFF: %[[SLICE:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x1xf32> to tensor<2xf32>
// OFF: return %[[SLICE]] : tensor<2xf32>
// ON-LABEL: func.func @reduce_maxnumf_f32_unit_axis
// ON-SAME: (%[[X:.*]]: tensor<2x1xf32>) -> tensor<2xf32>
// ON-NOT: tt.reduce
// ON-NOT: linalg.reduce
// ON: %[[SLICE:.*]] = tensor.extract_slice %[[X]][0, 0] [2, 1] [1, 1] : tensor<2x1xf32> to tensor<2xf32>
// ON: return %[[SLICE]] : tensor<2xf32>
func.func @reduce_maxnumf_f32_unit_axis(%x: tensor<2x1xf32>) -> tensor<2xf32> {
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %m = arith.maxnumf %a, %b : f32
    tt.reduce.return %m : f32
  }) : (tensor<2x1xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}
