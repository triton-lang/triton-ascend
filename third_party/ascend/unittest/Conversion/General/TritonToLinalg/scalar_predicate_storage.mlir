// RUN: triton-opt %s --triton-to-linalg=named-ops=true --verify-each | FileCheck %s --check-prefix=BYTE
// RUN: triton-opt %s '--triton-to-linalg=named-ops=true compile-on-910-95=true' --verify-each | FileCheck %s --check-prefix=REGBASE

// A predicate crossing an SCF result cannot be scalarized by BubbleUp.
// A2/A3 must unpack its bitmap before scalar indexing, sharing one expansion
// between both users. RegBase retains its existing scalar predicate handling.
// BYTE-LABEL: func.func @scalar_predicate_storage(
// BYTE: %[[MASK:.*]] = scf.if
// BYTE: %[[BYTES:.*]] = arith.extui %[[MASK]] : tensor<16xi1> to tensor<16xi8>
// BYTE-NOT: arith.extui
// BYTE: %[[A:.*]] = tensor.extract %[[BYTES]][{{.*}}] : tensor<16xi8>
// BYTE: %[[P:.*]] = arith.trunci %[[A]] : i8 to i1
// BYTE: %[[B:.*]] = tensor.extract %[[BYTES]][{{.*}}] : tensor<16xi8>
// BYTE: %[[Q:.*]] = arith.trunci %[[B]] : i8 to i1
// BYTE: return %[[P]], %[[Q]] : i1, i1
// REGBASE-LABEL: func.func @scalar_predicate_storage(
// REGBASE: %[[MASK:.*]] = scf.if
// REGBASE-NOT: arith.extui
// REGBASE: tensor.extract %[[MASK]][{{.*}}] : tensor<16xi1>
// REGBASE: tensor.extract %[[MASK]][{{.*}}] : tensor<16xi1>
tt.func @scalar_predicate_storage(%choose: i1, %indices: tensor<16xi32>, %i: index, %j: index) -> (i1, i1) {
  %limit = arith.constant dense<12> : tensor<16xi32>
  %mask = scf.if %choose -> tensor<16xi1> {
    %p = arith.cmpi slt, %indices, %limit : tensor<16xi32>
    scf.yield %p : tensor<16xi1>
  } else {
    %p = arith.cmpi sge, %indices, %limit : tensor<16xi32>
    scf.yield %p : tensor<16xi1>
  }
  %first = tensor.extract %mask[%i] : tensor<16xi1>
  %second = tensor.extract %mask[%j] : tensor<16xi1>
  tt.return %first, %second : i1, i1
}
