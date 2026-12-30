// RUN: triton-opt %s --triton-to-linalg='compile-on-910-95=true' --split-input-file | FileCheck %s --check-prefix=A5
// RUN: triton-opt %s --triton-to-linalg='compile-on-910-95=false' --split-input-file | FileCheck %s --check-prefix=A3

// A5-LABEL: func.func @bool_max(
// A5-DAG: %[[AXIS:.*]] = arith.constant 0 : i32
// A5-DAG: %[[FALSE:.*]] = arith.constant false
// A5-NOT: scf.for
// A5: call @triton_cummax(%arg0, %[[AXIS]], %[[FALSE]], %[[FALSE]]) : (tensor<1899x6xi1>, i32, i1, i1) -> tensor<1899x6xi1>
// A3-LABEL: func.func @bool_max(
// A3-NOT: call @triton_cum
// A3: scf.for
// A3: arith.maxui
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @bool_max(%input: tensor<1899x6xi1>) -> tensor<1899x6xi1> {
    %scan = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.maxui %a, %b : i1
      tt.scan.return %r : i1
    }) : (tensor<1899x6xi1>) -> tensor<1899x6xi1>
    return %scan : tensor<1899x6xi1>
  }
}

// -----

// A5-LABEL: func.func @bool_min_reverse(
// A5-DAG: %[[AXIS:.*]] = arith.constant 1 : i32
// A5-DAG: %[[FALSE:.*]] = arith.constant false
// A5-DAG: %[[TRUE:.*]] = arith.constant true
// A5-NOT: scf.for
// A5: call @triton_cummin(%arg0, %[[AXIS]], %[[TRUE]], %[[FALSE]]) : (tensor<32x8xi1>, i32, i1, i1) -> tensor<32x8xi1>
// A3-LABEL: func.func @bool_min_reverse(
// A3-NOT: call @triton_cum
// A3: scf.for
// A3: arith.minui
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @bool_min_reverse(%input: tensor<32x8xi1>) -> tensor<32x8xi1> {
    %scan = "tt.scan"(%input) <{axis = 1 : i32, reverse = true}> ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.minui %b, %a : i1
      tt.scan.return %r : i1
    }) : (tensor<32x8xi1>) -> tensor<32x8xi1>
    return %scan : tensor<32x8xi1>
  }
}

// -----

// A5-LABEL: func.func @unsigned_max(
// A5-NOT: call @triton_cum
// A5: scf.for
// A5: arith.maxui
// A3-LABEL: func.func @unsigned_max(
// A3-NOT: call @triton_cum
// A3: scf.for
// A3: arith.maxui
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @unsigned_max(%input: tensor<32x8xi8>) -> tensor<32x8xi8> {
    %scan = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %r = arith.maxui %a, %b : i8
      tt.scan.return %r : i8
    }) : (tensor<32x8xi8>) -> tensor<32x8xi8>
    return %scan : tensor<32x8xi8>
  }
}

// -----

// A5-LABEL: func.func @unsigned_min(
// A5-NOT: call @triton_cum
// A5: scf.for
// A5: arith.minui
// A3-LABEL: func.func @unsigned_min(
// A3-NOT: call @triton_cum
// A3: scf.for
// A3: arith.minui
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @unsigned_min(%input: tensor<32x8xi8>) -> tensor<32x8xi8> {
    %scan = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %r = arith.minui %a, %b : i8
      tt.scan.return %r : i8
    }) : (tensor<32x8xi8>) -> tensor<32x8xi8>
    return %scan : tensor<32x8xi8>
  }
}

// -----

// A5-LABEL: func.func @bool_max_repeated_operand(
// A5-NOT: call @triton_cum
// A5: scf.for
// A5: memref.store
// A3-LABEL: func.func @bool_max_repeated_operand(
// A3-NOT: call @triton_cum
// A3: scf.for
// A3: memref.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @bool_max_repeated_operand(%input: tensor<32x8xi1>) -> tensor<32x8xi1> {
    %scan = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i1, %b: i1):
      %r = arith.maxui %a, %a : i1
      tt.scan.return %r : i1
    }) : (tensor<32x8xi1>) -> tensor<32x8xi1>
    return %scan : tensor<32x8xi1>
  }
}

// -----

// A5-LABEL: func.func @signed_max(
// A5-DAG: %[[AXIS:.*]] = arith.constant 0 : i32
// A5-DAG: %[[FALSE:.*]] = arith.constant false
// A5-NOT: scf.for
// A5: call @triton_cummax(%arg0, %[[AXIS]], %[[FALSE]], %[[FALSE]]) : (tensor<32x8xi8>, i32, i1, i1) -> tensor<32x8xi8>
// A3-LABEL: func.func @signed_max(
// A3-NOT: call @triton_cum
// A3: scf.for
// A3: arith.maxsi
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @signed_max(%input: tensor<32x8xi8>) -> tensor<32x8xi8> {
    %scan = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %r = arith.maxsi %a, %b : i8
      tt.scan.return %r : i8
    }) : (tensor<32x8xi8>) -> tensor<32x8xi8>
    return %scan : tensor<32x8xi8>
  }
}
