// RUN: triton-opt --triton-to-linalg="compile-on-910-95=false" --split-input-file --verify-each %s | FileCheck %s
// RUN: triton-opt --triton-to-linalg="compile-on-910-95=true" --split-input-file --verify-each %s | FileCheck %s

// The first two comparisons are false in every lane. In particular,
// reconstructing a prefix of length 17 is not a valid implementation.
// CHECK-LABEL: func.func @static_point_past(
// CHECK-NOT: tensor.extract_slice
// CHECK: arith.select
// CHECK-NOT: tensor.insert_slice
// CHECK: return
module {
  func.func @static_point_past(%true: tensor<16xi32>, %false: tensor<16xi32>) -> tensor<16xi32> {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %position = arith.constant dense<16> : tensor<16xi32>
    %mask = arith.cmpi eq, %range, %position : tensor<16xi32>
    %result = arith.select %mask, %true, %false : tensor<16xi1>, tensor<16xi32>
    return %result : tensor<16xi32>
  }
}

// -----

// CHECK-LABEL: func.func @static_point_negative(
// CHECK-NOT: tensor.extract_slice
// CHECK: arith.select
// CHECK-NOT: tensor.insert_slice
// CHECK: return
module {
  func.func @static_point_negative(%true: tensor<16xi32>, %false: tensor<16xi32>) -> tensor<16xi32> {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %position = arith.constant dense<-1> : tensor<16xi32>
    %mask = arith.cmpi eq, %range, %position : tensor<16xi32>
    %result = arith.select %mask, %true, %false : tensor<16xi1>, tensor<16xi32>
    return %result : tensor<16xi32>
  }
}

// -----

// CHECK-LABEL: func.func @static_point_first(
// CHECK: tensor.extract_slice
// CHECK: tensor.insert_slice
// CHECK-NOT: arith.select
// CHECK: return
module {
  func.func @static_point_first(%true: tensor<16xi32>, %false: tensor<16xi32>) -> tensor<16xi32> {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %position = arith.constant dense<0> : tensor<16xi32>
    %mask = arith.cmpi eq, %range, %position : tensor<16xi32>
    %result = arith.select %mask, %true, %false : tensor<16xi1>, tensor<16xi32>
    return %result : tensor<16xi32>
  }
}

// -----

// CHECK-LABEL: func.func @static_point_last(
// CHECK: tensor.extract_slice
// CHECK: tensor.insert_slice
// CHECK-NOT: arith.select
// CHECK: return
module {
  func.func @static_point_last(%true: tensor<16xi32>, %false: tensor<16xi32>) -> tensor<16xi32> {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %position = arith.constant dense<15> : tensor<16xi32>
    %mask = arith.cmpi eq, %range, %position : tensor<16xi32>
    %result = arith.select %mask, %true, %false : tensor<16xi1>, tensor<16xi32>
    return %result : tensor<16xi32>
  }
}

// -----

// For an arbitrary i32 base, INT_MAX-1 would wrap on lanes 8..15.
// CHECK-LABEL: func.func @quotient_aligned(
// CHECK: tensor.extract_slice
// CHECK: tensor.insert_slice
// CHECK: return
module {
  func.func @quotient_aligned(%pid: i32, %n: i32, %t: tensor<16xi32>, %f: tensor<16xi32>) -> tensor<16xi32> {
    %four = arith.constant 4 : i32
    %d = arith.constant dense<4> : tensor<16xi32>
    %aligned = arith.muli %pid, %four : i32
    %base = tt.splat %aligned : i32 -> tensor<16xi32>
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %q = arith.divsi %range, %d : tensor<16xi32>
    %idx = arith.addi %base, %q : tensor<16xi32>
    %limit = tt.splat %n : i32 -> tensor<16xi32>
    %mask = arith.cmpi slt, %idx, %limit : tensor<16xi32>
    %r = arith.select %mask, %t, %f : tensor<16xi1>, tensor<16xi32>
    return %r : tensor<16xi32>
  }
}

// -----

// For an arbitrary i32 base, INT_MAX-1 would wrap on lanes 8..15.
// CHECK-LABEL: func.func @quotient_unknown(
// CHECK-NOT: tensor.extract_slice
// CHECK: arith.select
// CHECK: return
module {
  func.func @quotient_unknown(%pid: i32, %n: i32, %t: tensor<16xi32>, %f: tensor<16xi32>) -> tensor<16xi32> {
    %four = arith.constant 4 : i32
    %d = arith.constant dense<4> : tensor<16xi32>
    %aligned = arith.muli %pid, %four : i32
    %base = tt.splat %pid : i32 -> tensor<16xi32>
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %q = arith.divsi %range, %d : tensor<16xi32>
    %idx = arith.addi %base, %q : tensor<16xi32>
    %limit = tt.splat %n : i32 -> tensor<16xi32>
    %mask = arith.cmpi slt, %idx, %limit : tensor<16xi32>
    %r = arith.select %mask, %t, %f : tensor<16xi1>, tensor<16xi32>
    return %r : tensor<16xi32>
  }
}
