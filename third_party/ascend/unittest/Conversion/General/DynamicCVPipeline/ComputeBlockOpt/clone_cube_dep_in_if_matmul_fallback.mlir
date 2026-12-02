// RUN: triton-opt --clone-cube-dep-in-if --split-input-file %s | FileCheck %s

// CHECK: module attributes {triton_ascend.dynamic_cv_pipeline.rc = 1 : i32}
// CHECK-LABEL: func.func @reject_matmul_clone
// CHECK: linalg.matmul
// CHECK: %[[COPY:.*]] = linalg.matmul {{.*}}ssbuffer.clone = 1 : i32
// CHECK: tensor.extract_slice %[[COPY]]
module {
  func.func @reject_matmul_clone(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %init: tensor<16x16xf32>, %cond: i1) -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %init) -> tensor<16x16xf32> {
      %v = scf.if %cond -> tensor<16x16xf32> {
        %dot = linalg.matmul {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
        %slice = tensor.extract_slice %dot[0, 0] [16, 16] [1, 1] {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32> to tensor<16x16xf32>
        scf.yield %slice : tensor<16x16xf32>
      } else {
        scf.yield %acc : tensor<16x16xf32>
      }
      scf.yield %v : tensor<16x16xf32>
    } {ssbuffer.core_type = "VECTOR"}
    return %result : tensor<16x16xf32>
  }
}

// -----

// CHECK: module {
// CHECK: linalg.matmul
// CHECK-NOT: ssbuffer.clone
module {
  func.func @keep_matmul_without_clone(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %init: tensor<16x16xf32>, %cond: i1) -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %init) -> tensor<16x16xf32> {
      %v = scf.if %cond -> tensor<16x16xf32> {
        %dot = linalg.matmul {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
        %slice = tensor.extract_slice %acc[0, 0] [16, 16] [1, 1] {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32> to tensor<16x16xf32>
        scf.yield %slice : tensor<16x16xf32>
      } else {
        scf.yield %acc : tensor<16x16xf32>
      }
      scf.yield %v : tensor<16x16xf32>
    } {ssbuffer.core_type = "VECTOR"}
    return %result : tensor<16x16xf32>
  }
}

// -----

// CHECK: module {
// CHECK: arith.addf
// CHECK: arith.addf {{.*}}ssbuffer.clone = 1 : i32
module {
  func.func @allow_non_matmul_clone(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %init: tensor<16x16xf32>, %cond: i1) -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %init) -> tensor<16x16xf32> {
      %v = scf.if %cond -> tensor<16x16xf32> {
        %copy = arith.addf %a, %b {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32>
        %slice = tensor.extract_slice %copy[0, 0] [16, 16] [1, 1] {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32> to tensor<16x16xf32>
        scf.yield %slice : tensor<16x16xf32>
      } else {
        scf.yield %acc : tensor<16x16xf32>
      }
      scf.yield %v : tensor<16x16xf32>
    } {ssbuffer.core_type = "VECTOR"}
    return %result : tensor<16x16xf32>
  }
}

// -----

// CHECK: module {
// CHECK-LABEL: func.func @allow_dead_matmul_clone
// CHECK: linalg.matmul
// CHECK-NOT: linalg.matmul
// CHECK: %[[COPY:.*]] = arith.addf {{.*}}ssbuffer.clone = 1 : i32
// CHECK-NOT: linalg.matmul
// CHECK: tensor.extract_slice %[[COPY]]
// CHECK-NOT: linalg.matmul
module {
  func.func @allow_dead_matmul_clone(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %init: tensor<16x16xf32>, %cond: i1) -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %init) -> tensor<16x16xf32> {
      %v = scf.if %cond -> tensor<16x16xf32> {
        %shared = arith.addf %a, %b {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32>
        %dot = linalg.matmul {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ins(%shared, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
        %slice = tensor.extract_slice %shared[0, 0] [16, 16] [1, 1] {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32> to tensor<16x16xf32>
        scf.yield %slice : tensor<16x16xf32>
      } else {
        scf.yield %acc : tensor<16x16xf32>
      }
      scf.yield %v : tensor<16x16xf32>
    } {ssbuffer.core_type = "VECTOR"}
    return %result : tensor<16x16xf32>
  }
}
