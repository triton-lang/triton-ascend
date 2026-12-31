// RUN: triton-opt --clone-cube-dep-in-if --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @keep_clone_used_in_nested_region
// CHECK: arith.addf {{.*}}ssbuffer.clone = 1 : i32
// CHECK: scf.if %{{.*}}
// CHECK: arith.addf %{{.*}}
module {
  func.func @keep_clone_used_in_nested_region(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %init: tensor<16x16xf32>, %cond: i1, %inner: i1) -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %init) -> tensor<16x16xf32> {
      %v = scf.if %cond -> tensor<16x16xf32> {
        %shared = arith.addf %a, %b {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32>
        %anchor = arith.addf %init, %init {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32>
        "scf.if"(%inner) ({
          %nested = arith.addf %shared, %anchor {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32>
          scf.yield
        }, {
          scf.yield
        }) {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "CUBE"} : (i1) -> ()
        %slice = tensor.extract_slice %anchor[0, 0] [16, 16] [1, 1] {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "CUBE"} : tensor<16x16xf32> to tensor<16x16xf32>
        scf.yield %slice : tensor<16x16xf32>
      } else {
        scf.yield %acc : tensor<16x16xf32>
      }
      scf.yield %v : tensor<16x16xf32>
    } {ssbuffer.core_type = "VECTOR"}
    return %result : tensor<16x16xf32>
  }
}
