// RUN: triton-opt %s --export-bishengir | FileCheck %s
// CHECK-LABEL: func.func @assume
// CHECK: hfusion.assume %{{.*}}
// CHECK: return
// CHECK-NOT: op_bundle_sizes

func.func @assume(%c: i1) {
  "llvm.intr.assume"(%c) <{op_bundle_sizes = array<i32>}> : (i1) -> ()
  return
}
