// RUN: triton-opt %s --export-bishengir | FileCheck %s
// CHECK-LABEL: func.func @for_unsigned
// CHECK: scf.for unsigned %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: return

func.func @for_unsigned(%lb: index, %ub: index, %st: index) {
  scf.for unsigned %i = %lb to %ub step %st {
  }
  return
}
