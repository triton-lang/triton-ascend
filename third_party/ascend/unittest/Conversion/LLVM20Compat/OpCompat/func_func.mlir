// RUN: triton-opt %s --export-bishengir | FileCheck %s
// CHECK-LABEL: func.func @f(%{{.*}}: i32) -> i32 attributes {no_inline}
// CHECK: return %{{.*}} : i32

func.func @f(%x: i32) -> i32 attributes {no_inline} {
  return %x : i32
}
