// RUN: triton-opt %s --export-bishengir | FileCheck %s
// CHECK-LABEL: func.func @to_memref
// CHECK: %{{.*}} = hfusion.to_buffer %{{.*}} {read_only} : tensor<4xf32> to memref<4xf32>
// CHECK: return %{{.*}} : memref<4xf32>
// CHECK-NOT: bufferization.to_buffer

func.func @to_memref(%t: tensor<4xf32>) -> memref<4xf32> {
  %0 = bufferization.to_buffer %t read_only : tensor<4xf32> to memref<4xf32>
  return %0 : memref<4xf32>
}
