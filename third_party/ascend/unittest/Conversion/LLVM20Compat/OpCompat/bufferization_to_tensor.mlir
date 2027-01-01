// RUN: triton-opt %s --export-bishengir | FileCheck %s
// CHECK-LABEL: func.func @to_tensor
// CHECK: %{{.*}} = hfusion.to_tensor %{{.*}} {restrict, writable} : memref<4xf32> to tensor<4xf32>
// CHECK: return %{{.*}} : tensor<4xf32>

func.func @to_tensor(%m: memref<4xf32>) -> tensor<4xf32> {
  %0 = bufferization.to_tensor %m restrict writable : memref<4xf32> to tensor<4xf32>
  return %0 : tensor<4xf32>
}
