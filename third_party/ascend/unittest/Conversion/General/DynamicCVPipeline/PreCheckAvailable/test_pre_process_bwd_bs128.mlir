// RUN: triton-opt --tcb-buffer-reuse-blacklist --split-input-file %s | FileCheck %s

// Positive case: `pre_process_bwd_kernel_merged` whose matmul output is larger
// than the threshold (2 * 128 * 128 = 32768), so the pass must emit the
// fallback attribute.

// CHECK-LABEL: module attributes {triton_ascend.dynamic_cv_pipeline.rc = 2 : i32}
// CHECK: linalg.matmul

module {
  func.func @pre_process_bwd_kernel_merged(%arg0: tensor<256x256xf32>, %arg1: tensor<256x256xf32>) -> tensor<256x256xf32> {
    %c = tensor.empty() : tensor<256x256xf32>
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<256x256xf32>, tensor<256x256xf32>) outs(%c : tensor<256x256xf32>) -> tensor<256x256xf32>
    return %0 : tensor<256x256xf32>
  }
}

// -----

// Negative case: same kernel name but the matmul output (128x64 = 8192) is
// below the threshold, so no fallback attribute.

// CHECK-LABEL: module {
// CHECK-NOT: triton_ascend.dynamic_cv_pipeline.rc
// CHECK: linalg.matmul

module {
  func.func @pre_process_bwd_kernel_merged(%arg0: tensor<128x64xf32>, %arg1: tensor<64x64xf32>) -> tensor<128x64xf32> {
    %c = tensor.empty() : tensor<128x64xf32>
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<128x64xf32>, tensor<64x64xf32>) outs(%c : tensor<128x64xf32>) -> tensor<128x64xf32>
    return %0 : tensor<128x64xf32>
  }
}

// -----

// Aggregate case: the total size of all matmul outputs is 128x128 + 128x64 =
// 24576, still below the threshold, so no fallback attribute.

// CHECK-LABEL: module {
// CHECK-NOT: triton_ascend.dynamic_cv_pipeline.rc
// CHECK: linalg.matmul
// CHECK: linalg.matmul

module {
  func.func @pre_process_bwd_kernel_merged(%arg0: tensor<128x128xf32>, %arg1: tensor<128x128xf32>, %arg2: tensor<128x64xf32>, %arg3: tensor<64x64xf32>) -> tensor<128x128xf32> {
    %c0 = tensor.empty() : tensor<128x128xf32>
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<128x128xf32>, tensor<128x128xf32>) outs(%c0 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %c1 = tensor.empty() : tensor<128x64xf32>
    %1 = linalg.matmul ins(%arg2, %arg3 : tensor<128x64xf32>, tensor<64x64xf32>) outs(%c1 : tensor<128x64xf32>) -> tensor<128x64xf32>
    return %0 : tensor<128x128xf32>
  }
}
