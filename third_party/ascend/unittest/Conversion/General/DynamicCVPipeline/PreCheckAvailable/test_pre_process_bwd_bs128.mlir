// RUN: triton-opt --tcb-buffer-reuse-blacklist --split-input-file %s | FileCheck %s

// Positive case: `pre_process_bwd_kernel_merged` with every linalg.matmul
// producing N == 128, so the pass must emit the fallback attribute.

// CHECK-LABEL: module attributes {triton_ascend.dynamic_cv_pipeline.rc = 2 : i32}
// CHECK: linalg.matmul

module {
  func.func @pre_process_bwd_kernel_merged(%arg0: tensor<128x128xf32>, %arg1: tensor<128x128xf32>) -> tensor<128x128xf32> {
    %c = tensor.empty() : tensor<128x128xf32>
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<128x128xf32>, tensor<128x128xf32>) outs(%c : tensor<128x128xf32>) -> tensor<128x128xf32>
    return %0 : tensor<128x128xf32>
  }
}

// -----

// Negative case: same kernel name but N == 64, so no fallback attribute.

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

// Mixed case: the kernel has one 128x128 matmul plus one N == 64 matmul. Even
// though not every matmul has N == 128, the "some matmul produces 128x128" rule
// must still emit the fallback attribute.

// CHECK-LABEL: module attributes {triton_ascend.dynamic_cv_pipeline.rc = 2 : i32}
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
