// A pure per-row predicate must guard the gather itself. The unified memory
// pass passes the original mask to the indirect template. A rectangular mask
// on a structured pointer instead uses a bounded memory copy.
//
// RUN: triton-opt %s '--triton-memory-access=compile-on-910-95=true compile-mode=simd_simt_template' | FileCheck %s

// CHECK-LABEL: tt.func @pure_discrete_mask_gather_load
tt.func @pure_discrete_mask_gather_load(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<i32>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<32x64xbf16>
  %cst_0 = arith.constant dense<0> : tensor<32xi32>
  %cst_row = arith.constant dense<128> : tensor<32x1xi64>
  // Per-row page ids come from memory, so axis 0 is unstructured.
  %0 = tt.splat %arg2 : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
  %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  %2 = tt.addptr %0, %1 : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
  %3 = tt.load %2 : tensor<32x!tt.ptr<i32>>
  %4 = arith.extsi %3 : tensor<32xi32> to tensor<32xi64>
  %5 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi64> -> tensor<32x1xi64>
  %6 = arith.muli %5, %cst_row : tensor<32x1xi64>
  %7 = tt.broadcast %6 : tensor<32x1xi64> -> tensor<32x64xi64>
  // Rows are contiguous: add the element index along axis 1.
  %row = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %row_64 = arith.extsi %row : tensor<64xi32> to tensor<64xi64>
  %row_e = tt.expand_dims %row_64 {axis = 0 : i32} : tensor<64xi64> -> tensor<1x64xi64>
  %row_b = tt.broadcast %row_e : tensor<1x64xi64> -> tensor<32x64xi64>
  %row_o = arith.addi %7, %row_b : tensor<32x64xi64>
  %8 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<32x64x!tt.ptr<bf16>>
  %9 = tt.addptr %8, %row_o : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi64>
  // Pure discrete mask: broadcast of a per-row predicate, no continuous leaf.
  %10 = arith.cmpi sgt, %3, %cst_0 : tensor<32xi32>
  %11 = tt.expand_dims %10 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
  %12 = tt.broadcast %11 : tensor<32x1xi1> -> tensor<32x64xi1>
  %13 = tt.load %9, %12, %cst : tensor<32x64x!tt.ptr<bf16>>
  %14 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<32x64x!tt.ptr<bf16>>
  tt.store %14, %13 : tensor<32x64x!tt.ptr<bf16>>
  tt.return
}

// CHECK: func.call @triton_indirect_load{{.*}}tensor<32x64xi1>, tensor<32x64xbf16>) -> tensor<32x64xbf16>
// CHECK-NOT: arith.select
// CHECK-NOT: tt.load
// CHECK: tt.return

// CHECK-LABEL: tt.func @pure_discrete_mask_structured_load
tt.func @pure_discrete_mask_structured_load(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %topk: i32) {
  %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf16>
  %cst_0 = arith.constant dense<128> : tensor<64x1xi32>
  %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %3 = arith.muli %2, %cst_0 : tensor<64x1xi32>
  %4 = tt.expand_dims %1 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
  %5 = tt.broadcast %3 : tensor<64x1xi32> -> tensor<64x128xi32>
  %6 = tt.broadcast %4 : tensor<1x128xi32> -> tensor<64x128xi32>
  %7 = arith.addi %5, %6 : tensor<64x128xi32>
  %8 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x128x!tt.ptr<f16>>
  %9 = tt.addptr %8, %7 : tensor<64x128x!tt.ptr<f16>>, tensor<64x128xi32>
  // A contiguous row prefix permits a bounded structured copy.
  %10 = tt.splat %topk : i32 -> tensor<64xi32>
  %11 = arith.cmpi slt, %0, %10 : tensor<64xi32>
  %12 = tt.expand_dims %11 {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %13 = tt.broadcast %12 : tensor<64x1xi1> -> tensor<64x128xi1>
  %14 = tt.load %9, %13, %cst : tensor<64x128x!tt.ptr<f16>>
  %15 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x128x!tt.ptr<f16>>
  tt.store %15, %14 : tensor<64x128x!tt.ptr<f16>>
  tt.return
}

// CHECK-NOT: func.call @triton_indirect_load
// CHECK: memref.copy
// CHECK-NOT: func.call @triton_indirect_load
// CHECK-NOT: tt.load
// CHECK: tt.return
