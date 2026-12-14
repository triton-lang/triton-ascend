// RUN: triton-opt %s --ssbuf-standardize-op --split-input-file --verify-each | FileCheck %s

// Strict floating-point addition reductions initialize with -0.0 : f32.
// FuseNZSoftmax must accept -0.0 (as well as +0.0) on the exponential row sum
// and fuse the pre-fusion sequence into __builtin_online_softmax_nz.
// CHECK-LABEL: func.func @fuse_nz_softmax_negzero_sum
// CHECK-NOT: linalg.reduce
// CHECK-NOT: math.exp
// CHECK: hivm.hir.custom {{.*}} "__builtin_online_softmax_nz"
// CHECK-SAME: -> (tensor<16x2x16x32xf8E4M3FN>, tensor<32xf16>, tensor<32xf32>)
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fuse_nz_softmax_negzero_sum(
      %q: tensor<32x128xf8E4M3FN>, %k: tensor<128x512xf8E4M3FN>,
      %old_m: tensor<32xf16>)
      -> (tensor<16x2x16x32xf8E4M3FN>, tensor<32xf16>, tensor<32xf32>) {
    %zero = arith.constant 0.000000e+00 : f32
    %neg_zero = arith.constant -0.000000e+00 : f32
    %neg_inf = arith.constant 0xFF800000 : f32
    %shape_score = arith.constant dense<[32, 512]> : tensor<2xi64>
    %shape_p = arith.constant dense<[2, 16, 16, 32]> : tensor<4xi64>

    %qk_empty = tensor.empty() : tensor<32x512xf32>
    %qk_init = linalg.fill ins(%zero : f32) outs(%qk_empty : tensor<32x512xf32>) -> tensor<32x512xf32>
    %qk = linalg.matmul ins(%q, %k : tensor<32x128xf8E4M3FN>, tensor<128x512xf8E4M3FN>) outs(%qk_init : tensor<32x512xf32>) -> tensor<32x512xf32>
    %qk_nz = hivm.hir.convert_layout %qk output_shape [32, 2, 16, 16] {srcLayout = #hivm.data_layout<ND>, dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>} : (tensor<32x512xf32>) -> tensor<32x2x16x16xf32>
    %half = arith.truncf %qk_nz : tensor<32x2x16x16xf32> to tensor<32x2x16x16xf16>
    %unpack_empty = tensor.empty() : tensor<2x16x32x16xf16>
    %unpack = linalg.transpose ins(%half : tensor<32x2x16x16xf16>) outs(%unpack_empty : tensor<2x16x32x16xf16>) permutation = [1, 2, 0, 3]
    %reshape_score = tensor.reshape %unpack(%shape_score) : (tensor<2x16x32x16xf16>, tensor<2xi64>) -> tensor<32x512xf16>
    %score = arith.extf %reshape_score : tensor<32x512xf16> to tensor<32x512xf32>

    %row_empty = tensor.empty() : tensor<32xf32>
    %max_init = linalg.fill ins(%neg_inf : f32) outs(%row_empty : tensor<32xf32>) -> tensor<32xf32>
    %row_max = linalg.reduce ins(%score : tensor<32x512xf32>) outs(%max_init : tensor<32xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %m = arith.maximumf %in, %init : f32
        linalg.yield %m : f32
      }
    %old_ext = arith.extf %old_m : tensor<32xf16> to tensor<32xf32>
    %maximum = arith.maximumf %old_ext, %row_max : tensor<32xf32>
    %next = arith.truncf %maximum : tensor<32xf32> to tensor<32xf16>
    %next_ext = arith.extf %next : tensor<32xf16> to tensor<32xf32>
    %next_brc_empty = tensor.empty() : tensor<32x512xf32>
    %next_brc = linalg.broadcast ins(%next_ext : tensor<32xf32>) outs(%next_brc_empty : tensor<32x512xf32>) dimensions = [1]
    %sub = arith.subf %score, %next_brc : tensor<32x512xf32>
    %exp = math.exp %sub : tensor<32x512xf32>

    %sum_init = linalg.fill ins(%neg_zero : f32) outs(%row_empty : tensor<32xf32>) -> tensor<32xf32>
    %sum = linalg.reduce ins(%exp : tensor<32x512xf32>) outs(%sum_init : tensor<32xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %s = arith.addf %in, %init : f32
        linalg.yield %s : f32
      }

    %fp8_cast = arith.truncf %exp {round_mode = #hfusion.round_mode<rint>} : tensor<32x512xf32> to tensor<32x512xf8E4M3FN>
    %reshape_p = tensor.reshape %fp8_cast(%shape_p) : (tensor<32x512xf8E4M3FN>, tensor<4xi64>) -> tensor<2x16x16x32xf8E4M3FN>
    %pack_empty = tensor.empty() : tensor<16x2x16x32xf8E4M3FN>
    %pack = linalg.transpose ins(%reshape_p : tensor<2x16x16x32xf8E4M3FN>) outs(%pack_empty : tensor<16x2x16x32xf8E4M3FN>) permutation = [2, 0, 1, 3]
    return %pack, %next, %sum : tensor<16x2x16x32xf8E4M3FN>, tensor<32xf16>, tensor<32xf32>
  }
}

// -----

// Paired +0.0 control must also continue fusing into __builtin_online_softmax_nz.
// CHECK-LABEL: func.func @fuse_nz_softmax_poszero_sum
// CHECK-NOT: linalg.reduce
// CHECK-NOT: math.exp
// CHECK: hivm.hir.custom {{.*}} "__builtin_online_softmax_nz"
// CHECK-SAME: -> (tensor<16x2x16x32xf8E4M3FN>, tensor<32xf16>, tensor<32xf32>)
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fuse_nz_softmax_poszero_sum(
      %q: tensor<32x128xf8E4M3FN>, %k: tensor<128x512xf8E4M3FN>,
      %old_m: tensor<32xf16>)
      -> (tensor<16x2x16x32xf8E4M3FN>, tensor<32xf16>, tensor<32xf32>) {
    %zero = arith.constant 0.000000e+00 : f32
    %neg_inf = arith.constant 0xFF800000 : f32
    %shape_score = arith.constant dense<[32, 512]> : tensor<2xi64>
    %shape_p = arith.constant dense<[2, 16, 16, 32]> : tensor<4xi64>

    %qk_empty = tensor.empty() : tensor<32x512xf32>
    %qk_init = linalg.fill ins(%zero : f32) outs(%qk_empty : tensor<32x512xf32>) -> tensor<32x512xf32>
    %qk = linalg.matmul ins(%q, %k : tensor<32x128xf8E4M3FN>, tensor<128x512xf8E4M3FN>) outs(%qk_init : tensor<32x512xf32>) -> tensor<32x512xf32>
    %qk_nz = hivm.hir.convert_layout %qk output_shape [32, 2, 16, 16] {srcLayout = #hivm.data_layout<ND>, dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>} : (tensor<32x512xf32>) -> tensor<32x2x16x16xf32>
    %half = arith.truncf %qk_nz : tensor<32x2x16x16xf32> to tensor<32x2x16x16xf16>
    %unpack_empty = tensor.empty() : tensor<2x16x32x16xf16>
    %unpack = linalg.transpose ins(%half : tensor<32x2x16x16xf16>) outs(%unpack_empty : tensor<2x16x32x16xf16>) permutation = [1, 2, 0, 3]
    %reshape_score = tensor.reshape %unpack(%shape_score) : (tensor<2x16x32x16xf16>, tensor<2xi64>) -> tensor<32x512xf16>
    %score = arith.extf %reshape_score : tensor<32x512xf16> to tensor<32x512xf32>

    %row_empty = tensor.empty() : tensor<32xf32>
    %max_init = linalg.fill ins(%neg_inf : f32) outs(%row_empty : tensor<32xf32>) -> tensor<32xf32>
    %row_max = linalg.reduce ins(%score : tensor<32x512xf32>) outs(%max_init : tensor<32xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %m = arith.maximumf %in, %init : f32
        linalg.yield %m : f32
      }
    %old_ext = arith.extf %old_m : tensor<32xf16> to tensor<32xf32>
    %maximum = arith.maximumf %old_ext, %row_max : tensor<32xf32>
    %next = arith.truncf %maximum : tensor<32xf32> to tensor<32xf16>
    %next_ext = arith.extf %next : tensor<32xf16> to tensor<32xf32>
    %next_brc_empty = tensor.empty() : tensor<32x512xf32>
    %next_brc = linalg.broadcast ins(%next_ext : tensor<32xf32>) outs(%next_brc_empty : tensor<32x512xf32>) dimensions = [1]
    %sub = arith.subf %score, %next_brc : tensor<32x512xf32>
    %exp = math.exp %sub : tensor<32x512xf32>

    %sum_init = linalg.fill ins(%zero : f32) outs(%row_empty : tensor<32xf32>) -> tensor<32xf32>
    %sum = linalg.reduce ins(%exp : tensor<32x512xf32>) outs(%sum_init : tensor<32xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %s = arith.addf %in, %init : f32
        linalg.yield %s : f32
      }

    %fp8_cast = arith.truncf %exp {round_mode = #hfusion.round_mode<rint>} : tensor<32x512xf32> to tensor<32x512xf8E4M3FN>
    %reshape_p = tensor.reshape %fp8_cast(%shape_p) : (tensor<32x512xf8E4M3FN>, tensor<4xi64>) -> tensor<2x16x16x32xf8E4M3FN>
    %pack_empty = tensor.empty() : tensor<16x2x16x32xf8E4M3FN>
    %pack = linalg.transpose ins(%reshape_p : tensor<2x16x16x32xf8E4M3FN>) outs(%pack_empty : tensor<16x2x16x32xf8E4M3FN>) permutation = [2, 0, 1, 3]
    return %pack, %next, %sum : tensor<16x2x16x32xf8E4M3FN>, tensor<32xf16>, tensor<32xf32>
  }
}
