/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright (c) Microsoft Corporation.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#ifndef TRITON_TO_LINALG_TRITONASCENDOPCONVERTER_H
#define TRITON_TO_LINALG_TRITONASCENDOPCONVERTER_H

#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringRef.h"

namespace TritonAscendOpConverters {
using namespace mlir;
using namespace triton;

struct DotConverter : public OpConversionPattern<triton::ascend::DotOp> {
  using OpConversionPattern<triton::ascend::DotOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ascend::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct FlipOpConverter : public OpConversionPattern<triton::ascend::FlipOp> {
  using OpConversionPattern<triton::ascend::FlipOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ascend::FlipOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

  static constexpr StringRef baseFuncName = "triton_flip";
};

struct SortOpConverter : public OpConversionPattern<triton::ascend::SortOp> {
  using OpConversionPattern<triton::ascend::SortOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ascend::SortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

} // namespace TritonAscendOpConverters

#endif
