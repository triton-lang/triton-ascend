/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
#ifndef TRITON_ADAPTER_MEMOPCONVERTER_H
#define TRITON_ADAPTER_MEMOPCONVERTER_H

#include "TritonToStructured/MaskAnalysis.h"
#include "TritonToStructured/PtrAnalysis.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace MemOpConverter {

using namespace mlir;
using namespace triton;

class LoadConverter : public OpRewritePattern<triton::LoadOp> {
public:
  explicit LoadConverter(MLIRContext *context,
                         bool optimizeDynamicOffset = false,
                         bool enableMaskFallbackConversion = false)
      : OpRewritePattern<triton::LoadOp>(context),
        optimizeDynamicOffset(optimizeDynamicOffset),
        enableMaskFallbackConversion(enableMaskFallbackConversion) {};

  using OpRewritePattern<triton::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::LoadOp op,
                                PatternRewriter &rewriter) const override;

private:
  bool optimizeDynamicOffset;
  bool enableMaskFallbackConversion;
};

class StoreConverter : public OpRewritePattern<triton::StoreOp> {
public:
  explicit StoreConverter(MLIRContext *context,
                          bool optimizeDynamicOffset = false,
                          bool enableMaskFallbackConversion = false)
      : OpRewritePattern<triton::StoreOp>(context),
        optimizeDynamicOffset(optimizeDynamicOffset),
        enableMaskFallbackConversion(enableMaskFallbackConversion) {};

  using OpRewritePattern<triton::StoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::StoreOp op,
                                PatternRewriter &rewriter) const override;

private:
  bool optimizeDynamicOffset;
  bool enableMaskFallbackConversion;
};

/// Shared helper for Structured linearization and ImplicitPermute:
/// Linearization uses createNewPtr + generateOriginPermuteIds;
/// ImplicitPermute uses createNewAddPtr/TensorPtr/AdvancePtr + analyzePermute.
class MemOpTransformer {
public:
  TritonToStructured::PtrState ptrState;
  TritonToStructured::MaskState maskState;

  enum class MemType { load, store, deafaultType };

  bool optimizeDynamicOffset;
  // Whether the ImplicitPermute path may treat a tt.load result (integer
  // tensor) as an opaque data-dependent offset (dynamicOffsets). Only the
  // createNewAddPtr path enables it; the linearization path keeps the legacy
  // behavior. Also enables remapping broadcast masks when mask analysis fails.
  bool enableDataTensorOffset = false;

  MemType currentType = MemType::deafaultType;

  MemOpTransformer(MemType memType, bool optimizeDynamicOffset = false,
                   bool enableDataTensorOffset = false)
      : currentType(memType), optimizeDynamicOffset(optimizeDynamicOffset),
        enableDataTensorOffset(enableDataTensorOffset) {}

  Value materializeImplicitBroadcast(Value srcTensor, const Location loc,
                                     PatternRewriter &rewriter);

  Value materializeImplicitReshape(Value srcTensor, const Location loc,
                                   PatternRewriter &rewriter);

  Value materializeImplicitSelect(Value srcTensor, Value mask, Value other,
                                  const Location loc,
                                  PatternRewriter &rewriter);

  Value materializeImplicitPermute(Value srcTensor, const Location loc,
                                   PatternRewriter &rewriter);

  Value createNewPtr(Value oldPtr, const Location loc,
                     PatternRewriter &rewriter,
                     bool enableExpandedRemainder = false);

  Value createNewAddPtr(Value oldPtr, const Location loc,
                        PatternRewriter &rewriter);

  Value createNewAdvancePtr(Value oldPtr, const Location loc,
                            PatternRewriter &rewriter);

  Value createNewTensorPtr(Value oldPtr, const Location loc,
                           PatternRewriter &rewriter);

  Value createNewMask(Value oldMask, const Location loc,
                      PatternRewriter &rewriter);

  Value createNewOther(Value oldOther, const Location loc,
                       PatternRewriter &rewriter);

  SmallVector<int32_t>
  getBoundaryCheck(ArrayRef<int32_t> oldBoundaryCheck) const;

  bool canApplyPermuteOnMask();
  bool canApplyPermuteOnOther(Value other);
};

// Create local lock var
hivm::CreateSyncBlockLockOp createSyncBlockLockVar(OpBuilder &builder,
                                                   Location loc);

} // namespace MemOpConverter

#endif
