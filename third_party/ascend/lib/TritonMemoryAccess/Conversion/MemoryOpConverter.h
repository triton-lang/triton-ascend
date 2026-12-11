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

#ifndef TRITON_MEMORY_ACCESS_MEMORY_OP_CONVERTER_H
#define TRITON_MEMORY_ACCESS_MEMORY_OP_CONVERTER_H

#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "TritonMemoryAccess/Conversion/MemoryOpConversion.h"
#include "TritonMemoryAccess/Conversion/MemoryPointer.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"

namespace MemoryOpConverter {

using namespace mlir;
using namespace triton;

/// The access dispatcher calls this emitter after selecting a block/view
/// implementation. TLA has its own adapter in TritonToLinalg/LegacyTLA.
class LoadConverter : public OpConversionPattern<triton::LoadOp> {
public:
  LoadConverter(MLIRContext *context, const MemoryPointerInfos &infos,
                const MaskState *mask = nullptr,
                const llvm::DenseSet<Operation *> *pairs = nullptr)
      : OpConversionPattern<triton::LoadOp>(context), pointerInfos(infos),
        rectangle(mask), pairedLoads(pairs) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  const MemoryPointerInfos &pointerInfos;
  const MaskState *rectangle = nullptr;
  const llvm::DenseSet<Operation *> *pairedLoads = nullptr;
};

class StoreConverter : public OpConversionPattern<triton::StoreOp> {
public:
  StoreConverter(MLIRContext *context, const MemoryPointerInfos &infos,
                 const MaskState *mask = nullptr)
      : OpConversionPattern<triton::StoreOp>(context), pointerInfos(infos),
        rectangle(mask) {}

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  const MemoryPointerInfos &pointerInfos;
  const MaskState *rectangle = nullptr;
};

class AtomicCASConverter : public OpConversionPattern<triton::AtomicCASOp> {
public:
  AtomicCASConverter(MLIRContext *context, const MemoryPointerInfos &infos)
      : OpConversionPattern<triton::AtomicCASOp>(context), pointerInfos(infos) {
  }

  LogicalResult
  matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  const MemoryPointerInfos &pointerInfos;
};

/// True when a GM DMA store can perform this update in hardware.
bool hasDmaAtomic(triton::AtomicRMWOp op);

class AtomicRMWConverter : public OpConversionPattern<triton::AtomicRMWOp> {
public:
  AtomicRMWConverter(MLIRContext *context, const MemoryPointerInfos &infos,
                     const MaskState *mask = nullptr)
      : OpConversionPattern<triton::AtomicRMWOp>(context), pointerInfos(infos),
        rectangle(mask) {}

  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  const MemoryPointerInfos &pointerInfos;
  const MaskState *rectangle;
};

} // namespace MemoryOpConverter

namespace mlir::triton::memory_access {
/// Emit a selected indirect atomic template using current numerical operands.
/// The dispatcher has already checked target, kind, element type and shape.
FailureOr<Value> emitAtomicTile(AtomicRMWOp op, Value base, Value offsets,
                                Value update, Value mask,
                                ConversionPatternRewriter &rw);
FailureOr<Value> emitAtomicTile(AtomicCASOp op, Value base, Value offsets,
                                Value update, Value compare,
                                ConversionPatternRewriter &rw);

/// The view names one active GM element. The returned scalar is the value
/// observed by that update when the caller consumes the atomic result.
FailureOr<Value> emitAtomicLane(AtomicRMWOp op, Value value, Value view,
                                bool templates, ConversionPatternRewriter &rw);
FailureOr<Value> emitAtomicLane(AtomicCASOp op, Value value, Value compare,
                                Value view, bool templates,
                                ConversionPatternRewriter &rw);
void atomicFence(Location loc, ConversionPatternRewriter &rw);

} // namespace mlir::triton::memory_access
#endif
