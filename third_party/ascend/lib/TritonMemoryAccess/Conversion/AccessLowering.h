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

#ifndef TRITON_MEMORY_ACCESS_LOWERING_H
#define TRITON_MEMORY_ACCESS_LOWERING_H

#include "AccessFacts.h"
#include "Utils/Utils.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::triton::memory_access {

/// Register one entry per TT memory op. Each entry selects a structured
/// implementation before the general exact-address fallback. Once selected,
/// an emission error fails conversion. Both paths use the same pointer facts.
void populateAccessPatterns(RewritePatternSet &patterns,
                            const TypeConverter &typeConverter,
                            const AccessFacts &facts, bool compileOn91095,
                            triton::ascend::CompileMode compileMode,
                            bool singleAiv);

/// Lower Ascend indirect, strided, gather/scatter and indexed memory helpers.
void populateAscendMemoryOpPatterns(RewritePatternSet &patterns,
                                    const MemoryPointerInfos &infos);

// A non-owning view of one access in the pre-conversion snapshot. The
// rectangle alone can describe a block only if no residual mask remains.
struct Access {
  const ptr::PtrInfo &info;
  RankedTensorType tile;
  const MaskState *bounds;
  Value residual;
  ArrayRef<bool> invariantAxes;

  bool isStructured() const {
    return info.hasScalarBase() && info.offsets.hasStructuredForm();
  }

  bool canUseBlock() const;
};

enum class MatrixLoad { Rows, DynamicPitch, DynamicInner, Gather };

Value initializeLoadBuffer(Value buffer, Value other, Location loc,
                           ConversionPatternRewriter &rewriter,
                           bool partialCopy = false);
LogicalResult emitAdjacentLoads(LoadOp first, LoadOp second,
                                const AccessFacts &facts, const Access &access,
                                bool parallelRows,
                                ConversionPatternRewriter &rw);
FailureOr<Value> emitMatrixLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                const AccessFacts &facts, const Access &access,
                                MatrixLoad plan, int64_t run, bool regBase,
                                ConversionPatternRewriter &rw);
LogicalResult emitUniformLoad(LoadOp op, LoadOp::Adaptor adaptor,
                              const AccessFacts &facts, const Access &access,
                              bool templates, ConversionPatternRewriter &rw);
LogicalResult emitDynamicStrideLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                    const AccessFacts &facts,
                                    const Access &access,
                                    ConversionPatternRewriter &rw);
LogicalResult emitPitchedStore(StoreOp op, StoreOp::Adaptor adaptor,
                               const AccessFacts &facts, const Access &access,
                               ConversionPatternRewriter &rw);

/// Emit a view-based access selected by LowerAccess. The rectangle contains
/// source SSA values and must be remapped before use.
LogicalResult emitBlockLoad(triton::LoadOp op, triton::LoadOp::Adaptor adaptor,
                            const MemoryPointerInfos &pointerInfos,
                            const MaskState *rectangle, bool tryDeinterleave,
                            ConversionPatternRewriter &rewriter);
LogicalResult emitBlockStore(triton::StoreOp op,
                             triton::StoreOp::Adaptor adaptor,
                             const MemoryPointerInfos &pointerInfos,
                             const MaskState *rectangle,
                             ConversionPatternRewriter &rewriter);
LogicalResult emitBlockAtomicRMW(triton::AtomicRMWOp op,
                                 triton::AtomicRMWOp::Adaptor adaptor,
                                 const MemoryPointerInfos &pointerInfos,
                                 const MaskState *rectangle,
                                 ConversionPatternRewriter &rewriter);
LogicalResult emitBlockAtomicCAS(triton::AtomicCASOp op,
                                 triton::AtomicCASOp::Adaptor adaptor,
                                 const MemoryPointerInfos &pointerInfos,
                                 ConversionPatternRewriter &rewriter);

/// True when a GM DMA store can perform this update in hardware.
bool hasDmaAtomic(triton::AtomicRMWOp op);

template <typename Op>
LogicalResult emitAtomicTile(Op op, typename Op::Adaptor adaptor,
                             const ptr::PtrInfo &info,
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
