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

#include "../MemoryStages.h"
#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton::memory_access {

// Integer CAS and floating updates can address the same storage. Snapshot
// all users of each element width before conversion changes their uses.
// An isolated fetch can still use the locked block DMA path.
struct AtomicFacts {
  unsigned gpuUpdates = 0;
  bool needsReadback = false;
  bool hasGpuUnsignedExtremum = false;
  bool needsSingleAiv = false;

  bool needsSharedProtocol() const {
    return hasGpuUnsignedExtremum || (gpuUpdates > 1 && needsReadback);
  }
};

using AtomicGroups = DenseMap<std::pair<Operation *, unsigned>, AtomicFacts>;
/// Collect source atomic dependencies and set the MIX core ratio if required.
LogicalResult prepareAtomicGroups(ModuleOp module, AccessTarget target,
                                  AtomicGroups &groups);
bool hasDmaAtomic(triton::AtomicRMWOp op);

/// The complete source write graph is needed only for these dependencies.
void populateAccessPatterns(RewritePatternSet &patterns,
                            ptr::PtrAnalysis &analysis,
                            const DenseSet<Operation *> &volatileLoads,
                            const AtomicGroups &groups, AccessTarget target);

struct AccessInfo {
  ptr::PtrInfo info;
  MaskDecomposition mask;
  RankedTensorType tile;

  const MaskState *bounds() const {
    return mask.bounds ? &*mask.bounds : nullptr;
  }

  bool isStructured() const {
    return info.hasScalarBase() && info.offsets.hasStructuredForm();
  }

  bool hasBlockLayout() const;
  bool canCopyWhole() const {
    return (!tile || !mask.residual) && hasBlockLayout();
  }
};

struct LaneAddress;
FailureOr<Value> emitLoadLane(LoadOp op, LaneAddress addr,
                              ConversionPatternRewriter &rw);
LogicalResult emitStoreLane(StoreOp op, Value value, LaneAddress addr,
                            Value buffer, ConversionPatternRewriter &rw);
Value loadPadding(LoadOp op, Type element, ConversionPatternRewriter &rw);

enum class MatrixLoad { Rows, DynamicPitch, DynamicInner, Gather };

void fillPartialLoad(Value other, Value localMem,
                     ArrayRef<OpFoldResult> maskDim,
                     ConversionPatternRewriter &rewriter);
Value initializeLoadBuffer(Value buffer, Value other, Location loc,
                           ConversionPatternRewriter &rewriter,
                           bool partialCopy = false);
void copyFromView(LoadOp op, Value source, Value buffer,
                  ConversionPatternRewriter &rw);
FailureOr<Value> emitMatrixLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                ptr::PtrAnalysis &analysis,
                                const AccessInfo &access, MatrixLoad plan,
                                int64_t run, bool regBase,
                                ConversionPatternRewriter &rw);
LogicalResult emitDynamicStrideLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                    ptr::PtrAnalysis &analysis,
                                    const AccessInfo &access,
                                    ConversionPatternRewriter &rw);
LogicalResult emitPitchedStore(StoreOp op, StoreOp::Adaptor adaptor,
                               ptr::PtrAnalysis &analysis,
                               const AccessInfo &access, AccessTarget target,
                               ConversionPatternRewriter &rw);

/// Emit a view-based access selected by LowerAccess. The rectangle contains
/// source SSA values and must be remapped before use.
LogicalResult emitBlockLoad(triton::LoadOp op, triton::LoadOp::Adaptor adaptor,
                            ptr::PtrAnalysis &analysis,
                            const AccessInfo &access, AccessTarget target,
                            ConversionPatternRewriter &rewriter);
void copyToView(StoreOp op, Value buffer, Value destination,
                ConversionPatternRewriter &rw);
void storeToView(StoreOp op, Value value, Value destination,
                 ConversionPatternRewriter &rw);
LogicalResult emitBlockStore(triton::StoreOp op,
                             triton::StoreOp::Adaptor adaptor,
                             ptr::PtrAnalysis &analysis,
                             const AccessInfo &access, AccessTarget target,
                             ConversionPatternRewriter &rewriter);
LogicalResult emitBlockAtomicRMW(triton::AtomicRMWOp op,
                                 triton::AtomicRMWOp::Adaptor adaptor,
                                 ptr::PtrAnalysis &analysis,
                                 const MaskState *rectangle, bool regBase,
                                 bool shareLock,
                                 ConversionPatternRewriter &rewriter);
LogicalResult emitBlockAtomicCAS(triton::AtomicCASOp op,
                                 triton::AtomicCASOp::Adaptor adaptor,
                                 ptr::PtrAnalysis &analysis,
                                 ConversionPatternRewriter &rewriter);

template <typename Op>
LogicalResult emitAtomicTile(Op op, typename Op::Adaptor adaptor,
                             const ptr::PtrInfo &info,
                             ConversionPatternRewriter &rw);

/// Enter a no-result VECTOR scope inside an existing insertion guard.
/// Any value needed outside must first be written to its result buffer.
void enterAtomicVectorScope(Location loc, ConversionPatternRewriter &rw);

/// The view names one active GM element. The returned scalar is the value
/// observed by that update when the caller consumes the atomic result.
Value emitLockedScalarRMW(AtomicRMWOp op, Value value, Value view,
                          ConversionPatternRewriter &rw);
FailureOr<Value> emitAtomicLane(AtomicRMWOp op, Value value, Value view,
                                bool templates, bool forceCas,
                                ConversionPatternRewriter &rw);
FailureOr<Value> emitAtomicLane(AtomicCASOp op, Value value, Value compare,
                                Value view, bool templates,
                                ConversionPatternRewriter &rw);
void atomicFence(Location loc, ConversionPatternRewriter &rw);

} // namespace mlir::triton::memory_access
#endif
