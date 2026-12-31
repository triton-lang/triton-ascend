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

#include "AccessLowering.h"
#include "AccessLoops.h"
#include "AscendMemoryOpConversion.h"
#include "MemoryView.h"
#include "StrideTemplate.h"
#include "TritonMemoryAccess/Analysis/AccessLayout.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::memory_access {

bool AccessInfo::hasBlockLayout() const {
  // A rank-zero tensor has one lane, but its GM view is rank one. The
  // lane emitter preserves the empty index list on the tensor side.
  if (tile && tile.getRank() == 0)
    return false;
  return isStructured() && (!tile || hasDisjointLanes(info.offsets));
}

namespace {
template <typename Op>
bool supportsIndirectTemplate(Op op, const AccessInfo &access,
                              bool isVolatile) {
  const auto &info = access.info;
  auto tile = access.tile;
  if ((info.offsets.hasStructuredForm() && !access.mask.residual) ||
      !op.getBoundaryCheck().empty())
    return false;
  if constexpr (std::is_same_v<Op, StoreOp>) {
    // The value transpose can cancel against its producer. A transposed
    // predicate still needs a transfer in the destination's lane order.
    if (Value mask = op.getMask();
        mask && mask.template getDefiningOp<TransOp>())
      return false;
  }
  if (!tile || tile.getRank() < 1 || tile.getRank() > 5 ||
      !tile.hasStaticShape() || !info.hasScalarBase() ||
      !info.offsets.fullOffsets)
    return false;
  auto offsets = dyn_cast<Value>(info.offsets.fullOffsets);
  auto type = offsets ? dyn_cast<RankedTensorType>(offsets.getType())
                      : RankedTensorType();
  if (!type || type.getShape() != tile.getShape() ||
      !(type.getElementType().isInteger(32) ||
        type.getElementType().isInteger(64)))
    return false;
  Type el = tile.getElementType();
  if constexpr (std::is_same_v<Op, LoadOp>)
    if (tile.getNumElements() == 1 && !el.isInteger(1) && !isVolatile)
      return false;
  return supportsIndirectElement(el);
}

bool canBranchOnStride(LoadOp op, const AccessInfo &access, bool isVolatile) {
  auto tile = access.tile;
  const auto &offsets = access.info.offsets;
  return access.isStructured() && tile && tile.getRank() == 1 &&
         tile.getDimSize(0) > 1 && !tile.getElementType().isInteger(1) &&
         !op.getMask() && op.getBoundaryCheck().empty() && !isVolatile &&
         offsets.fullOffsets &&
         !getConstantIntValue(offsets.axes.front().stride);
}

template <typename Op>
bool canUseAtomicTemplate(Op op, const AccessInfo &access) {
  auto tile = access.tile;
  if (op.getScope() == MemSyncScope::SYSTEM || !tile || tile.getRank() == 0 ||
      !tile.hasStaticShape() || !access.info.hasScalarBase() ||
      !access.info.offsets.fullOffsets)
    return false;
  Type t = tile.getElementType();
  if (!t.isInteger(32) && !t.isInteger(64) && !t.isF32())
    return false;
  if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
    auto kind = op.getAtomicRmwOp();
    return kind == RMWOp::ADD || kind == RMWOp::FADD || kind == RMWOp::XCHG ||
           kind == RMWOp::MIN || kind == RMWOp::MAX;
  }
  return true;
}

// Only the innermost proven unit-stride run may become a copy. A mixed-radix
// digit ends at its own boundary even when the logical tensor axis is longer.
int64_t contiguousRun(const ptr::PtrInfo &info, RankedTensorType tile) {
  if (!tile || !tile.hasStaticShape() || info.offsets.axes.empty() ||
      !info.hasScalarBase())
    return 1;
  const auto &axis = info.offsets.axes.back();
  if (axis.kind == ptr::AxisKind::Structured &&
      isConstantIntValue(axis.stride, 1))
    return tile.getShape().back();
  if (!axis.subAxes.empty() &&
      isConstantIntValue(axis.subAxes.back().stride, 1))
    return axis.subAxes.back().shape;
  return 1;
}

// Unit-stride rows can be transferred independently. A single memref for
// the whole rectangle additionally requires a pitch at least as wide as
// a row, even when reading repeated addresses is legal.
bool hasDynamicRowPitch(const AccessInfo &access) {
  auto tile = access.tile;
  if (!tile || tile.getRank() != 2 || !tile.hasStaticShape() ||
      tile.getDimSize(0) <= 1 || tile.getDimSize(1) <= 1 ||
      access.mask.residual || access.info.block || !access.isStructured())
    return false;
  const auto &axes = access.info.offsets.axes;
  return isConstantIntValue(axes[1].stride, 1) &&
         !getConstantIntValue(axes[0].stride);
}

bool hasAlignedRows(RankedTensorType tile) {
  constexpr uint64_t ubBlockBits = 32 * 8;
  uint64_t width = tile.getDimSize(1);
  return width * tile.getElementTypeBitWidth() % ubBlockBits == 0;
}

// A read can repeat GM rows. Distinct iterations must write disjoint
// whole UB blocks and share neither a mask nor a partial boundary.
bool canParallelizeRows(LoadOp op, const AccessInfo &access,
                        AccessTarget target, int64_t run) {
  auto tile = access.tile;
  return target.regBase && target.singleAiv() && tile && tile.getRank() == 2 &&
         tile.getDimSize(0) > 1 && run == tile.getDimSize(1) && run > 1 &&
         !op.getMask() && op.getBoundaryCheck().empty() &&
         hasAlignedRows(tile) &&
         access.info.offsets.axes.front().kind == ptr::AxisKind::Unknown;
}

// A single copy can feed multiple strided slices of the same rows.
// Short rows with a single consumer still benefit from the indirect
// template. Inspect only the live layout, including on replayed TTIR.
bool preferParallelRows(LoadOp op) {
  if (op->use_empty() || op->hasOneUse())
    return false;
  auto shape = cast<RankedTensorType>(op.getType()).getShape();
  return llvm::all_of(op->getUsers(), [&](Operation *user) {
    auto slice = dyn_cast<tensor::ExtractSliceOp>(user);
    if (!slice || slice.getType().getRank() != 2)
      return false;
    auto strides = slice.getStaticStrides();
    auto sizes = slice.getStaticSizes();
    return strides.front() == 1 && sizes.front() == shape.front() &&
           strides.back() > 1 && shape.back() % strides.back() == 0 &&
           sizes.back() == shape.back() / strides.back();
  });
}

bool needsPitchedStore(const AccessInfo &access) {
  auto tile = access.tile;
  if (!hasDynamicRowPitch(access) || !tile.getElementType().isIntOrFloat() ||
      tile.getElementType().isInteger(1))
    return false;
  return !hasAlignedRows(tile);
}

std::optional<MatrixLoad> planMatrixLoad(LoadOp op, const AccessInfo &access,
                                         bool regBase, int64_t rowRun) {
  auto tile = access.tile;
  if (!tile || tile.getRank() != 2 || !tile.hasStaticShape() ||
      op.getIsVolatile() || !tile.getElementType().isIntOrFloat() ||
      tile.getElementType().isInteger(1))
    return std::nullopt;

  const auto &offsets = access.info.offsets;
  if (!op.getMask() && op.getBoundaryCheck().empty() &&
      hasDynamicRowPitch(access))
    return MatrixLoad::DynamicPitch;
  if (regBase)
    return std::nullopt;
  // A single column is already one complete matrix row per iteration.
  if (rowRun > 1 || tile.getDimSize(1) == 1 || access.mask.residual ||
      !op.getBoundaryCheck().empty())
    return MatrixLoad::Rows;

  // A non-affine outer axis (e.g. modulo) does not invalidate the inner
  // stride. Check for a contiguous row before falling back to exact lanes.
  if (access.info.hasScalarBase() && !access.info.block &&
      offsets.axes.back().kind == ptr::AxisKind::Structured &&
      !getConstantIntValue(offsets.axes.back().stride))
    return MatrixLoad::DynamicInner;
  return MatrixLoad::Gather;
}

// A copy axis must describe one legal view and share its lane predicate.
// On MemBase, only contiguous rows (possibly with a pitch) are safe. On
// RegBase an invariant outer axis can also carry a positive-stride column.
template <typename Op> bool canCopyWhole(Op op, const AccessInfo &access) {
  if constexpr (std::is_same_v<Op, LoadOp>)
    return !op.getIsVolatile() &&
           !getElementTypeOrSelf(op.getType()).isInteger(1) &&
           access.canCopyWhole();
  else
    return access.tile && !access.tile.getElementType().isInteger(1) &&
           access.canCopyWhole();
}

template <typename Op>
SmallVector<unsigned, 2> getSIMDCopyAxes(Op op, const AccessInfo &access,
                                         AccessTarget target, bool isVolatile,
                                         int64_t run, bool allowMaskedRows) {
  auto tile = access.tile;
  if (!tile || !tile.hasStaticShape() || tile.getRank() == 0 ||
      !access.info.hasScalarBase() || tile.getElementType().isInteger(1) ||
      (!op.getBoundaryCheck().empty() && !access.info.block))
    return {};
  if constexpr (std::is_same_v<Op, LoadOp>)
    if (op.getIsVolatile())
      return {};
  const auto &mask = access.mask;
  const auto &invariant = mask.residualInvariantAxes;
  unsigned last = tile.getRank() - 1;
  if (!mask.residual || (!invariant.empty() && invariant.back())) {
    if (run <= 1)
      return {};
    if (op.getBoundaryCheck().empty() &&
        getRowPitch(access, last, run, allowMaskedRows))
      return {last - 1, last};
    return {last};
  }
  if (!target.regBase || isVolatile || !op.getBoundaryCheck().empty())
    return {};
  for (unsigned axis = 0; axis < invariant.size(); ++axis) {
    const auto &layout = access.info.offsets.axes[axis];
    if (invariant[axis] && tile.getDimSize(axis) > 1 &&
        layout.kind != ptr::AxisKind::Unknown &&
        getConstantIntValue(layout.stride).value_or(0) > 0)
      return {axis};
  }
  return {};
}

template <typename Op>
bool preferIndirectTemplate(Op op, const AccessInfo &access,
                            ArrayRef<unsigned> copyAxes, int64_t run,
                            bool parallelRows) {
  if (copyAxes.empty())
    return true;
  // A column copy is already guarded by a single shared residual predicate.
  if (parallelRows || copyAxes.back() + 1 != access.tile.getRank())
    return false;
  // A transpose moving the contiguous axis consumes the copied rows in
  // their memory order. Keep the aligned transfer into the transpose input.
  if constexpr (std::is_same_v<Op, LoadOp>) {
    if (run == access.tile.getShape().back() && op->hasOneUse()) {
      if (auto trans = dyn_cast<TransOp>(*op->user_begin());
          trans && trans.getOrder().back() != access.tile.getRank() - 1)
        return false;
    }
  }
  return getContiguousBytes(access.info.offsets, access.tile.getElementType(),
                            run) <= indirectThresholdBytes;
}

// A single RegBase vector core can consume clipped 3-D tiles without
// changing the matrix or boundary-checked transfer contracts.
template <typename Op>
bool supportsMaskedTile(Op op, const AccessInfo &access, AccessTarget target,
                        bool isVolatile) {
  auto tile = access.tile;
  return target.regBase && target.singleAiv() && !isVolatile && op.getMask() &&
         op.getBoundaryCheck().empty() && tile && tile.hasStaticShape() &&
         tile.getRank() == 3 && !tile.getElementType().isInteger(1) &&
         access.info.hasScalarBase() && !access.info.block;
}

template <typename Op>
FailureOr<AccessInfo> analyzeAccess(Op op, ptr::PtrAnalysis &analysis) {
  auto info = analyzePointer(op.getPtr(), analysis);
  if (failed(info))
    return failure();
  Type type;
  if constexpr (std::is_same_v<Op, StoreOp>)
    type = op.getValue().getType();
  else
    type = op.getType();
  MaskDecomposition mask;
  if constexpr (!std::is_same_v<Op, AtomicCASOp>) {
    if (Value predicate = op.getMask()) {
      // Sibling regions may share the same mask. Place all derived bounds
      // at its definition so they dominate either use and can be CSE'd.
      auto &builder = analysis.getBuilder();
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointAfterValue(predicate);
      mask = decomposeMask(predicate, op.getLoc(), analysis);
    }
  }
  return AccessInfo{std::move(*info), std::move(mask),
                    dyn_cast<RankedTensorType>(type)};
}

template <typename Op>
class LowerAccess final : public OpConversionPattern<Op> {
public:
  LowerAccess(MLIRContext *ctx, ptr::PtrAnalysis &analysis,
              const DenseSet<Operation *> &volatileLoads,
              const AtomicGroups &groups, AccessTarget target)
      : OpConversionPattern<Op>(ctx), analysis(analysis),
        volatileLoads(volatileLoads), groups(groups), target(target) {}

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto access = analyzeAccess(op, analysis);
    if (failed(access))
      return op.emitError("missing pointer analysis for memory access");
    if constexpr (std::is_same_v<Op, AtomicRMWOp> ||
                  std::is_same_v<Op, AtomicCASOp>)
      return lowerAtomic(op, adaptor, *access, rewriter);
    else
      return lowerLoadStore(op, adaptor, *access, rewriter);
  }

private:
  LogicalResult lowerAtomic(Op op, typename Op::Adaptor adaptor,
                            AccessInfo &access,
                            ConversionPatternRewriter &rewriter) const {
    const auto &info = access.info;
    auto tile = access.tile;
    const bool templates = target.useTemplates();
    auto func = op->template getParentOfType<triton::FuncOp>();
    Type elem = getElementTypeOrSelf(op.getType());
    unsigned width = elem.getIntOrFloatBitWidth();
    const AtomicFacts group = groups.lookup({func.getOperation(), width});
    // RegBase updates adjacent bytes and halfwords with a single i32 CAS.
    // Even disjoint CTA and GPU addresses can occupy the same physical
    // word. A competing DMA must participate in the retry protocol.
    const bool subwordRetry =
        templates && (width == 8 || width == 16) &&
        (group.needsSingleAiv ||
         groups.lookup({func.getOperation(), width == 8 ? 16u : 8u})
             .needsSingleAiv);
    const bool singleAiv =
        target.singleAiv() || group.needsSingleAiv || subwordRetry;
    bool vectorAtomic = target.requiresCube && singleAiv;
    bool forceCas = false;
    bool whole =
        access.canCopyWhole() &&
        ptr::detail::hasNonWrappingAccessOffsets(info.offsets.fullOffsets);
    Location loc = op.getLoc();
    bool blockDma = false;
    bool laneDma = false;
    bool blockXchg = false;
    bool shareLock = false;
    if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
      // A software CAS and an unlocked DMA to the same storage can lose an
      // update even when the DMA result is unused.
      auto kind = op.getAtomicRmwOp();
      bool isUnsigned = kind == RMWOp::UMIN || kind == RMWOp::UMAX;
      bool isExtremum = isUnsigned || kind == RMWOp::MIN || kind == RMWOp::MAX;
      bool supportsDma = hasDmaAtomic(op);
      bool gpuWord =
          singleAiv && op.getScope() == MemSyncScope::GPU && width >= 8;
      bool shared = supportsDma &&
                    (subwordRetry ||
                     (gpuWord && !templates && group.needsSharedProtocol()));
      // MemBase unifies unordered locks inside one vector kernel. Keep a
      // whole addition in DMA under that lock. An irregular access still
      // needs the original per-lane addresses, masks and retry loop.
      shareLock = shared && !target.regBase && target.singleAiv() &&
                  !group.hasGpuUnsignedExtremum && whole && tile &&
                  (kind == RMWOp::ADD || kind == RMWOp::FADD);
      forceCas = (gpuWord && group.hasGpuUnsignedExtremum && isExtremum &&
                  isa<IntegerType>(elem)) ||
                 (shared && !shareLock);
      supportsDma &= !forceCas;
      bool permitsDmaResult =
          op->use_empty() ||
          (!templates && singleAiv && op.getScope() == MemSyncScope::GPU);
      blockDma = supportsDma && permitsDmaResult && whole && tile &&
                 op.getScope() != MemSyncScope::SYSTEM;
      // An unused DMA result needs no cross-subblock old-value transport.
      // Preserve the exact lane addresses and residual mask when a whole
      // block view cannot represent the access.
      laneDma = !singleAiv && op->use_empty() && supportsDma &&
                op.getScope() != MemSyncScope::SYSTEM;
      blockXchg = !templates && singleAiv && op->use_empty() && whole && tile &&
                  op.getScope() == MemSyncScope::GPU &&
                  op.getAtomicRmwOp() == RMWOp::XCHG;
    }
    // The scalar executor and DMA access GM through different paths.
    // Drain the pipes and reconcile the scalar cache at both boundaries.
    bool scalarGM = !templates && op.getScope() == MemSyncScope::CTA &&
                    !blockDma && !laneDma;
    auto semantics = op.getSem();
    if (scalarGM || semantics == MemSemantic::RELEASE ||
        semantics == MemSemantic::ACQUIRE_RELEASE)
      atomicFence(loc, rewriter);
    auto lower = [&]() -> LogicalResult {
      if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
        if (blockDma || blockXchg)
          return emitBlockAtomicRMW(op, adaptor, analysis, access.bounds(),
                                    target.regBase, shareLock, rewriter);
        if (laneDma)
          return emitLanes(op, adaptor, access, templates, rewriter,
                           vectorAtomic, forceCas);
      } else if (!templates && singleAiv && whole && tile &&
                 op.getScope() == MemSyncScope::GPU) {
        return emitBlockAtomicCAS(op, adaptor, analysis, rewriter);
      }
      // In a mixed program other vector subblocks can see the VF output
      // initializer instead of the old value. CAS retries also need it.
      if (!singleAiv)
        return op.emitError("this atomic requires one AIV executor per "
                            "program to observe the old value");
      if (templates && !forceCas && canUseAtomicTemplate(op, access))
        return emitAtomicTile(op, adaptor, info, rewriter);
      return emitLanes(op, adaptor, access, templates, rewriter, vectorAtomic,
                       forceCas);
    };
    if (failed(lower()))
      return failure();
    if (scalarGM || semantics == MemSemantic::ACQUIRE ||
        semantics == MemSemantic::ACQUIRE_RELEASE) {
      // A later address query can sample the result just after the source
      // op. Finish synchronization before that point.
      rewriter.setInsertionPoint(op);
      atomicFence(loc, rewriter);
    }
    return success();
  }

  LogicalResult lowerLoadStore(Op op, typename Op::Adaptor adaptor,
                               AccessInfo &access,
                               ConversionPatternRewriter &rw) const {
    const bool isVolatile = volatileLoads.contains(op);

    auto lowerGeneral = [&](Op source) {
      return lowerGeneralAccess(source, adaptor, access, isVolatile, rw);
    };
    if (!target.useTemplates() ||
        (!op.getBoundaryCheck().empty() && !access.info.block))
      return lowerGeneral(op);
    auto stride = getStaticTemplateStride(op, op.getPtr(), access);
    if (!stride)
      return lowerGeneral(op);

    // A masked single tile can have zero active lanes on over-launched
    // programs. Keep its exact predicate even for power-of-two strides.
    bool powerOfTwo = llvm::isPowerOf2_64(*stride);
    if ((!access.info.block && isMaskedSingleTile(op.getMask(), access.tile)) ||
        (!powerOfTwo &&
         (access.tile.getRank() > 3 || !fitsStrideTemplate(access))))
      return emitStridedIndirect(op, adaptor, access, isVolatile, rw);
    if (!powerOfTwo) {
      auto guards =
          getStrideGuardAxes(op, op.getPtr(), op.getBoundaryCheck(), access);
      if (guards)
        return emitStrideTemplate<Op>(op, adaptor, access, *guards,
                                      lowerGeneral, rw);
    }
    return lowerGeneral(op);
  }

  LogicalResult lowerGeneralAccess(Op op, typename Op::Adaptor adaptor,
                                   AccessInfo &access, bool isVolatile,
                                   ConversionPatternRewriter &rw) const {
    auto tile = access.tile;
    if constexpr (std::is_same_v<Op, LoadOp>) {
      if (canBranchOnStride(op, access, isVolatile))
        return emitDynamicStrideLoad(op, adaptor, analysis, access, rw);
    }

    int64_t run = contiguousRun(access.info, tile);
    const bool maskedTile = supportsMaskedTile(op, access, target, isVolatile);
    // Keep the existing masked-transfer route for every non-wrapping tile.
    // Only the new bounds rewrite is limited to the exact capped-row mask
    // understood by MaskAnalysis. Other residual predicates retain their
    // original template, slice, or lane selection.
    const bool maskedTransferCandidate =
        maskedTile && ptr::detail::hasNonWrappingAccessOffsets(
                          access.info.offsets.fullOffsets, /*addressWidth=*/32);
    const bool rowBoundsCandidate =
        maskedTransferCandidate && access.mask.residual &&
        access.mask.canFoldCappedRows();
    const bool wholeLayout =
        maskedTransferCandidate && access.hasBlockLayout();
    auto applyRowBounds = [&]() {
      auto &builder = analysis.getBuilder();
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointAfterValue(op.getMask());
      if (!access.mask.foldCappedRows(op.getLoc(), builder))
        return false;
      return true;
    };
    if (wholeLayout && rowBoundsCandidate)
      applyRowBounds();
    const bool whole = wholeLayout ? !access.mask.residual
                                   : canCopyWhole(op, access);
    // Keep unit dimensions on indexed table loads, including their
    // single-row fallback. A regular tile with a per-row predicate still
    // uses its original vector views.
    const bool table = std::is_same_v<Op, LoadOp> && maskedTile &&
                       !wholeLayout && run > 1 && run == tile.getShape().back();
    SmallVector<unsigned, 2> axes;
    bool parallelRows = false;
    auto finish = [&](FailureOr<Value> result) -> LogicalResult {
      if (failed(result))
        return op.emitError("failed to emit the selected memory transfer");
      if constexpr (std::is_same_v<Op, LoadOp>)
        rw.replaceOp(op, *result);
      else
        rw.eraseOp(op);
      return success();
    };
    auto emitSIMDAccess = [&]() -> LogicalResult {
      if (whole) {
        if constexpr (std::is_same_v<Op, LoadOp>)
          return emitBlockLoad(op, adaptor, analysis, access, target, rw);
        else
          return emitBlockStore(op, adaptor, analysis, access, target, rw);
      }
      if (axes.empty())
        return emitLanes(op, adaptor, access, target.useTemplates(), rw);
      unsigned axis = axes.back();
      bool row = axis + 1 == tile.getRank();
      int64_t width = row ? run : tile.getDimSize(axis);
      int64_t stride =
          row ? 1 : *getConstantIntValue(access.info.offsets.axes[axis].stride);
      SliceKind kind =
          table && row ? SliceKind::FullRankVector : SliceKind::Vector;
      return finish(emitSlices(op, adaptor, access, axes, width, stride, kind,
                               parallelRows, rw));
    };
    if (whole)
      return emitSIMDAccess();
    axes = getSIMDCopyAxes(op, access, target, isVolatile, run,
                           table && maskedTransferCandidate);
    if constexpr (std::is_same_v<Op, LoadOp>) {
      if (target.requiresCube) {
        int64_t width = axes.empty() ? 1 : run;
        if (auto matrix = planMatrixLoad(op, access, target.regBase, width))
          return finish(emitMatrixLoad(op, adaptor, analysis, access, *matrix,
                                       width, target.regBase, rw));
      }
      parallelRows = !isVolatile && !axes.empty() &&
                     canParallelizeRows(op, access, target, run) &&
                     preferParallelRows(op);
    } else {
      if (!target.regBase && op.getBoundaryCheck().empty() &&
          needsPitchedStore(access))
        return emitPitchedStore(op, adaptor, analysis, access, target, rw);
    }
    if (target.useTemplates() &&
        supportsIndirectTemplate(op, access, isVolatile) &&
        preferIndirectTemplate(op, access, axes, run, parallelRows))
      return emitIndirectTemplate(op, adaptor, access.info, isVolatile, rw);
    if (table && rowBoundsCandidate && axes.size() == 2 && access.mask.residual)
      applyRowBounds();
    return emitSIMDAccess();
  }

  ptr::PtrAnalysis &analysis;
  const DenseSet<Operation *> &volatileLoads;
  const AtomicGroups &groups;
  const AccessTarget target;
};
} // namespace

void populateAccessPatterns(RewritePatternSet &patterns,
                            ptr::PtrAnalysis &analysis,
                            const DenseSet<Operation *> &volatileLoads,
                            const AtomicGroups &groups, AccessTarget target) {
  patterns.add<LowerAccess<LoadOp>, LowerAccess<StoreOp>,
               LowerAccess<AtomicRMWOp>, LowerAccess<AtomicCASOp>>(
      patterns.getContext(), analysis, volatileLoads, groups, target);
}
} // namespace mlir::triton::memory_access
