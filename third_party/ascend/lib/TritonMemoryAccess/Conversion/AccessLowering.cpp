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
#include "IndirectAccess.h"
#include "TritonMemoryAccess/Utils/MemoryAccessTags.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::memory_access {

// A block store must cover distinct addresses. Sort strides so permutations
// are accepted too. The occupied span includes gaps and can exceed numel.
static bool hasDisjointLanes(const ptr::OffsetInfo &offsets) {
  SmallVector<std::pair<int64_t, int64_t>> axes;
  for (auto [axis, size] : llvm::zip_equal(offsets.axes, offsets.getShape())) {
    if (size == 1)
      continue;
    if (!axis.stride)
      return false;
    auto stride = getConstantIntValue(axis.stride);
    if (!stride || *stride == 0 ||
        *stride == std::numeric_limits<int64_t>::min() ||
        ShapedType::isDynamic(size))
      return false;
    axes.emplace_back(std::abs(*stride), size);
  }
  llvm::sort(axes);
  int64_t span = 1;
  for (auto [stride, size] : axes) {
    int64_t delta;
    if (stride < span || llvm::MulOverflow(stride, size - 1, delta) ||
        llvm::AddOverflow(span, delta, span))
      return false;
  }
  return true;
}

bool Access::canUseBlock() const {
  return isStructured() &&
         (!tile || (!residual && hasDisjointLanes(info.offsets)));
}

namespace {
bool canUseIndirectTemplate(const ptr::PtrInfo &info, RankedTensorType tile) {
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
  return el.isF16() || el.isBF16() || el.isF32() || el.isInteger(8) ||
         el.isInteger(16) || el.isInteger(32) || el.isInteger(64) ||
         isa<Float8E4M3FNType, Float8E5M2Type>(el);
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

// The template threshold uses the entire contiguous suffix, even when the
// row copier emits separate transfers for each innermost row.
bool reachesTemplateThreshold(const ptr::OffsetInfo &offsets, Type element,
                              int64_t innerRun) {
  int64_t elements = innerRun;
  int64_t bytes = (element.getIntOrFloatBitWidth() + 7) / 8;
  int64_t minimum = 128 / bytes + 1;
  if (innerRun == offsets.getShape().back()) {
    for (int i = static_cast<int>(offsets.axes.size()) - 2;
         i >= 0 && elements < minimum; --i) {
      int64_t size = offsets.getShape()[i];
      if (size == 1)
        continue;
      if (size < 1 || !offsets.axes[i].stride ||
          !isConstantIntValue(offsets.axes[i].stride, elements))
        break;
      if (size >= llvm::divideCeil(minimum, elements))
        return true;
      elements *= size;
    }
  }
  return elements >= minimum;
}

// Unit-stride rows can be transferred independently. A single memref for
// the whole rectangle additionally requires a pitch at least as wide as
// a row, even when reading repeated addresses is legal.
bool hasDynamicRowPitch(const Access &access) {
  auto tile = access.tile;
  if (!tile || tile.getRank() != 2 || !tile.hasStaticShape() ||
      tile.getDimSize(0) <= 1 || tile.getDimSize(1) <= 1 || access.residual ||
      access.info.block || !access.isStructured())
    return false;
  const auto &axes = access.info.offsets.axes;
  return isConstantIntValue(axes[1].stride, 1) &&
         !getConstantIntValue(axes[0].stride);
}

bool hasAlignedRows(RankedTensorType tile, uint64_t interleave = 1) {
  constexpr uint64_t ubBlockBits = 32 * 8;
  uint64_t width = interleave * tile.getDimSize(1);
  return width * tile.getElementTypeBitWidth() % ubBlockBits == 0;
}

// collectPairedLoads has proved that the two stride-2 loads cover the
// widened row exactly. Source indices can repeat: each iteration writes
// a distinct row of whole UB blocks in the new allocation.
bool canPairIndexedRows(const Access &access) {
  auto tile = access.tile;
  return tile.getRank() == 2 && tile.getDimSize(0) > 1 &&
         access.info.offsets.axes.front().kind == ptr::AxisKind::Unknown &&
         hasAlignedRows(tile, /*interleave=*/2);
}

bool needsPitchedStore(const Access &access) {
  auto tile = access.tile;
  if (!hasDynamicRowPitch(access) || !tile.getElementType().isIntOrFloat() ||
      tile.getElementType().isInteger(1))
    return false;
  return !hasAlignedRows(tile);
}

std::optional<MatrixLoad> planMatrixLoad(LoadOp op, const Access &access,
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
  if (rowRun > 1 || tile.getDimSize(1) == 1 || access.residual ||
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

template <typename Op>
class LowerAccess final : public OpConversionPattern<Op> {
public:
  LowerAccess(const TypeConverter &converter, MLIRContext *ctx,
              const AccessFacts &facts, bool compileOn91095,
              triton::ascend::CompileMode mode, bool singleAiv)
      : OpConversionPattern<Op>(converter, ctx), facts(facts),
        compileOn91095(compileOn91095),
        templates(compileOn91095 && triton::ascend::isSimtTemplateMode(mode)),
        singleAiv(singleAiv) {}

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type;
    if constexpr (std::is_same_v<Op, StoreOp>)
      type = op.getValue().getType();
    else
      type = op.getType();
    auto pointer = facts.pointers.find(op.getPtr());
    if (pointer == facts.pointers.end())
      return op.emitError("missing pointer analysis for memory access");
    auto mask = facts.masks.find(getMask(op));
    const MaskDecomposition unmasked;
    const auto &parts = mask == facts.masks.end() ? unmasked : mask->second;
    Access access{pointer->second, dyn_cast<RankedTensorType>(type),
                  parts.bounds ? &*parts.bounds : nullptr, parts.residual,
                  parts.residualInvariantAxes};
    if constexpr (std::is_same_v<Op, AtomicRMWOp> ||
                  std::is_same_v<Op, AtomicCASOp>)
      return lowerAtomic(op, adaptor, access, rewriter);
    else
      return lowerLoadStore(op, adaptor, access, rewriter);
  }

private:
  LogicalResult lowerAtomic(Op op, typename Op::Adaptor adaptor,
                            const Access &access,
                            ConversionPatternRewriter &rewriter) const {
    const auto &info = access.info;
    auto tile = access.tile;
    bool whole =
        facts.blockAtomicCandidates.contains(op) && access.canUseBlock();
    Location loc = op.getLoc();
    bool blockDma = false;
    bool laneDma = false;
    bool blockXchg = false;
    if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
      bool supportsDma = hasDmaAtomic(op);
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
          return emitBlockAtomicRMW(op, adaptor, facts.pointers, access.bounds,
                                    rewriter);
        if (laneDma)
          return emitUnstructured(op, adaptor, facts, access, templates,
                                  rewriter);
      } else if (!templates && singleAiv && whole && tile &&
                 op.getScope() == MemSyncScope::GPU) {
        return emitBlockAtomicCAS(op, adaptor, facts.pointers, rewriter);
      }
      // In a mixed program other vector subblocks can see the VF output
      // initializer instead of the old value. CAS retries also need it.
      if (!singleAiv)
        return op.emitError("this atomic requires one AIV executor per "
                            "program to observe the old value");
      if (templates && op.getScope() != MemSyncScope::SYSTEM && tile &&
          tile.hasStaticShape() && info.hasScalarBase() &&
          info.offsets.fullOffsets) {
        Type t = tile.getElementType();
        bool direct = t.isInteger(32) || t.isInteger(64) || t.isF32();
        if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
          auto kind = op.getAtomicRmwOp();
          direct &= kind == RMWOp::ADD || kind == RMWOp::FADD ||
                    kind == RMWOp::XCHG || kind == RMWOp::MIN ||
                    kind == RMWOp::MAX;
        }
        if (direct)
          return emitAtomicTile(op, adaptor, info, rewriter);
      }
      return emitUnstructured(op, adaptor, facts, access, templates, rewriter);
    };
    if (failed(lower()))
      return failure();
    if (scalarGM || semantics == MemSemantic::ACQUIRE ||
        semantics == MemSemantic::ACQUIRE_RELEASE)
      atomicFence(loc, rewriter);
    return success();
  }

  LogicalResult lowerLoadStore(Op op, typename Op::Adaptor adaptor,
                               const Access &access,
                               ConversionPatternRewriter &rewriter) const {
    const auto &info = access.info;
    auto tile = access.tile;
    bool whole = access.canUseBlock();
    bool singleLoad = false;
    if constexpr (std::is_same_v<Op, LoadOp>)
      singleLoad = tile && tile.hasStaticShape() &&
                   tile.getNumElements() == 1 &&
                   !tile.getElementType().isInteger(1) &&
                   !facts.volatileLoads.contains(op);
    bool canIndirect =
        templates && !singleLoad && !op->hasAttr(ImplicitPermuteHandledTAG) &&
        (!info.offsets.hasStructuredForm() || access.residual) &&
        canUseIndirectTemplate(info, tile) && op.getBoundaryCheck().empty();

    if constexpr (std::is_same_v<Op, LoadOp>) {
      if (auto next = facts.adjacentLoads.lookup(op); singleAiv && next) {
        bool parallelRows = compileOn91095 && canPairIndexedRows(access);
        if (!templates || tile.getRank() == 1 || (canIndirect && parallelRows))
          return emitAdjacentLoads(op, next, facts, access, parallelRows,
                                   rewriter);
      }
      if (tile && tile.hasStaticShape() && tile.getNumElements() > 1 &&
          !op.getMask() && !op.getIsVolatile() &&
          op.getBoundaryCheck().empty() && info.hasScalarBase() &&
          info.offsets.isUniform()) {
        Location loc = op.getLoc();
        Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        SmallVector<Value> origin(tile.getRank(), zero);
        auto addr = getLaneAddress(access.info, facts, origin, loc, rewriter);
        if (failed(addr))
          return failure();
        auto scalar =
            emitLane(op, adaptor, *addr, origin, {}, templates, rewriter);
        if (failed(scalar))
          return failure();
        rewriter.replaceOpWithNewOp<triton::SplatOp>(op, tile, *scalar);
        return success();
      }
      if (access.isStructured() && tile && tile.getRank() == 1 &&
          tile.getDimSize(0) > 1 && !tile.getElementType().isInteger(1) &&
          !op.getMask() && op.getBoundaryCheck().empty() &&
          !facts.volatileLoads.contains(op) && info.offsets.fullOffsets &&
          !getConstantIntValue(info.offsets.axes.front().stride))
        return emitDynamicStrideLoad(op, adaptor, facts, access, rewriter);
      if (whole && !op.getIsVolatile() &&
          !getElementTypeOrSelf(op.getType()).isInteger(1))
        return emitBlockLoad(op, adaptor, facts.pointers, access.bounds,
                             facts.pairedLoads.contains(op), rewriter);
    } else {
      if (whole && tile && !tile.getElementType().isInteger(1))
        return emitBlockStore(op, adaptor, facts.pointers, access.bounds,
                              rewriter);
      if (!compileOn91095 && op.getBoundaryCheck().empty() &&
          needsPitchedStore(access))
        return emitPitchedStore(op, adaptor, facts, access, rewriter);
    }
    int64_t run = contiguousRun(info, tile);
    bool rowMask = !access.residual || (!access.invariantAxes.empty() &&
                                        access.invariantAxes.back());
    bool rowCopy = run > 1 && rowMask &&
                   (op.getBoundaryCheck().empty() || info.block) &&
                   !tile.getElementType().isInteger(1);
    auto finish = [&](FailureOr<Value> result) -> LogicalResult {
      if (failed(result))
        return failure();
      if constexpr (std::is_same_v<Op, LoadOp>)
        rewriter.replaceOp(op, *result);
      else
        rewriter.eraseOp(op);
      return success();
    };
    if constexpr (std::is_same_v<Op, LoadOp>) {
      rowCopy &= !op.getIsVolatile();
      if (!singleAiv) {
        int64_t width = rowCopy ? run : 1;
        if (auto matrix = planMatrixLoad(op, access, compileOn91095, width))
          return finish(emitMatrixLoad(op, adaptor, facts, access, *matrix,
                                       width, compileOn91095, rewriter));
      }
    }
    if (rowCopy &&
        (!canIndirect ||
         reachesTemplateThreshold(info.offsets, tile.getElementType(), run)))
      return finish(emitSlices(op, adaptor, facts, access, tile.getRank() - 1,
                               run, 1, SliceKind::Vector, rewriter));
    // A predicate that is invariant along an outer axis can guard a
    // strided slice, even when it varies along the contiguous inner axis.
    // Leave row-invariant masks to the profitability decision above. Only
    // known positive strides can describe a column copy.
    // Buffer-based targets cannot safely lower these column copies; use
    // guarded lanes there and keep this path on RegBase.
    bool canSlice = compileOn91095 && access.residual && !rowMask && tile &&
                    !tile.getElementType().isInteger(1) &&
                    op.getBoundaryCheck().empty() && info.hasScalarBase();
    if constexpr (std::is_same_v<Op, LoadOp>)
      canSlice &= !facts.volatileLoads.contains(op);
    if (canSlice) {
      const auto &axes = info.offsets.axes;
      const auto &invariant = access.invariantAxes;
      for (unsigned axis = 0; axis < invariant.size(); ++axis) {
        if (!invariant[axis] || tile.getDimSize(axis) <= 1 ||
            axes[axis].kind == ptr::AxisKind::Unknown)
          continue;
        auto stride = getConstantIntValue(axes[axis].stride);
        if (stride && *stride > 0)
          return finish(emitSlices(op, adaptor, facts, access, axis,
                                   tile.getDimSize(axis), *stride,
                                   SliceKind::Vector, rewriter));
      }
    }
    if (canIndirect)
      return emitIndirectTemplate(op, adaptor, info,
                                  facts.volatileLoads.contains(op), rewriter);

    return emitUnstructured(op, adaptor, facts, access, templates, rewriter);
  }

  const AccessFacts &facts;
  bool compileOn91095;
  bool templates;
  bool singleAiv;
};

} // namespace

void populateAccessPatterns(RewritePatternSet &patterns,
                            const TypeConverter &converter,
                            const AccessFacts &facts, bool compileOn91095,
                            triton::ascend::CompileMode mode, bool singleAiv) {
  patterns.add<LowerAccess<LoadOp>, LowerAccess<StoreOp>,
               LowerAccess<AtomicRMWOp>, LowerAccess<AtomicCASOp>>(
      converter, patterns.getContext(), facts, compileOn91095, mode, singleAiv);
}

} // namespace mlir::triton::memory_access
