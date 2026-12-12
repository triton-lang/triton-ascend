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

#include "TritonMemoryAccess/Conversion/MemoryPointer.h"
#include "TritonMemoryAccess/Transforms/MemoryPostprocess.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "Utils/InterleaveOptimization.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SmallPtrSet.h"

#define DEBUG_TYPE "triton-to-linalg"

using namespace mlir;
using namespace triton;

// Recomputes the result layouts of subviews whose source descriptor has been
// rebased. A memref.subview result layout is derived from both its mixed
// offsets/strides and its source layout. For example, changing the source from
// `memref<32xf32, strided<[1], offset: ?>>` to the equivalent rebased
// `memref<32xf32, strided<[1]>>` changes a zero-offset subview result from a
// dynamic offset to offset zero. Merely changing the source SSA value leaves
// the old result type behind and makes SubViewOp verification fail.
//
// Subviews may be chained, so every updated result becomes a new worklist
// source. Rank-reduced subviews retain their existing result shape while their
// layout is inferred again from the rebased source.
static LogicalResult propagateRebasedSubviewTypes(Value rebasedSource,
                                                  IRRewriter &rewriter) {
  SmallVector<Value> sources{rebasedSource};
  llvm::SmallPtrSet<Operation *, 8> visited;

  while (!sources.empty()) {
    Value source = sources.pop_back_val();
    for (Operation *user : source.getUsers()) {
      auto subview = dyn_cast<memref::SubViewOp>(user);
      if (!subview || !visited.insert(user).second)
        continue;

      auto sourceType = dyn_cast<MemRefType>(subview.getSource().getType());
      auto oldResultType = dyn_cast<MemRefType>(subview.getResult().getType());
      if (!sourceType || !oldResultType)
        return failure();

      Type inferredType;
      if (sourceType.getRank() == oldResultType.getRank()) {
        inferredType = memref::SubViewOp::inferResultType(
            sourceType, subview.getMixedOffsets(), subview.getMixedSizes(),
            subview.getMixedStrides());
      } else {
        inferredType = memref::SubViewOp::inferRankReducedResultType(
            oldResultType.getShape(), sourceType, subview.getMixedOffsets(),
            subview.getMixedSizes(), subview.getMixedStrides());
      }

      auto inferredMemRefType = dyn_cast<MemRefType>(inferredType);
      if (!inferredMemRefType)
        return failure();
      if (inferredMemRefType != oldResultType) {
        rewriter.modifyOpInPlace(
            subview, [&] { subview.getResult().setType(inferredMemRefType); });
      }
      sources.push_back(subview.getResult());
    }
  }
  return success();
}

// Returns true when rebasing a descriptor would change a type owned by a
// different operation. A subview chain ending in direct memref loads/stores is
// local to this rewrite. Calls, returns, SCF/CFG boundaries, and every other
// user retain their existing descriptor layout and therefore stop rebasing.
static bool reachesLayoutSensitiveBoundary(Value root) {
  SmallVector<Value> worklist{root};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (auto subview = dyn_cast<memref::SubViewOp>(user)) {
        if (subview.getSource() == value) {
          worklist.push_back(subview.getResult());
          continue;
        }
      }
      if (auto load = dyn_cast<memref::LoadOp>(user)) {
        if (load.getMemRef() == value)
          continue;
      }
      if (auto store = dyn_cast<memref::StoreOp>(user)) {
        if (store.getMemRef() == value)
          continue;
      }
      return true;
    }
  }
  return false;
}
// Version only the small, bufferized row-copy loops emitted for mixed-axis
// loads. The column extent is shared by every row: checking it once outside
// the loop lets full tiles recover a static copy while tails keep their mask.
// Run after memory conversion so both branches use the same outer allocation.
static void specializeFullRowCopies(ModuleOp moduleOp) {
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp loop) {
    if (loop->hasAttr("ExtractedLoadOrStore") &&
        loop->hasAttr("hivm.parallel_loop") && loop.getNumResults() == 0)
      loops.push_back(loop);
  });
  IRRewriter rewriter(moduleOp.getContext());
  for (scf::ForOp loop : loops) {
    // Allow one conditional padding fill, checked against the copied row
    // below. Other nested control flow, allocations and accesses stay intact.
    memref::CopyOp copy;
    scf::IfOp padding;
    bool supported = true;
    unsigned numOps = 0;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (++numOps > 32) {
        supported = false;
        break;
      }
      if (auto candidate = dyn_cast<scf::IfOp>(op)) {
        if (padding || candidate.getNumResults() != 0 ||
            !candidate.getElseRegion().empty()) {
          supported = false;
          break;
        }
        padding = candidate;
      } else if (op.getNumRegions() != 0) {
        supported = false;
        break;
      } else if (auto candidate = dyn_cast<memref::CopyOp>(op)) {
        if (copy) {
          supported = false;
          break;
        }
        copy = candidate;
      } else if (!isMemoryEffectFree(&op)) {
        supported = false;
        break;
      }
    }
    if (!supported || !copy)
      continue;

    auto src = copy.getSource().getDefiningOp<memref::SubViewOp>();
    auto dst = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    if (!src || !dst || src.getSourceType().getRank() != 2 ||
        dst.getSourceType().getRank() != 2 || src.getType().getRank() != 2 ||
        dst.getType().getRank() != 2)
      continue;
    auto shape = src.getSourceType().getShape();
    if (shape[0] != 1 || ShapedType::isDynamic(shape[1]) || shape[1] <= 1 ||
        dst.getSourceType().getShape() != shape)
      continue;
    int64_t width = shape[1];
    auto isZero = [](OpFoldResult v) { return isConstantIntValue(v, 0); };
    auto isOne = [](OpFoldResult v) { return isConstantIntValue(v, 1); };
    auto isRowPrefix = [&](memref::SubViewOp view) {
      auto [strides, offset] = view.getSourceType().getStridesAndOffset();
      return strides.back() == 1 &&
             llvm::all_of(view.getMixedOffsets(), isZero) &&
             llvm::all_of(view.getMixedStrides(), isOne) &&
             isOne(view.getMixedSizes()[0]);
    };
    if (!isRowPrefix(src) || !isRowPrefix(dst) ||
        src.getMixedSizes()[1] != dst.getMixedSizes()[1])
      continue;
    auto extent = dyn_cast<Value>(src.getMixedSizes()[1]);
    if (!extent || !loop.isDefinedOutsideOfLoop(extent))
      continue;

    // Require the existing load buffer and its exact row slice. This excludes
    // stores and avoids moving/duplicating a per-row allocation into a branch.
    auto row = dst.getSource().getDefiningOp<memref::SubViewOp>();
    auto source = src.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    if (!row || !source || row.getSourceType().getRank() != 2 ||
        !row.getSource().getDefiningOp<memref::AllocOp>() ||
        !loop.isDefinedOutsideOfLoop(row.getSource()) ||
        !loop.isDefinedOutsideOfLoop(source.getSource()) ||
        row.getMixedOffsets()[0] != OpFoldResult(loop.getInductionVar()) ||
        !isZero(row.getMixedOffsets()[1]) ||
        !llvm::all_of(row.getMixedStrides(), isOne) ||
        !isOne(row.getMixedSizes()[0]) ||
        !isConstantIntValue(row.getMixedSizes()[1], width))
      continue;

    if (padding) {
      auto condition = padding.getCondition().getDefiningOp<arith::CmpIOp>();
      auto body = padding.thenBlock()->without_terminator();
      if (!condition || condition.getPredicate() != arith::CmpIPredicate::slt ||
          condition.getLhs() != extent ||
          !isConstantIntValue(condition.getRhs(), width) ||
          !llvm::hasSingleElement(body))
        continue;
      auto fill = dyn_cast<linalg::FillOp>(*body.begin());
      if (!fill || fill.getNumResults() != 0 ||
          fill.getOutputs().front() != row.getResult())
        continue;
    }

    rewriter.setInsertionPoint(loop);
    Location loc = copy.getLoc();
    Value fullWidth = rewriter.create<arith::ConstantIndexOp>(loc, width);
    Value full = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                extent, fullWidth);
    auto branch =
        rewriter.create<scf::IfOp>(loc, full, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(branch.thenBlock());
    IRMapping mapping;
    auto fastLoop = cast<scf::ForOp>(rewriter.clone(*loop, mapping));
    // extent == width makes the recognized extent < width padding inactive.
    // Keep the original padding and its value unchanged in the tail loop.
    if (padding)
      rewriter.eraseOp(*fastLoop.getBody()->getOps<scf::IfOp>().begin());
    auto fastCopy = *fastLoop.getBody()->getOps<memref::CopyOp>().begin();
    // Under extent == width the two zero-offset subviews are the complete
    // static rows. Bypass them explicitly; no branch-sensitive folding needed.
    fastCopy->setOperand(0, mapping.lookupOrDefault(src.getSource()));
    fastCopy->setOperand(1, mapping.lookupOrDefault(dst.getSource()));
    loop->moveBefore(branch.elseBlock()->getTerminator());
    // The A5 backend must be able to specialize the full-width library call
    // independently of the dynamic tail call that shares its callee.
    moduleOp->setAttr("tt.full_row_copy", rewriter.getUnitAttr());
  }
}

// Rebase pointer-cast views and propagate layout changes through subviews.
// ScalarPointerCarrier must survive until this step, unlike the descriptor
// handoff retired at the memory-conversion boundary.
static LogicalResult finalizePointerCasts(ModuleOp moduleOp) {
  // Calculate size of PointerCastOp precisely
  SmallVector<hivm::PointerCastOp> castOps;

  moduleOp.walk([&](hivm::PointerCastOp op) { castOps.push_back(op); });

  for (auto op : castOps) {
    SmallVector<memref::ReinterpretCastOp> reinterpretCastOps;
    for (Operation *user : op->getUsers()) {
      if (auto reinterpretCast = dyn_cast<memref::ReinterpretCastOp>(user))
        reinterpretCastOps.push_back(reinterpretCast);
    }
    if (reinterpretCastOps.empty())
      continue;

    bool isScalarPointerCarrier = op->hasAttr(kScalarPointerCarrierAttr);
    IRRewriter rewriter(moduleOp.getContext());
    rewriter.setInsertionPointAfter(op);
    Value addr = op.getAddrs()[0];
    auto castType = cast<MemRefType>(op.getResult().getType());
    auto elementType = castType.getElementType();

    for (memref::ReinterpretCastOp reinterpretCastOp : reinterpretCastOps) {
      auto sizes = reinterpretCastOp.getStaticSizes();
      auto staticStrides = reinterpretCastOp.getStaticStrides();
      auto strides = reinterpretCastOp.getStrides();
      if (reinterpretCastOp.getStaticOffsets().size() != 1) {
        reinterpretCastOp->emitError(
            "IntToPtrOp must converted to PointerCastOp of "
            "memref<?xdtype> type");
        return failure();
      }
      rewriter.setInsertionPoint(reinterpretCastOp);
      Location loc = reinterpretCastOp.getLoc();
      OpFoldResult zero = rewriter.getIndexAttr(0);
      OpFoldResult one = rewriter.getIndexAttr(1);
      OpFoldResult minimumReach = zero, maximumReach = zero;
      bool keepLayout =
          isScalarPointerCarrier &&
          reachesLayoutSensitiveBoundary(reinterpretCastOp.getResult());
      Value dynamicSize;
      if (isScalarPointerCarrier) {
        // A view reaches sum(min(0, (size - 1) * stride)) through
        // sum(max(0, (size - 1) * stride)), inclusive. Summing each axis
        // preserves multidimensional, zero and negative stride layouts.
        // Custom memory operations can keep source dimensions dynamic.
        for (auto [size, stride] :
             llvm::zip_equal(reinterpretCastOp.getConstifiedMixedSizes(),
                             reinterpretCastOp.getMixedStrides())) {
          OpFoldResult lastIndex = subOpFoldResult(size, one, loc, rewriter);
          OpFoldResult extent = mulOpFoldResult(
              lastIndex, stride, loc, rewriter, rewriter.getIndexType());
          if (!keepLayout)
            minimumReach = addOpFoldResult(
                minimumReach, minOpFoldResult(zero, extent, loc, rewriter), loc,
                rewriter);
          maximumReach = addOpFoldResult(
              maximumReach, maxOpFoldResult(zero, extent, loc, rewriter), loc,
              rewriter);
        }
        if (!keepLayout) {
          OpFoldResult span = addOpFoldResult(
              subOpFoldResult(maximumReach, minimumReach, loc, rewriter), one,
              loc, rewriter);
          dynamicSize = getValueOrCreateConstantIndexOp(rewriter, loc, span);
        }
      } else {
        int64_t castOpSize = 0;
        SmallVector<int64_t> dynamicSizes;
        for (const auto &[size, stride] :
             llvm::zip_equal(sizes, staticStrides)) {
          assert(!ShapedType::isDynamic(size));
          if (ShapedType::isDynamic(stride))
            dynamicSizes.push_back(size);
          else
            castOpSize = size * stride;
        }
        dynamicSize = rewriter.create<arith::ConstantIndexOp>(loc, castOpSize);
        for (const auto &[size, stride] :
             llvm::zip_equal(dynamicSizes, strides)) {
          Value axisSize = rewriter.create<arith::ConstantIndexOp>(loc, size);
          axisSize = rewriter.create<arith::MulIOp>(loc, stride, axisSize);
          dynamicSize =
              rewriter.create<arith::AddIOp>(loc, dynamicSize, axisSize);
        }
      }
      auto staticOffset = reinterpretCastOp.getStaticOffsets()[0];
      auto materializeOffset = [&](Type targetType) -> Value {
        if (ShapedType::isDynamic(staticOffset)) {
          Value offset = reinterpretCastOp.getOffsets()[0];
          if (offset.getType() != targetType)
            offset = rewriter.create<arith::IndexCastOp>(op.getLoc(),
                                                         targetType, offset);
          return offset;
        }
        if (targetType.isIndex())
          return rewriter.create<arith::ConstantIndexOp>(op.getLoc(),
                                                         staticOffset);
        return rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getIntegerAttr(targetType, staticOffset));
      };

      auto memrefType = MemRefType::get({ShapedType::kDynamic}, elementType,
                                        MemRefLayoutAttrInterface{},
                                        castType.getMemorySpace());
      auto createPointerCast = [&](Value address, Value capacity) {
        auto cast = rewriter.create<hivm::PointerCastOp>(
            op.getLoc(), memrefType, address, capacity);
        auto mark =
            rewriter.create<annotation::MarkOp>(op.getLoc(), cast.getResult());
        mark->setAttr(hivm::AddressSpaceAttr::getMnemonic(),
                      {hivm::AddressSpaceAttr::get(rewriter.getContext(),
                                                   hivm::AddressSpace::GM)});
        return cast;
      };

      if (!isScalarPointerCarrier) {
        // Preserve main-dev behavior for ordinary PointerCast operations. The
        // provenance-gated branches below exist specifically for scalar
        // pointer carriers introduced by this conversion pipeline.
        Value offsetValue = materializeOffset(addr.getType());
        Value elementTypeSize;
        if (auto intType = dyn_cast<IntegerType>(elementType)) {
          elementTypeSize = rewriter.create<arith::ConstantOp>(
              op.getLoc(),
              rewriter.getIntegerAttr(addr.getType(), intType.getWidth() / 8));
        } else if (auto floatType = dyn_cast<FloatType>(elementType)) {
          elementTypeSize = rewriter.create<arith::ConstantOp>(
              op.getLoc(), rewriter.getIntegerAttr(addr.getType(),
                                                   floatType.getWidth() / 8));
        } else {
          llvm_unreachable("Cannot get memory size");
        }
        offsetValue = rewriter.create<arith::MulIOp>(op.getLoc(), offsetValue,
                                                     elementTypeSize);
        Value realAddr =
            rewriter.create<arith::AddIOp>(op.getLoc(), addr, offsetValue);
        auto newCastOp = createPointerCast(realAddr, dynamicSize);

        auto oldResultType =
            cast<MemRefType>(reinterpretCastOp.getResult().getType());
        MemRefType newResultType = oldResultType;
        if (auto stridedLayout =
                dyn_cast<StridedLayoutAttr>(oldResultType.getLayout())) {
          if (!ShapedType::isDynamic(stridedLayout.getOffset())) {
            auto newLayout =
                StridedLayoutAttr::get(rewriter.getContext(), /*offset=*/0,
                                       stridedLayout.getStrides());
            newResultType = MemRefType::get(
                oldResultType.getShape(), oldResultType.getElementType(),
                newLayout, oldResultType.getMemorySpace());
          }
        }
        rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
            reinterpretCastOp, newResultType, newCastOp, ValueRange({}),
            reinterpretCastOp.getSizes(), reinterpretCastOp.getStrides(),
            SmallVector<int64_t>({0}), reinterpretCastOp.getStaticSizes(),
            reinterpretCastOp.getStaticStrides());
        continue;
      }

      if (keepLayout) {
        // Keep the original offset and result type at externally typed
        // boundaries. The replacement PointerCast still starts at the old
        // address, so its capacity must include the leading view displacement.
        OpFoldResult end = addOpFoldResult(
            reinterpretCastOp.getConstifiedMixedOffset(), maximumReach, loc,
            rewriter, rewriter.getIndexType());
        end = addOpFoldResult(end, one, loc, rewriter);
        Value pointerCapacity = getValueOrCreateConstantIndexOp(
            rewriter, loc, maxOpFoldResult(zero, end, loc, rewriter));
        auto newCastOp = createPointerCast(addr, pointerCapacity);
        rewriter.modifyOpInPlace(reinterpretCastOp, [&] {
          reinterpretCastOp.getSourceMutable().assign(newCastOp.getResult());
        });
        continue;
      }

      OpFoldResult firstElement =
          addOpFoldResult(reinterpretCastOp.getConstifiedMixedOffset(),
                          minimumReach, loc, rewriter, rewriter.getIndexType());
      Value offsetValue =
          getValueOrCreateConstantIndexOp(rewriter, loc, firstElement);
      if (offsetValue.getType() != addr.getType())
        offsetValue = rewriter.create<arith::IndexCastOp>(loc, addr.getType(),
                                                          offsetValue);
      OpFoldResult rebasedOffset =
          subOpFoldResult(zero, minimumReach, loc, rewriter);
      Value elementTypeSize;
      if (auto intType = dyn_cast<IntegerType>(elementType)) {
        elementTypeSize = rewriter.create<arith::ConstantOp>(
            op.getLoc(),
            rewriter.getIntegerAttr(addr.getType(), intType.getWidth() / 8));
      } else if (auto floatType = dyn_cast<FloatType>(elementType)) {
        elementTypeSize = rewriter.create<arith::ConstantOp>(
            op.getLoc(),
            rewriter.getIntegerAttr(addr.getType(), floatType.getWidth() / 8));
      } else {
        llvm_unreachable("Cannot get memory size");
      }
      offsetValue = rewriter.create<arith::MulIOp>(op.getLoc(), offsetValue,
                                                   elementTypeSize);
      Value realAddr =
          rewriter.create<arith::AddIOp>(op.getLoc(), addr, offsetValue);
      auto newCastOp = createPointerCast(realAddr, dynamicSize);
      // The new allocation starts at the lowest addressed element. A
      // reverse view retains a positive origin within that allocation.
      auto oldResultType =
          cast<MemRefType>(reinterpretCastOp.getResult().getType());
      SmallVector<int64_t> rebasedStrides(
          oldResultType.getStridesAndOffset().first);
      auto rebasedResultType = MemRefType::get(
          oldResultType.getShape(), oldResultType.getElementType(),
          StridedLayoutAttr::get(
              oldResultType.getContext(),
              getConstantIntValue(rebasedOffset).value_or(ShapedType::kDynamic),
              rebasedStrides),
          oldResultType.getMemorySpace());

      // Keep the old result and replacement types equal while RAUW updates all
      // users to the rebased descriptor type.
      rewriter.modifyOpInPlace(reinterpretCastOp, [&] {
        reinterpretCastOp.getResult().setType(rebasedResultType);
      });
      auto rebasedReinterpretCast =
          rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
              reinterpretCastOp, rebasedResultType, newCastOp, rebasedOffset,
              reinterpretCastOp.getMixedSizes(),
              reinterpretCastOp.getMixedStrides());
      if (failed(propagateRebasedSubviewTypes(
              rebasedReinterpretCast.getResult(), rewriter))) {
        rebasedReinterpretCast.emitError(
            "failed to propagate rebased layout through subview users");
        return failure();
      }
    }
    if (op->use_empty())
      rewriter.eraseOp(op);
  }

  // ScalarPointerCarrier is a pass-local provenance marker. Keep it through
  // PointerCast post-processing so only known scalar-address carriers use the
  // new layout path. A carrier that is consumed directly (without an
  // intermediate reinterpret_cast) is not rebuilt by the loop above, so give
  // that remaining GM pointer the same address-space annotation before the
  // provenance marker is removed.
  moduleOp.walk([](hivm::PointerCastOp pointerCast) {
    if (!pointerCast->hasAttr(kScalarPointerCarrierAttr))
      return;
    OpBuilder builder(pointerCast);
    builder.setInsertionPointAfter(pointerCast);
    auto mark = builder.create<annotation::MarkOp>(pointerCast.getLoc(),
                                                   pointerCast.getResult());
    mark->setAttr(hivm::AddressSpaceAttr::getMnemonic(),
                  {hivm::AddressSpaceAttr::get(pointerCast.getContext(),
                                               hivm::AddressSpace::GM)});
    pointerCast->removeAttr(kScalarPointerCarrierAttr);
  });
  return success();
}

// Inspect the finalized destination views for the existing interleave paths.
static void optimizeInterleavedStores(ModuleOp moduleOp) {
  // Try interleave optimization
  llvm::DenseMap<BlockArgument, SmallVector<Operation *>> interleaveCandidate;
  llvm::DenseMap<BlockArgument, SmallVector<Operation *>>
      interleaveCandidateWithMask;
  moduleOp.walk([&](bufferization::MaterializeInDestinationOp materializeOp) {
    if (auto reinterpretCastOp =
            materializeOp.getDest()
                .getDefiningOp<memref::ReinterpretCastOp>()) {
      if (llvm::isa<BlockArgument>(reinterpretCastOp.getSource()) &&
          reinterpretCastOp.getStaticStrides().back() == 2) {
        interleaveCandidate[llvm::cast<BlockArgument>(
                                reinterpretCastOp.getSource())]
            .push_back(materializeOp);
      }
    }

    // Difference is that converted op chain of store with mask has
    // `memref::SubViewOp`
    if (auto subviewOp =
            materializeOp.getDest().getDefiningOp<memref::SubViewOp>()) {
      if (!llvm::isa<tensor::ExtractSliceOp>(
              materializeOp.getSource().getDefiningOp()))
        return WalkResult::advance();

      if (auto reinterpretCastOp =
              subviewOp.getSource()
                  .getDefiningOp<memref::ReinterpretCastOp>()) {
        if (llvm::isa<BlockArgument>(reinterpretCastOp.getSource()) &&
            reinterpretCastOp.getStaticStrides().back() == 2) {
          interleaveCandidateWithMask[llvm::cast<BlockArgument>(
                                          reinterpretCastOp.getSource())]
              .push_back(materializeOp);
        }
      }
    }

    return WalkResult::advance();
  });

  for (auto [blockArg, materializeVec] : interleaveCandidate) {
    // Just enable optimization where exists double materializeOp with same
    // block argument destination.
    // Merging stores must preserve the condition under which each executes.
    if (materializeVec.size() != 2 ||
        materializeVec[0]->getBlock() != materializeVec[1]->getBlock())
      continue;
    auto result = InterleaveStatusOptimization(materializeVec);
  }

  for (auto [blockArg, materializeVec] : interleaveCandidateWithMask) {
    if (materializeVec.size() != 2 ||
        materializeVec[0]->getBlock() != materializeVec[1]->getBlock())
      continue;
    auto result = InterleaveStatusWithMaskOptimization(materializeVec);
  }
}

void memory_access::optimizeMemoryCopies(ModuleOp module) {
  optimizeDiscreteDeinterleavedLoads(module);
  specializeFullRowCopies(module);
}

LogicalResult memory_access::finalizeMemoryViews(ModuleOp module) {
  if (failed(finalizePointerCasts(module)))
    return failure();
  optimizeInterleavedStores(module);
  return success();
}
