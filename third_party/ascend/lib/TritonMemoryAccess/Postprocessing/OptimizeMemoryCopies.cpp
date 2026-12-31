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

#include "TritonMemoryAccess/Analysis/AccessLayout.h"
#include "TritonMemoryAccess/Postprocessing/MemoryPostprocess.h"
#include "Utils/InterleaveOptimization.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::triton::memory_access {

// Version only the small, bufferized row-copy loops emitted for mixed-axis
// loads. The column extent is shared by every row: checking it once outside
// the loop lets full tiles recover a static copy while tails keep their mask.
// Run after memory conversion so both branches use the same outer allocation.
void optimizeLoadCopies(ModuleOp moduleOp) {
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

// The two narrow stores may alias each other even when each one has a
// disjoint layout. Check the full view that the rewrite will construct,
// including when a mask selects only a subview of it.
static bool canMergeInterleavedStores(ArrayRef<Operation *> stores) {
  if (stores.size() != 2 || stores[0]->getBlock() != stores[1]->getBlock() ||
      stores[0]->getDiscardableAttrDictionary() !=
          stores[1]->getDiscardableAttrDictionary())
    return false;

  // Both rewrites insert at the second store, where both sets of offsets
  // dominate. Only sink the first store past pure operations.
  for (Operation *op = stores[0]->getNextNode(); op != stores[1];
       op = op->getNextNode())
    if (!op || !isPure(op))
      return false;

  // Both rewrites also require equal sizes and strides on the second view.
  Value dest =
      cast<bufferization::MaterializeInDestinationOp>(stores[0]).getDest();
  if (auto subview = dest.getDefiningOp<memref::SubViewOp>())
    dest = subview.getSource();
  auto view = dest.getDefiningOp<memref::ReinterpretCastOp>();
  return hasDisjointLanes(view.getType().getShape(),
                          view.getConstifiedMixedStrides(), /*laneWidth=*/2);
}

// Inspect the finalized destination views for the existing interleave paths.
void optimizeInterleavedStores(ModuleOp moduleOp) {
  llvm::DenseMap<BlockArgument, SmallVector<Operation *>> interleaveCandidate;
  llvm::DenseMap<BlockArgument, SmallVector<Operation *>>
      interleaveCandidateWithMask;
  moduleOp.walk([&](bufferization::MaterializeInDestinationOp store) {
    Value dest = store.getDest();
    auto subview = dest.getDefiningOp<memref::SubViewOp>();
    if (subview) {
      if (!store.getSource().getDefiningOp<tensor::ExtractSliceOp>())
        return;
      dest = subview.getSource();
    }
    auto view = dest.getDefiningOp<memref::ReinterpretCastOp>();
    if (!view || view.getStaticStrides().empty() ||
        view.getStaticStrides().back() != 2)
      return;
    if (auto base = dyn_cast<BlockArgument>(view.getSource())) {
      auto &candidates =
          subview ? interleaveCandidateWithMask : interleaveCandidate;
      candidates[base].push_back(store);
    }
  });

  for (auto &entry : interleaveCandidate)
    if (canMergeInterleavedStores(entry.second))
      (void)InterleaveStatusOptimization(entry.second);

  for (auto &entry : interleaveCandidateWithMask)
    if (canMergeInterleavedStores(entry.second))
      (void)InterleaveStatusWithMaskOptimization(entry.second);
}

} // namespace mlir::triton::memory_access
