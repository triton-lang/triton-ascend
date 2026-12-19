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

#include "MemoryPreparation.h"
#include "TritonControlFlowOpt/ControlFlowRewrite.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include <optional>

namespace {
using namespace mlir;
using namespace triton;

// Only signed comparisons against the same fixed, zero-based range are
// accepted. Preserve the original bound's integer semantics, including
// negative values; MaskState clamps the eventual access extent.
static OpFoldResult getPrefixBound(Value mask, Value range) {
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      cmp.getLhs() != range)
    return {};
  if (auto splat = cmp.getRhs().getDefiningOp<triton::SplatOp>())
    return splat.getSrc();
  if (auto constant = cmp.getRhs().getDefiningOp<arith::ConstantOp>()) {
    auto dense = dyn_cast<DenseIntElementsAttr>(constant.getValue());
    if (dense && dense.isSplat())
      return IntegerAttr::get(dense.getElementType(),
                              dense.getSplatValue<APInt>());
  }
  return {};
}

// (lane < bound) & (lane < limit) == lane < min(bound, limit).
// Carry the exact scalar boundary instead of a tensor<i1>. This retains the
// history even when limits grow again, and lets the existing range lowering
// keep using subview/copy. Do not change CFO-owned descriptor signatures.
struct CanonicalizeLoopPrefixMask : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    if (loop->hasAttr(triton::controlflow::kPointerDescriptorBoundaryAttr))
      return failure();

    std::optional<unsigned> maskSlot;
    for (auto [slot, init] : llvm::enumerate(loop.getInitArgs())) {
      auto type = dyn_cast<RankedTensorType>(init.getType());
      if (!type || !type.getElementType().isInteger(1))
        continue;
      if (maskSlot || type.getRank() != 1 || !type.hasStaticShape())
        return failure();
      maskSlot = slot;
    }
    if (!maskSlot)
      return failure();

    unsigned slot = *maskSlot;
    auto iterMask = loop.getRegionIterArgs()[slot];
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    auto update = yield.getOperand(slot).getDefiningOp<arith::AndIOp>();
    if (!update || update->getBlock() != loop.getBody())
      return failure();
    Value condition;
    if (update.getLhs() == iterMask)
      condition = update.getRhs();
    else if (update.getRhs() == iterMask)
      condition = update.getLhs();
    else
      return failure();

    auto cmp = condition.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return failure();
    auto range = cmp.getLhs().getDefiningOp<triton::MakeRangeOp>();
    auto maskType = cast<RankedTensorType>(iterMask.getType());
    if (!range || range.getStart() != 0 || range.getEnd() <= 0 ||
        range.getEnd() != maskType.getDimSize(0) ||
        !loop.isDefinedOutsideOfLoop(range.getResult()))
      return failure();
    OpFoldResult limit = getPrefixBound(condition, range);
    if (!limit)
      return failure();

    Value init = loop.getInitArgs()[slot];
    OpFoldResult initialBound = getPrefixBound(init, range);
    if (!initialBound) {
      auto constant = init.getDefiningOp<arith::ConstantOp>();
      auto dense = constant
                       ? dyn_cast<DenseIntElementsAttr>(constant.getValue())
                       : DenseIntElementsAttr();
      if (!dense || !dense.isSplat())
        return failure();
      initialBound = rewriter.getI32IntegerAttr(
          dense.getSplatValue<APInt>().isZero() ? 0 : range.getEnd());
    }

    IRMapping mapping;
    auto materializeBound = [&](OpFoldResult bound) -> Value {
      if (auto value = dyn_cast<Value>(bound))
        return mapping.lookupOrDefault(value);
      return rewriter.create<arith::ConstantOp>(
          loop.getLoc(), cast<IntegerAttr>(cast<Attribute>(bound)));
    };
    auto makeMask = [&](Value bound) -> Value {
      auto splat = rewriter.create<triton::SplatOp>(loop.getLoc(),
                                                    range.getType(), bound);
      return rewriter.create<arith::CmpIOp>(
          loop.getLoc(), arith::CmpIPredicate::slt, range.getResult(), splat);
    };

    SmallVector<Value> inits(loop.getInitArgs());
    inits[slot] = materializeBound(initialBound);
    auto newLoop = rewriter.create<scf::ForOp>(
        loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(),
        loop.getStep(), inits);
    newLoop->setAttrs(loop->getAttrs());
    if (!newLoop.getBody()->empty())
      rewriter.eraseOp(newLoop.getBody()->getTerminator());
    rewriter.setInsertionPointToStart(newLoop.getBody());
    mapping.map(loop.getInductionVar(), newLoop.getInductionVar());
    for (auto [index, argument] : llvm::enumerate(loop.getRegionIterArgs())) {
      Value replacement = newLoop.getRegionIterArgs()[index];
      if (index == slot)
        replacement = makeMask(replacement);
      mapping.map(argument, replacement);
    }

    Value nextBound;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (&op == update.getOperation()) {
        nextBound = rewriter.create<arith::MinSIOp>(
            update.getLoc(), newLoop.getRegionIterArgs()[slot],
            materializeBound(limit));
        mapping.map(update.getResult(), makeMask(nextBound));
      } else {
        rewriter.clone(op, mapping);
      }
    }
    SmallVector<Value> yielded;
    for (auto [index, value] : llvm::enumerate(yield.getOperands()))
      yielded.push_back(index == slot ? nextBound
                                      : mapping.lookupOrDefault(value));
    rewriter.create<scf::YieldOp>(yield.getLoc(), yielded);

    rewriter.setInsertionPointAfter(newLoop);
    SmallVector<Value> results(newLoop.getResults());
    // Reconstruct the initial mask too when the loop executes zero times.
    results[slot] = makeMask(results[slot]);
    rewriter.replaceOp(loop, results);
    return success();
  }
};

class SplatCmpConverter : public OpRewritePattern<arith::CmpIOp> {
public:
  explicit SplatCmpConverter(MLIRContext *context)
      : OpRewritePattern<arith::CmpIOp>(context) {}
  using OpRewritePattern<arith::CmpIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::CmpIOp op,
                                PatternRewriter &rewriter) const override;
};

class AddPtrSplatConverter : public OpRewritePattern<triton::AddPtrOp> {
public:
  explicit AddPtrSplatConverter(MLIRContext *context)
      : OpRewritePattern<triton::AddPtrOp>(context) {}

  LogicalResult matchAndRewrite(triton::AddPtrOp op,
                                PatternRewriter &rewriter) const override;
};

// Rewrites `tt.load %bptr` whose `%bptr = tt.make_tensor_ptr ...` has all
// statically zero strides. The zero strides are the IR-level signature of a
// broadcasted tensor: every element of the loaded block refers to the same
// memory location `base`. Lower the load into a single scalar `tt.load %base`
// followed by `tt.broadcast` back to the original block shape, so downstream
// passes see only standard ops.
class ZeroStrideMakeTensorPtrConverter
    : public OpRewritePattern<triton::MakeTensorPtrOp> {
public:
  explicit ZeroStrideMakeTensorPtrConverter(MLIRContext *context)
      : OpRewritePattern<triton::MakeTensorPtrOp>(context) {}

  LogicalResult matchAndRewrite(triton::MakeTensorPtrOp op,
                                PatternRewriter &rewriter) const override;
};

class IfYieldAddHoistConverter : public OpRewritePattern<scf::IfOp> {
public:
  explicit IfYieldAddHoistConverter(MLIRContext *context)
      : OpRewritePattern<scf::IfOp>(context) {}

  LogicalResult matchAndRewrite(scf::IfOp ifOp,
                                PatternRewriter &rewriter) const override;

private:
  bool isSupportedTensorResultType(Type type) const;

  bool isDefinedOutsideIf(Value value, scf::IfOp ifOp) const;

  bool extractAddendFromAddExpr(Value maybeAddExpr, Value baseValue,
                                Value &addendOut) const;

  Value buildZeroTensorLikeType(Type laneType, Location loc,
                                PatternRewriter &rewriter) const;

  bool tryRewriteSingleLane(unsigned laneIdx, Value baseBranchYield,
                            Value addExprBranchYield, bool baseInThenBranch,
                            Type laneType, scf::IfOp ifOp,
                            PatternRewriter &rewriter,
                            SmallVectorImpl<Value> &updatedThenYieldOperands,
                            SmallVectorImpl<Value> &updatedElseYieldOperands,
                            SmallVectorImpl<Value> &hoistedBasePerLane,
                            SmallVectorImpl<bool> &laneRewrittenFlags) const;
};

// Detect when both operands of the cmpOp are triton::SplatOp. If so,
// replace the original comparison by comparing the underlying scalar values
// and then splatting (broadcasting) the scalar comparison result back to the
// original tensor shape.
// Example:
//   Input IR:
//     %splat_lhs = tt.splat %val1 : tensor<128xi32>
//     %splat_rhs = tt.splat %val2 : tensor<128xi32>
//     %cmp = arith.cmpi slt, %splat_lhs, %splat_rhs : tensor<128xi32>
//   Output IR:
//     %cmp_scalar = arith.cmpi slt, %val1, %val2
//     %splat_cmp = tt.splat %cmp_scalar : tensor<128xi1>
LogicalResult
SplatCmpConverter::matchAndRewrite(arith::CmpIOp cmpOp,
                                   PatternRewriter &rewriter) const {
  auto lhs = cmpOp.getLhs();
  auto rhs = cmpOp.getRhs();
  auto lhsSplatOp = lhs.getDefiningOp<triton::SplatOp>();
  auto rhsSplatOp = rhs.getDefiningOp<triton::SplatOp>();
  if (!lhsSplatOp || !rhsSplatOp) {
    return failure();
  }
  auto lhsSrc = lhsSplatOp.getSrc();
  auto rhsSrc = rhsSplatOp.getSrc();
  auto newCmpOp = rewriter.create<arith::CmpIOp>(
      cmpOp.getLoc(), cmpOp.getPredicate(), lhsSrc, rhsSrc);
  auto cmpType = dyn_cast<RankedTensorType>(cmpOp.getType());
  if (!cmpType) {
    return failure();
  }
  auto splatType =
      RankedTensorType::get(cmpType.getShape(), newCmpOp.getType());
  auto splatOp = rewriter.create<triton::SplatOp>(cmpOp.getLoc(), splatType,
                                                  newCmpOp.getResult());
  rewriter.replaceOp(cmpOp, splatOp.getResult());
  return success();
}

// Convert AddPtr when ptr is produced by tt.splat and offset is produced by
// tt.broadcast of a smaller-shaped value. Transformation:
//   %ptr_splat = tt.splat %ptr_src : tensor<Large x !tt.ptr<...>>
//   %offset_b = tt.broadcast %offset_src : tensor<Large x i32>
//   %res = tt.addptr %ptr_splat, %offset_b
// =>
//   %ptr_small_splat = tt.splat %ptr_src : tensor<Small x !tt.ptr<...>>
//   %add_small = tt.addptr %ptr_small_splat, %offset_src
//   %res = tt.broadcast %add_small : tensor<Large x !tt.ptr<...>>
LogicalResult
AddPtrSplatConverter::matchAndRewrite(triton::AddPtrOp addPtrOp,
                                      PatternRewriter &rewriter) const {
  // Match ptr produced by splat
  auto ptr = addPtrOp.getPtr();
  auto ptrSplatOp = ptr.getDefiningOp<triton::SplatOp>();
  if (!ptrSplatOp)
    return failure();

  // Match offset produced by broadcast
  auto offset = addPtrOp.getOffset();
  auto offsetBroadcastOp = offset.getDefiningOp<triton::BroadcastOp>();
  if (!offsetBroadcastOp)
    return failure();

  // Extract sources
  auto ptrSrc = ptrSplatOp.getSrc();
  auto offsetSrc = offsetBroadcastOp.getSrc();

  // Types must be ranked to reason about shapes
  auto resultType = dyn_cast<RankedTensorType>(addPtrOp.getResult().getType());
  auto offsetSrcType = dyn_cast<RankedTensorType>(offsetSrc.getType());
  if (!resultType || !offsetSrcType)
    return failure();

  // If offset source already has same shape as result, nothing to do
  if (resultType.getShape() == offsetSrcType.getShape())
    return failure();

  auto loc = addPtrOp.getLoc();

  // Build pointer tensor type corresponding to offset's (smaller) shape
  // ptrSrc should be a pointer type (element type)
  auto ptrElementType = dyn_cast<triton::PointerType>(ptrSrc.getType());
  auto smallPtrTensorType =
      RankedTensorType::get(offsetSrcType.getShape(), ptrElementType);

  // Create splat of ptrSrc to the smaller shape
  auto smallPtrSplat =
      rewriter.create<triton::SplatOp>(loc, smallPtrTensorType, ptrSrc);

  // Create addptr on the smaller shape
  auto smallAdd = rewriter.create<triton::AddPtrOp>(
      loc, smallPtrTensorType, smallPtrSplat.getResult(), offsetSrc);

  // Broadcast the small add result back to the original (larger) shape
  auto broadcasted = rewriter.create<triton::BroadcastOp>(loc, resultType,
                                                          smallAdd.getResult());

  rewriter.replaceOp(addPtrOp, broadcasted.getResult());
  return success();
}

LogicalResult ZeroStrideMakeTensorPtrConverter::matchAndRewrite(
    triton::MakeTensorPtrOp op, PatternRewriter &rewriter) const {
  // Only rewrite when every stride is statically 0; any non-zero stride
  // would mean the dimension actually varies in memory and the broadcast
  // pattern doesn't apply.
  if (!llvm::all_of(op.getStrides(), [](Value stride) {
        Attribute attr;
        if (!matchPattern(stride, m_Constant(&attr)))
          return false;
        if (auto intAttr = dyn_cast<IntegerAttr>(attr))
          return intAttr.getValue() == 0;
        return false;
      })) {
    return failure();
  }

  auto isAllowedUser = [](Operation *user) {
    auto load = dyn_cast<triton::LoadOp>(user);
    return load && !load.getIsVolatile() && load.getBoundaryCheck().empty() &&
           !load.getMask();
  };
  if (!llvm::all_of(op->getUsers(), isAllowedUser))
    return failure();

  Location loc = op.getLoc();
  Value base = op.getBase();

  auto ptrType = cast<triton::PointerType>(op.getResult().getType());
  auto pointeeTensorTy = cast<RankedTensorType>(ptrType.getPointeeType());

  for (Operation *user : llvm::make_early_inc_range(op->getUsers())) {
    auto load = cast<triton::LoadOp>(user);
    rewriter.setInsertionPoint(load);
    auto scalar = rewriter.create<triton::LoadOp>(
        loc, base, /*mask=*/Value(), /*other=*/Value(), load.getCache(),
        load.getEvict(), /*isVolatile=*/false);
    scalar->setDiscardableAttrs(load->getDiscardableAttrDictionary());
    rewriter.replaceOpWithNewOp<triton::SplatOp>(load, pointeeTensorTy, scalar);
  }
  rewriter.eraseOp(op);
  return success();
}

bool IfYieldAddHoistConverter::isSupportedTensorResultType(Type type) const {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  return tensorType && !isa<triton::PointerType>(tensorType.getElementType());
}

bool IfYieldAddHoistConverter::isDefinedOutsideIf(Value value,
                                                  scf::IfOp ifOp) const {
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    Block *owner = blockArg.getOwner();
    return owner && owner->getParentOp() != ifOp.getOperation();
  }

  Operation *defOp = value.getDefiningOp();
  return defOp && !ifOp->isAncestor(defOp);
}

bool IfYieldAddHoistConverter::extractAddendFromAddExpr(
    Value maybeAddExpr, Value baseValue, Value &addendOut) const {
  if (auto addi = maybeAddExpr.getDefiningOp<arith::AddIOp>()) {
    if (addi.getLhs() == baseValue) {
      addendOut = addi.getRhs();
      return true;
    }
    if (addi.getRhs() == baseValue) {
      addendOut = addi.getLhs();
      return true;
    }
    return false;
  }

  if (auto addf = maybeAddExpr.getDefiningOp<arith::AddFOp>()) {
    if (addf.getLhs() == baseValue) {
      addendOut = addf.getRhs();
      return true;
    }
    if (addf.getRhs() == baseValue) {
      addendOut = addf.getLhs();
      return true;
    }
    return false;
  }

  return false;
}

Value IfYieldAddHoistConverter::buildZeroTensorLikeType(
    Type laneType, Location loc, PatternRewriter &rewriter) const {
  auto tensorType = dyn_cast<RankedTensorType>(laneType);
  if (!tensorType)
    return Value();

  Type elemType = tensorType.getElementType();
  Attribute zeroElemAttr;
  if (isa<FloatType>(elemType)) {
    zeroElemAttr = rewriter.getFloatAttr(elemType, 0.0);
  } else if (elemType.isIntOrIndex()) {
    zeroElemAttr = rewriter.getIntegerAttr(elemType, 0);
  } else {
    return Value();
  }

  auto zeroTensorAttr = DenseElementsAttr::get(tensorType, zeroElemAttr);
  return rewriter.create<arith::ConstantOp>(loc, laneType, zeroTensorAttr);
}

bool IfYieldAddHoistConverter::tryRewriteSingleLane(
    unsigned laneIdx, Value baseBranchYield, Value addExprBranchYield,
    bool baseInThenBranch, Type laneType, scf::IfOp ifOp,
    PatternRewriter &rewriter, SmallVectorImpl<Value> &updatedThenYieldOperands,
    SmallVectorImpl<Value> &updatedElseYieldOperands,
    SmallVectorImpl<Value> &hoistedBasePerLane,
    SmallVectorImpl<bool> &laneRewrittenFlags) const {
  if (!isDefinedOutsideIf(baseBranchYield, ifOp))
    return false;

  Value addendValue;
  if (!extractAddendFromAddExpr(addExprBranchYield, baseBranchYield,
                                addendValue))
    return false;
  if (!addendValue || addendValue.getType() != laneType)
    return false;

  Value zeroTensor = buildZeroTensorLikeType(laneType, ifOp.getLoc(), rewriter);
  if (!zeroTensor)
    return false;

  if (baseInThenBranch) {
    updatedThenYieldOperands[laneIdx] = zeroTensor;
    updatedElseYieldOperands[laneIdx] = addendValue;
  } else {
    updatedThenYieldOperands[laneIdx] = addendValue;
    updatedElseYieldOperands[laneIdx] = zeroTensor;
  }

  hoistedBasePerLane[laneIdx] = baseBranchYield;
  laneRewrittenFlags[laneIdx] = true;
  return true;
}

// scf.if lane rewrite:
// one branch yields A, the other yields A + B
// => if yields 0 / B, then outside do A + if_result
LogicalResult
IfYieldAddHoistConverter::matchAndRewrite(scf::IfOp ifOp,
                                          PatternRewriter &rewriter) const {
  if (ifOp.getNumResults() == 0) {
    return failure();
  }

  // Robust guard for malformed / emptied regions.
  Block *thenBlockPtr = ifOp.thenBlock();
  Block *elseBlockPtr = ifOp.elseBlock();
  if (!thenBlockPtr || !elseBlockPtr) {
    return failure();
  }
  if (!thenBlockPtr->mightHaveTerminator() ||
      !elseBlockPtr->mightHaveTerminator()) {
    return failure();
  }

  auto thenYieldOp = dyn_cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
  auto elseYieldOp = dyn_cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator());
  if (!thenYieldOp || !elseYieldOp) {
    return failure();
  }

  Location loc = ifOp.getLoc();
  bool anyLaneRewritten = false;

  SmallVector<Value> updatedThenYieldOperands(thenYieldOp.getOperands().begin(),
                                              thenYieldOp.getOperands().end());
  SmallVector<Value> updatedElseYieldOperands(elseYieldOp.getOperands().begin(),
                                              elseYieldOp.getOperands().end());

  // for each lane, record whether we need post-if add with baseYield
  SmallVector<Value> hoistedBasePerLane(ifOp.getNumResults(), Value());
  SmallVector<bool> laneRewrittenFlags(ifOp.getNumResults(), false);

  for (unsigned laneIdx = 0; laneIdx < ifOp.getNumResults(); ++laneIdx) {
    Type laneType = ifOp.getResultTypes()[laneIdx];
    if (!isSupportedTensorResultType(laneType)) {
      continue;
    }

    Value thenYieldVal = thenYieldOp.getOperand(laneIdx);
    Value elseYieldVal = elseYieldOp.getOperand(laneIdx);

    // Assume that only one of the two branches can have the add pattern, and
    // try both ways to find a rewrite opportunity.
    bool rewritten =
        tryRewriteSingleLane(
            laneIdx, thenYieldVal, elseYieldVal, /* baseInThenBranch= */ true,
            laneType, ifOp, rewriter, updatedThenYieldOperands,
            updatedElseYieldOperands, hoistedBasePerLane, laneRewrittenFlags) ||
        tryRewriteSingleLane(
            laneIdx, elseYieldVal, thenYieldVal, /* baseInThenBranch= */ false,
            laneType, ifOp, rewriter, updatedThenYieldOperands,
            updatedElseYieldOperands, hoistedBasePerLane, laneRewrittenFlags);

    anyLaneRewritten |= rewritten;
  }

  if (!anyLaneRewritten) {
    return failure();
  }

  rewriter.setInsertionPoint(ifOp);
  auto rewrittenIfOp = rewriter.create<scf::IfOp>(loc, ifOp.getResultTypes(),
                                                  ifOp.getCondition(),
                                                  /* withElseRegion= */ true);

  {
    IRMapping thenMapping;
    Block *oldThenBlock = ifOp.thenBlock();
    Block *newThenBlock = rewrittenIfOp.thenBlock();

    rewriter.setInsertionPointToStart(newThenBlock);
    for (Operation &op : oldThenBlock->without_terminator()) {
      rewriter.clone(op, thenMapping);
    }

    SmallVector<Value> mappedThenYieldOperands;
    mappedThenYieldOperands.reserve(updatedThenYieldOperands.size());
    for (Value v : updatedThenYieldOperands) {
      mappedThenYieldOperands.push_back(thenMapping.lookupOrDefault(v));
    }

    rewriter.create<scf::YieldOp>(loc, mappedThenYieldOperands);
  }

  {
    IRMapping elseMapping;
    Block *oldElseBlock = ifOp.elseBlock();
    Block *newElseBlock = rewrittenIfOp.elseBlock();

    rewriter.setInsertionPointToStart(newElseBlock);
    for (Operation &op : oldElseBlock->without_terminator()) {
      rewriter.clone(op, elseMapping);
    }

    SmallVector<Value> mappedElseYieldOperands;
    mappedElseYieldOperands.reserve(updatedElseYieldOperands.size());
    for (Value v : updatedElseYieldOperands) {
      mappedElseYieldOperands.push_back(elseMapping.lookupOrDefault(v));
    }

    rewriter.create<scf::YieldOp>(loc, mappedElseYieldOperands);
  }

  rewriter.setInsertionPointAfter(rewrittenIfOp);
  SmallVector<Value> finalResults;
  finalResults.reserve(ifOp.getNumResults());

  for (unsigned laneIdx = 0; laneIdx < ifOp.getNumResults(); ++laneIdx) {
    if (!laneRewrittenFlags[laneIdx]) {
      finalResults.push_back(rewrittenIfOp.getResult(laneIdx));
      continue;
    }

    Value hoistedBase = hoistedBasePerLane[laneIdx];
    Value laneDelta = rewrittenIfOp.getResult(laneIdx);

    auto laneTensorType = dyn_cast<RankedTensorType>(laneDelta.getType());
    if (!laneTensorType)
      return failure();

    Type elemType = laneTensorType.getElementType();
    Value reconstructedLane;
    if (isa<FloatType>(elemType)) {
      reconstructedLane =
          rewriter.create<arith::AddFOp>(loc, hoistedBase, laneDelta);
    } else if (elemType.isIntOrIndex()) {
      reconstructedLane =
          rewriter.create<arith::AddIOp>(loc, hoistedBase, laneDelta);
    } else {
      return failure();
    }

    finalResults.push_back(reconstructedLane);
  }

  rewriter.replaceOp(ifOp, finalResults);
  return success();
}

} // namespace

namespace mlir::triton::memory_access {
void populateMemoryCanonicalizationPatterns(RewritePatternSet &patterns) {
  patterns.add<CanonicalizeLoopPrefixMask>(patterns.getContext());
  populateSimplifyTensorIterArgsPatterns(patterns);
  patterns.add<AddPtrSplatConverter, ZeroStrideMakeTensorPtrConverter,
               SplatCmpConverter, IfYieldAddHoistConverter>(
      patterns.getContext());
}
} // namespace mlir::triton::memory_access
