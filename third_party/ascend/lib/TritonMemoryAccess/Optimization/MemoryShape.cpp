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

#include "Optimization.h"
#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <type_traits>

namespace mlir::triton::memory_access {
namespace {

// Keep addptr on the smaller shape so FoldBroadcastAccess can see the
// broadcast of the pointer, not just the broadcast of the offset.
struct BroadcastAddPtr : OpRewritePattern<triton::AddPtrOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::AddPtrOp op,
                                PatternRewriter &rewriter) const override {
    auto ptr = op.getPtr().getDefiningOp<triton::SplatOp>();
    auto offset = op.getOffset().getDefiningOp<triton::BroadcastOp>();
    auto type = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!ptr || !offset || !type)
      return failure();
    auto small = dyn_cast<RankedTensorType>(offset.getSrc().getType());
    if (!small || small.getShape() == type.getShape())
      return failure();

    auto ptrType =
        RankedTensorType::get(small.getShape(), ptr.getSrc().getType());
    auto base =
        rewriter.create<triton::SplatOp>(op.getLoc(), ptrType, ptr.getSrc());
    auto add = rewriter.create<triton::AddPtrOp>(op.getLoc(), ptrType, base,
                                                 offset.getSrc());
    rewriter.replaceOpWithNewOp<triton::BroadcastOp>(op, type, add);
    return success();
  }
};

bool canReuseRead(triton::LoadOp load) {
  return !load.getIsVolatile() &&
         load.getCache() != triton::CacheModifier::CV &&
         !ConverterUtils::mayReadAfterWrite(load.getPtr(), load);
}

// A zero-stride descriptor reads a single address. Leave checked, volatile
// or write-dependent reads to the regular access conversion.
struct FoldZeroStrideLoad : OpRewritePattern<triton::MakeTensorPtrOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::MakeTensorPtrOp op,
                                PatternRewriter &rewriter) const override {
    if (!llvm::all_of(op.getStrides(), [](Value stride) {
          return matchPattern(stride, m_Zero());
        }))
      return failure();

    auto isAllowedUser = [](Operation *user) {
      auto load = dyn_cast<triton::LoadOp>(user);
      return load && load.getBoundaryCheck().empty() && !load.getMask() &&
             canReuseRead(load);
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
      rewriter.replaceOpWithNewOp<triton::SplatOp>(load, pointeeTensorTy,
                                                   scalar);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct CatPointerShape {
  int64_t lhsSize;
  int64_t rhsSize;

  int64_t totalSize() const { return lhsSize + rhsSize; }
};

struct SplitValues {
  Value lhs;
  Value rhs;
};

FailureOr<CatPointerShape> getCatPointerShape(triton::CatOp catOp) {
  auto lhsType = dyn_cast<RankedTensorType>(catOp.getLhs().getType());
  auto rhsType = dyn_cast<RankedTensorType>(catOp.getRhs().getType());
  auto resultType = dyn_cast<RankedTensorType>(catOp.getType());
  if (!lhsType || !rhsType || !resultType || lhsType.getRank() != 1 ||
      rhsType.getRank() != 1 || resultType.getRank() != 1 ||
      !lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
      !resultType.hasStaticShape() ||
      !isa<triton::PointerType>(lhsType.getElementType()) ||
      lhsType.getElementType() != rhsType.getElementType() ||
      lhsType.getElementType() != resultType.getElementType()) {
    return failure();
  }

  CatPointerShape shape{lhsType.getDimSize(0), rhsType.getDimSize(0)};
  if (shape.lhsSize != shape.rhsSize ||
      resultType.getDimSize(0) != shape.totalSize())
    return failure();
  return shape;
}

bool isCatAlignedValue(Value value, int64_t totalSize) {
  if (!value)
    return true;
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() == 1 && type.hasStaticShape() &&
         type.getDimSize(0) == totalSize;
}

SplitValues splitCatAlignedValue(Value value, const CatPointerShape &shape,
                                 Location loc, PatternRewriter &rewriter) {
  if (!value)
    return {};

  auto valueType = cast<RankedTensorType>(value.getType());
  Type elementType = valueType.getElementType();
  // Ascend's downstream tensor layout requires byte-aligned mask slices.
  // Convert back to i1 only after selecting the contiguous halves.
  if (elementType.isInteger(1)) {
    auto byteType = valueType.clone(rewriter.getI8Type());
    Value byteValue = rewriter.create<arith::ExtUIOp>(loc, byteType, value);
    auto byteHalfType =
        RankedTensorType::get({shape.lhsSize}, rewriter.getI8Type());
    SmallVector<OpFoldResult> offsets{rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> sizes{rewriter.getIndexAttr(shape.lhsSize)};
    SmallVector<OpFoldResult> strides{rewriter.getIndexAttr(1)};
    Value lhsByte = rewriter.create<tensor::ExtractSliceOp>(
        loc, byteHalfType, byteValue, offsets, sizes, strides);
    offsets[0] = rewriter.getIndexAttr(shape.lhsSize);
    Value rhsByte = rewriter.create<tensor::ExtractSliceOp>(
        loc, byteHalfType, byteValue, offsets, sizes, strides);
    auto maskHalfType =
        RankedTensorType::get({shape.lhsSize}, rewriter.getI1Type());
    Value lhs = rewriter.create<arith::TruncIOp>(loc, maskHalfType, lhsByte);
    Value rhs = rewriter.create<arith::TruncIOp>(loc, maskHalfType, rhsByte);
    return {lhs, rhs};
  }
  auto reshapedType = RankedTensorType::get({2, shape.lhsSize}, elementType);
  auto transposedType = RankedTensorType::get({shape.lhsSize, 2}, elementType);
  auto halfType = RankedTensorType::get({shape.lhsSize}, elementType);

  Value reshaped = rewriter.create<triton::ReshapeOp>(loc, reshapedType, value);
  SmallVector<int32_t> order{1, 0};
  Value transposed =
      rewriter.create<triton::TransOp>(loc, transposedType, reshaped, order);
  auto split =
      rewriter.create<triton::SplitOp>(loc, halfType, halfType, transposed);
  return {split.getOutLHS(), split.getOutRHS()};
}

void copyMissingAttrs(Operation *source, Operation *target) {
  for (NamedAttribute attr : source->getAttrs()) {
    if (!target->hasAttr(attr.getName()))
      target->setAttr(attr.getName(), attr.getValue());
  }
}

LogicalResult rewriteCatPointerLoad(triton::LoadOp op, triton::CatOp catOp,
                                    PatternRewriter &rewriter) {
  FailureOr<CatPointerShape> shape = getCatPointerShape(catOp);
  if (failed(shape) || !isCatAlignedValue(op.getMask(), shape->totalSize()) ||
      !isCatAlignedValue(op.getOther(), shape->totalSize())) {
    return failure();
  }

  Location loc = op.getLoc();
  SplitValues masks = splitCatAlignedValue(op.getMask(), *shape, loc, rewriter);
  SplitValues others =
      splitCatAlignedValue(op.getOther(), *shape, loc, rewriter);
  auto lhsLoad = rewriter.create<triton::LoadOp>(
      loc, catOp.getLhs(), masks.lhs, others.lhs, op.getBoundaryCheck(),
      op.getPadding(), op.getCache(), op.getEvict(), op.getIsVolatile());
  auto rhsLoad = rewriter.create<triton::LoadOp>(
      loc, catOp.getRhs(), masks.rhs, others.rhs, op.getBoundaryCheck(),
      op.getPadding(), op.getCache(), op.getEvict(), op.getIsVolatile());
  copyMissingAttrs(op.getOperation(), lhsLoad.getOperation());
  copyMissingAttrs(op.getOperation(), rhsLoad.getOperation());

  auto result = rewriter.create<triton::CatOp>(
      loc, op.getType(), ValueRange{lhsLoad.getResult(), rhsLoad.getResult()});
  copyMissingAttrs(catOp.getOperation(), result.getOperation());
  rewriter.replaceOp(op, result.getResult());
  if (catOp.getResult().use_empty())
    rewriter.eraseOp(catOp);
  return success();
}

LogicalResult rewriteCatPointerStore(triton::StoreOp op, triton::CatOp catOp,
                                     PatternRewriter &rewriter) {
  FailureOr<CatPointerShape> shape = getCatPointerShape(catOp);
  if (failed(shape) || !isCatAlignedValue(op.getValue(), shape->totalSize()) ||
      !isCatAlignedValue(op.getMask(), shape->totalSize())) {
    return failure();
  }

  Location loc = op.getLoc();
  SplitValues values =
      splitCatAlignedValue(op.getValue(), *shape, loc, rewriter);
  SplitValues masks = splitCatAlignedValue(op.getMask(), *shape, loc, rewriter);
  auto lhsStore = rewriter.create<triton::StoreOp>(
      loc, catOp.getLhs(), values.lhs, masks.lhs, op.getBoundaryCheck(),
      op.getCache(), op.getEvict());
  auto rhsStore = rewriter.create<triton::StoreOp>(
      loc, catOp.getRhs(), values.rhs, masks.rhs, op.getBoundaryCheck(),
      op.getCache(), op.getEvict());
  copyMissingAttrs(op.getOperation(), lhsStore.getOperation());
  copyMissingAttrs(op.getOperation(), rhsStore.getOperation());

  rewriter.eraseOp(op);
  if (catOp.getResult().use_empty())
    rewriter.eraseOp(catOp);
  return success();
}

template <typename Op> struct SplitCatAccess : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    auto cat = op.getPtr().template getDefiningOp<triton::CatOp>();
    if (!cat)
      return failure();
    if constexpr (std::is_same_v<Op, triton::LoadOp>)
      return rewriteCatPointerLoad(op, cat, rewriter);
    else
      return rewriteCatPointerStore(op, cat, rewriter);
  }
};

// Project a value onto the smaller pointer tile only when its repeated lanes
// are provably identical. This is required for stores to aliased addresses.
static bool canProjectBroadcast(Value value, ArrayRef<int64_t> shape) {
  if (!value || cast<RankedTensorType>(value.getType()).getShape() == shape ||
      value.getDefiningOp<triton::SplatOp>())
    return true;
  if (auto bc = value.getDefiningOp<triton::BroadcastOp>())
    return bc.getSrc().getType().getShape() == shape;
  DenseElementsAttr constant;
  return matchPattern(value, m_Constant(&constant)) && constant.isSplat();
}

static Value projectBroadcast(Value value, ArrayRef<int64_t> shape,
                              Location loc, PatternRewriter &rw) {
  if (!value)
    return {};
  auto type = cast<RankedTensorType>(value.getType()).clone(shape);
  if (value.getType() == type)
    return value;
  if (auto bc = value.getDefiningOp<triton::BroadcastOp>()) {
    if (bc.getSrc().getType() == type)
      return bc.getSrc();
  }
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    return rw.create<triton::SplatOp>(loc, type, splat.getSrc());
  DenseElementsAttr constant;
  if (matchPattern(value, m_Constant(&constant)) && constant.isSplat())
    return rw.create<arith::ConstantOp>(loc, constant.resizeSplat(type));
  return {};
}

// For a mask broadcast across every non-repeated pointer axis, all addresses
// share one predicate: at least one of the source mask lanes is active.
static Value anyMaskLane(Value mask, Location loc, PatternRewriter &rw) {
  // An exact rectangle is nonempty iff each extent is positive. Keep this
  // check scalar instead of materializing and reducing a boolean tensor.
  MaskState bounds;
  if (isExactAccessMask(mask) && succeeded(bounds.parse(mask, loc, rw)) &&
      bounds.isMask()) {
    Value active = rw.create<arith::ConstantIntOp>(loc, 1, 1);
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    for (auto extent : bounds.dims) {
      Value size = getValueOrCreateConstantIndexOp(rw, loc, extent);
      Value nonempty =
          rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, size, zero);
      active = rw.create<arith::AndIOp>(loc, active, nonempty);
    }
    return active;
  }
  auto type = cast<RankedTensorType>(mask.getType());
  auto flat = rw.create<triton::ReshapeOp>(
      loc, ArrayRef<int64_t>{type.getNumElements()}, mask, false);
  auto reduce = rw.create<triton::ReduceOp>(loc, ValueRange{flat}, 0);
  {
    OpBuilder::InsertionGuard guard(rw);
    Block &block = reduce.getCombineOp().emplaceBlock();
    block.addArguments({rw.getI1Type(), rw.getI1Type()}, {loc, loc});
    rw.setInsertionPointToStart(&block);
    Value active = rw.create<arith::OrIOp>(loc, block.getArgument(0),
                                           block.getArgument(1));
    rw.create<triton::ReduceReturnOp>(loc, ValueRange{active});
  }
  return reduce->getResult(0);
}

template <typename Op> struct FoldBroadcastAccess final : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    auto ptr = op.getPtr();
    auto castPtr = ptr.template getDefiningOp<triton::BitcastOp>();
    auto bc = (castPtr ? castPtr.getSrc() : ptr)
                  .template getDefiningOp<triton::BroadcastOp>();
    if (!bc || !op.getBoundaryCheck().empty())
      return failure();
    Value small = bc.getSrc();
    auto type = cast<RankedTensorType>(small.getType());
    if (!type.hasStaticShape() || type.getEncoding() ||
        type.getShape() == bc.getType().getShape())
      return failure();
    if constexpr (std::is_same_v<Op, triton::LoadOp>)
      if (!canReuseRead(op))
        return failure();
    auto shape = type.getShape();
    Location loc = op.getLoc();
    Value mask = op.getMask();
    bool projectMask = canProjectBroadcast(mask, shape);
    Value sharedMask;
    if constexpr (std::is_same_v<Op, triton::StoreOp>) {
      if (!projectMask || !canProjectBroadcast(op.getValue(), shape))
        return failure();
    } else if (!projectMask) {
      auto maskBC = mask.template getDefiningOp<triton::BroadcastOp>();
      if (!maskBC)
        return failure();
      auto maskShape = maskBC.getSrc().getType().getShape();
      for (auto [ptrSize, maskSize] : llvm::zip_equal(shape, maskShape))
        if (ptrSize != 1 && maskSize != 1)
          return failure();
      sharedMask = maskBC.getSrc();
    }
    Value projectedMask =
        projectMask ? projectBroadcast(mask, shape, loc, rw) : Value();
    if (castPtr) {
      auto castType =
          type.clone(cast<RankedTensorType>(ptr.getType()).getElementType());
      small = rw.create<triton::BitcastOp>(loc, castType, small);
    }

    if constexpr (std::is_same_v<Op, triton::StoreOp>) {
      Value val = projectBroadcast(op.getValue(), shape, loc, rw);
      auto store = rw.create<triton::StoreOp>(loc, small, val, projectedMask,
                                              op.getBoundaryCheck(),
                                              op.getCache(), op.getEvict());
      copyMissingAttrs(op, store);
      rw.eraseOp(op);
    } else {
      auto smallLoad = [&](OpBuilder &b, Value smallMask,
                           Value other) -> Value {
        auto load = b.create<triton::LoadOp>(
            loc, small, smallMask, other, op.getBoundaryCheck(),
            op.getPadding(), op.getCache(), op.getEvict(), false);
        copyMissingAttrs(op, load);
        return load;
      };
      Value other = op.getOther();
      Value smallOther = projectBroadcast(other, shape, loc, rw);
      Value loaded;
      if (!mask || projectedMask) {
        loaded = smallLoad(rw, projectedMask, smallOther);
      } else {
        Value active = anyMaskLane(sharedMask, loc, rw);
        auto resultType = cast<RankedTensorType>(op.getType()).clone(shape);
        auto guarded = rw.create<scf::IfOp>(
            loc, active,
            [&](OpBuilder &b, Location l) {
              b.create<scf::YieldOp>(l, smallLoad(b, {}, {}));
            },
            [&](OpBuilder &b, Location l) {
              // Both paths feed a broadcast. Give the inactive path a
              // defined value without touching the source allocation.
              Value padding = smallOther;
              if (!padding)
                padding =
                    b.create<arith::ConstantOp>(l, b.getZeroAttr(resultType));
              b.create<scf::YieldOp>(l, padding);
            });
        loaded = guarded.getResult(0);
      }
      Value result = rw.create<triton::BroadcastOp>(loc, op.getType(), loaded);
      if (mask && (!projectedMask || (other && !smallOther))) {
        if (!other)
          other =
              rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(op.getType()));
        result = rw.create<arith::SelectOp>(loc, mask, result, other);
      }
      rw.replaceOp(op, result);
    }
    return success();
  }
};
} // namespace

void populateSplitCatPatterns(RewritePatternSet &patterns) {
  patterns.add<SplitCatAccess<triton::LoadOp>, SplitCatAccess<triton::StoreOp>>(
      patterns.getContext());
}

void populateMemoryShapePatterns(RewritePatternSet &patterns) {
  patterns.add<FoldBroadcastAccess<triton::LoadOp>,
               FoldBroadcastAccess<triton::StoreOp>, BroadcastAddPtr,
               FoldZeroStrideLoad>(patterns.getContext());
}

} // namespace mlir::triton::memory_access
