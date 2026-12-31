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

#include "../Analysis/AnalysisHelpers.h"
#include "../MemoryStages.h"
#include "Optimization.h"
#include "TritonMemoryAccess/Analysis/AccessLayout.h"
#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/MemoryAccessTags.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>
#include <type_traits>

namespace {
using namespace mlir;
using namespace triton;

using namespace mlir::triton::memory_access;
namespace {
// A loaded integer is an opaque offset: its arithmetic remains at source
// width. A range inside that arithmetic would instead add an affine axis.
static bool isDataOnlyOffset(Value v) {
  SmallVector<Value> worklist{v};
  DenseSet<Value> visited;
  bool hasData = false;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    Operation *op = value.getDefiningOp();
    if (op && isa<LoadOp>(op)) {
      hasData = true;
      continue;
    }
    if (op && isa<arith::ConstantOp>(op))
      continue;
    if (!op || !isa<BroadcastOp, ExpandDimsOp, arith::ExtSIOp, arith::MulIOp,
                    arith::AddIOp>(op))
      return false;
    llvm::append_range(worklist, op->getOperands());
  }
  return hasData;
}

static bool canPermuteOffset(Value offset) {
  using namespace mlir::triton::ptr::detail;
  if (hasNonWrappingAccessOffsets(offset) || isDataOnlyOffset(offset))
    return true;
  auto add = offset.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  for (unsigned i = 0; i != 2; ++i) {
    Value coord = add.getOperand(i);
    while (auto op = coord.getDefiningOp()) {
      if (!isa<BroadcastOp, ExpandDimsOp>(op))
        break;
      coord = op->getOperand(0);
    }
    auto range = coord.getDefiningOp<MakeRangeOp>();
    if (!range || range.getStartAttr().getInt() != 0 ||
        range.getEndAttr().getInt() <= 0)
      continue;
    // The local coordinate fits in the origin's low zero bits. Adding it
    // therefore cannot cross a signed boundary at the original width.
    Value origin = add.getOperand(1 - i);
    if (isDataOnlyOffset(origin) &&
        isKnownMultiple(origin,
                        llvm::PowerOf2Ceil(range.getEndAttr().getInt())))
      return true;
  }
  return false;
}

// Guard each original addptr increment before replacing affine coordinates.
// Data-only narrow arithmetic remains intact in the residual offset tensor.
static bool canPermuteAtomicPointer(Value pointer) {
  while (Operation *producer = pointer.getDefiningOp()) {
    if (auto add = dyn_cast<AddPtrOp>(producer)) {
      if (!canPermuteOffset(add.getOffset()))
        return false;
      pointer = add.getPtr();
    } else if (isa<SplatOp, BroadcastOp, ExpandDimsOp, BitcastOp>(producer)) {
      pointer = producer->getOperand(0);
    } else {
      // Scalar bases have no lane-varying offset to reconstruct. Block
      // pointers are rebuilt from their descriptor, not linearized offsets.
      auto type = dyn_cast<PointerType>(pointer.getType());
      return (type && !isa<ShapedType>(type.getPointeeType())) ||
             isa<MakeTensorPtrOp, AdvanceOp>(producer);
    }
  }
  return true;
}

static SmallVector<int64_t> permutedShape(ArrayRef<int64_t> shape,
                                          ArrayRef<int32_t> order) {
  SmallVector<int64_t> result;
  for (int32_t axis : order)
    result.push_back(shape[axis]);
  return result;
}

static Value transpose(Value value, ArrayRef<int32_t> order, bool inverse,
                       Location loc, PatternRewriter &rw) {
  SmallVector<int32_t> permutation(order);
  if (inverse)
    for (auto [axis, source] : llvm::enumerate(order))
      permutation[source] = axis;
  auto type = cast<RankedTensorType>(value.getType());
  auto resultType = type.clone(permutedShape(type.getShape(), permutation));
  return rw.create<TransOp>(loc, resultType, value, permutation);
}

static Value integerValue(OpFoldResult value, Type type, Location loc,
                          PatternRewriter &rw) {
  Value index = getValueOrCreateConstantIndexOp(rw, loc, value);
  if (index.getType() == type)
    return index;
  return rw.create<arith::IndexCastOp>(loc, type, index);
}

static Value broadcastAxis(Value vector, unsigned axis, ArrayRef<int64_t> shape,
                           Location loc, PatternRewriter &rw) {
  for (unsigned i = 0; i < shape.size(); ++i)
    if (i != axis)
      vector = rw.create<ExpandDimsOp>(loc, vector, i);
  auto target = RankedTensorType::get(
      shape, cast<RankedTensorType>(vector.getType()).getElementType());
  return rw.create<BroadcastOp>(loc, target, vector);
}

static Value coordinateRange(int64_t size, Location loc, PatternRewriter &rw) {
  auto type = RankedTensorType::get({size}, rw.getI32Type());
  Value range = rw.create<MakeRangeOp>(loc, type, 0, size);
  return rw.create<arith::ExtSIOp>(loc, type.clone(rw.getI64Type()), range);
}

static Value buildLanePointer(Value source, Value offsets,
                              ArrayRef<int64_t> shape,
                              ArrayRef<OpFoldResult> strides, Location loc,
                              PatternRewriter &rw) {
  for (auto [axis, stride] : llvm::enumerate(strides)) {
    if (!stride || shape[axis] == 1)
      continue;
    Value range = coordinateRange(shape[axis], loc, rw);
    Value step = integerValue(stride, rw.getI64Type(), loc, rw);
    Value scale = rw.create<SplatOp>(loc, range.getType(), step);
    Value term = rw.create<arith::MulIOp>(loc, range, scale);
    term = broadcastAxis(term, axis, shape, loc, rw);
    offsets = rw.create<arith::AddIOp>(loc, offsets, term);
  }
  auto pointerType = RankedTensorType::get(shape, source.getType());
  Value base = rw.create<SplatOp>(loc, pointerType, source);
  return rw.create<AddPtrOp>(loc, pointerType, base, offsets).getResult();
}

// Restore the physical row axes only for a complete, injective partition.
// Masks, mixed-core tiles and aliased rows retain the original coordinates.
// A sub-axis that was below the template threshold stays on the same path.
template <typename Op>
LogicalResult restoreSubAxes(Op op, const ptr::PtrInfo &info,
                             AccessTarget target, PatternRewriter &rw) {
  auto pointer = dyn_cast<RankedTensorType>(op.getPtr().getType());
  auto &offsets = info.offsets;
  if (!pointer || !pointer.hasStaticShape() || pointer.getEncoding() ||
      target.requiresCube || op.getMask() || !op.getBoundaryCheck().empty() ||
      !info.hasScalarBase() || info.block || offsets.axes.empty() ||
      !offsets.hasStructuredDecomposition())
    return failure();
  const auto &last = offsets.axes.back();
  if (last.kind != ptr::AxisKind::Unknown || last.subAxes.empty() ||
      !isConstantIntValue(last.subAxes.back().stride, 1))
    return failure();
  if constexpr (std::is_same_v<Op, LoadOp>)
    if (op.getIsVolatile() || op.getOther() || op.getPadding() ||
        ConverterUtils::requiresVolatileIndirectLoad(op.getPtr(), op))
      return failure();

  Type element = info.getElementType();
  if (!element.isIntOrFloat() || element.isInteger(1) ||
      (target.useTemplates() && supportsIndirectElement(element) &&
       getContiguousBytes(offsets, element, last.subAxes.back().shape) <=
           indirectThresholdBytes))
    return failure();

  SmallVector<int64_t> shape;
  SmallVector<OpFoldResult> strides;
  for (auto [axis, size] : llvm::zip_equal(offsets.axes, pointer.getShape())) {
    if (axis.kind != ptr::AxisKind::Unknown) {
      shape.push_back(size);
      strides.push_back(axis.stride);
      continue;
    }
    for (auto digit : axis.subAxes) {
      shape.push_back(digit.shape);
      strides.push_back(digit.stride);
    }
  }
  if (llvm::any_of(strides,
                   [](OpFoldResult stride) {
                     return getConstantIntValue(stride).value_or(0) <= 0;
                   }) ||
      !hasDisjointLanes(shape, strides, 1))
    return failure();

  auto loc = op.getLoc();
  auto origin = integerValue(offsets.scalarOffset, rw.getI64Type(), loc, rw);
  auto type = RankedTensorType::get(shape, rw.getI64Type());
  Value start = rw.create<SplatOp>(loc, type, origin);
  Value ptr = buildLanePointer(info.base, start, shape, strides, loc, rw);
  if constexpr (std::is_same_v<Op, LoadOp>) {
    auto load =
        rw.create<LoadOp>(loc, ptr, op.getCache(), op.getEvict(), false);
    load->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rw.replaceOpWithNewOp<ReshapeOp>(op, pointer.getShape(), load, false);
  } else {
    auto value = rw.create<ReshapeOp>(loc, shape, op.getValue(), false);
    auto store = rw.create<StoreOp>(loc, ptr, value, Value(), op.getCache(),
                                    op.getEvict());
    store->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rw.eraseOp(op);
  }
  return success();
}

static FailureOr<Value> permutePointer(Value source, const ptr::PtrInfo &info,
                                       ArrayRef<int32_t> order, Location loc,
                                       PatternRewriter &rw) {
  auto shape = info.offsets.getShape();
  auto targetShape = permutedShape(shape, order);
  if (info.block) {
    // Permute the original descriptor operands directly. An optional
    // advance is permuted separately, so its contribution is counted once.
    auto make = source.getDefiningOp<MakeTensorPtrOp>();
    if (!make)
      return failure();
    SmallVector<Value> parentShape, strides, coordinates;
    SmallVector<int32_t> tileShape, canonicalOrder;
    for (int32_t axis : order) {
      parentShape.push_back(make.getShape()[axis]);
      strides.push_back(make.getStrides()[axis]);
      coordinates.push_back(make.getOffsets()[axis]);
      tileShape.push_back(shape[axis]);
      canonicalOrder.push_back(order.size() - 1 - canonicalOrder.size());
    }
    return rw
        .create<MakeTensorPtrOp>(loc, make.getBase(), parentShape, strides,
                                 coordinates, tileShape, canonicalOrder)
        .getResult();
  }

  auto offsetType = RankedTensorType::get(targetShape, rw.getI64Type());
  bool hasData = llvm::any_of(info.offsets.axes, [](const ptr::AxisInfo &axis) {
    return axis.kind == ptr::AxisKind::Unknown;
  });
  Value offsets;
  if (hasData) {
    // Keep the entire data contribution, including narrow-width arithmetic
    // and the origin. Known coordinates are zero in this residual slice.
    auto fullType = RankedTensorType::get(shape, rw.getI64Type());
    auto full =
        ptr::detail::materializeFullOffset(info.offsets, fullType, rw, loc);
    if (failed(full))
      return failure();
    SmallVector<OpFoldResult> starts(shape.size(), rw.getIndexAttr(0));
    SmallVector<OpFoldResult> steps(shape.size(), rw.getIndexAttr(1)), sizes;
    SmallVector<int64_t> residualShape;
    for (auto [axis, extent] : llvm::enumerate(shape)) {
      int64_t size =
          info.offsets.axes[axis].kind == ptr::AxisKind::Unknown ? extent : 1;
      sizes.push_back(rw.getIndexAttr(size));
      residualShape.push_back(size);
    }
    Value residual = rw.create<tensor::ExtractSliceOp>(
        loc, RankedTensorType::get(residualShape, rw.getI64Type()), *full,
        starts, sizes, steps);
    auto reordered = permutedShape(residualShape, order);
    if (reordered != residualShape)
      residual = rw.create<ReshapeOp>(loc, reordered, residual, false);
    offsets = rw.create<BroadcastOp>(loc, offsetType, residual);
  } else {
    if (!info.offsets.scalarOffset)
      return failure();
    Value origin =
        integerValue(info.offsets.scalarOffset, rw.getI64Type(), loc, rw);
    offsets = rw.create<SplatOp>(loc, offsetType, origin);
  }
  SmallVector<OpFoldResult> strides;
  for (int32_t oldAxis : order) {
    const auto &axis = info.offsets.axes[oldAxis];
    strides.push_back(axis.kind == ptr::AxisKind::Structured ? axis.stride
                                                             : OpFoldResult());
  }
  return buildLanePointer(info.base, offsets, targetShape, strides, loc, rw);
}

// Move singleton dimensions without changing the order of the stored data.
static Value permuteBroadcast(Value value, ArrayRef<int32_t> order,
                              Location loc, PatternRewriter &rw) {
  auto type = cast<RankedTensorType>(value.getType());
  auto target = type.clone(permutedShape(type.getShape(), order));
  if (auto splat = value.getDefiningOp<SplatOp>())
    return rw.create<SplatOp>(loc, target, splat.getSrc());
  if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
    auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (dense && dense.isSplat())
      return rw.create<arith::ConstantOp>(loc, dense.resizeSplat(target));
  }
  auto broadcast = value.getDefiningOp<BroadcastOp>();
  if (!broadcast)
    return {};
  Value source = broadcast.getSrc();
  auto sourceType = cast<RankedTensorType>(source.getType());
  int32_t lastDataAxis = -1;
  for (int32_t axis : order) {
    if (sourceType.getDimSize(axis) == 1)
      continue;
    if (axis <= lastDataAxis)
      return {};
    lastDataAxis = axis;
  }
  auto shape = permutedShape(sourceType.getShape(), order);
  Value unexpanded = source;
  while (auto expand = unexpanded.getDefiningOp<ExpandDimsOp>())
    unexpanded = expand.getSrc();
  if (llvm::none_of(cast<RankedTensorType>(unexpanded.getType()).getShape(),
                    [](int64_t size) { return size == 1; })) {
    source = unexpanded;
    for (auto [axis, size] : llvm::enumerate(shape))
      if (size == 1)
        source = rw.create<ExpandDimsOp>(loc, source, axis);
  } else if (sourceType.getShape() != ArrayRef<int64_t>(shape)) {
    source = rw.create<ReshapeOp>(loc, shape, source, false);
  }
  return rw.create<BroadcastOp>(loc, target, source);
}

static Value permuteLoadMask(Value mask, ArrayRef<int32_t> order, Location loc,
                             PatternRewriter &rw) {
  if (!mask)
    return {};
  if (mask.getDefiningOp<SplatOp>())
    return permuteBroadcast(mask, order, loc, rw);
  if (auto constant = mask.getDefiningOp<arith::ConstantOp>())
    if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
        dense && dense.isSplat())
      return permuteBroadcast(mask, order, loc, rw);
  auto type = cast<RankedTensorType>(mask.getType());
  auto shape = permutedShape(type.getShape(), order);
  MaskState bounds;
  if (!isExactAccessMask(mask) || failed(bounds.parse(mask, loc, rw)) ||
      !bounds.isMask() || bounds.getRank() != order.size())
    return permuteBroadcast(mask, order, loc, rw);

  // Public mask facts describe the exact rectangle [offset, offset + size).
  // Rebuild it in the new coordinates; keep opaque predicates on the broadcast
  // path above instead of treating a partial interval as the complete mask.
  Value result;
  for (auto [axis, original] : llvm::enumerate(order)) {
    if (isConstantIntValue(bounds.offsets[original], 0) &&
        isConstantIntValue(bounds.dims[original], shape[axis]))
      continue;
    Value range = coordinateRange(shape[axis], loc, rw);
    auto rangeType = cast<RankedTensorType>(range.getType());
    Value lower =
        integerValue(bounds.offsets[original], rw.getI64Type(), loc, rw);
    Value size = integerValue(bounds.dims[original], rw.getI64Type(), loc, rw);
    Value upper = rw.create<arith::AddIOp>(loc, lower, size);
    Value lo = rw.create<SplatOp>(loc, rangeType, lower);
    Value hi = rw.create<SplatOp>(loc, rangeType, upper);
    Value above =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, range, lo);
    Value below =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, range, hi);
    Value active = rw.create<arith::AndIOp>(loc, above, below);
    active = broadcastAxis(active, axis, shape, loc, rw);
    result =
        result ? Value(rw.create<arith::AndIOp>(loc, result, active)) : active;
  }
  if (!result) {
    auto maskType = RankedTensorType::get(shape, rw.getI1Type());
    result = rw.create<arith::ConstantOp>(
        loc, DenseElementsAttr::get(maskType,
                                    ArrayRef<Attribute>{rw.getBoolAttr(true)}));
  }
  return result;
}

static SmallVector<int32_t> permuteBoundary(ArrayRef<int32_t> checks,
                                            ArrayRef<int32_t> order) {
  SmallVector<int32_t> result;
  for (int32_t axis : checks)
    result.push_back(std::distance(order.begin(), llvm::find(order, axis)));
  return result;
}

// A loop-carried origin advances an invariant tile in its original layout.
// Keep this recurrence intact. Permuting it can introduce a transpose and
// short, unaligned row copies on every iteration.
static bool hasLoopCarriedOrigin(Value pointer) {
  auto add = pointer.getDefiningOp<AddPtrOp>();
  if (!add)
    return false;
  auto sum = add.getOffset().getDefiningOp<arith::AddIOp>();
  if (!sum)
    return false;
  return llvm::any_of(sum.getOperands(), [](Value component) {
    auto splat = component.getDefiningOp<SplatOp>();
    if (!splat)
      return false;
    auto cast = splat.getSrc().getDefiningOp<arith::IndexCastOp>();
    if (!cast)
      return false;
    auto arg = dyn_cast<BlockArgument>(cast.getIn());
    if (!arg || !arg.getType().isIndex())
      return false;
    Operation *owner = arg.getOwner()->getParentOp();
    return isa<scf::WhileOp>(owner) ||
           (isa<scf::ForOp>(owner) && arg.getArgNumber() != 0);
  });
}

template <typename Op>
class NormalizeAccessLayout final : public OpRewritePattern<Op> {
public:
  NormalizeAccessLayout(MLIRContext *ctx, AccessTarget target, bool hasDot,
                        bool forceLoadTranspose)
      : OpRewritePattern<Op>(ctx), target(target), hasDot(hasDot),
        forceLoadTranspose(forceLoadTranspose) {}
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override;

private:
  AccessTarget target;
  bool hasDot;
  bool forceLoadTranspose;
};

template <typename Op>
LogicalResult
NormalizeAccessLayout<Op>::matchAndRewrite(Op op, PatternRewriter &rw) const {
  if (op->hasAttr(ImplicitPermuteHandledTAG))
    return failure();
  if constexpr (std::is_same_v<Op, AtomicRMWOp> ||
                std::is_same_v<Op, AtomicCASOp>)
    if (!canPermuteAtomicPointer(op.getPtr()))
      return failure();
  Value source = op.getPtr();
  if (hasLoopCarriedOrigin(source))
    return failure();
  auto advance = source.template getDefiningOp<AdvanceOp>();
  if (advance) {
    source = advance.getPtr();
    if (!source.template getDefiningOp<MakeTensorPtrOp>())
      return failure();
  } else if (!source.template getDefiningOp<AddPtrOp>() &&
             !source.template getDefiningOp<MakeTensorPtrOp>()) {
    return failure();
  }
  // Chunk coalescing follows every use of a program ID. Keep only the
  // address calculations actually used by the rewritten access.
  AnalysisHelpers helpers;
  auto info = [&]() {
    OpBuilder builder(op, &helpers);
    ptr::PtrAnalysis analysis(builder,
                              ptr::PtrAnalysis::Widening::RequireProof);
    return analysis.analyze(source);
  }();
  if (failed(info))
    return failure();
  // Keep the original iteration order when a merged block descriptor
  // can alias. Direct dynamic-pitch descriptors retain their row path.
  if constexpr (std::is_same_v<Op, StoreOp>) {
    if (info->block && !hasDisjointLanes(info->offsets)) {
      auto make = source.template getDefiningOp<MakeTensorPtrOp>();
      if (!make ||
          llvm::any_of(make->getOperands(),
                       ptr::detail::isControlFlowDependent) ||
          llvm::all_of(make.getStrides(), [](Value stride) {
            return getConstantIntValue(stride).has_value();
          }))
        return failure();
    }
  }
  if constexpr (std::is_same_v<Op, LoadOp> || std::is_same_v<Op, StoreOp>)
    if (succeeded(restoreSubAxes(op, *info, target, rw)))
      return success();
  auto order = getMemoryAccessPermutation(*info);
  if (order.empty())
    return failure();
  unsigned dataAxes =
      llvm::count_if(info->offsets.axes, [](const ptr::AxisInfo &axis) {
        return axis.kind == ptr::AxisKind::Unknown;
      });
  // With one data axis only singleton dimensions move in the residual slice.
  // Multiple unknown axes could require transposing the data itself.
  if (dataAxes > 1)
    return failure();
  if constexpr (!std::is_same_v<Op, LoadOp>) {
    if (dataAxes)
      return failure();
  } else {
    if (target.regBase && !hasDot && !forceLoadTranspose && !dataAxes)
      return failure();
    auto element = cast<RankedTensorType>(op.getType()).getElementType();
    int64_t contiguousBytes = getContiguousElements(info->offsets, order) *
                              (element.getIntOrFloatBitWidth() / 8);
    if (dataAxes &&
        ((target.regBase && contiguousBytes < 64) || contiguousBytes % 32 != 0))
      return failure();
  }

  Location loc = op.getLoc();
  Value mask, other;
  if constexpr (std::is_same_v<Op, LoadOp>) {
    mask = permuteLoadMask(op.getMask(), order, loc, rw);
    if (op.getMask() && !mask)
      return failure();
    if (op.getOther()) {
      // Other remains uniform in a load permutation; nonuniform tensor other
      // stays on the unchanged access path.
      Value old = op.getOther();
      bool uniform = static_cast<bool>(old.template getDefiningOp<SplatOp>());
      if (auto constant = old.template getDefiningOp<arith::ConstantOp>()) {
        auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
        uniform = dense && dense.isSplat();
      }
      if (!uniform)
        return failure();
      other = permuteBroadcast(old, order, loc, rw);
    }
  } else if constexpr (!std::is_same_v<Op, AtomicCASOp>) {
    if (op.getMask())
      mask = transpose(op.getMask(), order, false, loc, rw);
  }
  auto pointer = permutePointer(source, *info, order, loc, rw);
  if (failed(pointer))
    return failure();
  Value newPointer = *pointer;
  if (advance) {
    SmallVector<Value> offsets;
    for (int32_t axis : order)
      offsets.push_back(advance.getOffsets()[axis]);
    newPointer =
        rw.create<AdvanceOp>(loc, newPointer.getType(), newPointer, offsets);
  }

  Op rewritten;
  if constexpr (std::is_same_v<Op, LoadOp>) {
    rewritten = rw.create<LoadOp>(loc, newPointer, mask, other,
                                  permuteBoundary(op.getBoundaryCheck(), order),
                                  op.getPadding(), op.getCache(), op.getEvict(),
                                  op.getIsVolatile());
  } else if constexpr (std::is_same_v<Op, StoreOp>) {
    Value value = transpose(op.getValue(), order, false, loc, rw);
    rewritten =
        rw.create<StoreOp>(loc, newPointer, value, mask,
                           permuteBoundary(op.getBoundaryCheck(), order),
                           op.getCache(), op.getEvict());
  } else if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
    Value value = transpose(op.getVal(), order, false, loc, rw);
    rewritten = rw.create<AtomicRMWOp>(loc, value.getType(),
                                       op.getAtomicRmwOp(), newPointer, value,
                                       mask, op.getSem(), op.getScope());
  } else {
    Value value = transpose(op.getVal(), order, false, loc, rw);
    Value compare = transpose(op.getCmp(), order, false, loc, rw);
    rewritten =
        rw.create<AtomicCASOp>(loc, value.getType(), newPointer, compare, value,
                               op.getSem(), op.getScope());
  }
  if constexpr (std::is_same_v<Op, StoreOp>) {
    rw.eraseOp(op);
  } else {
    Value result = transpose(rewritten.getResult(), order, true, loc, rw);
    if constexpr (std::is_same_v<Op, LoadOp>)
      result.getDefiningOp()->setAttr(ImplicitLoadPermuteTransAttr,
                                      rw.getUnitAttr());
    rw.replaceOp(op, result);
  }
  return success();
}
} // namespace

} // namespace

namespace mlir::triton::memory_access {
void populateImplicitPermutePatterns(RewritePatternSet &patterns,
                                     AccessTarget target, bool hasDot,
                                     bool forceExplicitLoadTranspose) {
  patterns.add<NormalizeAccessLayout<LoadOp>, NormalizeAccessLayout<StoreOp>,
               NormalizeAccessLayout<AtomicRMWOp>,
               NormalizeAccessLayout<AtomicCASOp>>(
      patterns.getContext(), target, hasDot, forceExplicitLoadTranspose);
}
} // namespace mlir::triton::memory_access
