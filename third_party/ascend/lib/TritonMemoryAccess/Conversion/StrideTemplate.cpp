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

#include "StrideTemplate.h"
#include "AscendMemoryOpConversion.h"
#include "MemoryView.h"
#include "TritonMemoryAccess/Analysis/AccessLayout.h"
#include "TritonMemoryAccess/Utils/MemoryAccessTags.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <type_traits>

namespace mlir::triton::memory_access {
namespace {

std::optional<int64_t> getStaticConstInt(Value v) {
  if (auto splat = v.getDefiningOp<SplatOp>())
    v = splat.getSrc();
  if (auto c = ptr::detail::getIntegerConstant(v, 64); succeeded(c))
    return c->getSExtValue();
  return std::nullopt;
}

// Keep the original template eligibility for addptr. A stride inferred from
// general arithmetic (e.g. i + i + i) alone did not select this fast path.
bool hasStrideFactor(Value offset, unsigned depth = 16) {
  if (!depth)
    return true;
  if (!isa<RankedTensorType>(offset.getType()))
    return false;
  auto *def = offset.getDefiningOp();
  if (!def)
    return false;
  if (auto mul = dyn_cast<arith::MulIOp>(def)) {
    for (Value input : mul->getOperands()) {
      auto factor = getStaticConstInt(input);
      if (factor && (*factor > 1 || *factor < -1))
        return true;
    }
  }
  if (auto shift = dyn_cast<arith::ShLIOp>(def)) {
    if (getStaticConstInt(shift.getRhs()).value_or(0) >= 1)
      return true;
    return hasStrideFactor(shift.getLhs(), depth - 1);
  }
  return llvm::any_of(def->getOperands(), [&](Value input) {
    return hasStrideFactor(input, depth - 1);
  });
}

bool hasSplatBase(Value value) {
  for (unsigned depth = 0; depth < 8; ++depth) {
    if (auto splat = value.getDefiningOp<SplatOp>())
      return isa<PointerType>(splat.getSrc().getType());
    auto *op = value.getDefiningOp();
    if (!isa_and_nonnull<BroadcastOp, ExpandDimsOp>(op))
      return false;
    value = op->getOperand(0);
  }
  return false;
}

bool needsBlockFallback(Value origin) {
  if (ptr::detail::isControlFlowDependent(origin))
    return true;
  while (isa_and_nonnull<arith::IndexCastOp, arith::ExtSIOp>(
      origin.getDefiningOp()))
    origin = origin.getDefiningOp()->getOperand(0);
  auto min = origin.getDefiningOp<arith::MinSIOp>();
  return min && (getStaticConstInt(min.getLhs()) == 0 ||
                 getStaticConstInt(min.getRhs()) == 0);
}

bool hasScalarOther(LoadOp load, Type element) {
  Value other = load.getOther();
  if (!other)
    return true;
  DenseElementsAttr dense;
  return other.getDefiningOp<SplatOp>() ||
         (element.isIntOrFloat() && matchPattern(other, m_Constant(&dense)) &&
          dense.isSplat());
}

} // namespace

std::optional<uint64_t> getStaticTemplateStride(Operation *op, Value pointer,
                                                const AccessInfo &access) {
  auto tile = access.tile;
  if (!tile || !tile.hasStaticShape() || tile.getRank() < 1 ||
      tile.getRank() > 5 || !supportsIndirectElement(tile.getElementType()) ||
      !access.isStructured() ||
      access.info.offsets.axes.size() != tile.getShape().size() ||
      op->hasAttr(ImplicitPermuteHandledTAG) ||
      op->hasAttr(ConverterUtils::discreteAttrName))
    return std::nullopt;
  if (auto load = dyn_cast<LoadOp>(op)) {
    if (load.getIsVolatile() || (load.getPadding() == PaddingOption::PAD_NAN &&
                                 !isa<FloatType>(tile.getElementType())))
      return std::nullopt;
  }

  auto step = getConstantIntValue(access.info.offsets.axes.back().stride);
  if (!step || (*step >= -1 && *step <= 1))
    return std::nullopt;

  if (const auto &block = access.info.block) {
    // Limit this route to a direct descriptor, optionally advanced once.
    if (auto advance = pointer.getDefiningOp<AdvanceOp>())
      pointer = advance.getPtr();
    auto make = pointer.getDefiningOp<MakeTensorPtrOp>();
    if (!make || !getConstantIntValue(make.getStrides().back()))
      return std::nullopt;
    for (auto [axis, order] : llvm::enumerate(block->order))
      if (order != tile.getRank() - 1 - static_cast<int64_t>(axis))
        return std::nullopt;
  } else {
    auto add = pointer.getDefiningOp<AddPtrOp>();
    if (!add || !hasSplatBase(add.getPtr()) ||
        !hasStrideFactor(add.getOffset()) ||
        !getMemoryAccessPermutation(access.info).empty())
      return std::nullopt;
  }
  return *step < 0 ? -static_cast<uint64_t>(*step)
                   : static_cast<uint64_t>(*step);
}

bool fitsStrideTemplate(const AccessInfo &access) {
  // The ABI accepts i64, but the SIMT implementation uses i32 half-open
  // bounds and treats negative or repeated steps as an empty transfer.
  // Leave unsupported layouts to the exact i64 indirect path.
  const auto &offsets = access.info.offsets;
  int64_t start = getConstantIntValue(offsets.scalarOffset).value_or(0);
  if (!llvm::isInt<32>(start))
    return false;
  constexpr int64_t max = std::numeric_limits<int32_t>::max();
  int64_t last = start;
  for (auto [i, axis] : llvm::enumerate(offsets.axes)) {
    auto step = getConstantIntValue(axis.stride);
    if (!step)
      continue;
    int64_t size = access.tile.getDimSize(i);
    if (*step < 0 || (*step == 0 && size != 1) || size <= 0 ||
        *step > max / size)
      return false;
    // Only the first loop starts at the tile offset. A singleton with
    // stride zero uses [start, start + 1).
    if (i == 0 && start + std::max<int64_t>(1, size * *step) > max)
      return false;
    last += (size - 1) * *step;
    if (last > max)
      return false;
  }
  return true;
}

bool isMaskedSingleTile(Value mask, RankedTensorType tile) {
  if (!mask || tile.getRank() != 1)
    return false;
  if (auto both = mask.getDefiningOp<arith::AndIOp>())
    return isMaskedSingleTile(both.getLhs(), tile) ||
           isMaskedSingleTile(both.getRhs(), tile);
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return false;
  auto bound = getStaticConstInt(cmp.getRhs());
  if (!bound)
    return false;
  // Compare inclusive bounds directly, including INT64_MAX.
  if (cmp.getPredicate() == arith::CmpIPredicate::sle)
    return *bound < tile.getDimSize(0);
  return cmp.getPredicate() == arith::CmpIPredicate::slt &&
         *bound <= tile.getDimSize(0);
}

std::optional<SmallVector<int32_t>>
getStrideGuardAxes(Operation *op, Value pointer, ArrayRef<int32_t> checks,
                   const AccessInfo &access) {
  if (auto load = dyn_cast<LoadOp>(op);
      load && !hasScalarOther(load, access.tile.getElementType()))
    return std::nullopt;
  if (access.mask.residual)
    return std::nullopt;
  if (const auto *bounds = access.bounds()) {
    if (bounds->getRank() != access.tile.getRank() ||
        (access.info.block && bounds->getRank() != 1) ||
        !llvm::all_of(bounds->offsets, [](OpFoldResult start) {
          return isConstantIntValue(start, 0);
        }))
      return std::nullopt;
  }

  SmallVector<int32_t> guards;
  if (checks.empty())
    return guards;
  auto advance = pointer.getDefiningOp<AdvanceOp>();
  auto make =
      (advance ? advance.getPtr() : pointer).getDefiningOp<MakeTensorPtrOp>();
  if (!make)
    return std::nullopt;
  for (int32_t axis : checks) {
    Value start = make.getOffsets()[axis];
    Value step = advance ? advance.getOffsets()[axis] : Value();
    if (ptr::detail::isKnownNonNegative(start) &&
        (!step || ptr::detail::isKnownNonNegative(step)))
      continue;
    auto base = getStaticConstInt(start);
    auto delta = step ? getStaticConstInt(step) : std::optional<int64_t>{0};
    if (base && delta) {
      // Both source coordinates are i32 and widen before the advance.
      if (*base + *delta < 0)
        return std::nullopt;
      continue;
    }
    if (needsBlockFallback(start) || (step && needsBlockFallback(step)))
      return std::nullopt;
    guards.push_back(axis);
  }
  return guards;
}

namespace {
// The template ABI takes signed i64 element offsets and extents. Keep the
// source integer SSA intact up to its original extension into the index domain.
Value asI64(OpFoldResult field, Location loc, ConversionPatternRewriter &rw) {
  if (auto c = getConstantIntValue(field))
    return rw.create<arith::ConstantIntOp>(loc, *c, 64);
  Value value = remapField(field, loc, rw);
  if (!value)
    return {};
  if (auto cast = value.getDefiningOp<arith::IndexCastOp>();
      cast && value.getType().isIndex())
    value = cast.getIn();
  if (value.getType().isIndex())
    return rw.create<arith::IndexCastOp>(loc, rw.getI64Type(), value);
  if (value.getType().isInteger(64))
    return value;
  return rw.create<arith::ExtSIOp>(loc, rw.getI64Type(), value);
}

Value getStrideOther(LoadOp load, Type element, ConversionPatternRewriter &rw) {
  Value other = load.getOther();
  if (!other)
    return loadPadding(load, element, rw);
  if (auto splat = other.getDefiningOp<SplatOp>())
    return rw.getRemappedValue(splat.getSrc());
  DenseElementsAttr dense;
  if (!matchPattern(other, m_Constant(&dense)) || !dense.isSplat())
    return {};
  return rw.create<arith::ConstantOp>(
      load.getLoc(), cast<TypedAttr>(dense.getSplatValue<Attribute>()));
}

// A mask limits the tile prefix. A checked axis also ends at the parent
// extent, measured from the logical coordinate, not the physical GM offset.
LogicalResult getPrefixLengths(const AccessInfo &access,
                               ArrayRef<int32_t> checks,
                               ArrayRef<int32_t> guardAxes, Location loc,
                               SmallVectorImpl<Value> &numels, Value &guard,
                               ConversionPatternRewriter &rw) {
  Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 64);
  for (auto [axis, size] : llvm::enumerate(access.tile.getShape())) {
    Value count = rw.create<arith::ConstantIntOp>(loc, size, 64);
    auto limit = [&](Value n) {
      Value clamped = rw.create<arith::MaxSIOp>(loc, n, zero);
      count = rw.create<arith::MinSIOp>(loc, count, clamped);
    };
    if (const auto *bounds = access.bounds()) {
      Value dim = asI64(bounds->dims[axis], loc, rw);
      if (!dim)
        return failure();
      limit(dim);
    }
    if (llvm::is_contained(checks, static_cast<int32_t>(axis))) {
      const auto &block = *access.info.block;
      Value origin = asI64(block.coordinateOffsets[axis], loc, rw);
      Value extent = asI64(block.parentShape[axis], loc, rw);
      if (!origin || !extent)
        return failure();
      limit(rw.create<arith::SubIOp>(loc, extent, origin));
      if (llvm::is_contained(guardAxes, static_cast<int32_t>(axis))) {
        Value valid = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                               origin, zero);
        if (guard)
          valid = rw.create<arith::AndIOp>(loc, guard, valid);
        guard = valid;
      }
    }
    numels.push_back(count);
  }
  return success();
}

// Only high-rank block pointers need an explicit lane offset tensor. Ordinary
// addptr already has one in PtrInfo. Build the checked predicate from the same
// i64 lane coordinates used for the displacement on each axis.
Value getBlockIndirectOffsets(const AccessInfo &access,
                              ArrayRef<int32_t> checks, Value &mask,
                              Location loc, ConversionPatternRewriter &rw) {
  const auto &info = access.info;
  auto shape = access.tile.getShape();
  Type i64 = rw.getI64Type();
  Value start = asI64(info.offsets.scalarOffset, loc, rw);
  if (!start)
    return {};
  Value offsets =
      rw.create<SplatOp>(loc, RankedTensorType::get(shape, i64), start);
  for (auto [axis, size] : llvm::enumerate(shape)) {
    Value stride = asI64(info.offsets.axes[axis].stride, loc, rw);
    if (!stride)
      return {};
    auto broadcast = [&, axis = axis](Value v, Type element) -> Value {
      for (unsigned d = 0; d < shape.size(); ++d)
        if (d != axis)
          v = rw.create<ExpandDimsOp>(loc, v, d);
      return rw.create<BroadcastOp>(loc, RankedTensorType::get(shape, element),
                                    v);
    };
    auto lanes = RankedTensorType::get({size}, i64);
    auto splat = [&](Value v) -> Value {
      return rw.create<SplatOp>(loc, lanes, v);
    };
    Value range = rw.create<MakeRangeOp>(
        loc, RankedTensorType::get({size}, rw.getI32Type()), 0,
        static_cast<int32_t>(size));
    Value index = rw.create<arith::ExtSIOp>(loc, lanes, range);
    Value delta = rw.create<arith::MulIOp>(loc, index, splat(stride));
    offsets = rw.create<arith::AddIOp>(loc, offsets, broadcast(delta, i64));
    if (!llvm::is_contained(checks, static_cast<int32_t>(axis)))
      continue;
    Value origin = asI64(info.block->coordinateOffsets[axis], loc, rw);
    Value extent = asI64(info.block->parentShape[axis], loc, rw);
    if (!origin || !extent)
      return {};
    Value coord = rw.create<arith::AddIOp>(loc, index, splat(origin));
    Value zero = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(lanes));
    Value lower =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, coord, zero);
    Value upper = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                           coord, splat(extent));
    Value valid =
        broadcast(rw.create<arith::AndIOp>(loc, lower, upper), rw.getI1Type());
    if (mask)
      valid = rw.create<arith::AndIOp>(loc, mask, valid);
    mask = valid;
  }
  return offsets;
}

} // namespace

template <typename Op>
LogicalResult emitStridedIndirect(Op op, typename Op::Adaptor adaptor,
                                  const AccessInfo &access, bool isVolatile,
                                  ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  auto base = resolveTemplateBase(access.info, loc, rw);
  if (failed(base))
    return op.emitError("cannot resolve base for strided indirect access");
  Value mask = adaptor.getMask();
  Value offsets = access.info.block
                      ? getBlockIndirectOffsets(access, op.getBoundaryCheck(),
                                                mask, loc, rw)
                      : remapField(access.info.offsets.fullOffsets, loc, rw);
  if (!offsets)
    return op.emitError("cannot materialize strided indirect offsets");
  offsets = addIndirectBaseOffset(*base, offsets, loc, rw);
  Value data;
  if constexpr (std::is_same_v<Op, LoadOp>) {
    data = adaptor.getOther();
    if (!data && !op.getBoundaryCheck().empty()) {
      Value padding = loadPadding(op, access.tile.getElementType(), rw);
      data = rw.create<SplatOp>(loc, access.tile, padding);
    }
  } else {
    data = adaptor.getValue();
  }
  // The static-stride ABI preserves all dimensions, including singleton axes.
  emitIndirectCall(op, *base, offsets, mask, data, isVolatile, rw);
  return success();
}

template <typename Op>
LogicalResult emitStrideTemplate(Op op, typename Op::Adaptor adaptor,
                                 const AccessInfo &access,
                                 ArrayRef<int32_t> guardAxes,
                                 llvm::function_ref<LogicalResult(Op)> fallback,
                                 ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  auto base = resolveTemplateBase(access.info, loc, rw);
  Value offset = asI64(access.info.offsets.scalarOffset, loc, rw);
  if (failed(base) || !offset)
    return op.emitError("cannot resolve stride template address");
  // Stride adds the GM descriptor offset itself, unlike Indirect.
  SmallVector<Value> strides, numels;
  for (const auto &axis : access.info.offsets.axes) {
    Value stride = asI64(axis.stride, loc, rw);
    if (!stride)
      return op.emitError("cannot remap template stride");
    strides.push_back(stride);
  }
  Value condition;
  if (failed(getPrefixLengths(access, op.getBoundaryCheck(), guardAxes, loc,
                              numels, condition, rw)))
    return op.emitError("cannot remap stride template bounds");
  // A dynamic outer pitch can repeat or reverse rows. The ordinary
  // boundary-aware lowering handles those cases, including zero pitch.
  for (auto [axis, stride] : llvm::enumerate(strides)) {
    if (getConstantIntValue(access.info.offsets.axes[axis].stride))
      continue;
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 64);
    auto pred = access.tile.getDimSize(axis) == 1 ? arith::CmpIPredicate::sge
                                                  : arith::CmpIPredicate::sgt;
    Value valid = rw.create<arith::CmpIOp>(loc, pred, stride, zero);
    condition =
        condition ? rw.create<arith::AndIOp>(loc, condition, valid).getResult()
                  : valid;
  }
  Value data;
  if constexpr (std::is_same_v<Op, LoadOp>)
    data = getStrideOther(op, access.tile.getElementType(), rw);
  else
    data = adaptor.getValue();
  if (!data)
    return op.emitError("cannot remap stride template data");

  Operation *call =
      createStrideCall(op, *base, offset, data, strides, numels, rw);
  if (!condition) {
    rw.replaceOp(op, call->getResults());
    return success();
  }

  // Reuse the same AccessInfo and adaptor for the fallback without
  // re-entering the matcher.
  rw.setInsertionPoint(call);
  auto choice =
      rw.create<scf::IfOp>(loc, op->getResultTypes(), condition, true);
  rw.moveOpBefore(call, choice.thenBlock(), choice.thenBlock()->begin());
  if constexpr (std::is_same_v<Op, LoadOp>) {
    rw.setInsertionPointToEnd(choice.thenBlock());
    rw.create<scf::YieldOp>(loc, call->getResults());
  }
  rw.setInsertionPointToStart(choice.elseBlock());
  Op slow = cast<Op>(rw.clone(*op.getOperation()));
  if constexpr (std::is_same_v<Op, LoadOp>)
    rw.create<scf::YieldOp>(loc, slow->getResults());
  rw.setInsertionPoint(slow);
  if (failed(fallback(slow)))
    return failure();
  rw.replaceOp(op, choice.getResults());
  return success();
}

template LogicalResult
emitStrideTemplate(LoadOp, LoadOp::Adaptor, const AccessInfo &,
                   ArrayRef<int32_t>, llvm::function_ref<LogicalResult(LoadOp)>,
                   ConversionPatternRewriter &);
template LogicalResult emitStrideTemplate(
    StoreOp, StoreOp::Adaptor, const AccessInfo &, ArrayRef<int32_t>,
    llvm::function_ref<LogicalResult(StoreOp)>, ConversionPatternRewriter &);
template LogicalResult emitStridedIndirect(LoadOp, LoadOp::Adaptor,
                                           const AccessInfo &, bool,
                                           ConversionPatternRewriter &);
template LogicalResult emitStridedIndirect(StoreOp, StoreOp::Adaptor,
                                           const AccessInfo &, bool,
                                           ConversionPatternRewriter &);

} // namespace mlir::triton::memory_access
