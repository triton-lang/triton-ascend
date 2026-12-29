/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Traits.h"
#include "llvm/ADT/STLExtras.h"
#include <cstdlib>
#include <optional>
#include <type_traits>
#include <utility>

namespace mlir::triton::memory_access {
namespace {

// Combining moves a read earlier or a write later. Do not cross effects or
// regions, including a memory-free loop that may never reach the next access.
Operation *previousAccess(Operation *op) {
  Operation *prev = op->getPrevNode();
  while (prev && !prev->getNumRegions() && isPure(prev))
    prev = prev->getPrevNode();
  return prev;
}

bool canWidenInterleavedTile(Type tileType, Type pointerType) {
  auto tile = dyn_cast<RankedTensorType>(tileType);
  auto pointers = dyn_cast<RankedTensorType>(pointerType);
  return tile && pointers && !tile.getEncoding() && !pointers.getEncoding() &&
         tile.hasStaticShape() && tile.getRank() > 0 &&
         tile.getShape().back() > 1 &&
         tile.getNumElements() <= OpTrait::impl::maxTensorNumElements / 2 &&
         tile.getElementType().isIntOrFloat() &&
         !tile.getElementType().isInteger(1);
}

bool hasInterleavedColumns(const ptr::PtrInfo &info) {
  const auto &offsets = info.offsets;
  return info.hasScalarBase() && !offsets.axes.empty() &&
         offsets.axes.back().kind == ptr::AxisKind::Structured &&
         isConstantIntValue(offsets.axes.back().stride, 2);
}

// Compare displacements outside a shared pointer expression. Each addptr
// widens its own increment before accumulation, including narrow integers.
bool isNextElement(Value first, Value second) {
  auto b = second.getDefiningOp<AddPtrOp>();
  if (!b)
    return false;
  auto y = ptr::detail::getIntegerConstant(b.getOffset(), 64);
  if (failed(y))
    return false;
  if (b.getPtr() == first)
    return y->isOne();
  auto a = first.getDefiningOp<AddPtrOp>();
  if (!a || a.getPtr() != b.getPtr())
    return false;
  auto x = ptr::detail::getIntegerConstant(a.getOffset(), 64);
  return succeeded(x) && !x->isMaxSignedValue() && *x + 1 == *y;
}

// The supplied pointer starts in column zero or one of each wide row.
Value buildWidePointer(const ptr::PtrInfo &info, ArrayRef<int64_t> shape,
                       int64_t firstColumn, Location loc, IRRewriter &rw) {
  auto offsetType = RankedTensorType::get(shape, rw.getI64Type());
  Value rows;
  if (shape.size() == 1 && info.offsets.scalarOffset) {
    Value origin =
        getValueOrCreateConstantIndexOp(rw, loc, info.offsets.scalarOffset);
    Value offset =
        rw.createOrFold<arith::IndexCastOp>(loc, rw.getI64Type(), origin);
    rows = rw.create<SplatOp>(loc, offsetType, offset);
  } else {
    // Sample the exact first address of each row. This retains indexed
    // rows and the original source-width arithmetic. Broadcasting the unit
    // dimension makes the new column coordinate the only varying term.
    SmallVector<OpFoldResult> zeros(shape.size(), rw.getIndexAttr(0));
    SmallVector<OpFoldResult> steps(shape.size(), rw.getIndexAttr(1));
    auto sizes = getAsIndexOpFoldResult(rw.getContext(), shape);
    sizes.back() = rw.getIndexAttr(1);
    Value origins = rw.create<tensor::ExtractSliceOp>(
        loc, cast<Value>(info.offsets.fullOffsets), zeros, sizes, steps);
    rows = rw.create<BroadcastOp>(loc, offsetType, origins);
  }
  if (firstColumn) {
    Value one = rw.create<arith::ConstantOp>(loc, rw.getOneAttr(offsetType));
    rows = rw.create<arith::SubIOp>(loc, rows, one);
  }

  auto rangeType = RankedTensorType::get({shape.back()}, rw.getI32Type());
  Value columns = rw.create<MakeRangeOp>(loc, rangeType, 0, shape.back());
  if (shape.size() > 1) {
    for (unsigned axis = 0; axis + 1 < shape.size(); ++axis)
      columns = rw.create<ExpandDimsOp>(loc, columns, axis);
    columns =
        rw.create<BroadcastOp>(loc, offsetType.clone(rw.getI32Type()), columns);
  }
  auto ptrType = RankedTensorType::get(shape, info.base.getType());
  Value base = rw.create<SplatOp>(loc, ptrType, info.base);
  Value rowPtrs = rw.create<AddPtrOp>(loc, ptrType, base, rows);
  return rw.create<AddPtrOp>(loc, ptrType, rowPtrs, columns);
}

// Keep the analysis session local to a pair. The caller owns its temporary
// SSA values until the wide pointer has been built or the match is rejected.
template <typename Op>
std::optional<std::pair<ptr::PtrInfo, ptr::PtrInfo>>
analyzeColumns(Op first, Op second, AnalysisHelpers &helpers) {
  // A read samples the first pointer. A write may use either pointer as
  // its lower column and needs a regular layout for both.
  constexpr bool isStore = std::is_same_v<Op, StoreOp>;
  OpBuilder builder(isStore ? second : first, &helpers);
  ptr::PtrAnalysis analysis(builder, ptr::PtrAnalysis::Widening::RequireProof);
  auto a = analysis.analyze(first.getPtr());
  if (failed(a) || !hasInterleavedColumns(*a) ||
      !isa<Value>(a->offsets.fullOffsets) ||
      (isStore && !a->offsets.hasStructuredForm()))
    return std::nullopt;
  auto b = analysis.analyze(second.getPtr());
  if (failed(b) || !hasInterleavedColumns(*b) || a->base != b->base)
    return std::nullopt;
  if (isStore &&
      (!b->offsets.hasStructuredForm() || !isa<Value>(b->offsets.fullOffsets)))
    return std::nullopt;
  return std::make_pair(std::move(*a), std::move(*b));
}

SmallVector<int64_t> getWideShape(RankedTensorType tile) {
  SmallVector<int64_t> shape(tile.getShape());
  shape.back() *= 2;
  return shape;
}

SmallVector<OpFoldResult> getColumnStrides(RankedTensorType tile, Builder &b) {
  SmallVector<OpFoldResult> strides(tile.getRank(), b.getIndexAttr(1));
  strides.back() = b.getIndexAttr(2);
  return strides;
}

bool isCandidate(LoadOp load) {
  return canWidenInterleavedTile(load.getType(), load.getPtr().getType()) &&
         !load.getMask() && !load.getOther() && !load.getIsVolatile() &&
         load.getCache() != CacheModifier::CV &&
         load.getBoundaryCheck().empty() && !load.getPadding() &&
         !load->use_empty();
}

bool canReadTogether(LoadOp first, LoadOp second) {
  if (first->getBlock() != second->getBlock() ||
      first.getType() != second.getType() ||
      first.getPtr().getType() != second.getPtr().getType() ||
      first->getAttrDictionary() != second->getAttrDictionary())
    return false;
  return previousAccess(second) == first.getOperation() &&
         !ConverterUtils::requiresVolatileIndirectLoad(first.getPtr(), first) &&
         !ConverterUtils::requiresVolatileIndirectLoad(second.getPtr(), second);
}

// The first load supplies every row origin, even when the second pointer is
// defined later. Its starting column in the combined tile is either 0 or 1.
std::optional<int64_t> getLoadColumn(LoadOp first, LoadOp second,
                                     const ptr::PtrInfo &a,
                                     const ptr::PtrInfo &b,
                                     AccessTarget target) {
  if (a.offsets.hasStructuredForm() && b.offsets.hasStructuredForm()) {
    auto x = getConstantIntValue(a.offsets.scalarOffset);
    auto y = getConstantIntValue(b.offsets.scalarOffset);
    if (x && y && (*x ^ *y) == 1) {
      for (auto [lhs, rhs] : llvm::zip_equal(a.offsets.axes, b.offsets.axes))
        if (!isEqualConstantIntOrValue(lhs.stride, rhs.stride))
          return std::nullopt;
      // The last odd lane can overlap the next even row even when both
      // narrow views are independently disjoint.
      if (!hasDisjointLanes(a.offsets, /*laneWidth=*/2))
        return std::nullopt;
      return *x & 1;
    }
  }

  auto tile = cast<RankedTensorType>(first.getType());
  if (target.requiresCube || tile.getRank() > 2 ||
      !isNextElement(first.getPtr(), second.getPtr()))
    return std::nullopt;
  // Keep the two indirect reads on RegBase unless each indexed row can
  // fill whole UB blocks. Explicit SIMD can copy short rows serially.
  if (target.useTemplates() && tile.getRank() == 2) {
    constexpr int64_t ubBlockBits = 32 * 8;
    if (tile.getDimSize(0) <= 1 ||
        a.offsets.axes.front().kind != ptr::AxisKind::Unknown ||
        !supportsIndirectElement(tile.getElementType()) ||
        (2 * tile.getDimSize(1) * tile.getElementTypeBitWidth()) % ubBlockBits)
      return std::nullopt;
  }
  return 0;
}

void combineLoads(LoadOp first, LoadOp second, const ptr::PtrInfo &info,
                  int64_t firstColumn) {
  // Read at the first access so the wide value dominates both sets of users.
  IRRewriter rw(first);
  auto tile = cast<RankedTensorType>(first.getType());
  auto shape = getWideShape(tile);
  Value pointer =
      buildWidePointer(info, shape, firstColumn, first.getLoc(), rw);
  auto wide = rw.create<LoadOp>(first.getLoc(), pointer, first.getCache(),
                                first.getEvict(), /*isVolatile=*/false);
  wide->setDiscardableAttrs(first->getDiscardableAttrDictionary());

  SmallVector<OpFoldResult> starts(shape.size(), rw.getIndexAttr(0));
  auto strides = getColumnStrides(tile, rw);
  auto sizes = getAsIndexOpFoldResult(rw.getContext(), tile.getShape());
  auto slice = [&](Location loc, int64_t start) {
    starts.back() = rw.getIndexAttr(start);
    return rw.create<tensor::ExtractSliceOp>(loc, tile, wide, starts, sizes,
                                             strides);
  };
  auto lhs = slice(first.getLoc(), firstColumn);
  auto rhs = slice(second.getLoc(), 1 - firstColumn);
  rw.replaceOp(first, lhs);
  rw.replaceOp(second, rhs);
}

void combineLoadPairs(ModuleOp module, AccessTarget target) {
  SmallVector<LoadOp> loads;
  module.walk([&](LoadOp load) {
    if (isCandidate(load))
      loads.push_back(load);
  });
  for (unsigned i = 1; i < loads.size(); ++i) {
    LoadOp first = loads[i - 1], second = loads[i];
    if (!canReadTogether(first, second))
      continue;

    AnalysisHelpers helpers;
    auto pair = analyzeColumns(first, second, helpers);
    if (!pair)
      continue;
    auto &[a, b] = *pair;
    auto column = getLoadColumn(first, second, a, b, target);
    if (!column)
      continue;
    combineLoads(first, second, a, *column);
    ++i;
  }
}

bool isCandidate(StoreOp store) {
  // Keep checked views and partial writes for the final subview matcher.
  return !store.getMask() && store.getBoundaryCheck().empty() &&
         store.getCache() != CacheModifier::CV &&
         store->getDiscardableAttrs().empty() &&
         ptr::detail::getPointeeStorageWidth(store.getPtr().getType()) &&
         canWidenInterleavedTile(store.getValue().getType(),
                                 store.getPtr().getType());
}

// Equal strides and adjacent row origins prove coverage. Check the full
// two-element lanes. A pitch of 2*N-1 is legal for either N-element store
// alone, but the last odd element aliases the next row's first even element.
std::optional<int64_t> getStoreColumn(Value first, Value second,
                                      const ptr::PtrInfo &a,
                                      const ptr::PtrInfo &b) {
  if (!hasDisjointLanes(a.offsets, /*laneWidth=*/2))
    return std::nullopt;
  for (auto [x, y, size] :
       llvm::zip_equal(a.offsets.axes, b.offsets.axes, a.offsets.getShape())) {
    if (size == 1)
      continue;
    auto stride = getConstantIntValue(x.stride);
    if (!stride || *stride <= 0 || !isConstantIntValue(y.stride, *stride))
      return std::nullopt;
  }

  auto x = getConstantIntValue(a.offsets.scalarOffset);
  auto y = getConstantIntValue(b.offsets.scalarOffset);
  if (x && y) {
    // Let finalization handle negative static offsets as dynamic view slots.
    if (*x < 0 || *y < 0 || std::abs(*x - *y) != 1)
      return std::nullopt;
    return *x > *y ? 1 : 0;
  }

  // A common trailing bias can follow the lane selector on both pointers.
  // Cancel just this identical increment, preserving each addptr's width.
  auto lhs = first.getDefiningOp<AddPtrOp>();
  auto rhs = second.getDefiningOp<AddPtrOp>();
  if (lhs && rhs && lhs.getOffset() == rhs.getOffset()) {
    first = lhs.getPtr();
    second = rhs.getPtr();
  }
  if (isNextElement(first, second))
    return 0;
  if (isNextElement(second, first))
    return 1;
  return std::nullopt;
}

void combineStores(StoreOp first, StoreOp second, const ptr::PtrInfo &lower,
                   int64_t firstColumn) {
  // Sink to the second store so both values dominate the packed write.
  IRRewriter rw(second);
  Location loc = second.getLoc();
  auto tile = cast<RankedTensorType>(first.getValue().getType());
  auto shape = getWideShape(tile);
  Value pointer = buildWidePointer(lower, shape, /*firstColumn=*/0, loc, rw);
  Value empty = rw.create<tensor::EmptyOp>(loc, shape, tile.getElementType());
  SmallVector<OpFoldResult> starts(shape.size(), rw.getIndexAttr(0));
  auto strides = getColumnStrides(tile, rw);
  auto sizes = getAsIndexOpFoldResult(rw.getContext(), tile.getShape());
  auto insert = [&](StoreOp store, Value dest, int64_t start) -> Value {
    starts.back() = rw.getIndexAttr(start);
    return rw.create<tensor::InsertSliceOp>(store.getLoc(), store.getValue(),
                                            dest, starts, sizes, strides);
  };
  Value packed = insert(first, empty, firstColumn);
  packed = insert(second, packed, 1 - firstColumn);
  rw.create<StoreOp>(loc, pointer, packed, first.getCache(), first.getEvict());
  rw.eraseOp(first);
  rw.eraseOp(second);
}

void combineStorePairs(ModuleOp module) {
  module.walk([](StoreOp second) {
    if (!isCandidate(second))
      return;
    auto first = dyn_cast_if_present<StoreOp>(previousAccess(second));
    if (!first || !isCandidate(first) ||
        first.getPtr().getType() != second.getPtr().getType() ||
        first.getValue().getType() != second.getValue().getType() ||
        first.getCache() != second.getCache() ||
        first.getEvict() != second.getEvict())
      return;

    AnalysisHelpers helpers;
    auto pair = analyzeColumns(first, second, helpers);
    if (!pair)
      return;
    auto &[a, b] = *pair;
    auto column = getStoreColumn(first.getPtr(), second.getPtr(), a, b);
    if (column)
      combineStores(first, second, *column ? b : a, *column);
  });
}

} // namespace

void combineInterleavedAccesses(ModuleOp module, AccessTarget target) {
  combineLoadPairs(module, target);
  if (target.singleAiv())
    combineStorePairs(module);
}

} // namespace mlir::triton::memory_access
