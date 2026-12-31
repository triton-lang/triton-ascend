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

#include "TritonMemoryAccess/Analysis/AccessLayout.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <numeric>

namespace mlir::triton::memory_access {

// Sort strides to accept permutations. The span includes gaps between lanes.
bool hasDisjointLanes(ArrayRef<int64_t> shape, ArrayRef<OpFoldResult> strides,
                      int64_t laneWidth) {
  SmallVector<std::pair<int64_t, int64_t>> axes;
  for (auto [step, size] : llvm::zip_equal(strides, shape)) {
    if (size == 1)
      continue;
    if (!step)
      return false;
    auto stride = getConstantIntValue(step);
    if (!stride || *stride == 0 ||
        *stride == std::numeric_limits<int64_t>::min() ||
        ShapedType::isDynamic(size))
      return false;
    axes.emplace_back(std::abs(*stride), size);
  }
  llvm::sort(axes);
  assert(laneWidth > 0 && "expected a positive lane width");
  int64_t span = laneWidth;
  for (auto [stride, size] : axes) {
    int64_t delta;
    if (stride < span || llvm::MulOverflow(stride, size - 1, delta) ||
        llvm::AddOverflow(span, delta, span))
      return false;
  }
  return true;
}

bool hasDisjointLanes(const ptr::OffsetInfo &offsets, int64_t laneWidth) {
  return hasDisjointLanes(offsets.getShape(), ptr::detail::axisStrides(offsets),
                          laneWidth);
}

uint64_t getContiguousBytes(const ptr::OffsetInfo &offsets, Type element,
                            int64_t innerRun) {
  // A sub-axis ends at the digit boundary. Otherwise the contiguous suffix
  // can include complete preceding axes, regardless of the emitted loop nest.
  int64_t elements = innerRun;
  if (innerRun == offsets.getShape().back()) {
    for (int i = static_cast<int>(offsets.axes.size()) - 2; i >= 0; --i) {
      int64_t size = offsets.getShape()[i];
      if (size == 1)
        continue;
      if (size < 1 || !offsets.axes[i].stride ||
          !isConstantIntValue(offsets.axes[i].stride, elements))
        break;
      if (llvm::MulOverflow(elements, size, elements))
        return std::numeric_limits<uint64_t>::max();
    }
  }
  return llvm::SaturatingMultiply<uint64_t>(
      elements, llvm::divideCeil(element.getIntOrFloatBitWidth(), 8u));
}

int64_t getContiguousElements(const ptr::OffsetInfo &offsets,
                              ArrayRef<int32_t> order) {
  int64_t elements = 1;
  for (int32_t axis : llvm::reverse(order)) {
    if (offsets.getShape()[axis] == 1)
      continue;
    const auto &info = offsets.axes[axis];
    if (info.kind == ptr::AxisKind::Unknown)
      break;
    auto stride = getConstantIntValue(info.stride);
    if (!stride || *stride != elements)
      break;
    elements *= offsets.getShape()[axis];
  }
  return elements;
}

SmallVector<int32_t> getMemoryAccessPermutation(const ptr::PtrInfo &pointer) {
  const auto &offsets = pointer.offsets;
  auto shape = offsets.getShape();
  if (!pointer.hasScalarBase() || shape.size() < 2 ||
      llvm::any_of(shape, [](int64_t size) { return size <= 0; }))
    return {};
  SmallVector<int32_t> identity(shape.size());
  std::iota(identity.begin(), identity.end(), 0);
  SmallVector<int32_t> order = identity;
  if (pointer.block) {
    llvm::copy(llvm::reverse(pointer.block->order), order.begin());
    return order == identity ? SmallVector<int32_t>{} : order;
  }
  for (auto [axis, info] : llvm::enumerate(offsets.axes)) {
    // Keep exact mixed-radix offsets available to permutePointer. A reshaped
    // unknown axis can still participate in a rank-preserving permutation
    // because that helper rematerializes the residual from fullOffsets.
    // Repeated lanes are handled by MemoryShape, which also checks mask/value
    // invariance. A layout rewrite must keep every original lane.
    if (info.kind == ptr::AxisKind::Invariant && shape[axis] != 1)
      return {};
  }
  auto stride = [&](int32_t axis) -> std::optional<int64_t> {
    const auto &info = offsets.axes[axis];
    if (info.kind == ptr::AxisKind::Unknown)
      return std::nullopt;
    return getConstantIntValue(info.stride);
  };
  std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    auto lhs = stride(a), rhs = stride(b);
    if (!lhs || !rhs)
      return !lhs && rhs.has_value();
    // Unit axes have no memory displacement; keep them outside the dense tail.
    if (shape[a] == 1 || shape[b] == 1)
      return shape[a] == 1 && shape[b] != 1;
    return *lhs > *rhs;
  });
  if (getContiguousElements(offsets, order) <=
      getContiguousElements(offsets, identity))
    return {};
  return order;
}
} // namespace mlir::triton::memory_access
