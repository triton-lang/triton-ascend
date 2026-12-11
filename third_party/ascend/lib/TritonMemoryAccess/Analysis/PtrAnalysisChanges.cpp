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

#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>

namespace mlir::triton::ptr {

//===----------------------------------------------------------------------===//
// Component preservation
//===----------------------------------------------------------------------===//

namespace {
ChangeInfo changesFor(const PtrInfo &layout, bool changed) {
  ChangeInfo result;
  result.base = changed;
  result.uniform = result.residual = !layout.block && changed;
  unsigned rank = layout.offsets.axes.size();
  result.strides.assign(rank, changed);
  if (layout.block) {
    result.parentShape.assign(rank, changed);
    result.coordinates.assign(rank, changed);
  }
  result.order = layout.block && changed;
  return result;
}

// The fields refer to the same fixed query/layout. True can only accumulate.
bool joinChanges(ChangeInfo &current, const ChangeInfo &incoming) {
  bool changed = false;
  auto join = [&](bool &field, bool next) {
    changed |= next && !field;
    field |= next;
  };
  join(current.base, incoming.base);
  join(current.uniform, incoming.uniform);
  join(current.residual, incoming.residual);
  join(current.order, incoming.order);
  auto joinVector = [&](SmallVectorImpl<bool> &fields, ArrayRef<bool> next) {
    for (auto [field, value] : llvm::zip_equal(fields, next))
      join(field, value);
  };
  joinVector(current.strides, incoming.strides);
  joinVector(current.parentShape, incoming.parentShape);
  joinVector(current.coordinates, incoming.coordinates);
  return changed;
}

ChangeInfo compareComponents(const PtrInfo &info, const PtrInfo &layout) {
  ChangeInfo result = changesFor(layout, true);
  if (bool(info.block) != bool(layout.block) ||
      info.hasScalarBase() != layout.hasScalarBase())
    return result;
  result.base = info.base != layout.base;
  for (unsigned i = 0; i < result.strides.size(); ++i) {
    const auto &lhs = info.offsets.axes[i], &rhs = layout.offsets.axes[i];
    if (lhs.kind != AxisKind::Unknown && rhs.kind != AxisKind::Unknown)
      result.strides[i] = !detail::equalConstant(lhs.stride, rhs.stride);
  }
  if (layout.block) {
    result.base = info.block->descriptorBase != layout.block->descriptorBase;
    result.order = info.block->order != layout.block->order;
    for (unsigned i = 0; i < result.coordinates.size(); ++i) {
      result.coordinates[i] = !detail::equalConstant(
          info.block->coordinateOffsets[i], layout.block->coordinateOffsets[i]);
      result.parentShape[i] = !detail::equalConstant(
          info.block->parentShape[i], layout.block->parentShape[i]);
    }
  } else if (info.offsets.hasStructuredForm() &&
             layout.offsets.hasStructuredForm()) {
    // Only a complete affine form has its origin as the uniform contribution
    // and no irregular part. Unknown axes do not imply zero residuals.
    result.uniform = !detail::equalConstant(info.offsets.scalarOffset,
                                            layout.offsets.scalarOffset);
    result.residual = false;
  }
  return result;
}

struct ChangeCarrier {
  Value argument;
  Value incoming;
  ChangeInfo changes;
};

// A new loop hypothesis invalidates its body facts, not facts defined outside
// it. This local memo is scoped to a single reference, unlike the numeric
// cache.
llvm::DenseMap<Value, ChangeInfo>
externalChanges(const llvm::DenseMap<Value, ChangeInfo> &cache,
                Operation *loop) {
  llvm::DenseMap<Value, ChangeInfo> result;
  for (const auto &[value, info] : cache) {
    Value source = value;
    Operation *owner = source.getParentBlock()->getParentOp();
    if (!loop->isAncestor(owner))
      result.insert({value, info});
  }
  return result;
}
} // namespace

FailureOr<ChangeInfo> PtrAnalysis::analyzeChanges(Value value, Value reference,
                                                  Value initial) {
  if (!initial)
    initial = reference;
  if (!value || !reference || !initial ||
      value.getType() != reference.getType() ||
      initial.getType() != reference.getType() ||
      (!detail::isOrdinaryPtrType(reference.getType()) &&
       !detail::isBlockPtrType(reference.getType())))
    return failure();
  auto layout = analyze(initial);
  if (failed(layout))
    return failure();
  llvm::DenseMap<Value, ChangeInfo> cache;
  if (auto argument = dyn_cast<BlockArgument>(reference)) {
    Operation *loop = argument.getOwner()->getParentOp();
    if (isa<scf::ForOp, scf::WhileOp>(loop) &&
        !loop->isAncestor(initial.getParentBlock()->getParentOp())) {
      // Compare all carried fields to this fixed initial value first. This
      // includes the target argument: if its field varies, equality to an
      // unrelated argument's initial field says nothing about current values.
      llvm::DenseMap<Value, ChangeInfo> invariants;
      computeLoopChanges(loop, initial, initial, *layout, invariants);
      auto target = invariants.find(reference);
      if (target != invariants.end()) {
        for (const auto &[candidate, changes] : invariants) {
          auto other = dyn_cast<BlockArgument>(candidate);
          if (candidate == reference || !other ||
              other.getOwner()->getParentOp() != loop)
            continue;
          ChangeInfo relative = changes;
          joinChanges(relative, target->second);
          cache.try_emplace(candidate, std::move(relative));
        }
      }
    }
  }
  return computeChanges(value, reference, initial, *layout, cache);
}

void PtrAnalysis::computeLoopChanges(Operation *loop, Value reference,
                                     Value initial, const PtrInfo &layout,
                                     llvm::DenseMap<Value, ChangeInfo> &cache) {
  SmallVector<ChangeCarrier> before, after;
  auto query = [&](Value value, llvm::DenseMap<Value, ChangeInfo> &local) {
    return computeChanges(value, reference, initial, layout, local);
  };
  auto queryInitial = [&](Value value) {
    ChangeInfo result = query(value, cache);
    if (reference != initial || value == initial)
      return result;
    auto info = analyze(value);
    if (failed(info))
      return result;
    // With a fixed reference, compare the completed initial expressions too:
    // different addptr chains can still have identical final strides. Keep
    // preservation proved by either this comparison or the transfer rules,
    // which can also prove zero increments on otherwise unknown axes.
    ChangeInfo concrete = compareComponents(*info, layout);
    // An opaque current pointer may become a fresh base with zero offsets.
    // Those fields cannot refine facts expressed relative to the old base.
    if (concrete.base)
      return result;
    result.base &= concrete.base;
    result.uniform &= concrete.uniform;
    result.residual &= concrete.residual;
    result.order &= concrete.order;
    for (auto [field, other] :
         llvm::zip_equal(result.strides, concrete.strides))
      field &= other;
    for (auto [field, other] :
         llvm::zip_equal(result.parentShape, concrete.parentShape))
      field &= other;
    for (auto [field, other] :
         llvm::zip_equal(result.coordinates, concrete.coordinates))
      field &= other;
    cache.insert_or_assign(value, result);
    return result;
  };
  if (auto op = dyn_cast<scf::ForOp>(loop)) {
    auto yields =
        cast<scf::YieldOp>(op.getBody()->getTerminator()).getOperands();
    for (auto [arg, init, yielded] :
         llvm::zip_equal(op.getRegionIterArgs(), op.getInitArgs(), yields))
      if (arg.getType() == reference.getType())
        before.push_back({arg, yielded, queryInitial(init)});
  } else {
    auto whileOp = cast<scf::WhileOp>(loop);
    for (auto [arg, init, yielded] :
         llvm::zip_equal(whileOp.getBeforeArguments(), whileOp.getInits(),
                         whileOp.getYieldOp().getOperands()))
      if (arg.getType() == reference.getType())
        before.push_back({arg, yielded, queryInitial(init)});
    auto local = externalChanges(cache, loop);
    for (const auto &carrier : before)
      local.insert_or_assign(carrier.argument, carrier.changes);
    for (auto [arg, condition] : llvm::zip_equal(
             whileOp.getAfterArguments(), whileOp.getConditionOp().getArgs()))
      if (arg.getType() == reference.getType())
        after.push_back({arg, condition, query(condition, local)});
  }

  auto external = externalChanges(cache, loop);
  bool changed;
  do {
    auto local = external;
    for (ArrayRef<ChangeCarrier> carriers :
         {ArrayRef<ChangeCarrier>(before), ArrayRef<ChangeCarrier>(after)})
      for (const auto &carrier : carriers)
        local.insert_or_assign(carrier.argument, carrier.changes);
    changed = false;
    for (auto *carriers : {&before, &after})
      for (auto &carrier : *carriers)
        changed |= joinChanges(carrier.changes, query(carrier.incoming, local));
  } while (changed);

  for (ArrayRef<ChangeCarrier> carriers :
       {ArrayRef<ChangeCarrier>(before), ArrayRef<ChangeCarrier>(after)})
    for (const auto &carrier : carriers)
      cache.insert_or_assign(carrier.argument, carrier.changes);
  if (auto op = dyn_cast<scf::ForOp>(loop)) {
    for (auto [result, argument] :
         llvm::zip_equal(op.getResults(), op.getRegionIterArgs()))
      if (result.getType() == reference.getType())
        cache.insert_or_assign(result, cache.lookup(argument));
  } else {
    auto whileOp = cast<scf::WhileOp>(loop);
    for (auto [result, argument] :
         llvm::zip_equal(whileOp.getResults(), whileOp.getAfterArguments()))
      if (result.getType() == reference.getType())
        cache.insert_or_assign(result, cache.lookup(argument));
  }
}

ChangeInfo
PtrAnalysis::computeChanges(Value value, Value reference, Value initial,
                            const PtrInfo &layout,
                            llvm::DenseMap<Value, ChangeInfo> &cache) {
  if (auto found = cache.find(value); found != cache.end())
    return found->second;
  auto remember = [&](ChangeInfo info) {
    cache.insert_or_assign(value, info);
    return info;
  };
  if (value == reference || value == initial)
    return remember(changesFor(layout, false));
  auto unknown = changesFor(layout, true);
  if (value.getType() != reference.getType())
    return remember(std::move(unknown));
  // Only the enclosing-loop fixed point may supply a fact for another
  // parameter. Equal initial values alone do not establish current equality.
  if (isa<BlockArgument>(value))
    return remember(std::move(unknown));
  auto query = [&](Value input) {
    return computeChanges(input, reference, initial, layout, cache);
  };

  if (auto op = value.getDefiningOp<triton::AddPtrOp>()) {
    ChangeInfo result = query(op.getPtr());
    auto delta = analyze(op.getOffset());
    if (failed(delta)) {
      result.uniform = result.residual = true;
      std::fill(result.strides.begin(), result.strides.end(), true);
      return remember(std::move(result));
    }
    const OffsetInfo &offset = delta->offsets;
    if (offset.isUniform()) {
      // Each increment is widened before address accumulation. Adding a
      // uniform increment cannot change the residual, even on opaque axes.
      result.uniform |= !detail::zero(offset.scalarOffset);
    } else {
      auto width = detail::getIntegerWidth(op.getOffset().getType());
      bool separable =
          offset.hasStructuredForm() &&
          (*width == 64 || detail::decompositionFitsSigned(offset, *width));
      if (separable) {
        result.uniform |= !detail::zero(offset.scalarOffset);
        for (unsigned i = 0; i < result.strides.size(); ++i) {
          bool changed = !detail::zero(offset.axes[i].stride);
          if (layout.offsets.axes[i].kind == AxisKind::Unknown)
            result.residual |= changed;
          else
            result.strides[i] |= changed;
        }
      } else {
        result.uniform = result.residual = true;
        std::fill(result.strides.begin(), result.strides.end(), true);
      }
    }
    return remember(std::move(result));
  }
  if (auto op = value.getDefiningOp<triton::AdvanceOp>()) {
    ChangeInfo result = query(op.getPtr());
    for (auto [i, delta] : llvm::enumerate(op.getOffsets())) {
      auto info = analyze(delta);
      result.coordinates[i] |=
          failed(info) || !detail::zero(info->offsets.scalarOffset);
    }
    return remember(std::move(result));
  }
  if (auto op = value.getDefiningOp<arith::SelectOp>()) {
    ChangeInfo result = query(op.getTrueValue());
    joinChanges(result, query(op.getFalseValue()));
    if (isa<RankedTensorType>(op.getCondition().getType())) {
      auto condition = analyze(op.getCondition());
      if (failed(condition) || !condition->offsets.isUniform()) {
        // Selecting different uniform offsets lane by lane can create a new
        // residual. Per-branch preservation alone does not describe that mix.
        result.uniform = result.residual = true;
        std::fill(result.strides.begin(), result.strides.end(), true);
      }
    }
    return remember(std::move(result));
  }
  if (auto op = value.getDefiningOp<scf::IfOp>()) {
    unsigned index = cast<OpResult>(value).getResultNumber();
    ChangeInfo result = query(op.thenYield().getOperand(index));
    joinChanges(result, query(op.elseYield().getOperand(index)));
    return remember(std::move(result));
  }

  // The same solver handles nested results and enclosing argument invariants.
  if (Operation *op = value.getDefiningOp();
      isa<scf::ForOp, scf::WhileOp>(op)) {
    computeLoopChanges(op, reference, initial, layout, cache);
    return cache.lookup(value);
  }

  // Compare available concrete fields for independent expressions, notably two
  // make_tensor_ptr operations sharing all operands except one shape field.
  // These are actual values, not numeric guesses for current loop parameters.
  auto info = analyze(value);
  if (failed(info))
    return remember(std::move(unknown));
  return remember(compareComponents(*info, layout));
}

} // namespace mlir::triton::ptr
