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

#include "AccessFacts.h"
#include "../PointerBoundary.h"
#include "TritonControlFlowOpt/ControlFlowRewrite.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

namespace mlir::triton::memory_access {
Value getMask(Operation *op) {
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case<LoadOp, StoreOp, AtomicRMWOp>(
          [](auto access) { return access.getMask(); })
      .Default([](Operation *) { return Value{}; });
}

// A returned tensor of pointers crosses the ABI as a tensor of byte addresses.
// Record the numerical SSA before the original producers are rewritten.
static LogicalResult
collectReturnedAddresses(ModuleOp module, DenseMap<OpOperand *, Value> &out) {
  auto walk = module.walk([&](triton::ReturnOp ret) {
    OpBuilder builder(ret);
    PointerAddressBuilder addresses(builder);
    for (OpOperand &operand : ret->getOpOperands()) {
      Value v = operand.get();
      if (!isa<RankedTensorType>(v.getType()) ||
          !containsTritonPointer(v.getType()))
        continue;
      auto address = addresses.get(v);
      if (failed(address)) {
        ret.emitError("cannot materialize returned pointer tensor");
        return WalkResult::interrupt();
      }
      out[&operand] = *address;
    }
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

// CFO owns these qualitative proofs. Import them at the consumer boundary;
// obtain numerical origins/strides from the current complete offset SSA.
// The public analysis remains independent of conversion-pass attributes.
static LogicalResult importPointerDescriptorFacts(Operation *root,
                                                  ptr::PtrAnalysis &analysis) {
  SmallVector<triton::AddPtrOp> rebuilds;
  root->walk([&](triton::AddPtrOp op) {
    if (op->hasAttr(controlflow::kPointerDescriptorStructuredAxesAttr))
      rebuilds.push_back(op);
  });
  SmallVector<std::pair<Value, ptr::PtrInfo>, 0> known;
  OpBuilder &builder = analysis.getBuilder();
  OpBuilder::InsertionGuard guard(builder);
  for (auto rebuild : rebuilds) {
    auto axes = rebuild->getAttrOfType<DenseI32ArrayAttr>(
        controlflow::kPointerDescriptorStructuredAxesAttr);
    auto type = dyn_cast<RankedTensorType>(rebuild.getOffset().getType());
    // These proofs describe the offset independently of the pointer base.
    // CFO also rebuilds pointers with a different base in each lane.
    if (!rebuild->hasAttr(controlflow::kPointerDescriptorRebuildAttr) ||
        !axes || !type || !type.hasStaticShape() ||
        axes.size() != type.getRank() ||
        llvm::any_of(axes.asArrayRef(),
                     [](int32_t axis) { return axis != 0 && axis != 1; }))
      return rebuild.emitError("invalid pointer descriptor axis handoff");
    if (auto form =
            rebuild->getAttr(controlflow::kPointerDescriptorOffsetFormAttr)) {
      auto name = dyn_cast<StringAttr>(form);
      if (!name || name.getValue() != controlflow::kStrided1DOffsetForm ||
          type.getRank() != 1 || axes[0] != 1)
        return rebuild.emitError("invalid pointer descriptor offset form");
    }
    auto info = analysis.analyze(rebuild.getOffset());
    if (failed(info))
      return failure();
    bool needsProof =
        llvm::any_of(llvm::enumerate(axes.asArrayRef()), [&](auto axis) {
          return axis.value() == 1 && info->offsets.axes[axis.index()].kind ==
                                          ptr::AxisKind::Unknown;
        });
    if (!needsProof)
      continue;
    // The imported key can have users before this rebuild or in sibling
    // regions. Its sampled fields must be available to all of those users.
    builder.setInsertionPointAfterValue(rebuild.getOffset());
    SmallVector<Value> indices(
        type.getRank(),
        builder.create<arith::ConstantIndexOp>(rebuild.getLoc(), 0));
    auto sample = [&]() -> Value {
      Value value = builder.create<tensor::ExtractOp>(
          rebuild.getLoc(), rebuild.getOffset(), indices);
      return *castIntegerLike(builder, rebuild.getLoc(), value,
                              builder.getIndexType());
    };
    Value origin = sample();
    info->offsets.scalarOffset = origin;
    for (auto [dim, proved] : llvm::enumerate(axes.asArrayRef())) {
      if (!proved || info->offsets.axes[dim].kind != ptr::AxisKind::Unknown)
        continue;
      if (type.getDimSize(dim) == 1) {
        info->offsets.axes[dim] = {ptr::AxisKind::Invariant,
                                   builder.getIndexAttr(0)};
        continue;
      }
      Value zero = indices[dim];
      indices[dim] =
          builder.create<arith::ConstantIndexOp>(rebuild.getLoc(), 1);
      Value stride =
          builder.create<arith::SubIOp>(rebuild.getLoc(), sample(), origin);
      indices[dim] = zero;
      info->offsets.axes[dim] = {ptr::AxisKind::Structured, stride};
    }
    known.emplace_back(rebuild.getOffset(), *info);
  }
  if (failed(analysis.reset(known)))
    return failure();
  SmallVector<Operation *> customOps;
  root->walk([&](Operation *op) {
    if (isDistributedTypeCustomOp(op))
      customOps.push_back(op);
  });
  for (Operation *op : customOps) {
    auto sources = op->getAttrOfType<DenseI32ArrayAttr>(
        ConverterUtils::customSrcPtrIndexAttrName);
    if (!sources)
      continue;
    for (auto result : op->getResults()) {
      auto type = dyn_cast<RankedTensorType>(result.getType());
      if (!type || !isa<triton::PointerType>(type.getElementType()))
        continue;
      unsigned index = result.getResultNumber();
      if (index >= sources.size() || sources[index] < 0 ||
          sources[index] >= op->getNumOperands())
        return op->emitError("invalid custom pointer layout source");
      auto layout = analysis.analyze(op->getOperand(sources[index]));
      if (failed(layout) || !layout->hasScalarBase() || layout->block ||
          layout->offsets.getShape() != type.getShape())
        return op->emitError(
            "custom pointer result requires a compatible scalar-base layout");
      // A distributed custom result is converted to one memref allocation.
      // This explicit type bridge names that allocation; SrcPtrIndex
      // contributes its layout, never the input allocation's address.
      Value base;
      for (Operation *user : result.getUsers()) {
        if (auto cast = dyn_cast<UnrealizedConversionCastOp>(user);
            cast && cast.getInputs().size() == 1 &&
            cast.getOutputs().size() == 1 &&
            cast.getOutputs()[0].getType() == type.getElementType()) {
          base = cast.getOutputs()[0];
          break;
        }
      }
      if (!base) {
        builder.setInsertionPointAfter(op);
        base = builder
                   .create<UnrealizedConversionCastOp>(
                       op->getLoc(), type.getElementType(), result)
                   .getResult(0);
      }
      layout->base = base;
      if (failed(analysis.setInfo(result, *layout)))
        return failure();
    }
  }
  return success();
}

static LogicalResult collectMemoryPointerInfos(ModuleOp module,
                                               MemoryPointerInfos &infos) {
  infos.clear();
  llvm::SetVector<Value> values;
  module.walk([&](Operation *op) {
    for (Value value : op->getOperands())
      if (isMemoryPointerType(value.getType()))
        values.insert(value);
  });
  OpBuilder builder(module.getContext());
  ptr::PtrAnalysis analysis(builder);
  if (failed(importPointerDescriptorFacts(module, analysis)))
    return failure();
  for (unsigned i = 0; i < values.size(); ++i) {
    Value value = values[i];
    auto info = analysis.analyze(value);
    if (auto cast = value.getDefiningOp<triton::BitcastOp>();
        failed(info) && cast) {
      // A missed layout may still use the exact byte address. A statically
      // misaligned widening cast has already been diagnosed by the analysis.
      unsigned src =
          ptr::detail::getPointeeStorageWidth(cast.getSrc().getType());
      unsigned dst = ptr::detail::getPointeeStorageWidth(cast.getType());
      if (src && dst > src) {
        auto source = analysis.analyze(cast.getSrc());
        if (succeeded(source) &&
            ptr::detail::findNondivisibleOffset(source->offsets, dst / src))
          return failure();
      }
    }
    // A pointer with no decomposition still carries its own exact byte address.
    if (failed(info))
      info = ptr::detail::buildPointerInfo(value, builder);
    if (failed(info))
      continue;
    infos.try_emplace(value, *info);
    // A tensor bitcast can introduce a scalar pointer base. Its own address
    // conversion needs the same source facts as pre-existing pointer users.
    if (info->base) {
      values.insert(info->base);
      if (auto *producer = info->base.getDefiningOp())
        for (Value operand : producer->getOperands())
          if (isMemoryPointerType(operand.getType()))
            values.insert(operand);
    }
  }
  return success();
}

// Compare displacements outside the common pointer expression. This avoids
// reassociating any i32 operations inside the original address.
static bool isNextElement(Value first, Value second) {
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

// A wide read covers precisely the union of two adjacent unmasked loads.
// A lone even or odd load can sit on the edge of its allocation.
static void collectPairedLoads(ModuleOp module, AccessFacts &facts) {
  auto eligible = [&](LoadOp load) -> const ptr::PtrInfo * {
    if (load.getMask() || facts.volatileLoads.contains(load) ||
        !load.getBoundaryCheck().empty())
      return nullptr;
    auto it = facts.pointers.find(load.getPtr());
    if (it == facts.pointers.end())
      return nullptr;
    const auto &info = it->second;
    if (!info.hasScalarBase() || info.offsets.axes.empty() ||
        !info.offsets.axes.back().stride ||
        !isConstantIntValue(info.offsets.axes.back().stride, 2))
      return nullptr;
    return &info;
  };
  module.walk([&](LoadOp first) {
    const auto *a = eligible(first);
    if (!a)
      return;
    Operation *next = first->getNextNode();
    while (next && isMemoryEffectFree(next))
      next = next->getNextNode();
    auto second = dyn_cast_if_present<LoadOp>(next);
    if (!second || second.getType() != first.getType() ||
        second.getCache() != first.getCache() ||
        second.getEvict() != first.getEvict())
      return;
    const auto *b = eligible(second);
    if (!b || a->base != b->base)
      return;
    // The block emitter can normalize complementary constant origins
    // directly, including odd-before-even loads and higher-rank tiles.
    if (a->offsets.hasStructuredForm() && b->offsets.hasStructuredForm()) {
      auto x = getConstantIntValue(a->offsets.scalarOffset);
      auto y = getConstantIntValue(b->offsets.scalarOffset);
      if (x && y && (*x ^ *y) == 1) {
        for (auto [lhs, rhs] :
             llvm::zip_equal(a->offsets.axes, b->offsets.axes))
          if (!isEqualConstantIntOrValue(lhs.stride, rhs.stride))
            return;
        facts.pairedLoads.insert(first);
        facts.pairedLoads.insert(second);
        return;
      }
    }
    // A dynamic origin or outer stride need not be reconstructed in
    // order to identify adjacent pointers with a common SSA base.
    auto tile = cast<RankedTensorType>(first.getType());
    if (tile.hasStaticShape() && tile.getRank() <= 2 &&
        tile.getElementType().isIntOrFloat() &&
        !tile.getElementType().isInteger(1) && a->offsets.fullOffsets &&
        a->offsets.axes.back().kind == ptr::AxisKind::Structured &&
        isNextElement(first.getPtr(), second.getPtr()))
      facts.adjacentLoads.try_emplace(first, second);
  });
}

LogicalResult analyzeMemoryAccesses(ModuleOp module, AccessFacts &facts) {
  if (failed(collectReturnedAddresses(module, facts.returnedAddresses)) ||
      failed(collectMemoryPointerInfos(module, facts.pointers)))
    return failure();
  // Each reconstructed base dominates every access that uses it. Put it at
  // its original definition, including inside the proper SCF region.
  for (const auto &entry : facts.pointers) {
    Value base = entry.second.base;
    if (!base || entry.second.hasScalarBase() ||
        facts.laneBaseAddresses.count(base))
      continue;
    OpBuilder builder(module.getContext());
    builder.setInsertionPointAfterValue(base);
    PointerAddressBuilder addresses(builder);
    if (auto bytes = addresses.get(base); succeeded(bytes))
      facts.laneBaseAddresses.try_emplace(base, *bytes);
  }
  module.walk([&](Operation *op) {
    if (isa<AtomicRMWOp, AtomicCASOp>(op)) {
      auto it = facts.pointers.find(op->getOperand(0));
      if (it != facts.pointers.end() &&
          ptr::detail::hasNonWrappingAccessOffsets(
              it->second.offsets.fullOffsets))
        facts.blockAtomicCandidates.insert(op);
    }
    if (auto load = dyn_cast<LoadOp>(op))
      if (load.getIsVolatile() ||
          ConverterUtils::requiresVolatileIndirectLoad(load.getPtr(), load))
        facts.volatileLoads.insert(op);
    Value mask = getMask(op);
    if (!mask || facts.masks.contains(mask))
      return;
    OpBuilder builder(module.getContext());
    // Shared bounds must dominate all users, including sibling branches.
    builder.setInsertionPointAfterValue(mask);
    facts.masks.try_emplace(mask, decomposeMask(mask, op->getLoc(), builder));
  });
  collectPairedLoads(module, facts);
  return success();
}

} // namespace mlir::triton::memory_access
