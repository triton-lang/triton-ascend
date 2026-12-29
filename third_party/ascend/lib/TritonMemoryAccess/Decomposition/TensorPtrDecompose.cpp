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

#include "TensorPtrDecompose.h"

#include "ControlFlowRewrite.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::controlflow;

namespace {

// An offset is always expressed in elements of the original pointer. Keep
// exact, possibly irregular, i64 offsets. A uniform update needs only one
// scalar recurrence, even if the invariant initial offsets are irregular.
enum Field : unsigned { Base, Offsets, Delta };

bool hasScalarBase(const AnalyzedValue &value) {
  return value.components[Base].type.isInteger(64);
}

RankedTensorType offsetType(Type type) {
  return cast<RankedTensorType>(type).clone(
      IntegerType::get(type.getContext(), 64));
}

// Materialize zero in the enclosing function, so equivalent zero components
// from sibling branches also dominate the reconstructed result.
Value zeroField(OpBuilder &builder, Location loc, Type type) {
  OpBuilder::InsertionGuard guard(builder);
  Block *block = builder.getInsertionBlock();
  while (auto *parent = block->getParentOp()) {
    if (parent->hasTrait<OpTrait::IsIsolatedFromAbove>())
      break;
    block = parent->getBlock();
  }
  builder.setInsertionPointToStart(block);
  return builder.create<arith::ConstantOp>(loc, builder.getZeroAttr(type));
}

// A scalar recurrence also works for a compound uniform increment. Prove
// uniformity with the public analysis before rewriting the loop, which may
// otherwise hide this fact behind the irregular initial offsets.
void exposeUniformUpdates(ModuleOp module) {
  SmallVector<AddPtrOp> updates;
  module.walk([&](AddPtrOp add) {
    auto arg = dyn_cast<BlockArgument>(add.getPtr());
    if (arg && isa<RankedTensorType>(arg.getType()) &&
        isa<scf::ForOp, scf::WhileOp>(arg.getOwner()->getParentOp()) &&
        !mlir::triton::ptr::detail::isUniformInteger(add.getOffset()))
      updates.push_back(add);
  });
  OpBuilder builder(module.getContext());
  SmallVector<std::pair<AddPtrOp, OpFoldResult>> uniform;
  {
    ptr::PtrAnalysis analysis(builder,
                              ptr::PtrAnalysis::Widening::RequireProof);
    for (auto add : updates) {
      auto info = analysis.analyze(add.getOffset());
      if (succeeded(info) && info->offsets.isUniform())
        uniform.emplace_back(add, info->offsets.scalarOffset);
    }
  }
  for (auto [add, origin] : uniform) {
    builder.setInsertionPoint(add);
    auto type = cast<RankedTensorType>(add.getOffset().getType());
    Value value =
        getValueOrCreateConstantIndexOp(builder, add.getLoc(), origin);
    auto scalar =
        castIntegerLike(builder, add.getLoc(), value, type.getElementType());
    if (succeeded(scalar))
      add.getOffsetMutable().set(
          builder.create<SplatOp>(add.getLoc(), type, *scalar));
  }
}

class TensorPtrDecomposePolicy final : public ControlFlowRewritePolicy {
public:
  bool matches(Type type) const override {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && isa<PointerType>(tensor.getElementType());
  }

  FailureOr<AnalyzedValue>
  analyzeValue(Value value,
               ControlFlowAnalysisContext &context) const override {
    if (auto *known = context.lookupValue(value))
      return *known;
    if (!matches(value.getType()))
      return failure();

    if (auto add = value.getDefiningOp<AddPtrOp>()) {
      auto result = context.analyzeValue(add.getPtr());
      if (failed(result))
        return failure();
      unsigned field =
          mlir::triton::ptr::detail::isUniformInteger(add.getOffset())
              ? Delta
              : Offsets;
      result->components[field].identity =
          ComponentIdentity::fromValue(value, field);
      return *result;
    }
    if (auto broadcast = value.getDefiningOp<BroadcastOp>()) {
      auto source = context.analyzeValue(broadcast.getSrc());
      if (succeeded(source) && hasScalarBase(*source)) {
        source->originalType = value.getType();
        auto &offsets = source->components[Offsets];
        offsets.type = offsetType(value.getType());
        offsets.identity = ComponentIdentity::fromValue(value, Offsets);
        return *source;
      }
    }

    auto splat = value.getDefiningOp<SplatOp>();
    Type address =
        splat ? IntegerType::get(value.getContext(), 64) : value.getType();
    return AnalyzedValue{
        value.getType(),
        {{address,
          ComponentIdentity::fromValue(splat ? splat.getSrc() : value, Base)},
         {offsetType(value.getType()), ComponentIdentity::zero(Offsets)},
         {IndexType::get(value.getContext()), ComponentIdentity::zero(Delta)}},
        {}};
  }

  FailureOr<SmallVector<unsigned>>
  getCandidateComponents(const AnalyzedValue &value) const override {
    if (hasScalarBase(value))
      return SmallVector<unsigned>{Base, Offsets, Delta};
    return SmallVector<unsigned>{Offsets, Delta};
  }

  bool shouldDecomposeOperation(Operation *op) const override {
    return isa<AddPtrOp>(op);
  }

  FailureOr<DecomposedValue> decompose(Value value,
                                       const ControlFlowRewriteContext &context,
                                       OpBuilder &builder,
                                       Location loc) const override {
    if (auto *known = context.lookup(value))
      return *known;
    value = context.remap(value);
    if (!matches(value.getType()))
      return failure();
    OpBuilder::InsertionGuard guard(builder);
    if (auto add = value.getDefiningOp<AddPtrOp>()) {
      auto source = decompose(add.getPtr(), context, builder, loc);
      if (failed(source))
        return failure();
      builder.setInsertionPoint(add);
      auto offset = add.getOffset();
      auto &fields = source->components;
      if (mlir::triton::ptr::detail::isUniformInteger(offset)) {
        Value scalar;
        if (auto splat = offset.getDefiningOp<SplatOp>()) {
          scalar = *castIntegerLike(builder, loc, splat.getSrc(),
                                    builder.getIndexType());
        } else {
          APInt constant;
          if (!matchPattern(offset, m_ConstantInt(&constant)))
            return failure();
          scalar = builder.create<arith::ConstantIndexOp>(
              loc, constant.getSExtValue());
        }
        fields[Delta] = matchPattern(fields[Delta], m_Zero())
                            ? scalar
                            : builder.createOrFold<arith::AddIOp>(
                                  loc, fields[Delta], scalar);
      } else {
        // Evaluate each source increment at its own width before extending.
        auto wide =
            castIntegerLike(builder, loc, offset, fields[Offsets].getType());
        if (failed(wide))
          return failure();
        fields[Offsets] = matchPattern(fields[Offsets], m_Zero())
                              ? *wide
                              : builder.createOrFold<arith::AddIOp>(
                                    loc, fields[Offsets], *wide);
      }
      return *source;
    }

    if (auto broadcast = value.getDefiningOp<BroadcastOp>()) {
      auto source = decompose(broadcast.getSrc(), context, builder, loc);
      if (succeeded(source) &&
          source->components[Base].getType().isInteger(64)) {
        builder.setInsertionPoint(broadcast);
        source->originalType = value.getType();
        Value &offset = source->components[Offsets];
        offset = builder.createOrFold<BroadcastOp>(
            loc, offsetType(value.getType()), offset);
        return *source;
      }
    }

    builder.setInsertionPointAfterValue(value);
    Value base = value;
    if (auto splat = value.getDefiningOp<SplatOp>()) {
      auto address = materializeBaseAddress(splat.getSrc(), loc, builder);
      if (failed(address))
        return failure();
      base = *address;
    }
    return DecomposedValue{
        value.getType(),
        {base, zeroField(builder, loc, offsetType(value.getType())),
         zeroField(builder, loc, builder.getIndexType())},
        {}};
  }

  Value recompose(const DecomposedValue &value, OpBuilder &builder,
                  Location loc) const override {
    Value base = value.components[Base];
    if (base.getType().isInteger(64)) {
      auto type = cast<PointerType>(
          cast<RankedTensorType>(value.originalType).getElementType());
      Value pointer = recoverNativeBase(base, type);
      if (!pointer)
        pointer = builder.create<IntToPtrOp>(loc, type, base);
      base = builder.create<SplatOp>(loc, value.originalType, pointer);
    }
    Value full = value.components[Offsets];
    Value delta = value.components[Delta];
    if (!matchPattern(delta, m_Zero())) {
      Value increment =
          *castIntegerLike(builder, loc, delta, builder.getI64Type());
      Value splat = builder.create<SplatOp>(loc, full.getType(), increment);
      full = matchPattern(full, m_Zero())
                 ? splat
                 : builder.createOrFold<arith::AddIOp>(loc, full, splat);
    }
    return builder.create<AddPtrOp>(loc, value.originalType, base, full);
  }
};
} // namespace

namespace mlir::triton::controlflow {

LogicalResult runTensorPtrDecompose(ModuleOp module) {
  exposeUniformUpdates(module);
  TensorPtrDecomposePolicy policy;
  return rewriteControlFlow(module, policy, /*allowUnsupportedFallback=*/true);
}

} // namespace mlir::triton::controlflow
