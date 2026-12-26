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

#include "BlockPtrDecompose.h"
#include "TritonControlFlowOpt/BlockPtrDecompose.h"
#include "TritonControlFlowOpt/CFGStructuring.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"

#include "ControlFlowRewrite.h"
#include "Utils/Utils.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::controlflow;

namespace {

static constexpr unsigned kBaseComponent = 0;
static constexpr unsigned getShapeStart() { return kBaseComponent + 1; }
static constexpr unsigned getStrideStart(unsigned rank) {
  return getShapeStart() + rank;
}
static constexpr unsigned getOffsetStart(unsigned rank) {
  return getStrideStart(rank) + rank;
}

/// Block-pointer component layout used only by this policy:
///
///   components = [base_address, shape..., strides..., offsets...]
///   attributes = [order]
///
/// Analysis tracks all components in this exact order, while a rewritten SCF
/// boundary carries only the components whose symbolic identities may change.
/// The base is represented as an i64 address rather than a pointer/memref so a
/// control-flow merge remains an SSA value selection and cannot be lowered as
/// a memory-object copy by the backend.
/// `order` remains policy-owned static metadata and must agree on every
/// incoming path.
///
/// Keep rank/layout checks local to this file: the generic control-flow
/// machinery intentionally does not know the descriptor format of a policy.
// Extracts the block-pointer rank from the original type shared by analysis
// and rewrite states. Invalid pointer and pointee types fail consistently.
static FailureOr<unsigned> getRank(Type originalType) {
  auto pointerType = dyn_cast<triton::PointerType>(originalType);
  if (!pointerType)
    return failure();
  auto tensorType = dyn_cast<RankedTensorType>(pointerType.getPointeeType());
  if (!tensorType)
    return failure();
  return tensorType.getRank();
}

// Recovers the scalar pointer type accepted by tt.make_tensor_ptr from the
// BlockPtr result type. The address space is preserved across the temporary
// integer carrier.
static FailureOr<triton::PointerType> getBasePointerType(Type originalType) {
  auto pointerType = dyn_cast<triton::PointerType>(originalType);
  if (!pointerType)
    return failure();
  auto tensorType = dyn_cast<RankedTensorType>(pointerType.getPointeeType());
  if (!tensorType)
    return failure();
  return triton::PointerType::get(tensorType.getElementType(),
                                  pointerType.getAddressSpace());
}

// Analysis and rewrite must agree on which advance dimensions change the
// descriptor. Only a literal integer zero is ignored; values that merely fold
// to zero after another rewrite remain conservative transfer candidates.
static bool isConstantZeroInteger(Value value) {
  std::optional<int64_t> constant = getConstantIntValue(value);
  return constant && *constant == 0;
}

// Validates the common block-pointer schema for either state representation.
// Their component element types differ, but this check only needs field sizes.
template <typename StateT> static bool hasValidLayout(const StateT &state) {
  FailureOr<unsigned> rank = getRank(state.originalType);
  return succeeded(rank) && state.components.size() == 1 + 3 * *rank &&
         state.attributes.size() == 1 &&
         isa<DenseI32ArrayAttr>(state.attributes.front());
}

/// Returns the complete, ordered descriptor range used to expand one
/// block-pointer control-flow slot. Keeping this policy-local prevents the
/// generic SCF rewrite from depending on the BlockPtr field layout.
static SmallVector<unsigned>
getAllComponentIndices(const AnalyzedValue &value) {
  SmallVector<unsigned> indices;
  indices.reserve(value.components.size());
  for (unsigned index = 0; index < value.components.size(); ++index)
    indices.push_back(index);
  return indices;
}

// The native op accepts i32, but the sum of advances need not fit.
// Keep just the leading padding in the tile coordinate r in [-B, 0].
// Moving x-r into the base preserves every lane address. For 0 <= j < B,
// 0 <= r+j < remaining iff 0 <= x+j < parent, even for empty tiles.
// Only the native view is clipped. Subsequent advances use the full fields.
static Value materializeCoordinate(Value x, int64_t extent, Value stride,
                                   Value &shape, Value &displacement,
                                   OpBuilder &builder, Location loc) {
  if (x.getType().isInteger(32))
    return x;
  if (auto cast = x.getDefiningOp<arith::IndexCastOp>();
      cast && cast.getIn().getType().isInteger(32))
    return cast.getIn();
  if (auto c = getConstantIntValue(x); c && llvm::isInt<32>(*c))
    return builder.create<arith::ConstantIntOp>(loc, *c, 32);
  if (extent <= 0 || !llvm::isInt<32>(extent))
    return nullptr;

  auto index = [&](int64_t n) -> Value {
    return builder.create<arith::ConstantIndexOp>(loc, n);
  };
  auto asI64 = [&](Value v) {
    return builder.createOrFold<arith::IndexCastOp>(loc, builder.getI64Type(),
                                                    v);
  };
  Value zero = index(0);
  Value r = builder.createOrFold<arith::MaxSIOp>(loc, x, index(-extent));
  r = builder.createOrFold<arith::MinSIOp>(loc, r, zero);
  Value coordinate =
      builder.createOrFold<arith::IndexCastOp>(loc, builder.getI32Type(), r);
  Value shift = builder.createOrFold<arith::SubIOp>(loc, x, r);
  Value term = builder.createOrFold<arith::MulIOp>(loc, asI64(shift), stride);
  displacement =
      displacement
          ? builder.createOrFold<arith::AddIOp>(loc, displacement, term)
          : term;

  Value start = builder.createOrFold<arith::MaxSIOp>(loc, x, zero);
  Value parent = builder.createOrFold<arith::IndexCastOp>(
      loc, builder.getIndexType(), shape);
  Value remaining = builder.createOrFold<arith::SubIOp>(loc, parent, start);
  remaining = builder.createOrFold<arith::MaxSIOp>(loc, remaining, zero);
  remaining =
      builder.createOrFold<arith::MinSIOp>(loc, remaining, index(extent));
  shape = asI64(remaining);
  return coordinate;
}

class BlockPtrPolicy final : public ControlFlowRewritePolicy {
  StringRef targetOpName;
  // All incoming values of an SCF slot need the same field types. Only axes
  // subject to advance can outgrow their original signed i32 coordinates.
  DenseMap<std::pair<Operation *, Type>, llvm::SmallBitVector> advancedAxes;
  DenseMap<Value, DecomposedValue> &wideDescriptors;

public:
  BlockPtrPolicy(ModuleOp module, StringRef targetOpName,
                 DenseMap<Value, DecomposedValue> &wideDescriptors)
      : targetOpName(targetOpName), wideDescriptors(wideDescriptors) {
    module.walk([&](triton::AdvanceOp advance) {
      auto &axes = advancedAxes[{advance->getParentOfType<triton::FuncOp>(),
                                 advance.getType()}];
      axes.resize(advance.getOffsets().size());
      for (auto [axis, delta] : llvm::enumerate(advance.getOffsets()))
        if (!isConstantZeroInteger(delta))
          axes.set(axis);
    });
  }

  bool isTargetOp(Operation *op) const {
    return op && op->getName().getStringRef() == targetOpName;
  }

  bool matches(Type type) const override {
    // A Triton block pointer is a scalar !tt.ptr whose pointee is a ranked
    // tensor. Tensor-of-pointers are handled by their own decomposition.
    auto pointerType = dyn_cast<triton::PointerType>(type);
    return pointerType && isa<RankedTensorType>(pointerType.getPointeeType());
  }

  FailureOr<AnalyzedValue>
  analyzeValue(Value value,
               ControlFlowAnalysisContext &context) const override {
    // Region arguments and control-flow results are installed by the generic
    // analysis after merging their incoming abstract component states.
    if (const AnalyzedValue *known = context.lookupValue(value)) {
      if (!matches(known->originalType))
        return failure();
      return *known;
    }

    if (auto makePtr = value.getDefiningOp<triton::MakeTensorPtrOp>()) {
      // make_tensor_ptr exposes the complete descriptor directly. Record only
      // types and symbolic identities here; this phase must not create IR.
      AnalyzedValue result;
      result.originalType = value.getType();
      Value base = makePtr.getBase();
      result.components.push_back(
          {IntegerType::get(value.getContext(), 64),
           ComponentIdentity::fromValue(base, kBaseComponent)});
      unsigned componentIndex = getShapeStart();
      auto appendComponents = [&](ValueRange values) {
        for (Value component : values) {
          result.components.push_back(
              {component.getType(),
               ComponentIdentity::fromValue(component, componentIndex++)});
        }
      };
      appendComponents(makePtr.getShape());
      appendComponents(makePtr.getStrides());
      auto axes = advancedAxes.find(
          {makePtr->getParentOfType<triton::FuncOp>(), value.getType()});
      for (auto [axis, offset] : llvm::enumerate(makePtr.getOffsets())) {
        Type type = offset.getType();
        if (axes != advancedAxes.end() && axes->second.test(axis))
          type = IndexType::get(value.getContext());
        result.components.push_back(
            {type, ComponentIdentity::fromValue(offset, componentIndex++)});
      }
      result.attributes.push_back(makePtr.getOrderAttr());
      if (!hasValidLayout(result))
        return failure();
      return result;
    }

    if (Operation *op = value.getDefiningOp(); isTargetOp(op)) {
      auto result = context.analyzeValue(op->getOperand(0));
      if (failed(result))
        return failure();
      result->components[kBaseComponent].identity =
          ComponentIdentity::fromValue(value, kBaseComponent);
      return result;
    }

    auto advance = value.getDefiningOp<triton::AdvanceOp>();
    if (!advance)
      return failure();
    // tt.advance preserves base/shape/strides/order and produces new offsets.
    // Give those offsets identities tied to the result so a loop/if merge can
    // detect that they differ without materializing arith.addi operations.
    FailureOr<AnalyzedValue> result = context.analyzeValue(advance.getPtr());
    if (failed(result) || !hasValidLayout(*result))
      return failure();
    unsigned rank = *getRank(result->originalType);
    if (advance.getOffsets().size() != rank)
      return failure();
    for (unsigned dimension = 0; dimension < rank; ++dimension) {
      if (isConstantZeroInteger(advance.getOffsets()[dimension]))
        continue;
      unsigned componentIndex = getOffsetStart(rank) + dimension;
      result->components[componentIndex].identity =
          ComponentIdentity::fromValue(value, componentIndex);
    }
    result->originalType = value.getType();
    return *result;
  }

  FailureOr<SmallVector<unsigned>>
  getCandidateComponents(const AnalyzedValue &value) const override {
    if (!hasValidLayout(value))
      return failure();
    // Analyze the complete descriptor so changes to base, shape, stride, or
    // offset remain visible. The transfer hook below decides which candidates
    // actually become ordinary loop-carried SSA state.
    return getAllComponentIndices(value);
  }

  bool shouldDecomposeOperation(Operation *op) const override {
    // Recording each cloned advance lets downstream advances reuse its
    // flattened descriptor rather than walking through the rebuilt pointer.
    return isa<triton::AdvanceOp>(op) || isTargetOp(op);
  }

  FailureOr<DecomposedValue> decompose(Value value,
                                       const ControlFlowRewriteContext &context,
                                       OpBuilder &builder,
                                       Location loc) const override {
    // Prefer decompositions recorded while rebuilding the enclosing region;
    // this is how analysis results cross nested SCF boundaries at rewrite time.
    if (const DecomposedValue *known = context.lookup(value)) {
      if (!matches(known->originalType))
        return failure();
      return *known;
    }

    value = context.remap(value);
    if (auto makePtr = value.getDefiningOp<triton::MakeTensorPtrOp>()) {
      // Materialize the concrete counterpart of analyzeValue's descriptor.
      DecomposedValue result;
      result.originalType = value.getType();
      FailureOr<Value> baseAddress =
          materializeBaseAddress(makePtr.getBase(), makePtr.getLoc(), builder);
      if (failed(baseAddress))
        return failure();
      result.components.push_back(*baseAddress);
      result.components.append(makePtr.getShape().begin(),
                               makePtr.getShape().end());
      result.components.append(makePtr.getStrides().begin(),
                               makePtr.getStrides().end());
      result.components.append(makePtr.getOffsets().begin(),
                               makePtr.getOffsets().end());
      result.attributes.push_back(makePtr.getOrderAttr());
      if (!hasValidLayout(result))
        return failure();
      return result;
    }

    if (Operation *op = value.getDefiningOp(); isTargetOp(op)) {
      auto result = decompose(op->getOperand(0), context, builder, loc);
      if (failed(result))
        return failure();
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(op);
      auto ptrType = *getBasePointerType(value.getType());
      Value addr = result->components[kBaseComponent];
      Value base = recoverNativeBase(addr, ptrType);
      if (!base)
        base = builder.create<triton::IntToPtrOp>(loc, ptrType, addr);
      OperationState scalar(op->getLoc(), op->getName());
      scalar.addOperands(base);
      scalar.addOperands(op->getOperands().drop_front());
      scalar.addTypes(ptrType);
      scalar.addAttributes(op->getAttrs());
      Value ready = builder.create(scalar)->getResult(0);
      result->components[kBaseComponent] =
          builder.create<triton::PtrToIntOp>(loc, builder.getI64Type(), ready);
      return result;
    }

    auto advance = value.getDefiningOp<triton::AdvanceOp>();
    if (!advance)
      return failure();

    FailureOr<DecomposedValue> result =
        decompose(advance.getPtr(), context, builder, loc);
    if (failed(result) || !hasValidLayout(*result))
      return failure();
    FailureOr<unsigned> rank = getRank(result->originalType);
    if (advance.getOffsets().size() != *rank)
      return failure();

    // Flatten an advance into offset arithmetic at the original operation's
    // position. Base, shape, strides, and order are inherited unchanged.
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(advance);
    for (auto [dim, delta] : llvm::enumerate(advance.getOffsets())) {
      unsigned component = getOffsetStart(*rank) + dim;
      Value currentOffset = result->components[component];
      if (isConstantZeroInteger(delta))
        continue;
      Value remappedDelta = context.remap(delta);
      if (!remappedDelta)
        return failure();
      Value offset = dyn_cast<Value>(
          addOpFoldResult(currentOffset, remappedDelta, advance.getLoc(),
                          builder, builder.getIndexType()));
      if (!offset)
        return failure();
      result->components[component] = offset;
    }
    result->originalType = value.getType();
    return *result;
  }

  Value recompose(const DecomposedValue &value, OpBuilder &builder,
                  Location loc) const override {
    // Rebuild the original pointer type immediately inside/after the rewritten
    // control-flow boundary so ordinary users remain untouched.
    if (!hasValidLayout(value))
      return nullptr;
    unsigned rank = *getRank(value.originalType);
    auto order = cast<DenseI32ArrayAttr>(value.attributes.front());
    FailureOr<triton::PointerType> basePointerType =
        getBasePointerType(value.originalType);
    if (failed(basePointerType) ||
        value.components[kBaseComponent].getType() != builder.getI64Type())
      return nullptr;
    Value base =
        recoverNativeBase(value.components[kBaseComponent], *basePointerType);
    if (!base)
      base = builder.create<triton::IntToPtrOp>(
          loc, *basePointerType, value.components[kBaseComponent]);
    ValueRange fields(value.components);
    SmallVector<Value> shape(fields.slice(getShapeStart(), rank));
    auto strides = fields.slice(getStrideStart(rank), rank);
    auto offsets = fields.slice(getOffsetStart(rank), rank);
    auto tile = cast<RankedTensorType>(
        cast<triton::PointerType>(value.originalType).getPointeeType());
    SmallVector<Value> coordinates;
    Value displacement;
    for (auto [axis, x] : llvm::enumerate(offsets)) {
      Value coordinate =
          materializeCoordinate(x, tile.getDimSize(axis), strides[axis],
                                shape[axis], displacement, builder, loc);
      if (!coordinate)
        return nullptr;
      coordinates.push_back(coordinate);
    }
    if (displacement)
      base = builder.create<triton::AddPtrOp>(loc, base.getType(), base,
                                              displacement);
    Value pointer = builder.create<triton::MakeTensorPtrOp>(
        loc, value.originalType, base, shape, strides, coordinates, order);
    if (displacement)
      wideDescriptors.try_emplace(pointer, value);
    return pointer;
  }
};

} // namespace

namespace mlir::triton::controlflow {

static LogicalResult rewriteBlockPointers(ModuleOp module, StringRef opName) {
  // The distributed plugin can run before CFO. Expose all subsequent
  // advances through CFG edges and device calls before projecting a tile.
  bool hasBlockBranch = false, hasBlockCall = false;
  auto isBlock = [](Type type) { return succeeded(getRank(type)); };
  module.walk([&](Operation *op) {
    if (op->getNumSuccessors() && llvm::any_of(op->getOperandTypes(), isBlock))
      hasBlockBranch = true;
    if (isa<triton::CallOp>(op) &&
        (llvm::any_of(op->getOperandTypes(), isBlock) ||
         llvm::any_of(op->getResultTypes(), isBlock)))
      hasBlockCall = true;
  });
  if (hasBlockBranch && failed(structureCFG(module)))
    return failure();
  if (hasBlockCall && failed(FunctionConverter::inlineDeviceCalls(module)))
    return failure();

  DenseMap<Value, DecomposedValue> wideDescriptors;
  BlockPtrPolicy policy(module, opName, wideDescriptors);
  if (failed(rewriteControlFlow(module, policy)))
    return failure();

  // Straight-line advances after a rewritten region still refer to the
  // original parent, even when the previous tile was entirely out of bounds.
  if (wideDescriptors.empty() && opName.empty())
    return success();
  SmallVector<Operation *> ops;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<triton::AdvanceOp>(op) ||
        (policy.isTargetOp(op) && policy.matches(op->getResult(0).getType())))
      ops.push_back(op);
  });
  IRMapping mapping;
  ControlFlowRewriteContext context(mapping, wideDescriptors);
  for (Operation *op : ops) {
    if (auto advance = dyn_cast<triton::AdvanceOp>(op);
        advance && !wideDescriptors.contains(advance.getPtr()))
      continue;
    OpBuilder builder(op);
    auto descriptor =
        policy.decompose(op->getResult(0), context, builder, op->getLoc());
    if (failed(descriptor))
      return op->emitOpError("cannot decompose block pointer");
    Value ptr = policy.recompose(*descriptor, builder, op->getLoc());
    if (!ptr)
      return op->emitOpError("cannot rebuild block pointer");
    op->getResult(0).replaceAllUsesWith(ptr);
    op->erase();
  }
  return success();
}

LogicalResult runBlockPtrDecompose(ModuleOp module) {
  return rewriteBlockPointers(module, {});
}

LogicalResult rewriteBlockPtrBaseOps(ModuleOp module, StringRef opName) {
  return rewriteBlockPointers(module, opName);
}

} // namespace mlir::triton::controlflow
