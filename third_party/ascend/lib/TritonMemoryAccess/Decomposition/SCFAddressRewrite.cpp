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

#include "SCFAddressRewrite.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#include <type_traits>

namespace mlir::triton::memory_access {
namespace {
bool isScalarPointer(Type type) {
  auto pointer = dyn_cast<triton::PointerType>(type);
  return pointer && !isa<ShapedType>(pointer.getPointeeType());
}

// PtrAnalysis can express an edge relative to the current region argument
// (an increment) or directly to the invariant outer base (a replacement).
// A fresh opaque base, including the outgoing pointer itself, supplies neither.
struct ScalarPointerOffset {
  Value offset;
  bool fromArgument;
};

FailureOr<ScalarPointerOffset> getScalarEdgeOffset(OpOperand &outgoing,
                                                   BlockArgument argument,
                                                   Value initial, Value base,
                                                   ptr::PtrAnalysis &analysis) {
  auto info = analysis.analyze(outgoing.get());
  if (failed(info))
    return failure();
  if (info->base != base) {
    if (info->base != argument)
      return failure();
    auto changes = analysis.analyzeChanges(outgoing.get(), argument, initial);
    if (failed(changes) || changes->base)
      return failure();
  }
  auto &builder = analysis.getBuilder();
  builder.setInsertionPoint(outgoing.getOwner());
  auto offset = ptr::detail::materializeFullOffset(
      info->offsets, builder.getI64Type(), builder,
      outgoing.getOwner()->getLoc());
  if (failed(offset))
    return failure();
  return ScalarPointerOffset{*offset, info->base == argument};
}

void replaceScalarEdge(BlockArgument argument, OpOperand &outgoing, Value base,
                       ScalarPointerOffset edge, IRRewriter &rewriter) {
  Type pointerType = argument.getType();
  argument.setType(rewriter.getI64Type());
  rewriter.setInsertionPointToStart(argument.getOwner());
  auto pointer = rewriter.create<triton::AddPtrOp>(argument.getLoc(),
                                                   pointerType, base, argument);
  rewriter.replaceAllUsesExcept(argument, pointer.getResult(), pointer);
  Value offset = edge.offset;
  if (edge.fromArgument) {
    rewriter.setInsertionPoint(outgoing.getOwner());
    offset = rewriter.createOrFold<arith::AddIOp>(outgoing.getOwner()->getLoc(),
                                                  argument, offset);
  }
  outgoing.set(offset);
}

void carryScalarPointerOffsets(LoopLikeOpInterface loop, IRRewriter &rewriter) {
  auto whileOp = dyn_cast<scf::WhileOp>(loop.getOperation());
  if (whileOp &&
      !llvm::equal(whileOp.getOperandTypes(), whileOp.getResultTypes()))
    return;
  for (unsigned i = 0; i < loop.getInits().size(); ++i) {
    Value initial = loop.getInits()[i];
    if (!isScalarPointer(initial.getType()))
      continue;
    BlockArgument before = loop.getRegionIterArgs()[i];
    BlockArgument after = whileOp ? whileOp.getAfterArguments()[i] : before;
    OpOperand &yield = after.getOwner()->getTerminator()->getOpOperand(i);
    OpOperand *condition =
        whileOp ? &whileOp.getConditionOp()->getOpOperand(i + 1) : nullptr;
    Value base, initialOffset;
    ScalarPointerOffset backedge, forwarded;
    {
      ptr::PtrAnalysis analysis(rewriter,
                                ptr::PtrAnalysis::Widening::PreserveCast);
      auto layout = analysis.analyze(initial);
      if (failed(layout) || !layout->hasScalarBase())
        continue;
      base = layout->base;
      auto next = getScalarEdgeOffset(yield, after, initial, base, analysis);
      if (failed(next))
        continue;
      backedge = *next;
      if (condition) {
        auto exit =
            getScalarEdgeOffset(*condition, before, initial, base, analysis);
        if (failed(exit))
          continue;
        forwarded = *exit;
      }
      rewriter.setInsertionPoint(loop);
      auto offset = ptr::detail::materializeFullOffset(
          layout->offsets, rewriter.getI64Type(), rewriter, loop.getLoc());
      if (failed(offset))
        continue;
      initialOffset = *offset;
    }
    loop.getTiedLoopInit(before)->set(initialOffset);
    if (condition)
      replaceScalarEdge(before, *condition, base, forwarded, rewriter);
    replaceScalarEdge(after, yield, base, backedge, rewriter);

    Value result = loop->getResult(i);
    result.setType(rewriter.getI64Type());
    if (!result.use_empty()) {
      rewriter.setInsertionPointAfter(loop);
      auto pointer = rewriter.create<triton::AddPtrOp>(
          loop.getLoc(), initial.getType(), base, result);
      rewriter.replaceAllUsesExcept(result, pointer.getResult(), pointer);
    }
  }
}

// When a common base cannot be kept outside the region, each lane carries
// its complete byte address. Ordinary scalar and tensor slots are one-to-one.
Type addressFieldType(Type type, OpBuilder &builder) {
  if (!ptr::detail::isOrdinaryPtrType(type))
    return type;
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return tensor.clone(builder.getI64Type());
  return builder.getI64Type();
}

SmallVector<Value> addressOperands(ValueRange values, IRMapping &mapping,
                                   OpBuilder &builder, Location loc) {
  SmallVector<Value> result;
  for (Value value : values) {
    Value mapped = mapping.lookupOrDefault(value);
    Type type = addressFieldType(value.getType(), builder);
    if (type != mapped.getType())
      mapped = builder.create<triton::PtrToIntOp>(loc, type, mapped);
    result.push_back(mapped);
  }
  return result;
}

void cloneBody(Block *source, ValueRange arguments, OpBuilder &builder,
               Location loc, IRMapping &mapping) {
  for (auto [oldArg, argument] :
       llvm::zip_equal(source->getArguments(), arguments)) {
    Value value = argument;
    if (ptr::detail::isOrdinaryPtrType(oldArg.getType()))
      value = builder.create<triton::IntToPtrOp>(loc, oldArg.getType(), value);
    mapping.map(oldArg, value);
  }
  for (Operation &op : source->without_terminator())
    builder.clone(op, mapping);
  Operation *terminator = source->getTerminator();
  if (auto condition = dyn_cast<scf::ConditionOp>(terminator))
    builder.create<scf::ConditionOp>(
        loc, mapping.lookupOrDefault(condition.getCondition()),
        addressOperands(condition.getArgs(), mapping, builder, loc));
  else
    builder.create<scf::YieldOp>(
        loc, addressOperands(terminator->getOperands(), mapping, builder, loc));
}

// Unlike a loop, an if or scope only needs to agree on the outgoing fields.
// A base defined inside the region cannot be reused after it, even for the
// single exit of a scope.
void decomposePointerResults(Operation *op, IRRewriter &rewriter) {
  for (OpResult result : op->getResults()) {
    Type type = result.getType();
    if (!ptr::detail::isOrdinaryPtrType(type))
      continue;
    Type fieldType = addressFieldType(type, rewriter);
    SmallVector<OpOperand *, 2> edges;
    for (Region &region : op->getRegions()) {
      if (!llvm::hasSingleElement(region))
        return;
      Operation *exit = region.front().getTerminator();
      if (!isa<scf::YieldOp, scope::ReturnOp>(exit) ||
          exit->getNumOperands() != op->getNumResults())
        return;
      edges.push_back(&exit->getOpOperand(result.getResultNumber()));
    }

    Value base;
    SmallVector<Value, 2> offsets;
    {
      ptr::PtrAnalysis analysis(rewriter,
                                ptr::PtrAnalysis::Widening::PreserveCast);
      for (OpOperand *edge : edges) {
        auto info = analysis.analyze(edge->get());
        if (failed(info) || !info->base || (base && info->base != base))
          break;
        base = info->base;
        rewriter.setInsertionPoint(edge->getOwner());
        auto offset = ptr::detail::materializeFullOffset(
            info->offsets, fieldType, rewriter, edge->getOwner()->getLoc());
        if (failed(offset))
          break;
        offsets.push_back(*offset);
      }
    }
    rewriter.setInsertionPoint(op);
    if (offsets.size() != edges.size() ||
        failed(ptr::checkInsertionPoint(rewriter, {base})))
      base = {};
    for (auto [i, edge] : llvm::enumerate(edges)) {
      rewriter.setInsertionPoint(edge->getOwner());
      if (base)
        edge->set(offsets[i]);
      else
        edge->set(rewriter.create<triton::PtrToIntOp>(
            edge->getOwner()->getLoc(), fieldType, edge->get()));
    }
    result.setType(fieldType);
    if (result.use_empty())
      continue;
    rewriter.setInsertionPointAfter(op);
    Value pointer;
    if (base) {
      if (isa<RankedTensorType>(type) && base.getType() != type)
        base = rewriter.create<triton::SplatOp>(op->getLoc(), type, base);
      pointer =
          rewriter.create<triton::AddPtrOp>(op->getLoc(), type, base, result);
    } else {
      pointer = rewriter.create<triton::IntToPtrOp>(op->getLoc(), type, result);
    }
    rewriter.replaceAllUsesExcept(result, pointer, pointer.getDefiningOp());
  }
}

struct PointerSlot {
  unsigned index;
  Value initialPointer;
  ptr::PtrInfo layout;
  SmallVector<Value> initial, before, after, yielded, condition;
};

// The legacy boundary rewrite transported offsets or block coordinates.
// Prove that the remaining descriptor fields are invariant before retaining
// that compact representation. Block coordinates can exceed i32 after advance;
// only a completely invariant block descriptor can reuse its original value.
// Changing block descriptors are decomposed during pointer preparation.
bool preservesLayout(const ptr::ChangeInfo &changes, bool block) {
  if (changes.base)
    return false;
  return !block || (!changes.order &&
                    llvm::none_of(changes.coordinates,
                                  [](bool changed) { return changed; }) &&
                    llvm::none_of(changes.strides,
                                  [](bool changed) { return changed; }) &&
                    llvm::none_of(changes.parentShape,
                                  [](bool changed) { return changed; }));
}

SmallVector<Value> pointerFields(const ptr::PtrInfo &info, OpBuilder &builder,
                                 Location loc) {
  assert(!info.block && "invariant blocks transport no numerical fields");
  auto tensor = cast<RankedTensorType>(info.offsets.valueType);
  return {*ptr::detail::materializeFullOffset(
      info.offsets, tensor.clone(builder.getI64Type()), builder, loc)};
}

Value rebuildPointer(Type type, const ptr::PtrInfo &layout, ValueRange fields,
                     OpBuilder &builder, Location loc) {
  assert(!layout.block && "invariant blocks reuse their original SSA value");
  Value base = layout.base;
  if (layout.hasScalarBase())
    base = builder.create<triton::SplatOp>(loc, type, base);
  return builder.create<triton::AddPtrOp>(loc, type, base, fields.front());
}

// These temporary casts label the numerical fields of an unchanged source
// block argument. The clone maps their results directly to new arguments and
// omits the casts. No half-built SCF operation is analyzed.
LogicalResult seedArgument(Value argument, PointerSlot &slot,
                           SmallVectorImpl<Value> &fields,
                           ptr::PtrAnalysis &analysis, IRRewriter &rewriter) {
  if (slot.layout.block)
    return analysis.setInfo(argument, slot.layout);
  rewriter.setInsertionPointToStart(argument.getParentBlock());
  SmallVector<Type> types{
      cast<RankedTensorType>(argument.getType()).clone(rewriter.getI64Type())};
  auto placeholders = rewriter.create<UnrealizedConversionCastOp>(
      argument.getLoc(), types, argument);
  llvm::append_range(fields, placeholders.getResults());
  ptr::PtrInfo info = slot.layout;
  info.offsets = *ptr::buildOffsetInfo(fields.front(), rewriter);
  info.offsets.valueType =
      ptr::detail::addressValueType(argument.getType(), rewriter);
  return analysis.setInfo(argument, info);
}

static bool
isUsedWithCondition(Value v, std::function<bool(OpOperand *)> cond,
                    int depth = 0,
                    llvm::SmallSetVector<Value, 8> *visited = nullptr) {
  // Scalar uses do not require decomposition of their tensor producers.
  // Do not require upstream tensor carriers to be decomposed through them.
  if (isa<IntegerType>(v.getType()))
    return false;

  llvm::SmallSetVector<Value, 8> localVisited;
  if (!visited) {
    visited = &localVisited;
  }

  if (visited->contains(v)) {
    return false;
  }
  visited->insert(v);

  for (auto &use : v.getUses()) {
    auto *user = use.getOwner();
    if (user->hasAttr(ConverterUtils::discreteAttrName) ||
        isa<tensor::ExtractOp>(user))
      continue;
    if (cond(&use))
      return true;
    if (auto loopOp = dyn_cast<LoopLikeOpInterface>(user);
        loopOp && !loopOp->hasAttr("ExtractedLoadOrStore")) {
      Value tiedArg = loopOp.getTiedLoopRegionIterArg(&use);
      if (tiedArg && isUsedWithCondition(tiedArg, cond, depth + 1, visited))
        return true;
    } else if (auto yieldOp = dyn_cast<scf::YieldOp>(user);
               yieldOp && !isa<scf::WhileOp>(user->getParentOp())) {
      if (depth && isUsedWithCondition(yieldOp->getParentOp()->getResult(
                                           use.getOperandNumber()),
                                       cond, depth - 1, visited))
        return true;
    } else if (auto conditionOp = dyn_cast<scf::ConditionOp>(user);
               conditionOp && use.getOperandNumber() > 0) {
      auto whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
      if (depth &&
          isUsedWithCondition(whileOp->getResult(use.getOperandNumber() - 1),
                              cond, depth - 1, visited))
        return true;
      if (isUsedWithCondition(
              whileOp.getAfterArguments()[use.getOperandNumber() - 1], cond,
              depth, visited))
        return true;
    }
    for (auto res : user->getResults()) {
      if (isUsedWithCondition(res, cond, depth, visited))
        return true;
    }
  }
  return false;
}

// A loop-carried value may be consumed through a region argument, through a
// while after-argument, or only after the loop result. Check every semantic
// view of the same carried slot so an identity tensor.cast after the loop
// cannot hide an AddPtr/load/store use from the decomposition decision.
static bool isLoopCarriedValueUsedWithCondition(
    LoopLikeOpInterface loopOp, unsigned index,
    const std::function<bool(OpOperand *)> &condition) {
  if (index >= loopOp.getRegionIterArgs().size() ||
      index >= loopOp->getNumResults())
    return false;
  if (isUsedWithCondition(loopOp.getRegionIterArgs()[index], condition))
    return true;
  if (auto whileOp = dyn_cast<scf::WhileOp>(loopOp.getOperation())) {
    if (index < whileOp.getAfterArguments().size() &&
        isUsedWithCondition(whileOp.getAfterArguments()[index], condition))
      return true;
  }
  return isUsedWithCondition(loopOp->getResult(index), condition);
}

// The existing loop rewrite used a separate offset for every dimension. The
// public result has one origin and one stride per axis, in that order.
struct OffsetSlot {
  unsigned index;
  ptr::OffsetInfo argument;
  SmallVector<Value> initial;
  SmallVector<Value> yielded;
  SmallVector<Value> condition;
  ptr::OffsetInfo afterArgument;
  // An irregular initial tensor with uniform updates needs a single scalar
  // delta. An empty step forwards the incoming delta unchanged.
  Value invariantTensor;
  Value yieldStep;
  Value conditionStep;
};

SmallVector<Value> materializeFields(const ptr::OffsetInfo &info,
                                     OpBuilder &builder, Location loc) {
  SmallVector<Value> fields;
  fields.push_back(
      getValueOrCreateConstantIndexOp(builder, loc, info.scalarOffset));
  for (const auto &axis : info.axes)
    fields.push_back(
        getValueOrCreateConstantIndexOp(builder, loc, axis.stride));
  return fields;
}

Value rebuildOffset(RankedTensorType type, const ptr::OffsetInfo &info,
                    ValueRange fields, OpBuilder &builder, Location loc) {
  auto elementType = type.getElementType();
  Value origin = *castIntegerLike(builder, loc, fields.front(), elementType);
  Value result = builder.create<triton::SplatOp>(loc, type, origin);
  for (auto [dim, axis] : llvm::enumerate(info.axes)) {
    auto constant = ptr::detail::getIntegerConstant(axis.stride, 64);
    if (succeeded(constant) && constant->isZero())
      continue;
    int64_t size = type.getDimSize(dim);
    Value range = builder.create<triton::MakeRangeOp>(
        loc, RankedTensorType::get({size}, builder.getI32Type()), 0, size);
    auto axisType = RankedTensorType::get({size}, elementType);
    range = *castIntegerLike(builder, loc, range, axisType);
    if (failed(constant) || !constant->isOne()) {
      Value stride = succeeded(constant)
                         ? builder.create<arith::ConstantIndexOp>(
                               loc, constant->getSExtValue())
                         : fields[dim + 1];
      stride = *castIntegerLike(builder, loc, stride, elementType);
      stride = builder.create<triton::SplatOp>(loc, axisType, stride);
      range = builder.create<arith::MulIOp>(loc, range, stride);
    }
    for (unsigned d = 0; d < type.getRank(); ++d)
      if (d != dim)
        range = builder.create<triton::ExpandDimsOp>(loc, range, d);
    range = builder.create<triton::BroadcastOp>(loc, type, range);
    result = builder.create<arith::AddIOp>(loc, result, range);
  }
  return result;
}

// An earlier nested-loop analysis may have sampled this carrier before the
// current analysis created its own origin. Map those same-block samples too,
// so they do not keep the reconstructed offset tensor alive.
void mapOriginSamples(Value argument, Value origin, OpBuilder &builder,
                      IRMapping &mapping) {
  auto type = cast<RankedTensorType>(argument.getType());
  if (llvm::is_contained(type.getShape(), int64_t{0}))
    return;
  Value scalar;
  for (Operation *user : argument.getUsers()) {
    auto extract = dyn_cast<tensor::ExtractOp>(user);
    if (!extract || extract->getBlock() != argument.getParentBlock() ||
        !llvm::all_of(extract.getIndices(), [](Value index) {
          return matchPattern(index, m_Zero());
        }))
      continue;
    // Rebuilding casts the origin back to the tensor element width. Preserve
    // that truncation before any existing cast of the sample back to index.
    if (!scalar)
      scalar = *castIntegerLike(builder, extract.getLoc(), origin,
                                type.getElementType());
    mapping.map(extract.getResult(), scalar);
  }
}

Value restoreSlot(const PointerSlot &slot, Type type, ValueRange fields, bool,
                  OpBuilder &b, Location loc) {
  if (slot.layout.block)
    return slot.initialPointer;
  return rebuildPointer(type, slot.layout, fields, b, loc);
}

void mapSlotFields(const PointerSlot &slot, BlockArgument, ValueRange fields,
                   bool before, OpBuilder &, IRMapping &mapping) {
  mapping.map(before ? ValueRange(slot.before) : ValueRange(slot.after),
              fields);
}

Value restoreSlot(const OffsetSlot &slot, Type type, ValueRange fields,
                  bool before, OpBuilder &b, Location loc) {
  if (slot.invariantTensor) {
    Value delta = b.create<triton::SplatOp>(loc, type, fields.front());
    return b.create<arith::AddIOp>(loc, slot.invariantTensor, delta);
  }
  return rebuildOffset(cast<RankedTensorType>(type),
                       before ? slot.argument : slot.afterArgument, fields, b,
                       loc);
}

void mapSlotFields(const OffsetSlot &slot, BlockArgument argument,
                   ValueRange fields, bool before, OpBuilder &b,
                   IRMapping &mapping) {
  if (slot.invariantTensor)
    return;
  const auto &info = before ? slot.argument : slot.afterArgument;
  mapOriginSamples(argument, fields.front(), b, mapping);
  if (auto origin = dyn_cast<Value>(info.scalarOffset))
    mapping.map(origin, fields.front());
  for (auto [dim, axis] : llvm::enumerate(info.axes))
    if (auto stride = dyn_cast<Value>(axis.stride))
      mapping.map(stride, fields[dim + 1]);
}

// Both analyses finish before we clone or retire any source operations.
// Keep unaffected slots in order, followed by the decomposed fields.
template <typename Slot>
void rebuildAddressLoop(LoopLikeOpInterface loop, ArrayRef<Slot> slots,
                        IRRewriter &rewriter) {
  auto whileOp = dyn_cast<scf::WhileOp>(loop.getOperation());
  SmallVector<int64_t> indices(loop.getInits().size());
  SmallVector<Value> inits;
  for (const auto &slot : slots)
    indices[slot.index] = -1;
  for (auto [index, initial] : llvm::enumerate(loop.getInits())) {
    if (indices[index] == -1)
      continue;
    indices[index] = inits.size();
    inits.push_back(initial);
  }
  unsigned fieldStart = inits.size();
  for (const auto &slot : slots)
    llvm::append_range(inits, slot.initial);
  auto bodyBuilder = [&](Block *body, ValueRange arguments, OpBuilder &b,
                         Location loc, bool before, Value iv = {}) {
    IRMapping mapping;
    auto oldArguments = body->getArguments();
    if (iv) {
      mapping.map(oldArguments.front(), iv);
      oldArguments = oldArguments.drop_front();
    }
    for (auto [argument, index] : llvm::zip_equal(oldArguments, indices))
      if (index >= 0)
        mapping.map(argument, arguments[index]);
    unsigned cursor = fieldStart;
    for (const auto &slot : slots) {
      auto fields = arguments.slice(cursor, slot.initial.size());
      auto argument = oldArguments[slot.index];
      mapping.map(argument, restoreSlot(slot, argument.getType(), fields,
                                        before, b, loc));
      mapSlotFields(slot, argument, fields, before, b, mapping);
      cursor += fields.size();
    }
    // The analysis may already have mapped a field sample to its new
    // argument. Cloning that definition would overwrite the mapping.
    for (Operation &op : body->without_terminator()) {
      if (op.getNumResults() && llvm::all_of(op.getResults(), [&](Value v) {
            return mapping.contains(v);
          }))
        continue;
      b.clone(op, mapping);
    }
    auto condition = dyn_cast<scf::ConditionOp>(body->getTerminator());
    ValueRange operands =
        condition ? condition.getArgs() : body->getTerminator()->getOperands();
    SmallVector<Value> values;
    for (auto [operand, index] : llvm::zip_equal(operands, indices))
      if (index >= 0)
        values.push_back(mapping.lookupOrDefault(operand));
    cursor = fieldStart;
    for (const auto &slot : slots) {
      if constexpr (std::is_same_v<Slot, OffsetSlot>) {
        if (slot.invariantTensor) {
          Value delta = arguments[cursor++];
          if (Value step = condition ? slot.conditionStep : slot.yieldStep)
            delta = b.create<arith::AddIOp>(loc, delta,
                                            mapping.lookupOrDefault(step));
          values.push_back(delta);
          continue;
        }
      }
      for (Value value : condition ? slot.condition : slot.yielded)
        values.push_back(mapping.lookupOrDefault(value));
      cursor += slot.initial.size();
    }
    if (condition)
      b.create<scf::ConditionOp>(
          loc, mapping.lookupOrDefault(condition.getCondition()), values);
    else
      b.create<scf::YieldOp>(loc, values);
  };
  rewriter.setInsertionPoint(loop);
  Operation *replacement;
  if (auto forOp = dyn_cast<scf::ForOp>(loop.getOperation())) {
    replacement = rewriter.create<scf::ForOp>(
        loop.getLoc(), forOp.getLowerBound(), forOp.getUpperBound(),
        forOp.getStep(), inits,
        [&](OpBuilder &b, Location loc, Value iv, ValueRange args) {
          bodyBuilder(forOp.getBody(), args, b, loc, true, iv);
        });
  } else {
    SmallVector<Type> types;
    // Unchanged slots can have different before/after types. Fields have
    // the same types on each edge, including the zero-field block case.
    for (auto [type, index] :
         llvm::zip_equal(whileOp.getResultTypes(), indices))
      if (index >= 0)
        types.push_back(type);
    for (Value field : llvm::drop_begin(inits, fieldStart))
      types.push_back(field.getType());
    replacement = rewriter.create<scf::WhileOp>(
        loop.getLoc(), types, inits,
        [&](OpBuilder &b, Location loc, ValueRange args) {
          bodyBuilder(whileOp.getBeforeBody(), args, b, loc, true);
        },
        [&](OpBuilder &b, Location loc, ValueRange args) {
          bodyBuilder(whileOp.getAfterBody(), args, b, loc, false);
        });
  }
  replacement->setAttrs(loop->getAttrs());
  rewriter.setInsertionPointAfter(replacement);
  SmallVector<Value> results(loop->getNumResults());
  for (auto [index, mapped] : llvm::enumerate(indices))
    if (mapped >= 0)
      results[index] = replacement->getResult(mapped);
  unsigned cursor = fieldStart;
  for (const auto &slot : slots) {
    auto fields = replacement->getResults().slice(cursor, slot.initial.size());
    results[slot.index] =
        restoreSlot(slot, loop->getResult(slot.index).getType(), fields,
                    !whileOp, rewriter, loop.getLoc());
    cursor += slot.initial.size();
  }
  rewriter.replaceOp(loop, results);
}

LogicalResult rewritePointerLoop(LoopLikeOpInterface loop, IRRewriter &rewriter,
                                 bool &changed) {
  auto forOp = dyn_cast<scf::ForOp>(loop.getOperation());
  auto whileOp = dyn_cast<scf::WhileOp>(loop.getOperation());
  if (!forOp && !whileOp)
    return success();
  if (whileOp &&
      !llvm::equal(whileOp.getOperandTypes(), whileOp.getResultTypes()))
    return success();
  SmallVector<PointerSlot, 0> slots;
  {
    ptr::PtrAnalysis proof(rewriter, ptr::PtrAnalysis::Widening::PreserveCast);
    for (auto [index, initial] : llvm::enumerate(loop.getInits())) {
      bool tensorPointer = ptr::detail::isOrdinaryPtrType(initial.getType()) &&
                           isa<RankedTensorType>(initial.getType());
      bool blockPointer = ptr::detail::isBlockPtrType(initial.getType());
      if (!tensorPointer && !blockPointer)
        continue;
      auto layout = proof.analyze(initial);
      if (failed(layout))
        continue;
      // A tensor base already holds one address per lane. Keep the exact
      // SSA value outside the loop, even if it is a view or a selection
      // of widened pointers. Only the element offsets may change.
      if (!layout->hasScalarBase() &&
          (!tensorPointer || !layout->base ||
           layout->base.getType() != initial.getType()))
        continue;
      Value reference = whileOp ? whileOp.getAfterArguments()[index]
                                : loop.getRegionIterArgs()[index];
      auto backedge = proof.analyzeChanges(loop.getYieldedValues()[index],
                                           reference, initial);
      if (failed(backedge) || !preservesLayout(*backedge, blockPointer))
        continue;
      if (whileOp) {
        auto condition =
            proof.analyzeChanges(whileOp.getConditionOp().getArgs()[index],
                                 whileOp.getBeforeArguments()[index], initial);
        if (failed(condition) || !preservesLayout(*condition, blockPointer))
          continue;
      }
      PointerSlot slot;
      slot.index = index;
      slot.initialPointer = initial;
      slots.push_back(std::move(slot));
    }
  }
  if (slots.empty())
    return success();
  {
    ptr::PtrAnalysis analysis(rewriter,
                              ptr::PtrAnalysis::Widening::PreserveCast);
    for (auto &slot : slots) {
      // Analyze the initializer and its subexpressions in the same session
      // as the backedge. A reset to a shared slice must see the exact base
      // SSA value, not an independently materialized copy of that slice.
      auto layout = analysis.analyze(slot.initialPointer);
      if (failed(layout))
        return failure();
      slot.layout = *layout;
      rewriter.setInsertionPoint(loop);
      if (!layout->block)
        slot.initial = pointerFields(*layout, rewriter, loop.getLoc());

      if (failed(seedArgument(loop.getRegionIterArgs()[slot.index], slot,
                              slot.before, analysis, rewriter)))
        return failure();
      if (whileOp &&
          failed(seedArgument(whileOp.getAfterArguments()[slot.index], slot,
                              slot.after, analysis, rewriter)))
        return failure();
    }
    for (auto &slot : slots) {
      if (slot.layout.block)
        continue;
      auto yielded = analysis.analyze(loop.getYieldedValues()[slot.index]);
      if (failed(yielded) || yielded->block ||
          yielded->base != slot.layout.base)
        return loop.emitError("pointer backedge requires pointer decomposition "
                              "before memory optimization");
      rewriter.setInsertionPoint(whileOp ? whileOp.getYieldOp().getOperation()
                                         : forOp.getBody()->getTerminator());
      slot.yielded = pointerFields(*yielded, rewriter, loop.getLoc());
      if (whileOp) {
        auto condition =
            analysis.analyze(whileOp.getConditionOp().getArgs()[slot.index]);
        if (failed(condition) || condition->block ||
            condition->base != slot.layout.base)
          return loop.emitError("pointer condition requires pointer "
                                "decomposition before memory optimization");
        rewriter.setInsertionPoint(whileOp.getConditionOp());
        slot.condition = pointerFields(*condition, rewriter, loop.getLoc());
      }
    }
  }
  rebuildAddressLoop<PointerSlot>(loop, slots, rewriter);
  changed = true;
  return success();
}

// Recognize a single uniform increment on this edge. The displacement is
// accumulated in the original integer width before any addptr widening.
FailureOr<Value> getUniformStep(BlockArgument arg, Value next,
                                ptr::PtrAnalysis &analysis) {
  if (arg == next)
    return Value();
  auto add = next.getDefiningOp<arith::AddIOp>();
  if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
      (add.getLhs() != arg && add.getRhs() != arg))
    return failure();
  Value step = add.getLhs() == arg ? add.getRhs() : add.getLhs();
  if (auto splat = step.getDefiningOp<triton::SplatOp>())
    return splat.getSrc();
  auto info = analysis.analyze(step);
  if (failed(info) || !info->offsets.isUniform())
    return failure();
  auto &builder = analysis.getBuilder();
  builder.setInsertionPoint(arg.getOwner()->getTerminator());
  Value scalar = getValueOrCreateConstantIndexOp(builder, next.getLoc(),
                                                 info->offsets.scalarOffset);
  return castIntegerLike(builder, next.getLoc(), scalar,
                         getElementTypeOrSelf(next.getType()));
}

LogicalResult rewriteOffsetLoop(LoopLikeOpInterface loop,
                                IRRewriter &rewriter) {
  if (!isa<scf::ForOp, scf::WhileOp>(loop.getOperation()) ||
      loop->hasAttr("ExtractedLoadOrStore"))
    return success();
  auto whileOp = dyn_cast<scf::WhileOp>(loop.getOperation());
  // Before/after signatures may differ. Only slots present on every edge can
  // use the same scalar component layout.
  if (whileOp &&
      whileOp.getBeforeArguments().size() != whileOp.getAfterArguments().size())
    return success();
  SmallVector<OffsetSlot, 0> slots;
  {
    ptr::PtrAnalysis analysis(rewriter,
                              ptr::PtrAnalysis::Widening::RequireProof);
    for (auto [index, init] : llvm::enumerate(loop.getInits())) {
      auto type = dyn_cast<RankedTensorType>(init.getType());
      if (!type || !type.hasStaticShape() ||
          !isa<IntegerType>(type.getElementType()) ||
          type.getElementType().isInteger(1))
        continue;
      if (!isLoopCarriedValueUsedWithCondition(loop, index, [](OpOperand *use) {
            auto *user = use->getOwner();
            return isa<triton::AddPtrOp>(user) ||
                   (isa<triton::LoadOp>(user) &&
                    use->getOperandNumber() == 1) ||
                   (isa<triton::StoreOp>(user) && use->getOperandNumber() == 2);
          }))
        continue;
      BlockArgument arg = loop.getRegionIterArgs()[index];
      BlockArgument after = whileOp ? whileOp.getAfterArguments()[index] : arg;
      if (after.getType() != type)
        continue;
      Value yield = loop.getYieldedValues()[index];
      auto initInfo = analysis.analyze(init);
      if (failed(initInfo))
        continue;
      OffsetSlot slot;
      slot.index = index;
      if (!initInfo->offsets.hasStructuredForm()) {
        auto step = getUniformStep(after, yield, analysis);
        if (failed(step))
          continue;
        if (whileOp) {
          auto forwarded = getUniformStep(
              arg, whileOp.getConditionOp().getArgs()[index], analysis);
          if (failed(forwarded))
            continue;
          slot.conditionStep = *forwarded;
        }
        if (!*step && !slot.conditionStep)
          continue;
        slot.yieldStep = *step;
        slot.invariantTensor = init;
        rewriter.setInsertionPoint(loop);
        slot.initial.push_back(rewriter.create<arith::ConstantOp>(
            loop.getLoc(), rewriter.getZeroAttr(type.getElementType())));
        slots.push_back(std::move(slot));
        continue;
      }
      auto argInfo = analysis.analyze(arg);
      auto yieldInfo = analysis.analyze(yield);
      if (failed(argInfo) || failed(yieldInfo) ||
          !argInfo->offsets.hasStructuredForm() ||
          !yieldInfo->offsets.hasStructuredForm())
        continue;
      slot.argument = argInfo->offsets;
      if (whileOp) {
        auto afterInfo = analysis.analyze(after);
        auto condition =
            analysis.analyze(whileOp.getConditionOp().getArgs()[index]);
        if (failed(afterInfo) || failed(condition) ||
            !afterInfo->offsets.hasStructuredForm() ||
            !condition->offsets.hasStructuredForm())
          continue;
        slot.afterArgument = afterInfo->offsets;
        rewriter.setInsertionPoint(whileOp.getConditionOp());
        slot.condition =
            materializeFields(condition->offsets, rewriter, loop.getLoc());
      }
      rewriter.setInsertionPoint(loop);
      slot.initial =
          materializeFields(initInfo->offsets, rewriter, loop.getLoc());
      rewriter.setInsertionPoint(whileOp ? whileOp.getYieldOp().getOperation()
                                         : cast<scf::ForOp>(loop.getOperation())
                                               .getBody()
                                               ->getTerminator());
      slot.yielded =
          materializeFields(yieldInfo->offsets, rewriter, loop.getLoc());
      slots.push_back(std::move(slot));
    }
  }
  if (slots.empty())
    return success();
  rebuildAddressLoop<OffsetSlot>(loop, slots, rewriter);
  return success();
}
} // namespace

LogicalResult rewriteSCFPointerValues(triton::FuncOp funcOp) {
  IRRewriter rewriter(funcOp.getContext());
  // Postorder preserves nested rewrites when the outer body is cloned. No
  // analysis cache or retired operations survive a replacement.
  funcOp.walk([&](Operation *op) {
    if (isa<scf::IfOp, scope::ScopeOp>(op))
      decomposePointerResults(op, rewriter);
    else if (isa<scf::ForOp, scf::WhileOp>(op))
      carryScalarPointerOffsets(cast<LoopLikeOpInterface>(op), rewriter);
  });
  bool changed;
  do {
    changed = false;
    auto result = funcOp.walk([&](LoopLikeOpInterface loop) {
      return failed(rewritePointerLoop(loop, rewriter, changed))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (result.wasInterrupted())
      return failure();
  } while (changed);

  // The tensor policy can decline a whole graph. Finish changed bases and
  // asymmetric while signatures without making any correspondence assumption
  // between the before and after slots.
  funcOp.walk([&](Operation *op) {
    if (!isa<scf::ForOp, scf::WhileOp>(op))
      return;
    if (llvm::none_of(op->getResultTypes(), ptr::detail::isOrdinaryPtrType) &&
        llvm::none_of(op->getOperandTypes(), ptr::detail::isOrdinaryPtrType))
      return;
    rewriter.setInsertionPoint(op);
    IRMapping mapping;
    SmallVector<Type> types;
    for (Type type : op->getResultTypes())
      types.push_back(addressFieldType(type, rewriter));
    Operation *replacement = nullptr;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      replacement = rewriter.create<scf::ForOp>(
          op->getLoc(), loop.getLowerBound(), loop.getUpperBound(),
          loop.getStep(),
          addressOperands(loop.getInitArgs(), mapping, rewriter, op->getLoc()),
          [&](OpBuilder &b, Location loc, Value iv, ValueRange args) {
            SmallVector<Value> allArgs{iv};
            llvm::append_range(allArgs, args);
            cloneBody(loop.getBody(), allArgs, b, loc, mapping);
          });
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      replacement = rewriter.create<scf::WhileOp>(
          op->getLoc(), types,
          addressOperands(loop.getInits(), mapping, rewriter, op->getLoc()),
          [&](OpBuilder &b, Location loc, ValueRange args) {
            IRMapping before;
            cloneBody(loop.getBeforeBody(), args, b, loc, before);
          },
          [&](OpBuilder &b, Location loc, ValueRange args) {
            IRMapping after;
            cloneBody(loop.getAfterBody(), args, b, loc, after);
          });
    }
    replacement->setAttrs(op->getAttrs());
    rewriter.setInsertionPointAfter(replacement);
    SmallVector<Value> results;
    for (auto [old, value] :
         llvm::zip_equal(op->getResults(), replacement->getResults())) {
      Value result = value;
      if (ptr::detail::isOrdinaryPtrType(old.getType()))
        result = rewriter.create<triton::IntToPtrOp>(op->getLoc(),
                                                     old.getType(), result);
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
  });
  return success();
}

LogicalResult rewriteSCFOffsetTensors(triton::FuncOp func) {
  IRRewriter rewriter(func.getContext());
  WalkResult result = func.walk([&](LoopLikeOpInterface loop) {
    return failed(rewriteOffsetLoop(loop, rewriter)) ? WalkResult::interrupt()
                                                     : WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  // Unused samples and the original tensor recurrences may now be dead.
  // Wait until all nested loops have consumed the fields they need.
  (void)runRegionDCE(rewriter, func->getRegions());
  return success();
}
} // namespace mlir::triton::memory_access
