/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright (c) Microsoft Corporation.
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

#include "AccessLowering.h"
#include "MemoryOpConverter.h"
#include "../Transforms/MemoryPreparation.h"
#include "PointerConverter.h"
#include "TritonControlFlowOpt/BlockPtrDecompose.h"
#include "TritonControlFlowOpt/ControlFlowRewrite.h"
#include "TritonMemoryAccess/Conversion/MemoryPointer.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "TritonMemoryAccess/Passes.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "TritonToGraph/LayoutMemoryOptimization.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/DevicePrintRewrite.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "ascend/include/TritonToLinalg/MarkTensorKindPass.h"

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"

#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>

#undef DEBUG_TYPE
#define DEBUG_TYPE "triton-memory-access"

using namespace mlir;
using namespace triton;

static bool containsTritonPointer(Type type) {
  if (isa<triton::PointerType>(type))
    return true;
  auto shapedType = dyn_cast<ShapedType>(type);
  return shapedType && isa<triton::PointerType>(shapedType.getElementType());
}

template <typename RangeT> static bool hasPointerFreeTypes(RangeT types) {
  return llvm::none_of(types, containsTritonPointer);
}

template <typename RangeT> static bool hasPointerFreeValues(RangeT values) {
  return llvm::none_of(values, [](auto value) {
    return containsTritonPointer(value.getType());
  });
}

// Checks every structural edge of a marker loop. Looking only at the loop
// operation's operands/results misses region arguments and terminator operands,
// which can otherwise leave a half-converted pointer boundary.
static bool hasPointerFreeControlFlowBoundary(LoopLikeOpInterface loopOp) {
  Operation *loop = loopOp.getOperation();
  if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
    return hasPointerFreeValues(forOp.getInitArgs()) &&
           hasPointerFreeValues(forOp.getRegionIterArgs()) &&
           hasPointerFreeValues(forOp.getYieldedValues()) &&
           hasPointerFreeTypes(forOp.getResultTypes());
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(loop)) {
    return hasPointerFreeValues(whileOp.getInits()) &&
           hasPointerFreeValues(whileOp.getBeforeArguments()) &&
           hasPointerFreeValues(whileOp.getConditionOp().getArgs()) &&
           hasPointerFreeValues(whileOp.getAfterArguments()) &&
           hasPointerFreeTypes(whileOp.getYieldOp().getOperandTypes()) &&
           hasPointerFreeTypes(whileOp.getResultTypes());
  }
  return false;
}

// Validates every structural value represented by one dynamic descriptor slot.
// The result type is the slot contract; init values, region arguments and
// terminator operands must all agree with it exactly.
static LogicalResult validatePointerDescriptorBoundarySlot(Operation *loop,
                                                           int32_t slot) {
  if (!isa<scf::ForOp, scf::WhileOp>(loop) || slot < 0 ||
      static_cast<unsigned>(slot) >= loop->getNumResults())
    return failure();

  Type expectedType = loop->getResult(slot).getType();
  if (containsTritonPointer(expectedType))
    return failure();

  auto validateSlot = [&](auto values) {
    return static_cast<unsigned>(slot) < values.size() &&
           values[slot].getType() == expectedType;
  };

  if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
    return success(validateSlot(forOp.getInitArgs()) &&
                   validateSlot(forOp.getRegionIterArgs()) &&
                   validateSlot(forOp.getYieldedValues()));
  }

  auto whileOp = cast<scf::WhileOp>(loop);
  return success(validateSlot(whileOp.getInits()) &&
                 validateSlot(whileOp.getBeforeArguments()) &&
                 validateSlot(whileOp.getConditionOp().getArgs()) &&
                 validateSlot(whileOp.getAfterArguments()) &&
                 validateSlot(whileOp.getYieldOp().getOperands()));
}

// Validates one CFO-owned loop boundary without changing the IR. An empty
// DenseI32ArrayAttr is valid and means every descriptor component is invariant
// and therefore absent from the loop signature.
static LogicalResult
validatePointerDescriptorBoundary(Operation *loop, bool requirePointerFree) {
  if (!isa<scf::ForOp, scf::WhileOp>(loop))
    return failure();

  Attribute marker = loop->getAttr(controlflow::kPointerDescriptorBoundaryAttr);
  if (!marker)
    return failure();
  auto descriptorSlots = dyn_cast<DenseI32ArrayAttr>(marker);
  if (!descriptorSlots ||
      (requirePointerFree &&
       !hasPointerFreeControlFlowBoundary(cast<LoopLikeOpInterface>(loop))))
    return failure();

  llvm::SmallDenseSet<int32_t> seenSlots;
  for (int32_t slot : descriptorSlots.asArrayRef()) {
    if (!seenSlots.insert(slot).second ||
        failed(validatePointerDescriptorBoundarySlot(loop, slot)))
      return failure();
  }
  return success();
}

// Validates a complete descriptor reconstruction root without changing the
// IR. Rebuild roots need operands even when the corresponding loop marker is
// empty because those operands preserve the invariant descriptor components.
static LogicalResult validatePointerDescriptorRebuild(Operation *op) {
  Attribute marker = op->getAttr(controlflow::kPointerDescriptorRebuildAttr);
  if (!marker || !isa<UnitAttr>(marker) || op->getNumOperands() == 0 ||
      !llvm::any_of(op->getResultTypes(), containsTritonPointer))
    return failure();

  Attribute offsetForm =
      op->getAttr(controlflow::kPointerDescriptorOffsetFormAttr);
  if (!offsetForm)
    return success();
  auto form = dyn_cast<StringAttr>(offsetForm);
  auto addPtr = dyn_cast<triton::AddPtrOp>(op);
  if (!form || form.getValue() != controlflow::kStrided1DOffsetForm || !addPtr)
    return failure();

  auto resultType = dyn_cast<RankedTensorType>(addPtr.getType());
  auto offsetType = dyn_cast<RankedTensorType>(addPtr.getOffset().getType());
  auto offsetElementType =
      offsetType ? dyn_cast<IntegerType>(offsetType.getElementType())
                 : IntegerType();
  auto baseSplat = addPtr.getPtr().getDefiningOp<triton::SplatOp>();
  return success(resultType && resultType.getRank() == 1 && offsetType &&
                 isa<triton::PointerType>(resultType.getElementType()) &&
                 offsetElementType && offsetElementType.getWidth() <= 64 &&
                 resultType.getShape() == offsetType.getShape() &&
                 resultType.getEncoding() == offsetType.getEncoding() &&
                 baseSplat &&
                 isa<triton::PointerType>(baseSplat.getSrc().getType()));
}

// Checks the complete CFO-to-memory-conversion handoff before any rewrite can
// fold away a malformed marker. This function is deliberately read-only so it
// can run at pass entry, before memory conversion consumes the handoff.
static LogicalResult
validatePointerDescriptorHandoffMetadata(ModuleOp moduleOp,
                                         bool requirePointerFree = true) {
  bool valid = true;
  moduleOp.walk([&](Operation *op) {
    if (op->hasAttr(controlflow::kPointerDescriptorBoundaryAttr) &&
        failed(validatePointerDescriptorBoundary(op, requirePointerFree)))
      valid = false;
    if (op->hasAttr(controlflow::kPointerDescriptorRebuildAttr) &&
        failed(validatePointerDescriptorRebuild(op)))
      valid = false;
    if (op->hasAttr(controlflow::kPointerDescriptorOffsetFormAttr) &&
        !op->hasAttr(controlflow::kPointerDescriptorRebuildAttr))
      valid = false;
  });
  return success(valid);
}

// The generic canonicalizer may remove forwarded scf.for/scf.while iter-args,
// which changes a marker loop's positional signature without updating its
// external descriptor-slot metadata. Marker-bearing modules therefore use this
// narrow pre-clean: CSE remains enabled, and only constant scf.if regions are
// inlined so memory conversion does not visit unreachable branches.
class FoldConstantIfBeforeMemoryConversion final
    : public OpRewritePattern<scf::IfOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::IfOp ifOp,
                                PatternRewriter &rewriter) const override {
    auto condition = ifOp.getCondition().getDefiningOp<arith::ConstantOp>();
    if (!condition)
      return failure();
    auto conditionValue = dyn_cast<IntegerAttr>(condition.getValue());
    if (!conditionValue || !conditionValue.getType().isInteger(1))
      return failure();

    Block *selectedBlock =
        conditionValue.getValue().isOne() ? ifOp.thenBlock() : ifOp.elseBlock();
    if (!selectedBlock) {
      if (ifOp.getNumResults() != 0)
        return failure();
      rewriter.eraseOp(ifOp);
      return success();
    }

    auto yield = cast<scf::YieldOp>(selectedBlock->getTerminator());
    SmallVector<Value> replacements(yield.getOperands());
    rewriter.inlineBlockBefore(selectedBlock, ifOp->getBlock(),
                               ifOp->getIterator());
    rewriter.eraseOp(yield);
    rewriter.replaceOp(ifOp, replacements);
    return success();
  }
};

// Inspect Operation directly so discovery cannot silently miss an SCF marker
// or an if-only rebuild root. Any surviving handoff attribute disables generic
// pre-clean canonicalization because its validated slot positions and rebuild
// operands must remain stable until memory conversion.
static bool containsPointerDescriptorHandoff(Operation *root) {
  bool found = false;
  root->walk([&](Operation *op) {
    if (op->hasAttr(controlflow::kPointerDescriptorBoundaryAttr) ||
        op->hasAttr(controlflow::kPointerDescriptorRebuildAttr) ||
        op->hasAttr(controlflow::kPointerDescriptorOffsetFormAttr))
      found = true;
  });
  return found;
}

using RunPipeline =
    llvm::function_ref<LogicalResult(OpPassManager &, Operation *)>;

static LogicalResult preCleanBeforeMemoryConversion(ModuleOp moduleOp,
                                                    RunPipeline run) {
  bool hasPointerDescriptorHandoff = containsPointerDescriptorHandoff(moduleOp);

  OpPassManager csePipeline(moduleOp.getOperationName());
  csePipeline.addPass(createCSEPass());
  if (!hasPointerDescriptorHandoff)
    csePipeline.addPass(createCanonicalizerPass());
  if (failed(run(csePipeline, moduleOp)))
    return failure();

  if (!hasPointerDescriptorHandoff)
    return success();
  RewritePatternSet patterns(moduleOp.getContext());
  patterns.add<FoldConstantIfBeforeMemoryConversion>(moduleOp.getContext());
  return applyPatternsGreedily(moduleOp, std::move(patterns));
}

class ConvertPointerMark final
    : public OpConversionPattern<annotation::MarkOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(annotation::MarkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.modifyOpInPlace(op,
                             [&] { op->setOperands(adaptor.getOperands()); });
    return success();
  }
};

// Custom results retain their own converted address; SrcPtrIndex supplies
// layout facts only. Inputs are materialized at this memory boundary.
template <typename CustomOpT>
class StructuredCustomOpConverter : public OpConversionPattern<CustomOpT> {
public:
  StructuredCustomOpConverter(MLIRContext *context,
                              const MemoryPointerInfos &infos)
      : OpConversionPattern<CustomOpT>(context), pointerInfos(infos) {}
  LogicalResult
  matchAndRewrite(CustomOpT op, typename CustomOpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> inputs, outputs;
    auto isPointer = [](Type type) {
      if (auto tensor = dyn_cast<RankedTensorType>(type))
        type = tensor.getElementType();
      return isa<triton::PointerType>(type);
    };
    auto convertOperands = [&](ValueRange originalValues,
                               ValueRange convertedValues,
                               SmallVectorImpl<Value> &results) {
      for (auto [original, converted] :
           llvm::zip_equal(originalValues, convertedValues)) {
        if (isPointer(original.getType())) {
          auto value = materializeMemoryPointer(original, converted,
                                                pointerInfos, rewriter);
          if (failed(value))
            return failure();
          results.push_back(*value);
        } else {
          results.push_back(converted);
        }
      }
      return success();
    };
    SmallVector<Value> tempBuffers;
    if (failed(convertOperands(op.getInputs(), adaptor.getInputs(), inputs)) ||
        failed(convertOperands(op.getTempBuffers(), adaptor.getTempBuffers(),
                               tempBuffers)))
      return failure();
    bool distributed = isDistributedTypeCustomOp(op);
    for (auto [original, converted] :
         llvm::zip_equal(op.getOutputs(), adaptor.getOutputs())) {
      auto tensor = dyn_cast<RankedTensorType>(original.getType());
      if (distributed && tensor &&
          isa<triton::PointerType>(tensor.getElementType()))
        continue;
      if (isPointer(original.getType())) {
        auto value = materializeMemoryPointer(original, converted, pointerInfos,
                                              rewriter);
        if (failed(value))
          return failure();
        outputs.push_back(*value);
      } else {
        outputs.push_back(converted);
      }
    }
    SmallVector<Type> types;
    for (Type type : op->getResultTypes()) {
      if (auto pointer = dyn_cast<triton::PointerType>(type))
        type =
            MemRefType::get({ShapedType::kDynamic}, pointer.getPointeeType());
      else if (auto tensor = dyn_cast<RankedTensorType>(type)) {
        if (auto pointer =
                dyn_cast<triton::PointerType>(tensor.getElementType()))
          type = MemRefType::get(tensor.getShape(), pointer.getPointeeType());
      }
      types.push_back(type);
    }
    CustomOpT replacement;
    if constexpr (std::is_same_v<CustomOpT, hivm::CustomMacroOp>)
      replacement = rewriter.create<CustomOpT>(op.getLoc(), types, op.getName(),
                                               inputs, outputs, tempBuffers,
                                               adaptor.getSyncRelatedArgs());
    else
      replacement = rewriter.create<CustomOpT>(op.getLoc(), types, op.getName(),
                                               inputs, outputs, tempBuffers);
    auto segments = replacement->getAttr("operandSegmentSizes");
    replacement->setAttrs(op->getAttrs());
    replacement->setAttr("operandSegmentSizes", segments);
    rewriter.replaceOp(op, replacement.getResults());
    return success();
  }

private:
  const MemoryPointerInfos &pointerInfos;
};

static bool isCustomOpOperandTypesLegal(TypeRange types) {
  return llvm::all_of(types, [](Type t) {
    if (isa<triton::PointerType>(t)) {
      return false;
    }
    if (auto shapedType = dyn_cast<ShapedType>(t)) {
      return !isa<triton::PointerType>(shapedType.getElementType());
    }
    return true;
  });
}

namespace {

static Type normalizeMemoryElementType(Type elementType, MLIRContext *context) {
  if (isa<triton::PointerType>(elementType))
    return IntegerType::get(context, 64);
  if (auto intType = dyn_cast<IntegerType>(elementType);
      intType && intType.getWidth() == 1)
    return IntegerType::get(context, 8);
  return elementType;
}

static MemRefType convertPointerType(triton::PointerType pointerType) {
  if (auto tile = dyn_cast<RankedTensorType>(pointerType.getPointeeType())) {
    // A block pointer crossing a function boundary retains its physical
    // strides and displacement, including noncontiguous views.
    SmallVector<int64_t> strides(tile.getRank(), ShapedType::kDynamic);
    return MemRefType::get(
        tile.getShape(),
        normalizeMemoryElementType(tile.getElementType(), tile.getContext()),
        StridedLayoutAttr::get(tile.getContext(), ShapedType::kDynamic,
                               strides));
  }
  Type elementType = normalizeMemoryElementType(pointerType.getPointeeType(),
                                                pointerType.getContext());
  return MemRefType::get({ShapedType::kDynamic}, elementType);
}

// The first conversion stage changes only pointer-bearing types. Numerical
// tensors intentionally remain tensors so operations that are used both for
// address calculation and for stored data stay shared until memory operations
// have consumed their address use.
class MemoryTypeConverter final : public TypeConverter {
public:
  MemoryTypeConverter() {
    addConversion([](Type type) { return type; });

    addConversion([](triton::PointerType pointerType) {
      return convertPointerType(pointerType);
    });

    addConversion([](TensorType tensorType) -> Type {
      auto pointerType =
          dyn_cast<triton::PointerType>(tensorType.getElementType());
      if (!pointerType)
        return tensorType;
      return tensorType.clone(IntegerType::get(tensorType.getContext(), 64));
    });
  }
};

} // namespace

static void addMemoryConversionLegalities(ConversionTarget &target,
                                          MemoryTypeConverter &typeConverter) {
  target.addLegalOp<ModuleOp>();

  // Partial conversion is intentionally opt-in. Supporting operations such as
  // tensor.empty may temporarily carry a pointer element type but are owned by
  // the converter of their consuming structured custom op, not by a standalone
  // pointer conversion pattern.
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

  // Check whether pointer conversion is needed without running the type
  // converter: isLegal() would try to form memref<?xtensor<...>> for a block
  // pointer. The block-pointer patterns materialize its memref using the
  // pointer's shape, offsets and strides instead.
  target.addDynamicallyLegalDialect<triton::TritonDialect,
                                    triton::ascend::TritonAscendDialect>(
      [](Operation *op) {
        return hasPointerFreeTypes(op->getOperandTypes()) &&
               hasPointerFreeTypes(op->getResultTypes());
      });

  // These operations are the semantic boundary of the first stage. Most of
  // them also carry a Triton pointer and would be selected by the generic type
  // rule above; listing them explicitly makes the invariant robust if an
  // earlier pass has already adapted the pointer operand to a memref.
  target.addIllegalOp<triton::DescriptorLoadOp, triton::DescriptorStoreOp,
                      triton::DescriptorScatterOp, triton::DescriptorGatherOp,
                      triton::DescriptorReduceOp>();
  target.addIllegalOp<
      triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp, triton::AtomicCASOp,
      triton::ascend::IndirectLoadOp, triton::ascend::IndirectStoreOp,
      triton::ascend::StrideLoadOp, triton::ascend::StrideStoreOp,
      triton::ascend::GatherOutToUbOp, triton::ascend::ScatterUbToOutOp,
      triton::ascend::IndexSelectSimdOp, triton::ascend::IndexPutOp>();

  target.addDynamicallyLegalOp<triton::FuncOp>([&](triton::FuncOp op) {
    return !op.isExternal() &&
           typeConverter.isSignatureLegal(op.getFunctionType());
  });
  target.addDynamicallyLegalOp<hivm::CustomOp>([](hivm::CustomOp op) {
    return isCustomOpOperandTypesLegal(op->getOperandTypes()) &&
           hasPointerFreeTypes(op->getResultTypes());
  });
  target.addDynamicallyLegalOp<hivm::CustomMacroOp>([](hivm::CustomMacroOp op) {
    return isCustomOpOperandTypesLegal(op->getOperandTypes()) &&
           hasPointerFreeTypes(op->getResultTypes());
  });
  target.addDynamicallyLegalOp<annotation::MarkOp>([](annotation::MarkOp op) {
    return hasPointerFreeTypes(op->getOperandTypes());
  });
  target.addDynamicallyLegalOp<arith::SelectOp>([](arith::SelectOp op) {
    return !PointerConverter::isScalarPointerSelect(op);
  });
  target.addDynamicallyLegalOp<scf::IfOp>([](scf::IfOp op) {
    return !PointerConverter::hasScalarPointerResult(op);
  });

  auto controlFlowTerminatorLegal = [](Operation *op) {
    Operation *parent = op->getParentOp();
    if (parent &&
        parent->hasAttr(PointerConverter::kScalarPointerCarrierBoundaryAttr)) {
      if (auto parentIf = dyn_cast<scf::IfOp>(parent))
        return llvm::equal(op->getOperandTypes(), parentIf.getResultTypes());
    }
    if (parent && parent->hasAttr(controlflow::kPointerDescriptorBoundaryAttr))
      return hasPointerFreeControlFlowBoundary(
          cast<LoopLikeOpInterface>(parent));
    return hasPointerFreeTypes(op->getOperandTypes());
  };
  target.addDynamicallyLegalOp<scf::YieldOp, scf::ConditionOp>(
      controlFlowTerminatorLegal);

  target.addDynamicallyLegalOp<scf::ForOp, scf::WhileOp>([](Operation *op) {
    return hasPointerFreeControlFlowBoundary(cast<LoopLikeOpInterface>(op));
  });
  target.addLegalOp<triton::AddPtrOp, triton::SplatOp, triton::BroadcastOp,
                    triton::ExpandDimsOp, triton::MakeTensorPtrOp,
                    triton::AdvanceOp, triton::ReshapeOp, triton::TransOp>();
  target.addDynamicallyLegalOp<triton::BitcastOp>([](triton::BitcastOp op) {
    return !isa<triton::PointerType>(op.getType());
  });

  // Numerical TTIR is legal under the dialect rule above. Keeping it intact is
  // what lets ordinary DCE decide whether an address producer is dead after
  // the memory operations have disappeared.
}

static void removePointerConversionHandoffAttrs(ModuleOp moduleOp) {
  moduleOp.walk([](LoopLikeOpInterface loopOp) {
    loopOp->removeAttr(controlflow::kPointerDescriptorBoundaryAttr);
  });
  moduleOp.walk([](Operation *op) {
    op->removeAttr(controlflow::kPointerDescriptorRebuildAttr);
    op->removeAttr(controlflow::kPointerDescriptorOffsetFormAttr);
    op->removeAttr(controlflow::kPointerDescriptorStructuredAxesAttr);
    op->removeAttr(PointerConverter::kScalarPointerCarrierBoundaryAttr);
  });
}

// Establish the structural boundary required by numerical conversion.
// Include signatures and region arguments, not just operation results.
static LogicalResult verifyMemoryBoundary(ModuleOp moduleOp) {
  bool valid = true;
  moduleOp.walk([&](Operation *op) {
    if (isa<triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp,
            triton::AtomicCASOp, triton::DescriptorLoadOp,
            triton::DescriptorStoreOp, triton::DescriptorScatterOp,
            triton::DescriptorGatherOp, triton::DescriptorReduceOp,
            triton::ascend::IndirectLoadOp, triton::ascend::IndirectStoreOp,
            triton::ascend::StrideLoadOp, triton::ascend::StrideStoreOp,
            triton::ascend::GatherOutToUbOp, triton::ascend::ScatterUbToOutOp,
            triton::ascend::IndexSelectSimdOp, triton::ascend::IndexPutOp>(
            op)) {
      op->emitError("source memory operation survived memory conversion");
      valid = false;
    }
    if (!hasPointerFreeTypes(op->getOperandTypes()) ||
        !hasPointerFreeTypes(op->getResultTypes())) {
      op->emitError("pointer-bearing operation survived memory conversion");
      valid = false;
    }
    if (auto func = dyn_cast<triton::FuncOp>(op);
        func && (!hasPointerFreeTypes(func.getFunctionType().getInputs()) ||
                 !hasPointerFreeTypes(func.getFunctionType().getResults()))) {
      func.emitError("pointer-bearing signature survived memory conversion");
      valid = false;
    }
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        if (!hasPointerFreeTypes(block.getArgumentTypes())) {
          op->emitError(
              "pointer-bearing region argument survived memory conversion");
          valid = false;
        }
      }
    }
  });
  return success(valid);
}

static LogicalResult finishMemoryConversion(ModuleOp moduleOp,
                                            RunPipeline run) {
  // Pointer/control-flow handoff metadata has no consumers after the memory
  // stage. Drop it before canonicalization so SCF can safely remove dead
  // iter_args and results in addition to ordinary trivially-dead operations.
  removePointerConversionHandoffAttrs(moduleOp);

  OpPassManager cleanupPipeline(moduleOp.getOperationName());
  cleanupPipeline.addPass(createCSEPass());
  cleanupPipeline.addPass(createCanonicalizerPass());
  if (failed(run(cleanupPipeline, moduleOp)))
    return failure();

  // Folding can expose a constant stride. A singleton axis only uses index
  // zero, so a unit stride addresses the same element. Keep the dynamic slot
  // and result type for consumers that already use this view.
  moduleOp.walk([](memref::ReinterpretCastOp view) {
    if (!view.getSizes().empty() || view.getStrides().empty())
      return;
    Value one;
    for (auto [axis, size] : llvm::enumerate(view.getStaticSizes())) {
      if (size != 1 || !view.isDynamicStride(axis))
        continue;
      OpOperand &stride =
          view->getOpOperand(view.getIndexOfDynamicStride(axis));
      if (!mlir::isZero(stride.get()))
        continue;
      if (!one)
        one = OpBuilder(view).create<arith::ConstantIndexOp>(view.getLoc(), 1);
      stride.set(one);
    }
  });
  return verifyMemoryBoundary(moduleOp);
}

static void populatePreparationPatterns(RewritePatternSet &patterns) {
  memory_access::populateMemoryOpPreparationPatterns(patterns);
  patterns.add<PointerConverter::BitcastCanonicalizer>(patterns.getContext());
}

static LogicalResult processStridedLoadStoreRewriteOperations(ModuleOp moduleOp,
                                                              RunPipeline run) {
  auto runLayoutMemoryPhase =
      [&](cfg::LayoutMemoryCompatibilityPhase phase) -> LogicalResult {
    OpPassManager phasePm(moduleOp.getOperationName());
    phasePm.addPass(cfg::createLayoutMemoryCompatibilityPass(phase));
    return run(phasePm, moduleOp);
  };

  // Keep the original insertion point after ImplicitPermute.  Axis remains in
  // the pre-Diagonal slot; the current target has no Diagonal migration, so
  // the two compatibility phases run adjacently.
  if (failed(runLayoutMemoryPhase(
          cfg::LayoutMemoryCompatibilityPhase::BeforeDiagonal))) {
    return failure();
  }

  if (failed(runLayoutMemoryPhase(
          cfg::LayoutMemoryCompatibilityPhase::AfterDiagonal))) {
    return failure();
  }

  // Mirror processImplicitPermuteOperations: clean up dead IR left behind by
  // PtrAnalysis when the pattern decided not to rewrite (e.g. stride==1 case
  // returns failure() but PtrAnalysis has already inserted helper ExtSI ops).
  // Without this, downstream passes may trip on stale uses.
  OpPassManager pm(moduleOp.getOperationName());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  return run(pm, moduleOp);
}

static FailureOr<Value> physicalPointerSlots(Value ptr,
                                             PointerAddressBuilder &addresses,
                                             OpBuilder &builder) {
  auto scalar = cast<triton::PointerType>(getElementTypeOrSelf(ptr.getType()));
  Location loc = ptr.getLoc();
  if (auto block = dyn_cast<RankedTensorType>(scalar.getPointeeType())) {
    auto type = triton::PointerType::get(block.clone(builder.getI64Type()),
                                         scalar.getAddressSpace());
    if (auto advance = ptr.getDefiningOp<triton::AdvanceOp>()) {
      auto base = physicalPointerSlots(advance.getPtr(), addresses, builder);
      if (failed(base))
        return failure();
      return builder
          .create<triton::AdvanceOp>(loc, type, *base, advance.getOffsets())
          .getResult();
    }
    auto make = ptr.getDefiningOp<triton::MakeTensorPtrOp>();
    if (!make)
      return failure();
    auto base = physicalPointerSlots(make.getBase(), addresses, builder);
    if (failed(base))
      return failure();
    return builder
        .create<triton::MakeTensorPtrOp>(loc, type, *base, make.getShape(),
                                         make.getStrides(), make.getOffsets(),
                                         make.getOrder())
        .getResult();
  }
  auto address = addresses.get(ptr);
  if (failed(address))
    return failure();
  Type type =
      triton::PointerType::get(builder.getI64Type(), scalar.getAddressSpace());
  if (auto lanes = dyn_cast<RankedTensorType>(ptr.getType()))
    type = lanes.clone(type);
  return builder.create<triton::IntToPtrOp>(loc, type, *address).getResult();
}

// GM stores pointer values as 64-bit byte addresses. Keep that physical
// representation at the access, with the ordinary pointer SSA on either side.
static LogicalResult preparePointerValuedMemory(ModuleOp module) {
  SmallVector<Operation *> accesses;
  module.walk([&](Operation *op) {
    if (auto load = dyn_cast<triton::LoadOp>(op);
        load && containsTritonPointer(load.getType()))
      accesses.push_back(load);
    if (auto store = dyn_cast<triton::StoreOp>(op);
        store && containsTritonPointer(store.getValue().getType()))
      accesses.push_back(store);
  });
  for (Operation *op : accesses) {
    IRRewriter builder(op);
    auto load = dyn_cast<triton::LoadOp>(op);
    Value ptr = load ? load.getPtr() : cast<triton::StoreOp>(op).getPtr();
    PointerAddressBuilder addresses(builder);
    auto slots = physicalPointerSlots(ptr, addresses, builder);
    if (failed(slots))
      return op->emitError("cannot materialize pointer slots");
    Value physical = *slots;
    if (load) {
      Value other;
      if (load.getOther()) {
        auto addr = addresses.get(load.getOther());
        if (failed(addr))
          return load.emitError("cannot materialize pointer-valued other");
        other = *addr;
      }
      auto bytes = builder.create<triton::LoadOp>(
          op->getLoc(), physical, load.getMask(), other,
          load.getBoundaryCheck(), load.getPadding(), load.getCache(),
          load.getEvict(), load.getIsVolatile());
      bytes->setDiscardableAttrs(load->getDiscardableAttrDictionary());
      builder.replaceOpWithNewOp<triton::IntToPtrOp>(load, load.getType(),
                                                     bytes);
    } else {
      auto store = cast<triton::StoreOp>(op);
      auto value = addresses.get(store.getValue());
      if (failed(value))
        return store.emitError("cannot materialize stored pointer addresses");
      auto attrs = store->getDiscardableAttrDictionary();
      auto replacement = builder.replaceOpWithNewOp<triton::StoreOp>(
          store, physical, *value, store.getMask(), store.getBoundaryCheck(),
          store.getCache(), store.getEvict());
      replacement->setDiscardableAttrs(attrs);
    }
  }
  return success();
}

static LogicalResult preparePointerOperands(ModuleOp module) {
  SmallVector<Operation *> consumers;
  module.walk([&](Operation *op) {
    if (isa<triton::PtrToIntOp, triton::ElementwiseInlineAsmOp>(op))
      consumers.push_back(op);
  });
  for (Operation *op : consumers) {
    IRRewriter builder(op);
    PointerAddressBuilder addresses(builder);
    if (auto cast = dyn_cast<triton::PtrToIntOp>(op)) {
      if (!isa<RankedTensorType>(cast.getSrc().getType()))
        continue;
      if (auto bytes = addresses.get(cast.getSrc()); succeeded(bytes))
        builder.replaceOp(cast, *bytes);
      continue;
    }
    for (OpOperand &operand : op->getOpOperands()) {
      if (!containsTritonPointer(operand.get().getType()))
        continue;
      auto bytes = addresses.get(operand.get());
      if (failed(bytes))
        return op->emitError("cannot materialize inline asm pointer operand");
      operand.set(*bytes);
    }
    builder.setInsertionPointAfter(op);
    for (OpResult result : op->getResults()) {
      Type original = result.getType();
      if (!containsTritonPointer(original))
        continue;
      auto tensor = dyn_cast<RankedTensorType>(original);
      result.setType(tensor ? Type(tensor.clone(builder.getI64Type()))
                            : Type(builder.getI64Type()));
      auto ptr =
          builder.create<triton::IntToPtrOp>(op->getLoc(), original, result);
      result.replaceAllUsesExcept(ptr, ptr);
    }
  }
  return success();
}

static LogicalResult prepareAccesses(ModuleOp moduleOp,
                                     const TritonMemoryAccessOptions &options,
                                     triton::ascend::CompileMode mode,
                                     RunPipeline run) {
  if (failed(validatePointerDescriptorHandoffMetadata(
          moduleOp, /*requirePointerFree=*/false)))
    return moduleOp.emitError("invalid pointer descriptor handoff metadata");
  if (failed(FunctionConverter::inlineDeviceCalls(moduleOp)))
    return failure();
  // Forwarded loop slots already have an exact descriptor at the init SSA.
  // Remove them before decomposing raw block pointers: rebuilding an invariant
  // chain of tt.advance as one i32 make_tensor_ptr offset can truncate it.
  // CFO-owned signatures must remain intact until their metadata is consumed.
  for (auto func : moduleOp.getOps<triton::FuncOp>()) {
    if (containsPointerDescriptorHandoff(func))
      continue;
    RewritePatternSet loops(moduleOp.getContext());
    scf::ForOp::getCanonicalizationPatterns(loops, moduleOp.getContext());
    if (failed(applyPatternsGreedily(func, std::move(loops))))
      return failure();
  }
  // The default pipeline already decomposed these boundaries. Standalone
  // callers with raw block pointers use the same descriptor rewrite.
  bool hasBlockBoundary =
      moduleOp
          .walk([](Operation *op) {
            auto isBlock = [](Type type) {
              auto ptr = dyn_cast<PointerType>(type);
              return ptr && isa<RankedTensorType>(ptr.getPointeeType());
            };
            return isa<scf::ForOp, scf::WhileOp, scf::IfOp>(op) &&
                           (llvm::any_of(op->getOperandTypes(), isBlock) ||
                            llvm::any_of(op->getResultTypes(), isBlock))
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted();
  if (hasBlockBoundary && failed(controlflow::runBlockPtrDecompose(moduleOp)))
    return failure();
  moduleOp.walk([](annotation::MarkOp mark) {
    auto producer = mark.getSrc().getDefiningOp();
    if (producer && isDistributedTypeCustomOp(producer) &&
        mark->hasAttr(ConverterUtils::continuousAttrName))
      mark.erase();
  });
  // Pointers and their numerical offsets must use the same permitted lane
  // order.
  moduleOp.walk([](ReshapeOp op) {
    if (isa<PointerType>(op.getType().getElementType()) &&
        !op.getType().getEncoding())
      op->removeAttr("allow_reorder");
  });
  RewritePatternSet atomicForms(moduleOp.getContext());
  memory_access::populateAtomicMaxMinPatterns(atomicForms);
  // Recover the frontend expansion without folding CFO loop signatures.
  GreedyRewriteConfig atomicConfig;
  atomicConfig.enableFolding(false).setRegionSimplificationLevel(
      GreedySimplifyRegionLevel::Disabled);
  if (failed(applyPatternsGreedily(moduleOp, std::move(atomicForms),
                                   atomicConfig)))
    return moduleOp.emitError(
        "failed to normalize floating-point atomic min/max");

  if (failed(preparePointerValuedMemory(moduleOp)) ||
      failed(triton::prepareDevicePrintOperands(moduleOp)) ||
      failed(preparePointerOperands(moduleOp)) ||
      failed(memory_access::expandMemoryDescriptors(moduleOp)))
    return failure();

  existDotFlag = FunctionConverter::requiresCube(moduleOp);
  bool hasDot = moduleOp
                    .walk([](Operation *op) {
                      return isa<DotOp, DotScaledOp>(op)
                                 ? WalkResult::interrupt()
                                 : WalkResult::advance();
                    })
                    .wasInterrupted();
  // A CFO loop's slot metadata belongs to that precise region signature.
  // Keep its structural rewrites in rewriteOffsetLoops, which consumes it.
  for (auto func : moduleOp.getOps<triton::FuncOp>()) {
    if (containsPointerDescriptorHandoff(func))
      continue;
    RewritePatternSet layouts(moduleOp.getContext());
    memory_access::populateMemoryShapePatterns(layouts);
    memory_access::populateMemoryCanonicalizationPatterns(layouts);
    if (failed(applyPatternsGreedily(func, std::move(layouts))))
      return failure();
    RewritePatternSet permute(moduleOp.getContext());
    memory_access::populateImplicitPermutePatterns(
        permute, options.compileOn91095, hasDot,
        options.forceExplicitLoadTranspose);
    // Visit each source access once. Layout queries may emit numeric helpers;
    // a rewritten access is already in its selected memory order.
    walkAndApplyPatterns(func, std::move(permute));
  }
  // CFO owns the marked descriptor slots. Scalar pointer slots in the same
  // loop still need their normal address conversion.
  for (auto func : moduleOp.getOps<triton::FuncOp>())
    if (failed(replacePtrArguments(func)))
      return failure();
  if (options.compileOn91095 && triton::ascend::isSimtTemplateMode(mode) &&
      failed(processStridedLoadStoreRewriteOperations(moduleOp, run)))
    return failure();
  // Annotate Memory-Related Triton FuncOps with tensor_kind (used by
  // profiling).
  {
    OpPassManager pm(moduleOp.getOperationName());
    pm.addPass(triton::createMarkTensorKindPass());
    if (failed(run(pm, moduleOp))) {
      moduleOp->emitError("failed to mark tensor kinds");
      return failure();
    }
  }

  RewritePatternSet canonicalizerPatterns(moduleOp.getContext());
  // Canonicalize load/store related patterns.
  // The currently registered patterns rewrite pointer consumers but do not
  // replace tt.make_tensor_ptr/tt.addptr descriptor rebuild roots. A future
  // pattern that rewrites those producers must atomically transfer
  // PointerDescriptorRebuild to its replacement; entry validation alone
  // cannot preserve metadata across a producer rewrite.
  populatePreparationPatterns(canonicalizerPatterns);
  if (failed(
          applyPatternsGreedily(moduleOp, std::move(canonicalizerPatterns)))) {
    moduleOp->emitError("failed to apply Canonicalizer Patterns");
    return failure();
  }

  // Canonicalization may legitimately delete an unused, already validated
  // boundary. Revalidate every surviving handoff so later phases never consume
  // a marker whose structural edges changed without updating its slot contract.
  if (failed(validatePointerDescriptorHandoffMetadata(moduleOp))) {
    moduleOp->emitError("invalid pointer descriptor handoff metadata");
    return failure();
  }

  // Pre-clean genuinely dead TTIR. Descriptor handoff attributes require
  // stable loop positions and rebuild operands, so marked modules use a
  // restricted cleanup until the memory stage has consumed that contract.
  // This remains ordinary side-effect-aware DCE; it does not infer liveness
  // backwards from stores or discard memory reads on its own.
  if (failed(preCleanBeforeMemoryConversion(moduleOp, run))) {
    moduleOp->emitError(
        "failed to pre-clean dead control-flow before memory conversion");
    return failure();
  }

  return triton::rewriteOffsetLoops(moduleOp);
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

namespace {
struct ReturnPointerValues final : OpConversionPattern<triton::ReturnOp> {
  ReturnPointerValues(const TypeConverter &types, MLIRContext *ctx,
                      const MemoryPointerInfos &infos,
                      const DenseMap<OpOperand *, Value> &addresses)
      : OpConversionPattern(types, ctx), infos(infos), addresses(addresses) {}

  LogicalResult matchAndRewrite(triton::ReturnOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    SmallVector<Value> results;
    for (OpOperand &operand : op->getOpOperands()) {
      Value source = operand.get();
      Value mapped = adaptor.getOperands()[operand.getOperandNumber()];
      if (Value bytes = addresses.lookup(&operand)) {
        mapped = rw.getRemappedValue(bytes);
      } else if (auto ptr = dyn_cast<triton::PointerType>(source.getType())) {
        auto target = cast<MemRefType>(getTypeConverter()->convertType(ptr));
        if (mapped.getType() == target && isa<BlockArgument>(source)) {
          results.push_back(mapped);
          continue;
        }
        auto view = materializeMemoryPointer(source, mapped, infos, rw);
        if (failed(view))
          return failure();
        mapped = *view;
        if (mapped.getType() != target) {
          if (isa<RankedTensorType>(ptr.getPointeeType()))
            mapped = rw.create<memref::CastOp>(op.getLoc(), target, mapped);
          else {
            auto address = materializePointerAddress(mapped, op.getLoc(), rw);
            if (failed(address))
              return failure();
            mapped = createScalarPointerCast(rw, op.getLoc(), target, *address);
          }
        }
      }
      if (!mapped)
        return failure();
      results.push_back(mapped);
    }
    rw.replaceOpWithNewOp<triton::ReturnOp>(op, results);
    return success();
  }

  const MemoryPointerInfos &infos;
  const DenseMap<OpOperand *, Value> &addresses;
};
} // namespace

static LogicalResult convertMemory(ModuleOp module,
                                   const TritonMemoryAccessOptions &options,
                                   RunPipeline run) {
  using namespace mlir::triton::memory_access;
  auto mode = triton::ascend::parseCompileMode(options.compileMode);
  if (!mode)
    return module.emitError()
           << "unknown memory compile-mode: " << options.compileMode;
  compileOn91095Flag = options.compileOn91095;
  if (failed(prepareAccesses(module, options, *mode, run)))
    return failure();

  AccessFacts facts;
  DenseMap<OpOperand *, Value> returnedAddresses;
  if (failed(collectReturnedAddresses(module, returnedAddresses)) ||
      failed(analyzeMemoryAccesses(module, facts)))
    return failure();
  MLIRContext *ctx = module.getContext();
  MemoryTypeConverter converter;
  ConversionTarget target(*ctx);
  addMemoryConversionLegalities(target, converter);
  RewritePatternSet patterns(ctx);
  FunctionConverter::populateSignaturePatterns(converter, patterns);
  patterns.add<ConvertPointerMark>(converter, ctx);
  patterns.add<ReturnPointerValues>(converter, ctx, facts.pointers,
                                    returnedAddresses);
  const auto &pointerInfos = facts.pointers;
  populateAccessPatterns(patterns, converter, facts, options.compileOn91095,
                         *mode, !FunctionConverter::requiresCube(module));
  populateAscendMemoryOpPatterns(patterns, pointerInfos);
  patterns.add<PointerConverter::BitcastConverter,
               PointerConverter::PtrToIntConverter,
               StructuredCustomOpConverter<hivm::CustomOp>,
               StructuredCustomOpConverter<hivm::CustomMacroOp>>(ctx,
                                                                 pointerInfos);
  patterns.add<PointerConverter::YieldConverter>(ctx, pointerInfos,
                                                 PatternBenefit(2));
  patterns.add<PointerConverter::IfConverter>(converter, ctx,
                                              PatternBenefit(2));
  patterns.add<PointerConverter::PointerSelectConverter>(converter, ctx,
                                                         pointerInfos);
  patterns.add<PointerConverter::IntToPtrConverter>(converter, ctx);

  ConversionConfig config;
  config.buildMaterializations = false;
  config.foldingMode = DialectConversionFoldingMode::Never;
  if (failed(
          applyPartialConversion(module, target, std::move(patterns), config)))
    return module.emitError("failed to convert memory operations");

  return finishMemoryConversion(module, run);
}

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONMEMORYACCESS
#include "ascend/include/TritonMemoryAccess/Passes.h.inc"

namespace {
class TritonMemoryAccessPass final
    : public impl::TritonMemoryAccessBase<TritonMemoryAccessPass> {
public:
  using Base::Base;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    linalg::LinalgDialect, affine::AffineDialect,
                    cf::ControlFlowDialect, scf::SCFDialect, ub::UBDialect,
                    tensor::TensorDialect, bufferization::BufferizationDialect,
                    memref::MemRefDialect, hfusion::HFusionDialect,
                    hivm::HIVMDialect, annotation::AnnotationDialect,
                    LLVM::LLVMDialect, triton::ascend::TritonAscendDialect,
                    scope::ScopeDialect>();
  }
  void runOnOperation() override {
    TritonMemoryAccessOptions options;
    options.forceExplicitLoadTranspose = forceExplicitLoadTranspose;
    options.compileOn91095 = compileOn91095;
    options.compileMode = compileMode;
    auto run = [&](OpPassManager &pipeline, Operation *root) {
      return runPipeline(pipeline, root);
    };
    if (failed(convertMemory(getOperation(), options, run)))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
createTritonMemoryAccessPass(const TritonMemoryAccessOptions &options) {
  return std::make_unique<TritonMemoryAccessPass>(options);
}
} // namespace mlir::triton
