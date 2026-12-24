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

#include <cstdlib>

#include "TritonControlFlowOpt/ControlFlowRewrite.h"
#include "TritonMemoryAccess/OpFoldResultUtils.h"
#include "TritonToGraph/LayoutMemoryOptimization.h"
#include "TritonToLinalg/MemoryPointer.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/ArgMinMaxConverter.h"
#include "ascend/include/TritonToLinalg/CanonicalizeDebugLocationsPass.h"
#include "ascend/include/TritonToLinalg/DeduplicateDebugNopsPass.h"
#include "ascend/include/TritonToLinalg/DescriptorConverter.h"
#include "ascend/include/TritonToLinalg/DevicePrintRewrite.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "ascend/include/TritonToLinalg/HoistBroadcast.h"
#include "ascend/include/TritonToLinalg/LoadStoreConverter.h"
#include "ascend/include/TritonToLinalg/MarkTensorKindPass.h"
#include "ascend/include/TritonToLinalg/TritonAscendOpConverter.h"
#include "ascend/include/TritonToLinalg/TritonOpConverter.h"
#include "ascend/include/TritonToLinalg/TritonToLinalgPass.h"
#include "ascend/include/TritonToStructured/CannonicalizerConverter.h"
#include "ascend/include/TritonToUnstructure/UnstructureConversionPass.h"
#include "ascend/include/Utils/InterleaveOptimization.h"

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Tools/Sys/GetEnv.hpp"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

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

#define DEBUG_TYPE "triton-to-linalg"

using namespace mlir;
using namespace triton;

int nd2nzFlag = 0;
bool compileOn91095Flag = false;
bool existDotFlag = false;
triton::ascend::CompileMode compileModeFlag = triton::ascend::CompileMode::Simd;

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
static LogicalResult validatePointerDescriptorBoundary(Operation *loop) {
  if (!isa<scf::ForOp, scf::WhileOp>(loop))
    return failure();

  Attribute marker = loop->getAttr(controlflow::kPointerDescriptorBoundaryAttr);
  if (!marker)
    return failure();
  auto descriptorSlots = dyn_cast<DenseI32ArrayAttr>(marker);
  if (!descriptorSlots ||
      !hasPointerFreeControlFlowBoundary(cast<LoopLikeOpInterface>(loop)))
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

// Checks the complete CFO-to-TritonToLinalg handoff before any rewrite can
// fold away a malformed marker. This function is deliberately read-only so it
// can run at pass entry, before memory conversion consumes the handoff.
static LogicalResult
validatePointerDescriptorHandoffMetadata(ModuleOp moduleOp) {
  bool valid = true;
  moduleOp.walk([&](Operation *op) {
    if (op->hasAttr(controlflow::kPointerDescriptorBoundaryAttr) &&
        failed(validatePointerDescriptorBoundary(op)))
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
static bool containsPointerDescriptorHandoff(ModuleOp moduleOp) {
  bool found = false;
  moduleOp.walk([&](Operation *op) {
    if (op->hasAttr(controlflow::kPointerDescriptorBoundaryAttr) ||
        op->hasAttr(controlflow::kPointerDescriptorRebuildAttr) ||
        op->hasAttr(controlflow::kPointerDescriptorOffsetFormAttr))
      found = true;
  });
  return found;
}

static LogicalResult preCleanBeforeMemoryConversion(ModuleOp moduleOp) {
  bool hasPointerDescriptorHandoff = containsPointerDescriptorHandoff(moduleOp);

  PassManager csePipeline(moduleOp.getContext(), moduleOp.getOperationName());
  csePipeline.addPass(createCSEPass());
  if (!hasPointerDescriptorHandoff)
    csePipeline.addPass(createCanonicalizerPass());
  if (failed(csePipeline.run(moduleOp)))
    return failure();

  if (!hasPointerDescriptorHandoff)
    return success();
  RewritePatternSet patterns(moduleOp.getContext());
  patterns.add<FoldConstantIfBeforeMemoryConversion>(moduleOp.getContext());
  return applyPatternsGreedily(moduleOp, std::move(patterns));
}

// Recomputes the result layouts of subviews whose source descriptor has been
// rebased. A memref.subview result layout is derived from both its mixed
// offsets/strides and its source layout. For example, changing the source from
// `memref<32xf32, strided<[1], offset: ?>>` to the equivalent rebased
// `memref<32xf32, strided<[1]>>` changes a zero-offset subview result from a
// dynamic offset to offset zero. Merely changing the source SSA value leaves
// the old result type behind and makes SubViewOp verification fail.
//
// Subviews may be chained, so every updated result becomes a new worklist
// source. Rank-reduced subviews retain their existing result shape while their
// layout is inferred again from the rebased source.
static LogicalResult propagateRebasedSubviewTypes(Value rebasedSource,
                                                  IRRewriter &rewriter) {
  SmallVector<Value> sources{rebasedSource};
  llvm::SmallPtrSet<Operation *, 8> visited;

  while (!sources.empty()) {
    Value source = sources.pop_back_val();
    for (Operation *user : source.getUsers()) {
      auto subview = dyn_cast<memref::SubViewOp>(user);
      if (!subview || !visited.insert(user).second)
        continue;

      auto sourceType = dyn_cast<MemRefType>(subview.getSource().getType());
      auto oldResultType = dyn_cast<MemRefType>(subview.getResult().getType());
      if (!sourceType || !oldResultType)
        return failure();

      Type inferredType;
      if (sourceType.getRank() == oldResultType.getRank()) {
        inferredType = memref::SubViewOp::inferResultType(
            sourceType, subview.getMixedOffsets(), subview.getMixedSizes(),
            subview.getMixedStrides());
      } else {
        inferredType = memref::SubViewOp::inferRankReducedResultType(
            oldResultType.getShape(), sourceType, subview.getMixedOffsets(),
            subview.getMixedSizes(), subview.getMixedStrides());
      }

      auto inferredMemRefType = dyn_cast<MemRefType>(inferredType);
      if (!inferredMemRefType)
        return failure();
      if (inferredMemRefType != oldResultType) {
        rewriter.modifyOpInPlace(
            subview, [&] { subview.getResult().setType(inferredMemRefType); });
      }
      sources.push_back(subview.getResult());
    }
  }
  return success();
}

// Returns true when rebasing a descriptor would change a type owned by a
// different operation. A subview chain ending in direct memref loads/stores is
// local to this rewrite. Calls, returns, SCF/CFG boundaries, and every other
// user retain their existing descriptor layout and therefore stop rebasing.
static bool reachesLayoutSensitiveBoundary(Value root) {
  SmallVector<Value> worklist{root};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (auto subview = dyn_cast<memref::SubViewOp>(user)) {
        if (subview.getSource() == value) {
          worklist.push_back(subview.getResult());
          continue;
        }
      }
      if (auto load = dyn_cast<memref::LoadOp>(user)) {
        if (load.getMemRef() == value)
          continue;
      }
      if (auto store = dyn_cast<memref::StoreOp>(user)) {
        if (store.getMemRef() == value)
          continue;
      }
      return true;
    }
  }
  return false;
}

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

// Collect the ops in a scan body that actually contribute to the yielded
// result: compute the backward slice from the terminator operands, then drop
// pure type-cast ops. Mirrors ReductionOpBaseConverter::getRealReductionOps so
// that auxiliary ops (e.g. the overflow asserts injected by TRITON_DEBUG)
// never feed the yielded result and are ignored here as well.
static llvm::SmallVector<Operation *> getRealScanBodyOps(triton::ScanOp op) {
  Block *body = op.getBody();
  Operation *terminator = body->getTerminator();

  llvm::DenseSet<Operation *> liveOps;
  llvm::SmallVector<Value> worklist(terminator->getOperands());
  while (!worklist.empty()) {
    Value val = worklist.pop_back_val();
    if (auto *defOp = val.getDefiningOp()) {
      if (defOp->getBlock() == body && liveOps.insert(defOp).second) {
        for (auto operand : defOp->getOperands())
          worklist.push_back(operand);
      }
    }
  }

  llvm::SmallVector<Operation *> realOps;
  for (Operation &bodyOp : body->without_terminator()) {
    if (!liveOps.contains(&bodyOp))
      continue;
    if (isa<arith::ExtFOp, arith::TruncFOp, arith::BitcastOp>(&bodyOp))
      continue;
    realOps.push_back(&bodyOp);
  }
  return realOps;
}

// A tt.scan routed to the SIMT scan templates: a single add (cumsum) or mul
// (>=16-bit cumprod) combine, either collapsed to 1-D (non-scan dims all
// unit-sized) or, for cumprod only, scanning the innermost axis of any rank
// (the last-axis 2D/3D templates are SIMT and require mix_simd_simt).
// Everything else stays on SIMD.
static bool isSimtScan(triton::ScanOp op) {
  // Single add or mul combine body, mirroring getRealReductionOps.
  llvm::SmallVector<Operation *> realOps = getRealScanBodyOps(op);
  if (realOps.size() != 1)
    return false;
  Operation *combineOp = realOps.front();
  const bool isCumsum = isa<arith::AddFOp, arith::AddIOp>(combineOp);
  const bool isCumprod = isa<arith::MulFOp, arith::MulIOp>(combineOp);
  if (!isCumsum && !isCumprod)
    return false;

  auto srcTy = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
  if (!srcTy || !srcTy.hasRank())
    return false;
  // < 16 bits means 8-bit. GPU lowers 8-bit integer cumprod with truncation
  // back to 8 bits after every multiply, i.e. arithmetic is mod 256, so the
  // association order cannot change the result; 8-bit cumprod therefore
  // stays on the original SIMD path.
  if (isCumprod && srcTy.getElementTypeBitWidth() < 16)
    return false;
  int64_t axis = op.getAxis();
  ArrayRef<int64_t> shape = srcTy.getShape();
  if (axis < 0 || axis >= static_cast<int64_t>(shape.size()))
    return false;

  // Innermost-axis cumprod: the last-axis 2D/3D templates are SIMT.
  if (isCumprod && axis == static_cast<int64_t>(shape.size()) - 1)
    return true;

  // Otherwise the 1-D case: all non-scan dims unit-sized.
  for (int64_t i = 0; i < static_cast<int64_t>(shape.size()); ++i) {
    if (i != axis && shape[i] != 1)
      return false;
  }
  return true;
}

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

static bool isSIMTOp(Operation *op) {
  if (auto custom_op = dyn_cast<hivm::CustomOp>(op)) {
    return custom_op.getCoreType() == hivm::TCoreType::VECTOR &&
           custom_op.getVFMode() == hivm::VFMode::SIMT;
  }

  if (isa<triton::GatherOp>(op) && compileOn91095Flag) {
    return true;
  }

  if (isa<triton::HistogramOp>(op) && compileOn91095Flag) {
    return true;
  }

  // tt.scan: 1-D cumsum and >=16-bit 1-D cumprod are treated as SIMT ops
  // (drives the kernel parallel_mode -> mix_simd_simt -> enable_simt).
  // Everything else stays SIMD.
  if (compileOn91095Flag) {
    if (auto scan = dyn_cast<triton::ScanOp>(op)) {
      return isSimtScan(scan);
    }
  }

  // math.sin / math.cos on f16/f32 inputs: downstream (Ascend 950 RegBase
  // normalize, enable-high-precision defaults to true) rewrites them into a
  // Payne-Hanek range reduction that looks up a 320xi32 2/pi limbs table with
  // two hfusion.gather ops per collapsed region.  Match that scenario here and
  // route it to the SIMT template so the table gathers run in SIMT.
  if (compileOn91095Flag && (isa<math::SinOp>(op) || isa<math::CosOp>(op))) {
    Type inElem = getElementTypeOrSelf(op->getOperand(0).getType());
    if (inElem.isF16() || inElem.isF32()) {
      return true;
    }
  }

  return isa<triton::ascend::IndexPutOp, triton::ascend::GatherOutToUbOp,
             triton::ascend::ScatterUbToOutOp, triton::ascend::IndirectLoadOp,
             triton::ascend::StrideLoadOp, triton::ascend::StrideStoreOp,
             triton::ascend::IndirectStoreOp>(op);
}

// Inspect the input before normalization: implicit-permute and load lowering
// use this module-wide CUBE requirement, as does the final mix_mode attribute.
static bool collectCubeRequirements(ModuleOp moduleOp) {
  bool existDot = false;
  moduleOp.walk([&](hivm::CustomOp customOp) {
    if (customOp.getCoreType() == hivm::TCoreType::CUBE_AND_VECTOR ||
        customOp.getCoreType() == hivm::TCoreType::CUBE) {
      existDot = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  moduleOp.walk([&](hivm::CustomMacroOp customMacroOp) {
    if (customMacroOp.getCoreType() == hivm::TCoreType::CUBE_AND_VECTOR ||
        customMacroOp.getCoreType() == hivm::TCoreType::CUBE) {
      existDot = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  moduleOp.walk([&](Operation *op) {
    if (isa<triton::DotOp, triton::DotScaledOp, triton::ascend::DotOp,
            hfusion::Conv1DOp, hfusion::Conv2DOp>(op)) {
      existDot = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return existDot;
}

// Inspect after strided-load/store rewrites so newly materialized indirect
// accesses contribute to parallel_mode and the launch memory configuration.
static bool collectSimtRequirements(ModuleOp moduleOp) {
  bool existSIMTOp = false;
  moduleOp.walk([&](Operation *op) {
    if (isSIMTOp(op)) {
      existSIMTOp = true;
      LLVM_DEBUG({
        auto &os = llvm::dbgs();
        os << "Found SIMT op in function: ";
        os << op->getName();
        os << "\n";
      });
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return existSIMTOp;
}

namespace {

static Type normalizeMemoryElementType(Type elementType, MLIRContext *context) {
  if (auto intType = dyn_cast<IntegerType>(elementType);
      intType && intType.getWidth() == 1)
    return IntegerType::get(context, 8);
  return elementType;
}

static MemRefType convertPointerType(triton::PointerType pointerType) {
  Type elementType = normalizeMemoryElementType(pointerType.getPointeeType(),
                                                pointerType.getContext());
  return MemRefType::get({ShapedType::kDynamic}, elementType);
}

static MemRefType convertPointerTensorType(TensorType tensorType,
                                           triton::PointerType pointerType) {
  Type elementType = normalizeMemoryElementType(pointerType.getPointeeType(),
                                                tensorType.getContext());
  return MemRefType::get(tensorType.getShape(), elementType);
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
      return convertPointerTensorType(tensorType, pointerType);
    });
  }
};

} // namespace

TritonTypeConverter::TritonTypeConverter() {
  addConversion([](Type type) { return type; });

  addConversion([](triton::PointerType pointerType) {
    MemRefType convertedType = convertPointerType(pointerType);
    LLVM_DEBUG({
      if (pointerType.getPointeeType().isInteger(1))
        llvm::dbgs() << "[TritonTypeConverter] Normalize i1 pointer to i8 "
                        "memref. elemType="
                     << convertedType.getElementType() << "\n";
    });
    return convertedType;
  });

  addConversion([](TensorType tensorType) -> Type {
    auto elemType = tensorType.getElementType();
    if (auto ptrType = dyn_cast<triton::PointerType>(elemType)) {
      elemType = ptrType.getPointeeType();
    }
    // Handling special case: tensor<i1> -> memref<?x i8>
    Type originalElemType = elemType;
    elemType = normalizeMemoryElementType(elemType, tensorType.getContext());
    LLVM_DEBUG({
      if (elemType != originalElemType)
        llvm::dbgs() << "[TritonTypeConverter] Normalize i1 tensor to i8 "
                        "memref. elemType="
                     << elemType << "\n";
    });
    return MemRefType::get(tensorType.getShape(), elemType);
  });

  // A pointer-descriptor boundary can intentionally remain a legal SCF op
  // carrying pointer-free tensor values while function signature conversion
  // changes the corresponding argument to a memref. Materialize only the
  // canonical numerical memref-to-ranked-tensor pair produced by the
  // conversion above. The exact type check deliberately excludes pointer
  // tensors, encoded tensors, i1-to-i8 normalization, non-identity layouts,
  // and non-default memory spaces, so this does not become a general SCF
  // type-conversion path.
  addSourceMaterialization([](OpBuilder &builder, RankedTensorType resultType,
                              ValueRange inputs, Location loc) -> Value {
    if (inputs.size() != 1 || resultType.getEncoding() ||
        isa<triton::PointerType>(resultType.getElementType()))
      return nullptr;

    auto inputType = dyn_cast<MemRefType>(inputs.front().getType());
    if (!inputType || !inputType.getLayout().isIdentity() ||
        inputType.getMemorySpace())
      return nullptr;

    auto expectedInputType =
        MemRefType::get(resultType.getShape(), resultType.getElementType());
    if (inputType != expectedInputType)
      return nullptr;

    return builder.create<bufferization::ToTensorOp>(
        loc, resultType, inputs.front(), /*restrict=*/false,
        /*writable=*/false);
  });
}

void TritonToLinalgPass::addProgramInfo(triton::FuncOp func,
                                        bool globalKernel) {
  OpBuilder b(func);

  auto origFuncType = func.getFunctionType();
  auto origInputTypes = origFuncType.getInputs();
  SmallVector<Type> newInputTypes(origInputTypes);
  newInputTypes.append(TRITON_PROGRAM_INFO_ARG_COUNT, b.getI32Type());

  auto newFuncType =
      b.getFunctionType(newInputTypes, origFuncType.getResults());

  func.setFunctionType(newFuncType);

  // If argument attributes exist, extend attribute list.
  if (func.getAllArgAttrs()) {
    SmallVector<DictionaryAttr> newArgAttrs;
    func.getAllArgAttrs(newArgAttrs);
    newArgAttrs.append(TRITON_PROGRAM_INFO_ARG_COUNT, DictionaryAttr());
    func.setAllArgAttrs(newArgAttrs);
  }

  // Append the arguments to the entry block.
  for (unsigned i = 0; i < TRITON_PROGRAM_INFO_ARG_COUNT; i++) {
    func.getBody().front().addArgument(b.getI32Type(), func.getLoc());
  }

  // Only the public entry kernel carries the global_kernel attribute
  if (func.getSymVisibility() == "public") {
    if (globalKernel) {
      func->setAttr(globalKernelAttr, b.getStringAttr(""));
    } else {
      func->setAttr(globalKernelAttr, b.getStringAttr("local"));
    }
  }
}

LogicalResult
TritonToLinalgPass::convertMultipleBlockControlFlow(Operation *funcOp,
                                                    OpBuilder &builder) {
  if (!isa<func::FuncOp>(funcOp)) {
    funcOp->emitError(
        "convertMultipleBlockControlFlow can only process func::FuncOp!");
    return failure();
  }

  SmallVector<Operation *> candidate;
  SmallVector<Block *> eraseBlocks;
  for (Block &block : dyn_cast<func::FuncOp>(funcOp).getBody()) {
    auto curTerminator = block.getTerminator();
    if (isa<cf::CondBranchOp>(curTerminator)) {
      candidate.push_back(curTerminator);
    } else if (isa<triton::ReturnOp>(curTerminator)) {
      if (candidate.empty()) {
        curTerminator->emitError(
            "funcOp has more than one Block but got an early 'tt.return' Op.");
        return failure();
      }
    } else if (!isa<cf::BranchOp>(curTerminator)) {
      funcOp->emitError(
          "funcOp has more than one Block but found unsupported Terminator: ")
          << *curTerminator;
      return failure();
    }

    if (!block.isEntryBlock())
      eraseBlocks.push_back(&block);
  }

  LLVM_DEBUG({
    llvm::dbgs() << "Found " << candidate.size()
                 << " candidate cond_branch operations to convert.\n";
  });

  if (candidate.empty()) {
    funcOp->emitError("funcOp has more than one Block but no candidate "
                      "Terminator was found!");
    return failure();
  }

  llvm::BitVector visitFlag(candidate.size(), false);

  // Recursive function to convert all cf::CondBranchOp to scf::IfOp
  std::function<void(Operation *, Operation *)> convertToSCF =
      [&](Operation *op, Operation *insertPosOp) -> void {
    auto condBranchOp = dyn_cast_if_present<cf::CondBranchOp>(op);
    auto iter = llvm::find(candidate, condBranchOp);
    if (!(condBranchOp && iter != candidate.end())) {
      op->emitError(
          "convertToSCF must process with condBranchOp in candidates!");
      return;
    }
    visitFlag.set(iter - candidate.begin());

    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointAfter(insertPosOp);

    // Well, here force to destory original control flow
    builder.create<scf::IfOp>(
        condBranchOp->getLoc(), condBranchOp.getCondition(),
        /*thenBuilder=*/
        [&](OpBuilder &builder, Location loc) {
          SmallVector<Operation *> movedOps = llvm::map_to_vector(
              condBranchOp.getTrueDest()->without_terminator(),
              [](Operation &op) { return &op; });
          for (auto *innerOp : movedOps) {
            innerOp->moveBefore(builder.getInsertionBlock(),
                                builder.getInsertionPoint());
          }

          auto blockTerm = condBranchOp.getTrueDest()->getTerminator();
          if (auto nextCond = dyn_cast<cf::CondBranchOp>(blockTerm)) {
            if (movedOps.empty()) {
              blockTerm->emitError("movedOps can not be empty before entering "
                                   "convertToSCF (then)!");
              return;
            }
            convertToSCF(nextCond, movedOps.back());
          } else if (!isa<cf::BranchOp, triton::ReturnOp>(blockTerm)) {
            blockTerm->emitError(
                "Unsupported terminator in then branch after structuring");
          }

          builder.create<scf::YieldOp>(loc);
        },
        /*elseBuilder=*/
        [&](OpBuilder &builder, Location loc) {
          SmallVector<Operation *> movedOps = llvm::map_to_vector(
              condBranchOp.getFalseDest()->without_terminator(),
              [](Operation &op) { return &op; });
          for (auto *innerOp : movedOps) {
            innerOp->moveBefore(builder.getInsertionBlock(),
                                builder.getInsertionPoint());
          }

          auto blockTerm = condBranchOp.getFalseDest()->getTerminator();
          if (auto nextCond = dyn_cast<cf::CondBranchOp>(blockTerm)) {
            if (movedOps.empty()) {
              blockTerm->emitError("movedOps can not be empty before entering "
                                   "convertToSCF (else)!");
              return;
            }
            convertToSCF(nextCond, movedOps.back());
          } else if (!isa<cf::BranchOp, triton::ReturnOp>(blockTerm)) {
            blockTerm->emitError(
                "Unsupported terminator in else branch after structuring");
          }
          builder.create<scf::YieldOp>(loc);
        });
  };

  Block::iterator insertOp(candidate.front());
  if (insertOp == candidate.front()->getBlock()->begin()) {
    // if the first operation is a cond_branch, we need to insert before it
    convertToSCF(candidate.front(), candidate.front());
  } else {
    --insertOp;
    convertToSCF(candidate.front(), &(*insertOp));
  }

  if (!visitFlag.all()) {
    funcOp->emitError("Not all cf.cond_br converted!");
    return failure();
  }

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(candidate.front());
  builder.create<triton::ReturnOp>(candidate.front()->getLoc());

  for (Operation *eachTerm : candidate)
    eachTerm->erase();
  for (Block *block : llvm::reverse(eraseBlocks))
    block->erase();

  return success();
}

void TritonToLinalgPass::convertTTFunc(triton::FuncOp func, const bool existDot,
                                       const bool existSIMTOp) {
  OpBuilder builder(func);

  auto name = func.getName();
  auto type = func.getFunctionType();

  SmallVector<DictionaryAttr> argAttrs, resAttrs;
  func.getAllArgAttrs(argAttrs);
  func.getAllResultAttrs(resAttrs);

  // Special handling for bit-casted tt.ptr arguments
  SmallVector<Type> inputTypes{type.getInputs()};
  SmallVector<Type> retTypes{type.getResults()};
  if (func.getSymVisibility() == "public" && !func.isDeclaration()) {
    for (size_t i = 0; i < func.getNumArguments(); ++i) {
      auto arg = func.getArgument(i);
      // Special method for i1 arg
      if (!isa<BaseMemRefType>(arg.getType()) ||
          dyn_cast<BaseMemRefType>(arg.getType()).getElementTypeBitWidth() !=
              1) {
        continue;
      }

      SmallVector<Operation *> argVaildUser{arg.getUsers()};
      llvm::erase_if(argVaildUser, [](Operation *op) -> bool {
        return isOpTriviallyDead(op);
      });

      if (!argVaildUser.empty()) {
        LLVM_DEBUG({
          auto &os = llvm::dbgs();
          os << arg << " has users:\n";
          int cnt = 0;
          for (auto it : argVaildUser) {
            os << "users[" << cnt++ << "] = " << *it;
          }
        });
        if (llvm::all_of(argVaildUser, [](Operation *userOp) {
              return isa<UnrealizedConversionCastOp>(userOp);
            })) {
          auto castOp = cast<UnrealizedConversionCastOp>(*argVaildUser.begin());
          if (castOp.getInputs().size() == 1 &&
              castOp.getOutputs().size() == 1) {
            arg.setType(castOp.getOutputs()[0].getType());
            inputTypes[i] = arg.getType();
          }
        } else {
          func->emitError(Twine("Unsupported use of func arg at index ") +
                          Twine(i));
        }
      } else {
        // Process unused bool ptr type specially, which guarantees bool pointer
        // argument's type is realistic and don't mislead backend compiler.
        // realistic memory layout of bool pointer is 8 bit width
        auto memType = dyn_cast<BaseMemRefType>(arg.getType())
                           .cloneWith(std::nullopt, builder.getI8Type());
        arg.setType(memType);
        inputTypes[i] = arg.getType();
      }
    }
  }
  auto castType = FunctionType::get(func.getContext(), inputTypes, retTypes);

  auto funcFunc = builder.create<func::FuncOp>(func.getLoc(), name, castType);
  // Preserve the original visibility: private jit-function callees must stay
  // private.
  funcFunc.setVisibility(func.getVisibility());
  funcFunc.setAllArgAttrs(argAttrs);
  funcFunc.setAllResultAttrs(resAttrs);
  auto kernelAttr = func->getAttr(globalKernelAttr);
  if (kernelAttr) {
    funcFunc->setAttr(globalKernelAttr, kernelAttr);
  }
  std::string kernelMixMode = "aiv";
  if (existDot) {
    // mix also works for pure cube kernel by using the same MAGIC_ELF keyword
    kernelMixMode = "mix";
  }
  // Set mix_mode in the func attrs so that the backend could know
  // the mix_mode by parse the func attrs.
  // The backend needs to know the mix_mode because the host wrapper
  // needs to set the devbin.magic. Check npu_utils.cpp.
  funcFunc->setAttr(kernelMixModeName, builder.getStringAttr(kernelMixMode));

  std::string parallelMode = "simd";
  if (existSIMTOp) {
    parallelMode = "mix_simd_simt";
  }
  funcFunc->setAttr(kernelParallelModeName,
                    builder.getStringAttr(parallelMode));

  auto autoBlockifyAttr = func->getAttr("auto_blockify_size");
  if (autoBlockifyAttr)
    funcFunc->setAttr("auto_blockify_size", autoBlockifyAttr);

  auto &funcFuncBody = funcFunc.getBody();
  auto &funcBody = func.getBody();

  IRMapping map;
  funcBody.cloneInto(&funcFuncBody, map);

  if (!funcFuncBody.hasOneBlock()) {
    if (failed(convertMultipleBlockControlFlow(funcFunc, builder))) {
      llvm_unreachable("Encounter unsupported control flow");
    }
  }

  for (Block &block : funcFuncBody.getBlocks()) {
    auto term = block.getTerminator();
    builder.setInsertionPoint(term);
    builder.create<func::ReturnOp>(func.getLoc(), term->getOperands());
    term->erase();
  }
  func.erase();
}

void TritonToLinalgPass::addDynamicLegal(
    ConversionTarget &target, TritonTypeConverter &tritonTypeConverter) {
  target.addLegalDialect<
      func::FuncDialect, arith::ArithDialect, math::MathDialect,
      linalg::LinalgDialect, affine::AffineDialect, scf::SCFDialect,
      cf::ControlFlowDialect, tensor::TensorDialect, LLVM::LLVMDialect,
      bufferization::BufferizationDialect, memref::MemRefDialect,
      annotation::AnnotationDialect, hivm::HIVMDialect, hfusion::HFusionDialect,
      scope::ScopeDialect>();

  // add legal dialect on condition
  target.addLegalOp<ModuleOp>();

  // decide which ops need conversion based on uses
  target.addDynamicallyLegalOp<mlir::UnrealizedConversionCastOp>(
      [](mlir::Operation *op) {
        if (op->use_empty()) {
          return false;
        } else {
          return true;
        }
      });

  target.addDynamicallyLegalOp<triton::FuncOp>([&](triton::FuncOp op) {
    // Arguments must be converted (tt.ptr -> memref), but tensor results are
    // allowed to stay tensors:
    auto type = op.getFunctionType();
    for (Type arg : type.getInputs())
      if (!tritonTypeConverter.isLegal(arg))
        return false;
    for (Type res : type.getResults())
      if (!isa<RankedTensorType>(res) && !tritonTypeConverter.isLegal(res))
        return false;
    return true;
  });

  target.addDynamicallyLegalOp<arith::ConstantOp>([](arith::ConstantOp op) {
    auto res = op.getResult();
    if (!isa<RankedTensorType>(res.getType())) {
      return true;
    }

    if (auto denseAttr = dyn_cast<DenseElementsAttr>(op.getValue())) {
      if (!denseAttr.isSplat() ||
          !isa<FloatType, IntegerType>(denseAttr.getElementType())) {
        return true;
      }
      if (res.hasOneUse() && isa<tensor::ReshapeOp>(*res.user_begin())) {
        return true;
      }
      return false;
    }
    return true;
  });

  // Memory conversion has already removed pointers and handoff metadata.
  // Only the numerical operand constraints remain for SCF terminators.
  auto controlFlowTerminatorLegal = [](Operation *op) {
    return llvm::all_of(op->getOperandTypes(), [](Type t) {
      if (auto shapedType = dyn_cast<ShapedType>(t))
        return shapedType.getElementType().isIntOrFloat();
      assert(t.isIntOrIndexOrFloat());
      return true;
    });
  };

  target.addDynamicallyLegalOp<scf::YieldOp, scf::ConditionOp>(
      controlFlowTerminatorLegal);

  auto isArithOrMathOpLegal = [this](Operation *op) {
    if (isa<arith::ConstantOp>(op))
      return true;

    bool operateOnTensors = llvm::all_of(op->getOperandTypes(), [](Type type) {
      return isa<RankedTensorType>(type);
    });

    return this->namedOps || !operateOnTensors;
  };

  target.addDynamicallyLegalDialect<arith::ArithDialect, math::MathDialect>(
      isArithOrMathOpLegal);
}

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
  target.addIllegalOp<
      triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp, triton::AtomicCASOp,
      triton::ascend::IndirectLoadOp, triton::ascend::IndirectStoreOp,
      triton::ascend::StrideLoadOp, triton::ascend::StrideStoreOp,
      triton::ascend::GatherOutToUbOp, triton::ascend::ScatterUbToOutOp,
      triton::ascend::IndexSelectSimdOp, triton::ascend::IndexPutOp>();

  target.addDynamicallyLegalOp<triton::FuncOp>([&](triton::FuncOp op) {
    return typeConverter.isSignatureLegal(op.getFunctionType());
  });
  target.addDynamicallyLegalOp<hivm::CustomOp>([](hivm::CustomOp op) {
    return isCustomOpOperandTypesLegal(op->getOperandTypes());
  });
  target.addDynamicallyLegalOp<hivm::CustomMacroOp>([](hivm::CustomMacroOp op) {
    return isCustomOpOperandTypesLegal(op->getOperandTypes());
  });
  target.addDynamicallyLegalOp<arith::SelectOp>([](arith::SelectOp op) {
    return !TTOpConverters::isScalarPointerSelect(op);
  });
  target.addDynamicallyLegalOp<scf::IfOp>(
      [](scf::IfOp op) { return !TTOpConverters::hasScalarPointerResult(op); });

  auto controlFlowTerminatorLegal = [](Operation *op) {
    Operation *parent = op->getParentOp();
    if (parent &&
        parent->hasAttr(TTOpConverters::kScalarPointerCarrierBoundaryAttr)) {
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
    op->removeAttr(TTOpConverters::kScalarPointerCarrierBoundaryAttr);
  });
}

// Establish the structural boundary required by numerical conversion.
// Include signatures and region arguments, not just operation results.
static LogicalResult verifyNoTritonPointers(ModuleOp moduleOp) {
  bool valid = true;
  moduleOp.walk([&](Operation *op) {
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

static LogicalResult finishMemoryConversion(ModuleOp moduleOp) {
  // Pointer/control-flow handoff metadata has no consumers after the memory
  // stage. Drop it before canonicalization so SCF can safely remove dead
  // iter_args and results in addition to ordinary trivially-dead operations.
  removePointerConversionHandoffAttrs(moduleOp);

  PassManager cleanupPipeline(moduleOp.getContext(),
                              moduleOp.getOperationName());
  cleanupPipeline.addPass(createCSEPass());
  cleanupPipeline.addPass(createCanonicalizerPass());
  if (failed(cleanupPipeline.run(moduleOp)))
    return failure();

  return verifyNoTritonPointers(moduleOp);
}

namespace {

/// Convert the signature of a `tt.func` like the generic function-interface
/// pattern, but keep tensor results unconverted. A tensor crossing a call
/// boundary (noinline callee or a not-yet-inlined `tt.call`) must stay a
/// tensor: converting it to a memref in the signature would mismatch the
/// `tt.return` operands inside the callee and the `func.call` results in the
/// caller. The later bufferization materializes tensor results into the
/// store destinations.
class TritonFuncOpSignaturePattern
    : public OpConversionPattern<triton::FuncOp> {
public:
  using OpConversionPattern<triton::FuncOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *typeConverter = getTypeConverter();
    if (!typeConverter)
      return rewriter.notifyMatchFailure(op, "requires a type converter");

    FunctionType type = op.getFunctionType();

    // Convert the function arguments (tt.ptr -> memref).
    TypeConverter::SignatureConversion sigConv(type.getNumInputs());
    if (failed(typeConverter->convertSignatureArgs(type.getInputs(), sigConv)))
      return failure();

    // Convert the function results, but keep tensor results as tensors.
    SmallVector<Type> resultTypes;
    for (Type resultType : type.getResults()) {
      if (isa<RankedTensorType>(resultType)) {
        resultTypes.push_back(resultType);
        continue;
      }
      SmallVector<Type> converted;
      if (failed(typeConverter->convertTypes(resultType, converted)))
        return failure();
      resultTypes.append(converted.begin(), converted.end());
    }

    // Convert the entry block signature and update the function type
    // in-place, mirroring the upstream generic FunctionOpInterface
    // conversion. A replacement op would transiently coexist with the old one
    // and duplicate its symbol name during the driver, tripping SymbolTable
    // assertions in unrelated passes.
    if (!op.getBody().empty())
      rewriter.applySignatureConversion(&op.getBody().front(), sigConv,
                                        typeConverter);
    rewriter.modifyOpInPlace(op, [&] {
      op.setType(FunctionType::get(getContext(), sigConv.getConvertedTypes(),
                                   resultTypes));
    });
    return success();
  }
};

/// Convert a `tt.call` into a real device function call.
class TritonCallOpPattern : public OpConversionPattern<triton::CallOp> {
public:
  using OpConversionPattern<triton::CallOp>::OpConversionPattern;

  // Matches TritonToLinalgPass::TRITON_PROGRAM_INFO_ARG_COUNT
  // (= LAUNCH_GRID_RANK * 2), kept local like the constants in
  // FunctionConverter's GetProgramIDConverter/GetNumProgramsConverter.
  static uint32_t constexpr PROGRAM_INFO_ARG_COUNT =
      (getMaxEnumValForProgramIDDim() + 1) * 2;

  LogicalResult
  matchAndRewrite(triton::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto caller = op->getParentOfType<triton::FuncOp>();
    if (!caller)
      return failure();

    const TypeConverter *typeConverter = getTypeConverter();
    if (!typeConverter)
      return rewriter.notifyMatchFailure(op, "requires a type converter");

    // Convert the result types, but keep tensor results as tensors so the call
    // site matches the callee signature
    SmallVector<Type> resultTypes;
    for (Type resultType : op.getResultTypes()) {
      if (isa<RankedTensorType>(resultType)) {
        resultTypes.push_back(resultType);
        continue;
      }
      SmallVector<Type> converted;
      if (failed(typeConverter->convertTypes(resultType, converted)))
        return failure();
      resultTypes.append(converted.begin(), converted.end());
    }

    SmallVector<Value> operands(adaptor.getOperands().begin(),
                                adaptor.getOperands().end());
    Block &callerEntry = caller.getBody().front();
    auto callerArgs = callerEntry.getArguments();
    if (callerArgs.size() < PROGRAM_INFO_ARG_COUNT)
      return failure();
    for (unsigned i = 0; i < PROGRAM_INFO_ARG_COUNT; ++i) {
      operands.push_back(
          callerArgs[callerArgs.size() - PROGRAM_INFO_ARG_COUNT + i]);
    }

    rewriter.replaceOpWithNewOp<func::CallOp>(op, op.getCallee(), resultTypes,
                                              operands);
    return success();
  }
};

/// A call boundary hides pointer provenance: the memory conversion cannot
/// materialize a memref for a call result, nor follow a call-carried pointer
/// base. Ascend has no device-side calling convention, so pointer-bearing
/// callees have to be inlined before the memory stage instead of after it.
static bool carriesPointerType(TypeRange types) {
  return llvm::any_of(types, [](Type type) {
    if (isa<triton::PointerType>(type))
      return true;
    auto shaped = dyn_cast<ShapedType>(type);
    return shaped && isa<triton::PointerType>(shaped.getElementType());
  });
}

/// Inline private callees into their callers so the downstream ttadapter sees a
/// single kernel function. When `pointerCarryingOnly` is set only calls that
/// pass or return pointers are inlined; the remaining scalar-only calls stay
/// until after the memory stage, where their ABI is already settled.
static void inlineCallees(ModuleOp moduleOp, bool pointerCarryingOnly) {
  // Inlining a callee clones its body into the caller, which can bring in
  // further calls (nested noinline helpers). Iterate to a fixed point so no
  // call to a tt.func callee survives. Scalar-only `tt.call` ops stay legal
  // through the memory stage (operands and results are pointer-free), so both
  // the already converted `func.call` and the remaining `tt.call` flavors have
  // to be handled here.
  DenseSet<triton::FuncOp> inlinedCallees;
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> callOps;
    moduleOp.walk([&](Operation *op) {
      if (isa<func::CallOp, triton::CallOp>(op))
        callOps.push_back(op);
    });

    for (Operation *call : callOps) {
      StringRef calleeName;
      if (auto funcCall = dyn_cast<func::CallOp>(call))
        calleeName = funcCall.getCallee();
      else
        calleeName = cast<triton::CallOp>(call).getCallee();

      triton::FuncOp callee = nullptr;
      for (auto func : moduleOp.getOps<triton::FuncOp>()) {
        if (func.getName() == calleeName) {
          callee = func;
          break;
        }
      }
      if (!callee)
        continue;
      if (!callee.getBody().hasOneBlock() ||
          !isa<triton::ReturnOp>(callee.getBody().front().getTerminator()))
        continue;

      if (pointerCarryingOnly && !carriesPointerType(call->getOperandTypes()) &&
          !carriesPointerType(call->getResultTypes()))
        continue;

      if (auto noinlineAttr = callee->getAttrOfType<BoolAttr>("noinline");
          noinlineAttr && noinlineAttr.getValue())
        call->emitWarning(
            "Ascend has no device-side calling convention, so the "
            "noinline attribute is not honored; inlining the callee");

      Block &entry = callee.getBody().front();
      auto retOp = cast<triton::ReturnOp>(entry.getTerminator());
      if (retOp.getNumOperands() != call->getNumResults() ||
          entry.getNumArguments() < call->getNumOperands())
        continue;

      SmallVector<Value> operands(call->getOperands().begin(),
                                  call->getOperands().end());
      // A scalar-only `tt.call` is never rewritten by TritonCallOpPattern, so
      // it still passes only the original arguments while the callee signature
      // already carries the program-info arguments appended by
      // prepareMemoryConversion. Borrow them from the enclosing function,
      // mirroring the call conversion.
      size_t programInfoArgs = entry.getNumArguments() - operands.size();
      if (programInfoArgs != 0) {
        auto caller = call->getParentOfType<triton::FuncOp>();
        if (!caller || caller.getBody().empty())
          continue;
        auto callerArgs = caller.getBody().front().getArguments();
        if (callerArgs.size() < programInfoArgs)
          continue;
        operands.append(callerArgs.end() - programInfoArgs, callerArgs.end());
      }

      inlinedCallees.insert(callee);
      OpBuilder builder(call);
      IRMapping map;
      for (auto [arg, operand] : llvm::zip(entry.getArguments(), operands))
        map.map(arg, operand);
      // Deep-clone the callee body (regions included), except the terminator.
      for (Operation &op : entry.without_terminator())
        builder.clone(op, map);

      SmallVector<Value> results;
      for (Value operand : retOp.getOperands())
        results.push_back(map.lookupOrDefault(operand));
      call->replaceAllUsesWith(results);
      call->erase();
      changed = true;
    }
  }

  // Erase only the callees that were actually inlined above (and are no
  // longer referenced by any remaining call). Other private functions must
  // stay: single-function test modules declare their kernel as private.
  DenseSet<StringRef> referenced;
  moduleOp.walk([&](Operation *op) {
    if (auto funcCall = dyn_cast<func::CallOp>(op))
      referenced.insert(funcCall.getCallee());
    else if (auto tritonCall = dyn_cast<triton::CallOp>(op))
      referenced.insert(tritonCall.getCallee());
  });
  for (triton::FuncOp func : inlinedCallees) {
    if (func.getSymVisibility() != "public" &&
        !referenced.contains(func.getName()))
      func.erase();
  }
}

static void inlinePointerCarryingCallees(ModuleOp moduleOp) {
  inlineCallees(moduleOp, /*pointerCarryingOnly=*/true);
}

static void inlinePrivateCallees(ModuleOp moduleOp) {
  inlineCallees(moduleOp, /*pointerCarryingOnly=*/false);
}

/// Route the specific `splat(base) -> addptr(scan) -> addptr(constant) ->
/// store` form through the existing indirect-store operation before memory
/// conversion. Lowering either addptr independently would materialize a memref
/// while the remaining operation still expects tensor<ptr>.
class FoldScanOffsetAddPtrChain : public OpRewritePattern<triton::AddPtrOp> {
public:
  using OpRewritePattern<triton::AddPtrOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::AddPtrOp op,
                                PatternRewriter &rewriter) const override {
    if (!op->hasOneUse() || !op.getOffset().getDefiningOp<triton::ScanOp>())
      return failure();
    auto nextAddPtr = dyn_cast<triton::AddPtrOp>(*op->user_begin());
    if (!nextAddPtr ||
        !nextAddPtr.getOffset().getDefiningOp<arith::ConstantOp>() ||
        op.getOffset().getType() != nextAddPtr.getOffset().getType() ||
        !nextAddPtr->hasOneUse())
      return failure();
    auto store = dyn_cast<triton::StoreOp>(*nextAddPtr->user_begin());
    auto baseSplat = op.getPtr().getDefiningOp<triton::SplatOp>();
    if (!store || !baseSplat ||
        !isa<triton::PointerType>(baseSplat.getSrc().getType()))
      return failure();

    rewriter.setInsertionPoint(nextAddPtr);
    Value combinedOffset = rewriter.create<arith::AddIOp>(
        nextAddPtr.getLoc(), op.getOffset(), nextAddPtr.getOffset());
    rewriter.create<triton::ascend::IndirectStoreOp>(
        store.getLoc(), baseSplat.getSrc(), combinedOffset, store.getValue(),
        store.getMask());
    rewriter.eraseOp(store);
    rewriter.eraseOp(nextAddPtr);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

// Version only the small, bufferized row-copy loops emitted for mixed-axis
// loads. The column extent is shared by every row: checking it once outside
// the loop lets full tiles recover a static copy while tails keep their mask.
// Run after memory conversion so both branches use the same outer allocation.
static void specializeFullRowCopies(ModuleOp moduleOp) {
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp loop) {
    if (loop->hasAttr("ExtractedLoadOrStore") &&
        loop->hasAttr("hivm.parallel_loop") && loop.getNumResults() == 0)
      loops.push_back(loop);
  });
  IRRewriter rewriter(moduleOp.getContext());
  for (scf::ForOp loop : loops) {
    // Allow one conditional padding fill, checked against the copied row
    // below. Other nested control flow, allocations and accesses stay intact.
    memref::CopyOp copy;
    scf::IfOp padding;
    bool supported = true;
    unsigned numOps = 0;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (++numOps > 32) {
        supported = false;
        break;
      }
      if (auto candidate = dyn_cast<scf::IfOp>(op)) {
        if (padding || candidate.getNumResults() != 0 ||
            !candidate.getElseRegion().empty()) {
          supported = false;
          break;
        }
        padding = candidate;
      } else if (op.getNumRegions() != 0) {
        supported = false;
        break;
      } else if (auto candidate = dyn_cast<memref::CopyOp>(op)) {
        if (copy) {
          supported = false;
          break;
        }
        copy = candidate;
      } else if (!isMemoryEffectFree(&op)) {
        supported = false;
        break;
      }
    }
    if (!supported || !copy)
      continue;

    auto src = copy.getSource().getDefiningOp<memref::SubViewOp>();
    auto dst = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    if (!src || !dst || src.getSourceType().getRank() != 2 ||
        dst.getSourceType().getRank() != 2 || src.getType().getRank() != 2 ||
        dst.getType().getRank() != 2)
      continue;
    auto shape = src.getSourceType().getShape();
    if (shape[0] != 1 || ShapedType::isDynamic(shape[1]) || shape[1] <= 1 ||
        dst.getSourceType().getShape() != shape)
      continue;
    int64_t width = shape[1];
    auto isZero = [](OpFoldResult v) { return isConstantIntValue(v, 0); };
    auto isOne = [](OpFoldResult v) { return isConstantIntValue(v, 1); };
    auto isRowPrefix = [&](memref::SubViewOp view) {
      auto [strides, offset] = view.getSourceType().getStridesAndOffset();
      return strides.back() == 1 &&
             llvm::all_of(view.getMixedOffsets(), isZero) &&
             llvm::all_of(view.getMixedStrides(), isOne) &&
             isOne(view.getMixedSizes()[0]);
    };
    if (!isRowPrefix(src) || !isRowPrefix(dst) ||
        src.getMixedSizes()[1] != dst.getMixedSizes()[1])
      continue;
    auto extent = dyn_cast<Value>(src.getMixedSizes()[1]);
    if (!extent || !loop.isDefinedOutsideOfLoop(extent))
      continue;

    // Require the existing load buffer and its exact row slice. This excludes
    // stores and avoids moving/duplicating a per-row allocation into a branch.
    auto row = dst.getSource().getDefiningOp<memref::SubViewOp>();
    auto source = src.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    if (!row || !source || row.getSourceType().getRank() != 2 ||
        !row.getSource().getDefiningOp<memref::AllocOp>() ||
        !loop.isDefinedOutsideOfLoop(row.getSource()) ||
        !loop.isDefinedOutsideOfLoop(source.getSource()) ||
        row.getMixedOffsets()[0] != OpFoldResult(loop.getInductionVar()) ||
        !isZero(row.getMixedOffsets()[1]) ||
        !llvm::all_of(row.getMixedStrides(), isOne) ||
        !isOne(row.getMixedSizes()[0]) ||
        !isConstantIntValue(row.getMixedSizes()[1], width))
      continue;

    if (padding) {
      auto condition = padding.getCondition().getDefiningOp<arith::CmpIOp>();
      auto body = padding.thenBlock()->without_terminator();
      if (!condition || condition.getPredicate() != arith::CmpIPredicate::slt ||
          condition.getLhs() != extent ||
          !isConstantIntValue(condition.getRhs(), width) ||
          !llvm::hasSingleElement(body))
        continue;
      auto fill = dyn_cast<linalg::FillOp>(*body.begin());
      if (!fill || fill.getNumResults() != 0 ||
          fill.getOutputs().front() != row.getResult())
        continue;
    }

    rewriter.setInsertionPoint(loop);
    Location loc = copy.getLoc();
    Value fullWidth = rewriter.create<arith::ConstantIndexOp>(loc, width);
    Value full = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                extent, fullWidth);
    auto branch =
        rewriter.create<scf::IfOp>(loc, full, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(branch.thenBlock());
    IRMapping mapping;
    auto fastLoop = cast<scf::ForOp>(rewriter.clone(*loop, mapping));
    // extent == width makes the recognized extent < width padding inactive.
    // Keep the original padding and its value unchanged in the tail loop.
    if (padding)
      rewriter.eraseOp(*fastLoop.getBody()->getOps<scf::IfOp>().begin());
    auto fastCopy = *fastLoop.getBody()->getOps<memref::CopyOp>().begin();
    // Under extent == width the two zero-offset subviews are the complete
    // static rows. Bypass them explicitly; no branch-sensitive folding needed.
    fastCopy->setOperand(0, mapping.lookupOrDefault(src.getSource()));
    fastCopy->setOperand(1, mapping.lookupOrDefault(dst.getSource()));
    loop->moveBefore(branch.elseBlock()->getTerminator());
    // The A5 backend must be able to specialize the full-width library call
    // independently of the dynamic tail call that shares its callee.
    moduleOp->setAttr("tt.full_row_copy", rewriter.getUnitAttr());
  }
}

void TritonToLinalgPass::populateTritonToLinalgCanonicalizationPatterns(
    RewritePatternSet &patterns) {
  patterns.add<LoadStoreConverter::LoadStoreCanonicalizer<triton::LoadOp>,
               LoadStoreConverter::LoadStoreCanonicalizer<triton::StoreOp>,
               LoadStoreConverter::LoadStoreCanonicalizer<triton::AtomicRMWOp>,
               LoadStoreConverter::LoadStoreCanonicalizer<triton::AtomicCASOp>>(
      patterns.getContext());
  patterns.add<FoldScanOffsetAddPtrChain>(patterns.getContext());
  patterns.add<TTOpConverters::BitcastCanonicalizer>(patterns.getContext());
  patterns.add<TTOpConverters::FpToFpCanonicalizer>(patterns.getContext());
  patterns.add<LoadStoreConverter::ScalarStoreCanonicalizer>(
      patterns.getContext());
  patterns.add<LoadStoreConverter::ScalarAtomicRMWCanonicalizer>(
      patterns.getContext());
  patterns.add<LoadStoreConverter::ScalarAtomicCASCanonicalizer>(
      patterns.getContext());
  patterns.add<LoadStoreConverter::AtomicMaxMinCanonicalizer>(
      patterns.getContext());
  patterns.add<TTOpConverters::ScalarMathCanonicalizer<math::AbsFOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::AcosOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::AcoshOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::AsinOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::AsinhOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::AtanOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::Atan2Op>,
               // TTOpConverters::ScalarMathCanonicalizer<math::AtanhOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::CeilOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::CosOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::CoshOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::ErfOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::ExpOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::Exp2Op>,
               // TTOpConverters::ScalarMathCanonicalizer<math::ExpM1Op>,
               TTOpConverters::ScalarMathCanonicalizer<math::FloorOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::FmaOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::LogOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::Log10Op>,
               // TTOpConverters::ScalarMathCanonicalizer<math::Log1pOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::Log2Op>,
               // TTOpConverters::ScalarMathCanonicalizer<math::PowFOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::RoundOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::RsqrtOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::SinOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::SinhOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::SqrtOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::TanOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::TanhOp>,
               // TTOpConverters::ScalarMathCanonicalizer<math::TruncOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::AddFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::SubFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MulFOp>,
               // TTOpConverters::ScalarMathCanonicalizer<arith::DivFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::NegFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::RemFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MaxNumFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MaximumFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MinNumFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MinimumFOp>
               // By test, the following ops do not need canonicalization.
               // TTOpConverters::ScalarMathCanonicalizer<arith::CmpFOp>
               // TTOpConverters::ScalarMathCanonicalizer<arith::ExtFOp>
               // TTOpConverters::ScalarMathCanonicalizer<arith::TruncFOp>
               >(patterns.getContext());
  patterns.add<TTOpConverters::ReduceSingleCanonicalizer>(
      patterns.getContext());
  if (this->enableSelectAnalysis) {
    patterns.add<TTOpConverters::SelectCanonicalizer>(patterns.getContext(),
                                                      this->compileOn91095);
  }
}

void TritonToLinalgPass::populateTritonToLinalgConversionPatterns(
    TypeConverter &typeConverter, RewritePatternSet &patterns,
    unsigned int launchGridRank) {
  nd2nzFlag = this->enableNd2nzOnVector;
  patterns.add<TritonFuncOpSignaturePattern>(typeConverter,
                                             patterns.getContext());

  patterns.add<TritonCallOpPattern>(typeConverter, patterns.getContext());
  patterns.add<LoadStoreConverter::StoreConverter>(patterns.getContext(),
                                                   pointerInfos);
  patterns.add<FunctionConverter::GetProgramIDConverter>(patterns.getContext());
  patterns.add<FunctionConverter::GetNumProgramsConverter>(
      patterns.getContext());
  patterns.add<LoadStoreConverter::LoadConverter>(patterns.getContext(),
                                                  pointerInfos);
  patterns.add<LoadStoreConverter::AtomicRMWConverter>(patterns.getContext(),
                                                       pointerInfos);
  patterns.add<LoadStoreConverter::AtomicCASConverter>(patterns.getContext(),
                                                       pointerInfos);
  patterns.add<TTOpConverters::MakeRangeConverter>(patterns.getContext());
  patterns.add<TTOpConverters::SplatConverter>(patterns.getContext());
  patterns.add<TTOpConverters::UnsplatConverter>(patterns.getContext());
  patterns.add<TTOpConverters::ClampFConverter>(patterns.getContext());
  patterns.add<TTOpConverters::PreciseDivConverter>(patterns.getContext());
  // reduce converters
  patterns.add<TTOpConverters::ArgMinConverter>(patterns.getContext());
  patterns.add<TTOpConverters::ArgMaxConverter>(patterns.getContext());
  patterns.add<TTOpConverters::ReduceConverter>(patterns.getContext());
  patterns.add<TTOpConverters::ScanConverter>(patterns.getContext());
  patterns.add<TTOpConverters::MapElementwiseDecomposeConverter>(
      patterns.getContext());
  patterns.add<TTOpConverters::ReshapeConverter>(patterns.getContext());
  patterns.add<TTOpConverters::ExpandDimsConverter>(patterns.getContext());
  patterns.add<TTOpConverters::BroadcastConverter>(patterns.getContext());

  patterns.add<TTOpConverters::DenseConstantConverter>(patterns.getContext());
  patterns.add<TTOpConverters::ExternElementwiseClOpConverter>(
      patterns.getContext());
  patterns.add<TTOpConverters::TritonMulhiuiConverter>(patterns.getContext());
  patterns.add<TTOpConverters::TritonPreciseSqrtConverter>(
      patterns.getContext());
  patterns.add<TTOpConverters::TransposeConverter>(patterns.getContext());
  patterns.add<TTOpConverters::SplitConverter>(patterns.getContext());
  patterns.add<TTOpConverters::JoinConverter>(patterns.getContext());
  patterns.add<TTOpConverters::CatConverter>(patterns.getContext());
  patterns.add<TTOpConverters::BitcastConverter>(patterns.getContext(),
                                                 pointerInfos);
  patterns.add<TTOpConverters::YieldConverter>(patterns.getContext(),
                                               pointerInfos, PatternBenefit(2));
  patterns.add<TTOpConverters::IfConverter>(
      typeConverter, patterns.getContext(), PatternBenefit(2));
  patterns.add<TTOpConverters::PointerSelectConverter>(
      typeConverter, patterns.getContext(), pointerInfos);

  patterns.add<TTOpConverters::DeviceAssertConverter>(patterns.getContext());
  patterns.add<TTOpConverters::DevicePrintConverter>(patterns.getContext());
  patterns.add<TTOpConverters::MatmulConverter>(patterns.getContext());
  patterns.add<TritonAscendOpConverters::DotConverter>(patterns.getContext());
  patterns.add<TTOpConverters::DotScaledConverter>(patterns.getContext());
  patterns.add<TTOpConverters::PtrToIntConverter>(patterns.getContext(),
                                                  pointerInfos);
  patterns.add<TTOpConverters::IntToPtrConverter>(typeConverter,
                                                  patterns.getContext());

  patterns.add<TritonAscendOpConverters::IndirectLoadConverter>(
      patterns.getContext(), pointerInfos);
  patterns.add<TritonAscendOpConverters::StrideLoadConverter>(
      patterns.getContext(), pointerInfos);
  patterns.add<TritonAscendOpConverters::StrideStoreConverter>(
      patterns.getContext(), pointerInfos);
  patterns.add<TritonAscendOpConverters::IndirectStoreConverter>(
      patterns.getContext(), pointerInfos);
  patterns.add<TritonAscendOpConverters::GatherOutToUbConverter>(
      patterns.getContext(), pointerInfos);
  patterns.add<TritonAscendOpConverters::ScatterUbToOutConverter>(
      patterns.getContext(), pointerInfos);
  patterns.add<TritonAscendOpConverters::IndexSelectSimdConverter>(
      patterns.getContext(), pointerInfos);
  patterns.add<TritonAscendOpConverters::IndexPutConverter>(
      patterns.getContext(), pointerInfos);
  patterns.add<TritonAscendOpConverters::SortOpConverter>(
      patterns.getContext());
  patterns.add<TritonAscendOpConverters::FlipOpConverter>(
      patterns.getContext());
  patterns.add<TTOpConverters::GatherConverter>(patterns.getContext());
  // On 950 (910B4/91095), histogram is lowered via hivm.custom builtin
  // template. On other targets, histogram is handled by TritonToHFusion pass
  // instead.
  if (compileOn91095Flag) {
    patterns.add<TTOpConverters::HistogramConverter>(patterns.getContext());
  }

  // Add convert pattern for structured custom ops.
  patterns.add<StructuredCustomOpConverter<hivm::CustomOp>,
               StructuredCustomOpConverter<hivm::CustomMacroOp>>(
      patterns.getContext(), pointerInfos);

  if (!this->namedOps) {
    linalg::populateElementwiseToLinalgConversionPatterns(patterns);
  }
}

void TritonToLinalgPass::getDependentDialects(DialectRegistry &registry) const {
  registry
      .insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
              linalg::LinalgDialect, affine::AffineDialect, scf::SCFDialect,
              tensor::TensorDialect, bufferization::BufferizationDialect,
              memref::MemRefDialect, hfusion::HFusionDialect, hivm::HIVMDialect,
              annotation::AnnotationDialect, LLVM::LLVMDialect,
              triton::ascend::TritonAscendDialect, scope::ScopeDialect>();
}

LogicalResult
TritonToLinalgPass::processDescriptorOperations(ModuleOp moduleOp) {
  // --- ConversionTarget: dynamic legality checks ---
  mlir::ConversionTarget target(getContext());
  target.addLegalDialect<mlir::tensor::TensorDialect>();

  // Dialect-level dynamic legality: ops are legal if none of their
  // operands/results use TensorDescType.
  target.addDynamicallyLegalDialect<
      mlir::arith::ArithDialect, mlir::scf::SCFDialect, triton::TritonDialect>(
      [](mlir::Operation *op) {
        return !DescriptorConverter::hasATensorDescriptorType(
                   op->getOperandTypes()) &&
               !DescriptorConverter::hasATensorDescriptorType(
                   op->getResultTypes());
      });
  // Function signature legality: Triton FuncOp is legal if its inputs/outputs
  // contain no TensorDescType.
  target.addDynamicallyLegalOp<triton::FuncOp>([](triton::FuncOp funcOp) {
    return !DescriptorConverter::hasATensorDescriptorType(
               funcOp.getFunctionType().getInputs()) &&
           !DescriptorConverter::hasATensorDescriptorType(
               funcOp.getFunctionType().getResults());
  });
  target.addLegalOp<triton::MakeTensorDescOp>();
  target.addIllegalOp<triton::DescriptorLoadOp, triton::DescriptorStoreOp,
                      triton::DescriptorScatterOp, triton::DescriptorGatherOp,
                      triton::DescriptorReduceOp>();

  // --- Patterns ---
  mlir::RewritePatternSet patterns(&getContext());
  patterns.add<DescriptorConverter::DescriptorLoadConverter>(
      patterns.getContext());
  patterns.add<DescriptorConverter::DescriptorStoreConverter>(
      patterns.getContext());
  patterns.add<DescriptorConverter::DescriptorScatterConverter>(
      patterns.getContext());
  patterns.add<DescriptorConverter::DescriptorGatherConverter>(
      patterns.getContext());
  patterns.add<DescriptorConverter::DescriptorReduceConverter>(
      patterns.getContext());

  mlir::ConversionConfig config;
  config.buildMaterializations = true;
  if (failed(applyPartialConversion(moduleOp, target, std::move(patterns),
                                    config))) {
    moduleOp->emitError("failed to convert tensor descriptor operations");
    return failure();
  }

  return success();
}

LogicalResult
TritonToLinalgPass::processPtrBroadcastOperations(ModuleOp moduleOp) {
  // --- ConversionTarget: dynamic legality checks ---
  mlir::ConversionTarget target(getContext());
  target.addLegalOp<triton::SplatOp>();
  target.addLegalOp<triton::AddPtrOp>();
  target.addDynamicallyLegalOp<triton::BroadcastOp>([](triton::BroadcastOp op) {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    HoistBroadcast::BroadcastHoister hoister(op);
    return !(isa<triton::PointerType>(resultType.getElementType()) &&
             hoister.canBroadcast());
  });

  // --- Patterns ---
  mlir::RewritePatternSet patterns(&getContext());
  patterns.add<HoistBroadcast::BroadcastConverter>(patterns.getContext());

  if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
    moduleOp->emitError("failed to convert ptr broadcast operations");
    return failure();
  }

  return success();
}

namespace TensorPointerDemotion {
using namespace mlir;
using namespace triton;

namespace {

bool containsPointerType(Type type) {
  if (isa<triton::PointerType>(type))
    return true;
  if (auto shapedType = dyn_cast<ShapedType>(type))
    return containsPointerType(shapedType.getElementType());
  return false;
}

std::optional<triton::PointerType>
getScalarPointerElement(RankedTensorType tensorType) {
  auto pointerType = dyn_cast<triton::PointerType>(tensorType.getElementType());
  if (!pointerType || isa<ShapedType>(pointerType.getPointeeType()))
    return std::nullopt;
  return pointerType;
}

std::optional<int64_t> getElementByteSize(Type elementType) {
  if (auto intType = dyn_cast<IntegerType>(elementType))
    return (intType.getWidth() + 7) / 8;
  if (auto floatType = dyn_cast<FloatType>(elementType))
    return (floatType.getWidth() + 7) / 8;
  return std::nullopt;
}

Value createI64SplatConstant(IRRewriter &rewriter, Location loc,
                             ArrayRef<int64_t> shape, int64_t value) {
  auto type = RankedTensorType::get(shape, rewriter.getI64Type());
  auto attr = DenseElementsAttr::get(
      type, ArrayRef<Attribute>{rewriter.getI64IntegerAttr(value)});
  return rewriter.create<arith::ConstantOp>(loc, type, attr);
}

bool isIntDerived(Value value) {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (tensorType && tensorType.getElementType().isInteger(64))
    return true;

  auto *def = value.getDefiningOp();
  if (!def)
    return false;

  if (isa<triton::IntToPtrOp>(def))
    return true;

  if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
    unsigned index = cast<OpResult>(value).getResultNumber();
    return isIntDerived(cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator())
                            .getOperand(index)) &&
           isIntDerived(cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator())
                            .getOperand(index));
  }
  if (auto forOp = dyn_cast<scf::ForOp>(def)) {
    unsigned index = cast<OpResult>(value).getResultNumber();
    return isIntDerived(
        cast<scf::YieldOp>(forOp.getBody()->getTerminator()).getOperand(index));
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(def)) {
    unsigned index = cast<OpResult>(value).getResultNumber();
    return isIntDerived(
        cast<scf::YieldOp>(whileOp.getAfter().front().getTerminator())
            .getOperand(index));
  }

  if (isa<triton::SplatOp, triton::BroadcastOp>(def) &&
      isa<triton::PointerType>(def->getOperand(0).getType()))
    return false;

  if (tensorType && isa<triton::PointerType>(tensorType.getElementType())) {
    if (def->getNumRegions() != 0 || def->getNumOperands() == 0)
      return false;
    bool hasPointerOperand =
        llvm::any_of(def->getOperands(), [](Value operand) {
          return containsPointerType(operand.getType());
        });
    if (!hasPointerOperand)
      return true;
    return llvm::any_of(def->getOperands(), [](Value operand) {
      return containsPointerType(operand.getType()) && isIntDerived(operand);
    });
  }
  return false;
}

FailureOr<Value> materializeTensorAddress(Value value, Location loc,
                                          IRRewriter &rewriter) {
  if (auto tensorType = dyn_cast<RankedTensorType>(value.getType());
      tensorType && tensorType.getElementType().isInteger(64))
    return value;

  if (auto op = value.getDefiningOp<triton::IntToPtrOp>())
    return op.getSrc();

  if (auto pointerType = dyn_cast<triton::PointerType>(value.getType())) {
    if (isa<ShapedType>(pointerType.getPointeeType()))
      return failure();
    return rewriter
        .create<triton::PtrToIntOp>(loc, rewriter.getI64Type(), value)
        .getResult();
  }

  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType)
    return failure();
  auto addrType =
      RankedTensorType::get(tensorType.getShape(), rewriter.getI64Type());

  if (auto op = value.getDefiningOp<triton::SplatOp>()) {
    FailureOr<Value> addr =
        materializeTensorAddress(op.getSrc(), loc, rewriter);
    if (failed(addr))
      return failure();
    return rewriter.create<triton::SplatOp>(loc, addrType, *addr).getResult();
  }

  if (auto op = value.getDefiningOp<triton::BroadcastOp>()) {
    FailureOr<Value> addr =
        materializeTensorAddress(op.getSrc(), loc, rewriter);
    if (failed(addr))
      return failure();
    return rewriter.create<triton::BroadcastOp>(loc, addrType, *addr)
        .getResult();
  }

  if (auto op = value.getDefiningOp<triton::AddPtrOp>()) {
    auto pointerType = getScalarPointerElement(tensorType);
    if (!pointerType)
      return failure();
    auto byteSize = getElementByteSize(pointerType->getPointeeType());
    if (!byteSize)
      return failure();

    FailureOr<Value> base =
        materializeTensorAddress(op.getPtr(), loc, rewriter);
    if (failed(base))
      return failure();

    Value offset = op.getOffset();
    auto offsetType = dyn_cast<RankedTensorType>(offset.getType());
    if (!offsetType)
      return failure();
    Value offset64 = offset;
    if (!offsetType.getElementType().isInteger(64)) {
      auto offset64Type =
          RankedTensorType::get(offsetType.getShape(), rewriter.getI64Type());
      offset64 = rewriter.create<arith::ExtSIOp>(loc, offset64Type, offset);
    }
    Value byteSizeSplat =
        createI64SplatConstant(rewriter, loc, offsetType.getShape(), *byteSize);
    Value scaled = rewriter.create<arith::MulIOp>(loc, offset64, byteSizeSplat);
    return rewriter.create<arith::AddIOp>(loc, *base, scaled).getResult();
  }

  if (auto *def = value.getDefiningOp()) {
    if (!getScalarPointerElement(tensorType) || def->getNumRegions() != 0)
      return failure();
    if (isa<triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp,
            triton::AtomicCASOp, triton::MakeTensorPtrOp, triton::AdvanceOp,
            triton::FuncOp, triton::ReturnOp, triton::CallOp, scf::IfOp,
            scf::ForOp, scf::WhileOp>(def))
      return failure();

    SmallVector<Value> newOperands;
    newOperands.reserve(def->getNumOperands());
    for (Value operand : def->getOperands()) {
      if (!containsPointerType(operand.getType())) {
        newOperands.push_back(operand);
        continue;
      }
      FailureOr<Value> addr = materializeTensorAddress(operand, loc, rewriter);
      if (failed(addr))
        return failure();
      newOperands.push_back(*addr);
    }

    SmallVector<Type> newResultTypes;
    newResultTypes.reserve(def->getNumResults());
    for (Type resultType : def->getResultTypes()) {
      auto ranked = dyn_cast<RankedTensorType>(resultType);
      if (!ranked || !getScalarPointerElement(ranked))
        return failure();
      newResultTypes.push_back(
          RankedTensorType::get(ranked.getShape(), rewriter.getI64Type()));
    }

    OperationState state(loc, def->getName());
    state.addOperands(newOperands);
    state.addTypes(newResultTypes);
    state.addAttributes(def->getAttrs());
    Operation *rebuilt = rewriter.create(state);
    return rebuilt->getResult(cast<OpResult>(value).getResultNumber());
  }
  return failure();
}

LogicalResult demoteIfOp(scf::IfOp ifOp, IRRewriter &rewriter) {
  SmallVector<unsigned> demoted;
  for (auto [index, resultType] : llvm::enumerate(ifOp.getResultTypes())) {
    auto tensorType = dyn_cast<RankedTensorType>(resultType);
    if (!tensorType || !getScalarPointerElement(tensorType))
      continue;
    auto thenYield = cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
    auto elseYield = cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator());
    if (!isIntDerived(thenYield.getOperand(index)) ||
        !isIntDerived(elseYield.getOperand(index)))
      return failure();
    demoted.push_back(index);
  }
  if (demoted.empty())
    return failure();

  for (unsigned index : demoted) {
    auto tensorType = cast<RankedTensorType>(ifOp.getResultTypes()[index]);
    auto addrType =
        RankedTensorType::get(tensorType.getShape(), rewriter.getI64Type());
    for (scf::YieldOp yield :
         {cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator()),
          cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator())}) {
      rewriter.setInsertionPoint(yield);
      FailureOr<Value> addr = materializeTensorAddress(
          yield.getOperand(index), yield.getLoc(), rewriter);
      if (failed(addr))
        return failure();
      SmallVector<Value> operands = llvm::to_vector(yield.getOperands());
      operands[index] = *addr;
      yield->setOperands(operands);
    }
    ifOp.getResult(index).setType(addrType);
  }
  return success();
}

LogicalResult demoteForOp(scf::ForOp forOp, IRRewriter &rewriter) {
  SmallVector<unsigned> demoted;
  auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  for (auto [index, resultType] : llvm::enumerate(forOp.getResultTypes())) {
    auto tensorType = dyn_cast<RankedTensorType>(resultType);
    if (!tensorType || !getScalarPointerElement(tensorType))
      continue;
    if (!isIntDerived(yield.getOperand(index)))
      return failure();
    demoted.push_back(index);
  }
  if (demoted.empty())
    return failure();

  for (unsigned index : demoted) {
    auto tensorType = cast<RankedTensorType>(forOp.getResultTypes()[index]);
    auto addrType =
        RankedTensorType::get(tensorType.getShape(), rewriter.getI64Type());

    rewriter.setInsertionPoint(forOp);
    FailureOr<Value> initAddr = materializeTensorAddress(
        forOp.getInitArgs()[index], forOp.getLoc(), rewriter);
    if (failed(initAddr))
      return failure();
    forOp->setOperand(forOp.getNumControlOperands() + index, *initAddr);

    rewriter.setInsertionPoint(yield);
    FailureOr<Value> yieldAddr = materializeTensorAddress(
        yield.getOperand(index), yield.getLoc(), rewriter);
    if (failed(yieldAddr))
      return failure();
    SmallVector<Value> operands = llvm::to_vector(yield.getOperands());
    operands[index] = *yieldAddr;
    yield->setOperands(operands);

    forOp.getRegionIterArg(index).setType(addrType);
    forOp.getResult(index).setType(addrType);
  }
  return success();
}

LogicalResult demoteWhileOp(scf::WhileOp whileOp, IRRewriter &rewriter) {
  auto condition =
      cast<scf::ConditionOp>(whileOp.getBefore().front().getTerminator());
  auto yield = cast<scf::YieldOp>(whileOp.getAfter().front().getTerminator());
  SmallVector<unsigned> demoted;
  for (auto [index, resultType] : llvm::enumerate(whileOp.getResultTypes())) {
    auto tensorType = dyn_cast<RankedTensorType>(resultType);
    if (!tensorType || !getScalarPointerElement(tensorType))
      continue;
    if (!isIntDerived(yield.getOperand(index)))
      return failure();
    demoted.push_back(index);
  }
  if (demoted.empty())
    return failure();

  for (unsigned index : demoted) {
    auto tensorType = cast<RankedTensorType>(whileOp.getResultTypes()[index]);
    auto addrType =
        RankedTensorType::get(tensorType.getShape(), rewriter.getI64Type());

    rewriter.setInsertionPoint(whileOp);
    FailureOr<Value> initAddr = materializeTensorAddress(
        whileOp.getOperand(index), whileOp.getLoc(), rewriter);
    if (failed(initAddr))
      return failure();
    whileOp->setOperand(index, *initAddr);

    rewriter.setInsertionPoint(condition);
    FailureOr<Value> condArg = materializeTensorAddress(
        condition.getArgs()[index], condition.getLoc(), rewriter);
    if (failed(condArg))
      return failure();
    SmallVector<Value> condOperands = llvm::to_vector(condition.getArgs());
    condOperands[index] = *condArg;
    condition->setOperands(1, condOperands.size(), condOperands);

    rewriter.setInsertionPoint(yield);
    FailureOr<Value> yieldAddr = materializeTensorAddress(
        yield.getOperand(index), yield.getLoc(), rewriter);
    if (failed(yieldAddr))
      return failure();
    SmallVector<Value> operands = llvm::to_vector(yield.getOperands());
    operands[index] = *yieldAddr;
    yield->setOperands(operands);

    whileOp.getBefore().front().getArgument(index).setType(addrType);
    whileOp.getAfter().front().getArgument(index).setType(addrType);
    whileOp.getResult(index).setType(addrType);
  }
  return success();
}

LogicalResult diagnoseAddressTensorBases(ModuleOp moduleOp) {
  LogicalResult result = success();
  moduleOp.walk([&](Operation *op) {
    if (!isa<triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp,
             triton::AtomicCASOp>(op))
      return;
    Value base = op->getOperand(0);
    auto baseType = dyn_cast<RankedTensorType>(base.getType());
    if (!baseType || !baseType.getElementType().isInteger(64))
      return;
    op->emitError()
        << "tensor-of-address memory access is not supported yet: the base of "
        << op->getName()
        << " was demoted from a pointer tensor (per-element pointer "
           "materialization is planned)";
    result = failure();
  });
  return result;
}

} // namespace

LogicalResult run(ModuleOp moduleOp) {
  bool changed = true;
  while (changed) {
    changed = false;
    auto result = moduleOp.walk([&](Operation *op) {
      IRRewriter rewriter(op->getContext());

      if (auto intToPtr = dyn_cast<triton::IntToPtrOp>(op)) {
        auto resultType = dyn_cast<RankedTensorType>(intToPtr.getType());
        if (!resultType || !getScalarPointerElement(resultType))
          return WalkResult::advance();
        rewriter.replaceOp(intToPtr, intToPtr.getSrc());
        changed = true;
        return WalkResult::advance();
      }

      if (auto ptrToInt = dyn_cast<triton::PtrToIntOp>(op)) {
        if (!isa<RankedTensorType>(ptrToInt.getType()))
          return WalkResult::advance();
        rewriter.setInsertionPoint(ptrToInt);
        FailureOr<Value> addr = materializeTensorAddress(
            ptrToInt.getSrc(), ptrToInt.getLoc(), rewriter);
        if (failed(addr))
          return WalkResult::advance();
        rewriter.replaceOp(ptrToInt, *addr);
        changed = true;
        return WalkResult::advance();
      }

      if (auto addPtr = dyn_cast<triton::AddPtrOp>(op)) {
        auto resultType = dyn_cast<RankedTensorType>(addPtr.getType());
        if (!resultType || !getScalarPointerElement(resultType))
          return WalkResult::advance();
        if (!isIntDerived(addPtr.getResult()))
          return WalkResult::advance();
        rewriter.setInsertionPoint(addPtr);
        FailureOr<Value> addr = materializeTensorAddress(
            addPtr.getResult(), addPtr.getLoc(), rewriter);
        if (failed(addr))
          return WalkResult::advance();
        rewriter.replaceOp(addPtr, *addr);
        changed = true;
        return WalkResult::advance();
      }

      if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        if (succeeded(demoteIfOp(ifOp, rewriter)))
          changed = true;
        return WalkResult::advance();
      }
      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (succeeded(demoteForOp(forOp, rewriter)))
          changed = true;
        return WalkResult::advance();
      }
      if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
        if (succeeded(demoteWhileOp(whileOp, rewriter)))
          changed = true;
        return WalkResult::advance();
      }

      if (op->getNumResults() > 0 &&
          !isa<scf::IfOp, scf::ForOp, scf::WhileOp>(op)) {
        auto resultType =
            dyn_cast<RankedTensorType>(op->getResult(0).getType());
        if (resultType &&
            isa<triton::PointerType>(resultType.getElementType()) &&
            isIntDerived(op->getResult(0))) {
          rewriter.setInsertionPoint(op);
          FailureOr<Value> addr = materializeTensorAddress(
              op->getResult(0), op->getLoc(), rewriter);
          if (succeeded(addr)) {
            if (op->getNumResults() == 1) {
              rewriter.replaceOp(op, *addr);
            } else if (Operation *rebuilt = addr->getDefiningOp()) {
              rewriter.replaceOp(op, rebuilt->getResults());
            }
            changed = true;
          }
        }
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return failure();
  }

  bool erased = true;
  while (erased) {
    erased = false;
    moduleOp.walk([&](Operation *op) {
      if (op->getNumRegions() != 0 || !op->use_empty() ||
          op->getNumResults() == 0 || !isMemoryEffectFree(op))
        return;
      bool allPointerResults =
          llvm::all_of(op->getResultTypes(), [](Type type) {
            auto ranked = dyn_cast<RankedTensorType>(type);
            return ranked && isa<triton::PointerType>(ranked.getElementType());
          });
      if (!allPointerResults)
        return;
      op->erase();
      erased = true;
    });
  }

  return diagnoseAddressTensorBases(moduleOp);
}

} // namespace TensorPointerDemotion

LogicalResult
TritonToLinalgPass::processTensorPointerDemotion(ModuleOp moduleOp) {
  return TensorPointerDemotion::run(moduleOp);
}

LogicalResult TritonToLinalgPass::processStridedLoadStoreRewriteOperations(
    ModuleOp moduleOp) {
  // The strided-axis rewrites below only apply in 950 SIMT mode. On other
  // targets we leave strided loads to the legacy strided DMA lowering.
  if (!(compileOn91095Flag &&
        triton::ascend::isSimtTemplateMode(compileModeFlag))) {
    return success();
  }

  auto runLayoutMemoryPhase =
      [&](cfg::LayoutMemoryCompatibilityPhase phase) -> LogicalResult {
    mlir::PassManager phasePm(&getContext(), moduleOp.getOperationName());
    phasePm.addPass(cfg::createLayoutMemoryCompatibilityPass(phase));
    return runPipeline(phasePm, getOperation());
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
  mlir::PassManager pm(&getContext(), moduleOp.getOperationName());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  return runPipeline(pm, getOperation());
}

LogicalResult
TritonToLinalgPass::processLegalStrideOperations(ModuleOp moduleOp) {
  mlir::ConversionTarget target(getContext());
  target.addLegalOp<arith::ConstantOp>();
  target.addDynamicallyLegalOp<memref::ReinterpretCastOp>(
      [](memref::ReinterpretCastOp op) {
        return !LoadStoreConverter::ReinterpretCastStrideCanonicalizer::
            hasFixableZeroStride(op);
      });

  mlir::RewritePatternSet patterns(&getContext());
  patterns.add<LoadStoreConverter::ReinterpretCastStrideCanonicalizer>(
      patterns.getContext());

  if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
    moduleOp->emitError(
        "failed to legalize reinterpret_cast dynamic stride(0) with size(1)");
    return failure();
  }

  return success();
}

void TritonToLinalgPass::runOnOperation() {
  if (failed(initializeTargetOptions())) {
    signalPassFailure();
    return;
  }

  auto moduleOp = getOperation();

  // Remember whether the input carries concrete source locations before
  // conversion creates helper operations with synthetic NameLocs. If Triton
  // intentionally omitted file/line/column information
  // (TRITON_DISABLE_LINE_INFO), there is no source location to recover at the
  // end of this pass.
  bool inputHasSourceLocation = false;
  if (!triton::tools::getBoolEnv("TRITON_DISABLE_LINE_INFO")) {
    moduleOp.walk([&](Operation *op) {
      if (op->getLoc()->findInstanceOf<FileLineColLoc>()) {
        inputHasSourceLocation = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
  }

  // Validate the CFO handoff before any rewrite can erase malformed metadata.
  if (failed(validatePointerDescriptorHandoffMetadata(moduleOp))) {
    moduleOp->emitError("invalid pointer descriptor handoff metadata");
    signalPassFailure();
    return;
  }

  // Calls that carry pointers cannot survive the memory stage: their
  // provenance is opaque there. Inline them first, before any rewrite starts
  // depending on the call ABI.
  inlinePointerCarryingCallees(moduleOp);

  if (failed(triton::prepareDevicePrintOperands(moduleOp))) {
    signalPassFailure();
    return;
  }

  // CUBE requirements affect normalization itself. SIMT requirements must also
  // account for indirect accesses introduced by that normalization.
  bool hasCubeOps = collectCubeRequirements(moduleOp);
  existDotFlag = hasCubeOps;
  normalizeMemoryAccessForms(moduleOp);
  bool hasSimtOps = collectSimtRequirements(moduleOp);

  if (failed(prepareMemoryConversion(moduleOp))) {
    signalPassFailure();
    return;
  }
  if (failed(convertMemoryAndPointers(moduleOp))) {
    signalPassFailure();
    return;
  }

  // Inline private callees right after the memory stage. tt.call has already
  // been lowered to func.call, and a func.call may only reference a
  // func.func: tt.func callees stay tt.func until convertTTFunc runs in the
  // finalize stage, and finishMemoryConversion below runs a verified pass
  // pipeline that would reject the transient func.call -> tt.func pair.
  inlinePrivateCallees(moduleOp);

  // Retire the consumed handoff, remove dead address chains, and verify the
  // pointer-free boundary before converting the remaining computations.
  if (failed(finishMemoryConversion(moduleOp))) {
    moduleOp->emitError("failed to clean up after memory conversion");
    signalPassFailure();
    return;
  }
  if (failed(convertRemainingComputations(moduleOp))) {
    signalPassFailure();
    return;
  }

  if (failed(finalizeLoweredModule(moduleOp, hasCubeOps, hasSimtOps))) {
    signalPassFailure();
    return;
  }
  // Without input source locations, there is nothing useful to recover.
  if (inputHasSourceLocation)
    repairUnknownLocations(moduleOp);
}

// Initialize the existing target flags before any target-dependent analysis.
LogicalResult TritonToLinalgPass::initializeTargetOptions() {
  compileOn91095Flag = this->compileOn91095;
  auto compileMode = triton::ascend::parseCompileMode(this->compileMode);
  if (!compileMode) {
    getOperation().emitError()
        << "triton-to-linalg compile-mode is invalid: " << this->compileMode;
    return failure();
  }
  compileModeFlag = *compileMode;
  return success();
}

// Keep the descriptor, permute, and target rewrites (including their cleanup)
// in order. Preserve their existing failure reporting and continuation.
void TritonToLinalgPass::normalizeMemoryAccessForms(ModuleOp moduleOp) {
  // Execute tensor descriptor operations conversion
  if (failed(processDescriptorOperations(moduleOp))) {
    signalPassFailure();
  }

  // SIMT IndirectLoad fast-path rewrite (runs after ImplicitPermute so the
  // permuted access patterns have already been absorbed; this step only
  // catches non-permuted last-axis stride > 1 loads).
  if (failed(processStridedLoadStoreRewriteOperations(moduleOp))) {
    LLVM_DEBUG({
      llvm::dbgs() << "Failed to process indirect-load rewrite operations\n";
    });
    signalPassFailure();
  }
}

// Prepare both conversion stages against the same program ABI. Descriptor
// handoff metadata is still needed while pointer-bearing loops are marked.
LogicalResult TritonToLinalgPass::prepareMemoryConversion(ModuleOp moduleOp) {
  // Annotate Memory-Related Triton FuncOps with tensor_kind (used by
  // profiling).
  {
    PassManager pm(&getContext(), moduleOp.getOperationName());
    pm.addPass(triton::createMarkTensorKindPass());
    if (failed(runPipeline(pm, moduleOp))) {
      moduleOp->emitError("failed to run LoopCanonicalizerPass");
      return failure();
    }
  }

  RewritePatternSet canonicalizerPatterns(&getContext());
  // Canonicalize load/store related patterns.
  // The currently registered patterns rewrite pointer consumers but do not
  // replace tt.make_tensor_ptr/tt.addptr descriptor rebuild roots. A future
  // pattern that rewrites those producers must atomically transfer
  // PointerDescriptorRebuild to its replacement; entry validation alone
  // cannot preserve metadata across a producer rewrite.
  this->populateTritonToLinalgCanonicalizationPatterns(canonicalizerPatterns);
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
  if (failed(preCleanBeforeMemoryConversion(moduleOp))) {
    moduleOp->emitError(
        "failed to pre-clean dead control-flow before memory conversion");
    return failure();
  }

  // Normalize pointer broadcasts before the pointer-only type conversion.
  if (failed(processPtrBroadcastOperations(moduleOp))) {
    return failure();
  }

  // Demote int-derived pointer tensors to i64 address tensors, after pointer
  // broadcasts are normalized and before the memory stage's legality rules
  // would reject the pointer-tensor value forms.
  if (failed(processTensorPointerDemotion(moduleOp))) {
    return failure();
  }

  // Inject program id / number of programs arguments before the first
  // function signature conversion so both conversion stages observe the same
  // kernel ABI.
  for (auto func : getOperation().getOps<triton::FuncOp>()) {
    addProgramInfo(func, globalKernel);
  }

  if (failed(LoadStoreConverter::rewriteOffsetLoops(moduleOp)))
    return failure();
  if (failed(LoadStoreConverter::scalarizeIndirectAccesses(moduleOp)))
    return failure();
  // Indirect expansion can introduce new scalar stores/atomics. Normalize
  // those before collecting the immutable pointer facts for conversion.
  RewritePatternSet scalarPatterns(&getContext());
  scalarPatterns.add<LoadStoreConverter::ScalarStoreCanonicalizer,
                     LoadStoreConverter::ScalarAtomicRMWCanonicalizer,
                     LoadStoreConverter::ScalarAtomicCASCanonicalizer>(
      &getContext());
  return applyPatternsGreedily(moduleOp, std::move(scalarPatterns));
}

// Consume memory operations and pointer transports while numerical tensor
// types stay intact. Both stages retain the shared pattern registration;
// the type converter and legality rules select the work for this stage.
LogicalResult TritonToLinalgPass::convertMemoryAndPointers(ModuleOp moduleOp) {
  if (failed(collectMemoryPointerInfos(moduleOp, pointerInfos)))
    return failure();
  RewritePatternSet memoryPatterns(&getContext());
  ConversionTarget memoryTarget(getContext());
  MemoryTypeConverter memoryTypeConverter;
  addMemoryConversionLegalities(memoryTarget, memoryTypeConverter);
  this->populateTritonToLinalgConversionPatterns(
      memoryTypeConverter, memoryPatterns, LAUNCH_GRID_RANK);

  // Pure source pointer producers survive until the memory-stage cleanup.
  // Leave their type bridges in the IR for DCE instead of requiring reverse
  // memref-to-pointer materializations before those producers can be erased.
  ConversionConfig config;
  config.buildMaterializations = false;
  auto result = applyPartialConversion(moduleOp, memoryTarget,
                                       std::move(memoryPatterns), config);
  pointerInfos.clear();
  if (failed(result)) {
    moduleOp->emitError("failed to convert memory operations");
    return failure();
  }
  return success();
}

// Requires the pointer-free boundary established by finishMemoryConversion.
// Keep the numerical and loop legality rules of the second conversion.
LogicalResult
TritonToLinalgPass::convertRemainingComputations(ModuleOp moduleOp) {
  RewritePatternSet patterns(&getContext());
  ConversionTarget target(getContext());
  TritonTypeConverter tritonTypeConverter{};
  this->addDynamicLegal(target, tritonTypeConverter);

  auto loopOpLegalFn = [](LoopLikeOpInterface loopOp) { return true; };

  target.addIllegalOp<triton::ScanOp>();
  target.addIllegalOp<triton::MapElementwiseOp>();
  target.addDynamicallyLegalOp<scf::ForOp>(loopOpLegalFn);
  target.addDynamicallyLegalOp<scf::WhileOp>(loopOpLegalFn);
  this->populateTritonToLinalgConversionPatterns(tritonTypeConverter, patterns,
                                                 LAUNCH_GRID_RANK);

  if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
    moduleOp->emitError("failed to convert remaining Triton operations");
    return failure();
  }
  return success();
}

// Finalize the lowered IR in its existing order. Stride/cleanup failures
// still mark the pass and continue; debug passes retain warning-only errors.
LogicalResult TritonToLinalgPass::finalizeLoweredModule(ModuleOp moduleOp,
                                                        bool hasCubeOps,
                                                        bool hasSimtOps) {
  // Workaround: fold duplicated one-hot reconstruction emitted after
  // ArgMax lowering. The issue is not in triton::ReduceOp semantics themselves;
  // redundant value reconstruction is materialized later and can lower to
  // incorrect code on Ascend, so this is fixed post-conversion on
  // linalg::ReduceOp.
  {
    RewritePatternSet foldPatterns(&getContext());
    TTOpConverters::populatePostConversionCanonicalizationPatterns(
        foldPatterns);

    if (failed(applyPatternsGreedily(moduleOp, std::move(foldPatterns)))) {
      moduleOp->emitError("failed to fold one-hot gather after max_with_index");
      return failure();
    }
  }

  // Execute legal stride operations conversion
  if (failed(processLegalStrideOperations(moduleOp))) {
    signalPassFailure();
  }

  // 8. Private callees were already inlined at the memory-conversion
  // boundary, so only the function prologue/epilogue is left to convert here.
  moduleOp.walk([&](triton::FuncOp func) {
    this->convertTTFunc(func, hasCubeOps, hasSimtOps);
  });

  triton::postprocessDevicePrints(moduleOp);

  // Clean up dead code and simplify IR.
  PassManager pm(&getContext(), moduleOp.getOperationName());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  if (failed(runPipeline(pm, getOperation()))) {
    signalPassFailure();
  }

  optimizeDiscreteDeinterleavedLoads(moduleOp);
  specializeFullRowCopies(moduleOp);

  // Collapses call-site locations whose callee is an inlined Triton stdlib
  // helper (under site-packages) down to their caller (user-file) frame
  //     Opt-in via LLVM_EXTRACT_DI_LOCAL_VARIABLES=1.
  {
    PassManager pm(&getContext(), moduleOp.getOperationName());
    pm.addPass(triton::createCanonicalizeDebugLocationsPass());
    if (failed(runPipeline(pm, moduleOp))) {
      moduleOp->emitWarning("CanonicalizeDebugLocationsPass pass failed");
    }
  }

  // Deduplicate debug NOPs inserted by converters.
  //     Opt-in via LLVM_EXTRACT_DI_LOCAL_VARIABLES=1.
  {
    PassManager pm(&getContext(), moduleOp.getOperationName());
    pm.addPass(triton::createDeduplicateDebugNopsPass());
    if (failed(runPipeline(pm, moduleOp))) {
      moduleOp->emitWarning("DeduplicateDebugNops pass failed");
      // Non-fatal: dedup is a quality improvement, not a correctness pass.
    }
  }

  if (failed(finalizePointerCasts(moduleOp)))
    return failure();

  optimizeInterleavedStores(moduleOp);
  addRuntimeWorkspaceArguments(moduleOp);
  return success();
}

// Rebase pointer-cast views and propagate layout changes through subviews.
// ScalarPointerCarrier must survive until this step, unlike the descriptor
// handoff retired at the memory-conversion boundary.
LogicalResult TritonToLinalgPass::finalizePointerCasts(ModuleOp moduleOp) {
  // Calculate size of PointerCastOp precisely
  SmallVector<hivm::PointerCastOp> castOps;

  moduleOp.walk([&](hivm::PointerCastOp op) { castOps.push_back(op); });

  for (auto op : castOps) {
    SmallVector<memref::ReinterpretCastOp> reinterpretCastOps;
    for (Operation *user : op->getUsers()) {
      if (auto reinterpretCast = dyn_cast<memref::ReinterpretCastOp>(user))
        reinterpretCastOps.push_back(reinterpretCast);
    }
    if (reinterpretCastOps.empty())
      continue;

    bool isScalarPointerCarrier = op->hasAttr(kScalarPointerCarrierAttr);
    IRRewriter rewriter(&getContext());
    rewriter.setInsertionPointAfter(op);
    Value addr = op.getAddrs()[0];
    auto castType = cast<MemRefType>(op.getResult().getType());
    auto elementType = castType.getElementType();

    for (memref::ReinterpretCastOp reinterpretCastOp : reinterpretCastOps) {
      auto sizes = reinterpretCastOp.getStaticSizes();
      auto staticStrides = reinterpretCastOp.getStaticStrides();
      auto strides = reinterpretCastOp.getStrides();
      if (reinterpretCastOp.getStaticOffsets().size() != 1) {
        reinterpretCastOp->emitError(
            "IntToPtrOp must converted to PointerCastOp of "
            "memref<?xdtype> type");
        return failure();
      }
      rewriter.setInsertionPoint(reinterpretCastOp);
      Location loc = reinterpretCastOp.getLoc();
      OpFoldResult zero = rewriter.getIndexAttr(0);
      OpFoldResult one = rewriter.getIndexAttr(1);
      OpFoldResult minimumReach = zero, maximumReach = zero;
      bool keepLayout =
          isScalarPointerCarrier &&
          reachesLayoutSensitiveBoundary(reinterpretCastOp.getResult());
      Value dynamicSize;
      if (isScalarPointerCarrier) {
        // A view reaches sum(min(0, (size - 1) * stride)) through
        // sum(max(0, (size - 1) * stride)), inclusive. Summing each axis
        // preserves multidimensional, zero and negative stride layouts.
        // Custom memory operations can keep source dimensions dynamic.
        for (auto [size, stride] :
             llvm::zip_equal(reinterpretCastOp.getConstifiedMixedSizes(),
                             reinterpretCastOp.getMixedStrides())) {
          OpFoldResult lastIndex = subOpFoldResult(size, one, loc, rewriter);
          OpFoldResult extent = mulOpFoldResult(
              lastIndex, stride, loc, rewriter, rewriter.getIndexType());
          if (!keepLayout)
            minimumReach = addOpFoldResult(
                minimumReach, minOpFoldResult(zero, extent, loc, rewriter), loc,
                rewriter);
          maximumReach = addOpFoldResult(
              maximumReach, maxOpFoldResult(zero, extent, loc, rewriter), loc,
              rewriter);
        }
        if (!keepLayout) {
          OpFoldResult span = addOpFoldResult(
              subOpFoldResult(maximumReach, minimumReach, loc, rewriter), one,
              loc, rewriter);
          dynamicSize = getValueOrCreateConstantIndexOp(rewriter, loc, span);
        }
      } else {
        int64_t castOpSize = 0;
        SmallVector<int64_t> dynamicSizes;
        for (const auto &[size, stride] :
             llvm::zip_equal(sizes, staticStrides)) {
          assert(!ShapedType::isDynamic(size));
          if (ShapedType::isDynamic(stride))
            dynamicSizes.push_back(size);
          else
            castOpSize = size * stride;
        }
        dynamicSize = rewriter.create<arith::ConstantIndexOp>(loc, castOpSize);
        for (const auto &[size, stride] :
             llvm::zip_equal(dynamicSizes, strides)) {
          Value axisSize = rewriter.create<arith::ConstantIndexOp>(loc, size);
          axisSize = rewriter.create<arith::MulIOp>(loc, stride, axisSize);
          dynamicSize =
              rewriter.create<arith::AddIOp>(loc, dynamicSize, axisSize);
        }
      }
      auto staticOffset = reinterpretCastOp.getStaticOffsets()[0];
      auto materializeOffset = [&](Type targetType) -> Value {
        if (ShapedType::isDynamic(staticOffset)) {
          Value offset = reinterpretCastOp.getOffsets()[0];
          if (offset.getType() != targetType)
            offset = rewriter.create<arith::IndexCastOp>(op.getLoc(),
                                                         targetType, offset);
          return offset;
        }
        if (targetType.isIndex())
          return rewriter.create<arith::ConstantIndexOp>(op.getLoc(),
                                                         staticOffset);
        return rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getIntegerAttr(targetType, staticOffset));
      };

      auto memrefType = MemRefType::get({ShapedType::kDynamic}, elementType,
                                        MemRefLayoutAttrInterface{},
                                        castType.getMemorySpace());
      auto createPointerCast = [&](Value address, Value capacity) {
        auto cast = rewriter.create<hivm::PointerCastOp>(
            op.getLoc(), memrefType, address, capacity);
        auto mark =
            rewriter.create<annotation::MarkOp>(op.getLoc(), cast.getResult());
        mark->setAttr(hivm::AddressSpaceAttr::getMnemonic(),
                      {hivm::AddressSpaceAttr::get(rewriter.getContext(),
                                                   hivm::AddressSpace::GM)});
        return cast;
      };

      if (!isScalarPointerCarrier) {
        // Preserve main-dev behavior for ordinary PointerCast operations. The
        // provenance-gated branches below exist specifically for scalar
        // pointer carriers introduced by this conversion pipeline.
        Value offsetValue = materializeOffset(addr.getType());
        Value elementTypeSize;
        if (auto intType = dyn_cast<IntegerType>(elementType)) {
          elementTypeSize = rewriter.create<arith::ConstantOp>(
              op.getLoc(),
              rewriter.getIntegerAttr(addr.getType(), intType.getWidth() / 8));
        } else if (auto floatType = dyn_cast<FloatType>(elementType)) {
          elementTypeSize = rewriter.create<arith::ConstantOp>(
              op.getLoc(), rewriter.getIntegerAttr(addr.getType(),
                                                   floatType.getWidth() / 8));
        } else {
          llvm_unreachable("Cannot get memory size");
        }
        offsetValue = rewriter.create<arith::MulIOp>(op.getLoc(), offsetValue,
                                                     elementTypeSize);
        Value realAddr =
            rewriter.create<arith::AddIOp>(op.getLoc(), addr, offsetValue);
        auto newCastOp = createPointerCast(realAddr, dynamicSize);

        auto oldResultType =
            cast<MemRefType>(reinterpretCastOp.getResult().getType());
        MemRefType newResultType = oldResultType;
        if (auto stridedLayout =
                dyn_cast<StridedLayoutAttr>(oldResultType.getLayout())) {
          if (!ShapedType::isDynamic(stridedLayout.getOffset())) {
            auto newLayout =
                StridedLayoutAttr::get(rewriter.getContext(), /*offset=*/0,
                                       stridedLayout.getStrides());
            newResultType = MemRefType::get(
                oldResultType.getShape(), oldResultType.getElementType(),
                newLayout, oldResultType.getMemorySpace());
          }
        }
        rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
            reinterpretCastOp, newResultType, newCastOp, ValueRange({}),
            reinterpretCastOp.getSizes(), reinterpretCastOp.getStrides(),
            SmallVector<int64_t>({0}), reinterpretCastOp.getStaticSizes(),
            reinterpretCastOp.getStaticStrides());
        continue;
      }

      if (keepLayout) {
        // Keep the original offset and result type at externally typed
        // boundaries. The replacement PointerCast still starts at the old
        // address, so its capacity must include the leading view displacement.
        OpFoldResult end = addOpFoldResult(
            reinterpretCastOp.getConstifiedMixedOffset(), maximumReach, loc,
            rewriter, rewriter.getIndexType());
        end = addOpFoldResult(end, one, loc, rewriter);
        Value pointerCapacity = getValueOrCreateConstantIndexOp(
            rewriter, loc, maxOpFoldResult(zero, end, loc, rewriter));
        auto newCastOp = createPointerCast(addr, pointerCapacity);
        rewriter.modifyOpInPlace(reinterpretCastOp, [&] {
          reinterpretCastOp.getSourceMutable().assign(newCastOp.getResult());
        });
        continue;
      }

      OpFoldResult firstElement =
          addOpFoldResult(reinterpretCastOp.getConstifiedMixedOffset(),
                          minimumReach, loc, rewriter, rewriter.getIndexType());
      Value offsetValue =
          getValueOrCreateConstantIndexOp(rewriter, loc, firstElement);
      if (offsetValue.getType() != addr.getType())
        offsetValue = rewriter.create<arith::IndexCastOp>(loc, addr.getType(),
                                                          offsetValue);
      OpFoldResult rebasedOffset =
          subOpFoldResult(zero, minimumReach, loc, rewriter);
      Value elementTypeSize;
      if (auto intType = dyn_cast<IntegerType>(elementType)) {
        elementTypeSize = rewriter.create<arith::ConstantOp>(
            op.getLoc(),
            rewriter.getIntegerAttr(addr.getType(), intType.getWidth() / 8));
      } else if (auto floatType = dyn_cast<FloatType>(elementType)) {
        elementTypeSize = rewriter.create<arith::ConstantOp>(
            op.getLoc(),
            rewriter.getIntegerAttr(addr.getType(), floatType.getWidth() / 8));
      } else {
        llvm_unreachable("Cannot get memory size");
      }
      offsetValue = rewriter.create<arith::MulIOp>(op.getLoc(), offsetValue,
                                                   elementTypeSize);
      Value realAddr =
          rewriter.create<arith::AddIOp>(op.getLoc(), addr, offsetValue);
      auto newCastOp = createPointerCast(realAddr, dynamicSize);
      // The new allocation starts at the lowest addressed element. A
      // reverse view retains a positive origin within that allocation.
      auto oldResultType =
          cast<MemRefType>(reinterpretCastOp.getResult().getType());
      SmallVector<int64_t> rebasedStrides(
          oldResultType.getStridesAndOffset().first);
      auto rebasedResultType = MemRefType::get(
          oldResultType.getShape(), oldResultType.getElementType(),
          StridedLayoutAttr::get(
              oldResultType.getContext(),
              getConstantIntValue(rebasedOffset).value_or(ShapedType::kDynamic),
              rebasedStrides),
          oldResultType.getMemorySpace());

      // Keep the old result and replacement types equal while RAUW updates all
      // users to the rebased descriptor type.
      rewriter.modifyOpInPlace(reinterpretCastOp, [&] {
        reinterpretCastOp.getResult().setType(rebasedResultType);
      });
      auto rebasedReinterpretCast =
          rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
              reinterpretCastOp, rebasedResultType, newCastOp, rebasedOffset,
              reinterpretCastOp.getMixedSizes(),
              reinterpretCastOp.getMixedStrides());
      if (failed(propagateRebasedSubviewTypes(
              rebasedReinterpretCast.getResult(), rewriter))) {
        rebasedReinterpretCast.emitError(
            "failed to propagate rebased layout through subview users");
        return failure();
      }
    }
    if (op->use_empty())
      rewriter.eraseOp(op);
  }

  // ScalarPointerCarrier is a pass-local provenance marker. Keep it through
  // PointerCast post-processing so only known scalar-address carriers use the
  // new layout path. A carrier that is consumed directly (without an
  // intermediate reinterpret_cast) is not rebuilt by the loop above, so give
  // that remaining GM pointer the same address-space annotation before the
  // provenance marker is removed.
  moduleOp.walk([](hivm::PointerCastOp pointerCast) {
    if (!pointerCast->hasAttr(kScalarPointerCarrierAttr))
      return;
    OpBuilder builder(pointerCast);
    builder.setInsertionPointAfter(pointerCast);
    auto mark = builder.create<annotation::MarkOp>(pointerCast.getLoc(),
                                                   pointerCast.getResult());
    mark->setAttr(hivm::AddressSpaceAttr::getMnemonic(),
                  {hivm::AddressSpaceAttr::get(pointerCast.getContext(),
                                               hivm::AddressSpace::GM)});
    pointerCast->removeAttr(kScalarPointerCarrierAttr);
  });
  return success();
}

// Inspect the finalized destination views for the existing interleave paths.
void TritonToLinalgPass::optimizeInterleavedStores(ModuleOp moduleOp) {
  // Try interleave optimization
  llvm::DenseMap<BlockArgument, SmallVector<Operation *>> interleaveCandidate;
  llvm::DenseMap<BlockArgument, SmallVector<Operation *>>
      interleaveCandidateWithMask;
  moduleOp.walk([&](bufferization::MaterializeInDestinationOp materializeOp) {
    if (auto reinterpretCastOp =
            materializeOp.getDest()
                .getDefiningOp<memref::ReinterpretCastOp>()) {
      if (llvm::isa<BlockArgument>(reinterpretCastOp.getSource()) &&
          reinterpretCastOp.getStaticStrides().back() == 2) {
        interleaveCandidate[llvm::cast<BlockArgument>(
                                reinterpretCastOp.getSource())]
            .push_back(materializeOp);
      }
    }

    // Difference is that converted op chain of store with mask has
    // `memref::SubViewOp`
    if (auto subviewOp =
            materializeOp.getDest().getDefiningOp<memref::SubViewOp>()) {
      if (!llvm::isa<tensor::ExtractSliceOp>(
              materializeOp.getSource().getDefiningOp()))
        return WalkResult::advance();

      if (auto reinterpretCastOp =
              subviewOp.getSource()
                  .getDefiningOp<memref::ReinterpretCastOp>()) {
        if (llvm::isa<BlockArgument>(reinterpretCastOp.getSource()) &&
            reinterpretCastOp.getStaticStrides().back() == 2) {
          interleaveCandidateWithMask[llvm::cast<BlockArgument>(
                                          reinterpretCastOp.getSource())]
              .push_back(materializeOp);
        }
      }
    }

    return WalkResult::advance();
  });

  for (auto [blockArg, materializeVec] : interleaveCandidate) {
    // Just enable optimization where exists double materializeOp with same
    // block argument destination.
    // Merging stores must preserve the condition under which each executes.
    if (materializeVec.size() != 2 ||
        materializeVec[0]->getBlock() != materializeVec[1]->getBlock())
      continue;
    auto result = InterleaveStatusOptimization(materializeVec);
  }

  for (auto [blockArg, materializeVec] : interleaveCandidateWithMask) {
    if (materializeVec.size() != 2 ||
        materializeVec[0]->getBlock() != materializeVec[1]->getBlock())
      continue;
    auto result = InterleaveStatusWithMaskOptimization(materializeVec);
  }
}

// Add runtime-only arguments after function conversion and interleave
// optimization; program-id arguments were added before memory conversion.
void TritonToLinalgPass::addRuntimeWorkspaceArguments(ModuleOp moduleOp) {
  // Force to add an argument at the beginning of function arguments, which
  // represents stub arg for workspace. Default type is memref<?xi8>
  for (auto func : moduleOp.getOps<func::FuncOp>()) {
    if (!func->hasAttr("global_kernel") || func.isPrivate())
      continue;

    auto context = func.getContext();
    constexpr int64_t syncBlockLockArgIdx = 0;
    NamedAttribute syncBlockLockArgAttr(
        StringAttr::get(context, "syncBlockLock"), UnitAttr::get(context));
    MemRefType syncBlockLockArgType =
        MemRefType::get(SmallVector<int64_t>(1, ShapedType::kDynamic),
                        IntegerType::get(context, 8));
    llvm::LogicalResult syncBlockLockArg =
        func.insertArgument(syncBlockLockArgIdx,      // argIndex
                            syncBlockLockArgType,     // argType
                            nullptr, func->getLoc()); // dicAttr
    func->setAttr("SyncBlockLockArgIdx",
                  IntegerAttr::get(IntegerType::get(&getContext(), 64),
                                   0)); // 64: 64位整型

    constexpr int64_t workspaceArgIdx = 1;
    MemRefType workspaceArgType =
        MemRefType::get(SmallVector<int64_t>(1, ShapedType::kDynamic),
                        IntegerType::get(context, 8));
    NamedAttribute workspaceArgAttr(StringAttr::get(context, "workspace"),
                                    UnitAttr::get(context));

    llvm::LogicalResult workspaceArg =
        func.insertArgument(/*argIndex*/ workspaceArgIdx,
                            /*argType*/ workspaceArgType,
                            /*dicAttr*/ nullptr, func->getLoc());
    func->setAttr("WorkspaceArgIdx",
                  IntegerAttr::get(IntegerType::get(&getContext(), 64),
                                   1)); // 64: 64位整型
  }
}

// Propagate known locations after all IR and ABI mutations have completed.
void TritonToLinalgPass::repairUnknownLocations(ModuleOp moduleOp) {
  // Fix the Location info
  moduleOp.walk([&](Operation *op) {
    auto loc = op->getLoc();
    if (isa<UnknownLoc>(loc)) {
      llvm::SmallPtrSet<Operation *, 16> stopOps;
      traverseForwardUpdateUserChainIf(
          op,
          /*conditionFn*/
          [](Operation *curOp) { return false; },
          /*stopFn*/
          [](Operation *curOp) { return !isa<UnknownLoc>(curOp->getLoc()); },
          /*actionFn*/
          nullptr, stopOps);
      if (stopOps.empty()) {
        op->emitWarning() << *op << " and its users all have no location!";
      } else {
        Operation *goodOp = *stopOps.begin();
        op->setLoc(goodOp->getLoc());
      }
    }
    return WalkResult::advance();
  });
}

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonToLinalgPass(bool globalKernel, bool namedOps,
                                 bool enableNd2nzOnVector,
                                 bool enableSelectAnalysis, bool compileOn91095,
                                 const std::string &compileMode) {
  return std::make_unique<TritonToLinalgPass>(
      globalKernel, namedOps, enableNd2nzOnVector, enableSelectAnalysis,
      compileOn91095, compileMode);
}

std::unique_ptr<OperationPass<ModuleOp>> triton::createTritonToLinalgPass() {
  return std::make_unique<TritonToLinalgPass>();
}
