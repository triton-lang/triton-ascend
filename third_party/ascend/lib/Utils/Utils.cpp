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

#include "ascend/include/Utils/Utils.h"

#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <unordered_set>
#include <utility>
#include <variant>

#define DEBUG_TYPE "TritonNPU-Utils"

namespace mlir {

namespace ConverterUtils {

llvm::SmallString<128> generateUniqueFuncName(ModuleOp moduleOp,
                                              llvm::StringRef funcNameBase) {
  llvm::SmallString<128> funcName = funcNameBase;
  int uniqueId = 0;
  while (SymbolTable::lookupSymbolIn(moduleOp, funcName)) {
    funcName = funcNameBase;
    funcName += ("_" + std::to_string(uniqueId++));
  }
  return funcName;
}

std::optional<int64_t>
getLastStrideOfReinterpretCastOp(memref::ReinterpretCastOp op) {
  SmallVector<OpFoldResult> mixedStrides = op.getMixedStrides();
  if (mixedStrides.empty()) {
    op->emitError("ReinterpretCastOp has no strides");
    return std::nullopt;
  }

  OpFoldResult lastStride = mixedStrides.back();

  if (op.getStaticStrides().back() != ShapedType::kDynamic) {
    return op.getStaticStrides().back();
  } else if (isa<BlockArgument>(op.getStrides().back())) {
    auto u = op.getStrides().back();
    while (auto blkArg = dyn_cast<BlockArgument>(u)) {
      if (auto forOp = dyn_cast<scf::ForOp>(blkArg.getOwner()->getParentOp())) {
        auto prt = forOp->getOperand(3 + blkArg.getArgNumber() - 1);
        u = prt;
      } else {
        u = nullptr;
        break;
      }
    }
    if (!u)
      return std::nullopt;
    lastStride = u;
  }

  if (auto attr = lastStride.dyn_cast<Attribute>()) {
    return getConstantOfAttr(lastStride);
  } else if (auto value = lastStride.dyn_cast<Value>()) {
    auto defOp = value.getDefiningOp();
    if (auto constIndexOp = dyn_cast<arith::ConstantIndexOp>(defOp)) {
      int64_t constValue = constIndexOp.value();
      return constValue;
    } else if (auto constIntOp = dyn_cast<arith::ConstantIntOp>(defOp)) {
      int64_t constValue = constIntOp.value();
      return constValue;
    }
  }
  return std::nullopt;
}

bool isaPermutedMemRefType(MemRefType memRefType) {
  auto [ptrStrides, ptrOffsets] = memRefType.getStridesAndOffset();
  LLVM_DEBUG({
    llvm::dbgs() << "---------- [BEG] ptrStrides ----------\n";
    for (auto stride : ptrStrides)
      llvm::dbgs() << stride << " ";
    llvm::dbgs() << "\n";
    llvm::dbgs() << "---------- [END] ptrStrides ----------\n";
  });

  switch (ptrStrides.size()) {
  case 0:
    return false;
  case 1:
    return false;
  default: {
    return ptrStrides[ptrStrides.size() - 1] != 1;
  }
  }
}

Value getTransposedValue(Value source, const Location loc,
                         ConversionPatternRewriter &rewriter,
                         llvm::ArrayRef<int> order) {
  auto sourceType = cast<RankedTensorType>(source.getType());
  auto sourceRank = sourceType.getRank();

  SmallVector<int64_t> perm(order);
  SmallVector<int64_t> originalShape(sourceType.getShape());
  SmallVector<int64_t> transposedShape(sourceRank);
  for (size_t i = 0; i < sourceRank; i++) {
    transposedShape[i] = originalShape[perm[i]];
  }

  Value transposeInit = rewriter.create<tensor::EmptyOp>(
      loc, transposedShape, sourceType.getElementType());

  Value transpose =
      rewriter.create<linalg::TransposeOp>(loc, source, transposeInit, perm)
          .getResults()[0];

  return transpose;
}

SmallVector<utils::IteratorType> getNParallelLoopsAttrs(unsigned n) {
  return SmallVector<utils::IteratorType>(n, utils::IteratorType::parallel);
}

Value getScalarValue(Value operand, Location loc,
                     ConversionPatternRewriter &rewriter) {
  // Peel splat / cast / select chains down to a scalar; nullptr if non-splat
  // tensor.
  SmallVector<Operation *> ops;
  auto reconstructScalarValue = [&](Value src) {
    for (auto op = ops.rbegin(); op != ops.rend(); ++op) {
      src = mlir::TypeSwitch<Operation *, Value>(*op)
                .Case<arith::SIToFPOp>([&](Operation *op) {
                  auto resType = op->getResults()[0].getType();
                  if (auto shapedType = dyn_cast<ShapedType>(resType)) {
                    resType = shapedType.getElementType();
                  }
                  return rewriter.create<arith::SIToFPOp>(loc, resType, src);
                })
                .Case<arith::UIToFPOp>([&](Operation *op) {
                  auto resType = op->getResults()[0].getType();
                  if (auto shapedType = dyn_cast<ShapedType>(resType)) {
                    resType = shapedType.getElementType();
                  }
                  return rewriter.create<arith::UIToFPOp>(loc, resType, src);
                })
                .Case<arith::TruncFOp>([&](Operation *op) {
                  auto resType = op->getResults()[0].getType();
                  if (auto shapedType = dyn_cast<ShapedType>(resType)) {
                    resType = shapedType.getElementType();
                  }
                  return rewriter.create<arith::TruncFOp>(loc, resType, src);
                })
                .Default([](Operation *op) {
                  llvm_unreachable("unsupported op in generating ");
                  return nullptr;
                });
    }
    return src;
  };

  while (true) {
    if (!dyn_cast<ShapedType>(operand.getType())) {
      return reconstructScalarValue(operand);
    } else if (auto op = operand.getDefiningOp<arith::ConstantOp>()) {
      if (auto attr = dyn_cast<DenseElementsAttr>(op.getValue())) {
        if (!attr.isSplat())
          return nullptr;
        auto elemValue = attr.getSplatValue<Attribute>();
        auto constOp = arith::ConstantOp::materialize(
            rewriter, elemValue, attr.getElementType(), op.getLoc());
        return reconstructScalarValue(constOp.getResult());
      }
      return nullptr;
    } else if (auto op = operand.getDefiningOp<triton::SplatOp>()) {
      operand = op.getSrc();
    } else if (auto op = operand.getDefiningOp<arith::SelectOp>()) {
      // Descriptor padding: select(i1, splat_nan, splat_zero) -> scalar select.
      Value trueVal = getScalarValue(op.getTrueValue(), loc, rewriter);
      Value falseVal = getScalarValue(op.getFalseValue(), loc, rewriter);
      if (!trueVal || !falseVal)
        return nullptr;
      Value cond = op.getCondition();
      if (isa<ShapedType>(cond.getType())) {
        if (auto splat = cond.getDefiningOp<triton::SplatOp>())
          cond = splat.getSrc();
        else if (auto c = cond.getDefiningOp<arith::ConstantOp>()) {
          if (auto attr = dyn_cast<DenseElementsAttr>(c.getValue());
              attr && attr.isSplat()) {
            cond = arith::ConstantOp::materialize(
                rewriter, attr.getSplatValue<Attribute>(),
                attr.getElementType(), c.getLoc());
          } else {
            return nullptr;
          }
        } else {
          return nullptr;
        }
      }
      if (isa<ShapedType>(cond.getType()))
        return nullptr;
      Value scalarSelect = rewriter.create<arith::SelectOp>(
          loc, trueVal.getType(), cond, trueVal, falseVal);
      return reconstructScalarValue(scalarSelect);
    } else if (auto op = operand.getDefiningOp<arith::SIToFPOp>()) {
      ops.push_back(op.getOperation());
      operand = op.getIn();
    } else if (auto op = operand.getDefiningOp<arith::UIToFPOp>()) {
      ops.push_back(op.getOperation());
      operand = op.getIn();
    } else if (auto op = operand.getDefiningOp<arith::TruncFOp>()) {
      ops.push_back(op.getOperation());
      operand = op.getIn();
    } else {
      return nullptr;
    }
  }
  return nullptr;
}

memref::SubViewOp makeSubViewOp(Value src,
                                const llvm::SmallVector<OpFoldResult> &offsets,
                                const llvm::SmallVector<OpFoldResult> &sizes,
                                const Location &loc,
                                ConversionPatternRewriter &rewriter) {
  auto srcType = cast<MemRefType>(src.getType());
  SmallVector<OpFoldResult> strides(srcType.getRank(),
                                    rewriter.getIndexAttr(1));
  auto dstType =
      memref::SubViewOp::inferResultType(srcType, offsets, sizes, strides);
  return rewriter.create<memref::SubViewOp>(loc, dyn_cast<MemRefType>(dstType),
                                            src, offsets, sizes, strides);
}

tensor::ExtractSliceOp
makeExtractSliceOp(Value src, const llvm::SmallVector<OpFoldResult> &offsets,
                   const llvm::SmallVector<OpFoldResult> &sizes,
                   const Location &loc, ConversionPatternRewriter &rewriter) {
  auto srcType = cast<RankedTensorType>(src.getType());
  SmallVector<OpFoldResult> strides(srcType.getRank(),
                                    rewriter.getIndexAttr(1));
  auto dstType =
      tensor::ExtractSliceOp::inferResultType(srcType, offsets, sizes, strides);
  return rewriter.create<tensor::ExtractSliceOp>(loc, dstType, src, offsets,
                                                 sizes, strides);
}

std::optional<Operation *> getFullShapeOp(Value val,
                                          ConversionPatternRewriter &rewriter) {
  while (true) {
    if (isa<BlockArgument>(val)) {
      auto blockArg = dyn_cast<BlockArgument>(val);
      Operation *parentOp = blockArg.getOwner()->getParentOp();

      // When BlockArgument is from the scf.for loop, trace its initial value
      if (auto forOp = dyn_cast_or_null<scf::ForOp>(parentOp)) {
        auto init = forOp.getTiedLoopInit(blockArg);
        if (!init)
          return std::nullopt;
        val = init->get();
        continue;
      }

      // When BlockArgument is not scf::ForOp but FuncOp, it means that shape
      // information can no longer be tracked. In this case, std::nullopt is
      // returned, and getBoundarySizes() is called to return the current shape
      // as the boundary.
      if (isa<func::FuncOp>(parentOp)) {
        return std::nullopt;
      }

      emitWarning(val.getLoc())
          << "getFullShapeOp() only support ReinterpretCastOp, "
             "UnrealizedConversionCastOp "
             "and scf.for's block argument, but got : "
          << val << "\n";
      return std::nullopt;
    }

    Operation *defOp = val.getDefiningOp();
    if (!defOp)
      return std::nullopt;

    if (auto castOp = dyn_cast<UnrealizedConversionCastOp>(defOp)) {
      if (castOp.getInputs().size() == 1) {
        val = castOp.getInputs()[0];
        continue;
      }
      return std::nullopt;
    }

    if (!isa<BaseMemRefType>(val.getType()))
      return std::nullopt;

    if (auto reCastOp = dyn_cast<memref::ReinterpretCastOp>(defOp)) {
      if (reCastOp->hasAttr("tensor_ptr_full_shape"))
        return reCastOp;
      val = reCastOp.getSource();
      continue;
    }

    emitWarning(val.getLoc())
        << "getFullShapeOp() only support ReinterpretCastOp, "
           "UnrealizedConversionCastOp "
           "and scf.for's block argument, but got : "
        << val << "\n";
    return std::nullopt;
  }
}

SmallVector<OpFoldResult>
getBoundarySizes(llvm::ArrayRef<int32_t> boundaryCheck, Value ptr,
                 const Location &loc, ConversionPatternRewriter &rewriter) {
  if (isa<triton::PointerType>(ptr.getType())) {
    ptr = rewriter.getRemappedValue(ptr);
  }

  auto shapedType = dyn_cast_if_present<ShapedType>(ptr.getType());
  if (!shapedType) {
    LLVM_DEBUG(llvm::dbgs() << "ptr is not a ShapedType.\n";);
    return {};
  }

  if (!shapedType.hasStaticShape()) {
    LLVM_DEBUG(llvm::dbgs() << "shapedType does not have a static shape\n";);
    return {};
  }

  auto fullShapeOp = getFullShapeOp(ptr, rewriter);
  if (!fullShapeOp.has_value()) {
    // If fullShapeOp has no value, the current shape is returned as the
    // boundary.
    SmallVector<OpFoldResult> boundarySize =
        getAsIndexOpFoldResult(rewriter.getContext(), shapedType.getShape());

    return boundarySize;
  }

  SmallVector<OpFoldResult> boundarySize =
      getAsIndexOpFoldResult(rewriter.getContext(), shapedType.getShape());

  auto fullShapeReCast =
      dyn_cast<memref::ReinterpretCastOp>(fullShapeOp.value());
  if (!fullShapeReCast) {
    return getAsIndexOpFoldResult(rewriter.getContext(), shapedType.getShape());
  }

  OpFoldResult curPtrOffset;
  if (auto curReCast = ptr.getDefiningOp<memref::ReinterpretCastOp>()) {
    curPtrOffset = curReCast.getConstifiedMixedOffset();
  } else if (isa<BlockArgument>(ptr) &&
             isa<scf::ForOp>(ptr.getParentBlock()->getParentOp())) {
    // Here's to process loop state where ptr is just from loop interator.
    // Following assertion corresponds to conversion result from `rewriteFor`
    auto blockArg = dyn_cast<BlockArgument>(ptr);
    auto forOp = dyn_cast<scf::ForOp>(ptr.getParentBlock()->getParentOp());
    auto initReCastOfLoop = forOp.getTiedLoopInit(blockArg)
                                ->get()
                                .getDefiningOp<memref::ReinterpretCastOp>();
    assert(initReCastOfLoop && initReCastOfLoop.getOffsets().size() == 1);
    Value initReCastOffset = initReCastOfLoop.getOffsets()[0];

    for (OpOperand &use : initReCastOffset.getUses()) {
      if (use.getOwner() == initReCastOfLoop)
        continue;
      else if (isa<memref::ReinterpretCastOp>(use.getOwner()))
        continue;
      else if (use.getOwner() == forOp)
        curPtrOffset = OpFoldResult(forOp.getTiedLoopRegionIterArg(&use));
      else
        llvm_unreachable("Illegal interation offset after rewriteFor");
    }
  } else {
    llvm_unreachable("Unsupported state when check tensor_ptr boundary");
  }

  assert(curPtrOffset);

  OpFoldResult offsetShift = subOpFoldResult(
      curPtrOffset, fullShapeReCast.getConstifiedMixedOffset(), loc, rewriter);

  auto strides = fullShapeReCast.getConstifiedMixedStrides();
  SmallVector<int> axisOrder;
  axisOrder.reserve(shapedType.getRank());
  for (int i = 0; i < shapedType.getRank(); ++i)
    axisOrder.push_back(i);

  bool allStridesConstant = llvm::all_of(strides, [](OpFoldResult stride) {
    return getConstantIntValue(stride).has_value();
  });
  if (allStridesConstant) {
    llvm::stable_sort(axisOrder, [&strides](int lhs, int rhs) {
      return std::abs(*getConstantIntValue(strides[lhs])) >
             std::abs(*getConstantIntValue(strides[rhs]));
    });
  }

  for (int i : axisOrder) {
    OpFoldResult curStride = strides[i];
    if (llvm::find(boundaryCheck, i) != boundaryCheck.end()) {
      if (isZero(curStride)) {
        emitWarning(loc)
            << "getBoundarySizes() cannot reconstruct boundary on checked "
               "zero-stride axis "
            << i << "; keep current block size for this axis";
        continue;
      }

      OpFoldResult curOffset =
          divOpFoldResult(offsetShift, curStride, loc, rewriter);
      auto fullShape = fullShapeReCast.getConstifiedMixedSizes()[i];
      OpFoldResult curLeftSize =
          maxOpFoldResult(subOpFoldResult(fullShape, curOffset, loc, rewriter),
                          rewriter.getIndexAttr(0), loc, rewriter);

      boundarySize[i] =
          minOpFoldResult(boundarySize[i], curLeftSize, loc, rewriter);
    }

    if (!isZero(curStride)) {
      offsetShift = remOpFoldResult(offsetShift, curStride, loc, rewriter);
    }
  }

  return boundarySize;
}

static std::optional<Value> getRootPointer(Value ptr) {
  llvm::SmallPtrSet<Value, 8> visited;
  while (true) {
    if (!visited.insert(ptr).second) {
      return std::nullopt;
    }

    if (auto blockArg = dyn_cast<BlockArgument>(ptr)) {
      // A loop-carried pointer block argument is still rooted at its init
      // value unless the loop updates it through an unsupported cycle.
      Operation *parentOp = blockArg.getOwner()->getParentOp();
      if (auto whileOp = dyn_cast_or_null<scf::WhileOp>(parentOp);
          whileOp && whileOp.getAfterBody() == blockArg.getOwner()) {
        auto argNum = blockArg.getArgNumber();
        auto conditionArgs = whileOp.getConditionOp().getArgs();
        if (argNum < conditionArgs.size()) {
          ptr = conditionArgs[argNum];
          continue;
        }
      }

      if (auto loopOp = dyn_cast_or_null<LoopLikeOpInterface>(parentOp)) {
        if (OpOperand *initArgOperand = loopOp.getTiedLoopInit(blockArg)) {
          ptr = initArgOperand->get();
          continue;
        }
      }

      return ptr;
    }

    auto *defOp = ptr.getDefiningOp();
    if (!defOp) {
      return ptr;
    }

    auto nextPtr =
        llvm::TypeSwitch<Operation *, std::optional<Value>>(defOp)
            .Case<triton::AddPtrOp>(
                [](auto op) -> std::optional<Value> { return op.getPtr(); })
            .Case<triton::SplatOp>(
                [](auto op) -> std::optional<Value> { return op.getSrc(); })
            .Case<triton::BroadcastOp>(
                [](auto op) -> std::optional<Value> { return op.getSrc(); })
            .Case<triton::ExpandDimsOp>(
                [](auto op) -> std::optional<Value> { return op.getSrc(); })
            .Case<triton::MakeTensorPtrOp>(
                [](auto op) -> std::optional<Value> { return op.getBase(); })
            .Case<triton::AdvanceOp>(
                [](auto op) -> std::optional<Value> { return op.getPtr(); })
            .Case<memref::ReinterpretCastOp>(
                [](auto op) -> std::optional<Value> { return op.getSource(); })
            .Case<memref::SubViewOp>(
                [](auto op) -> std::optional<Value> { return op.getSource(); })
            .Case<memref::CastOp>(
                [](auto op) -> std::optional<Value> { return op.getSource(); })
            .Case<UnrealizedConversionCastOp>(
                [](auto op) -> std::optional<Value> {
                  if (op.getInputs().size() != 1) {
                    return std::nullopt;
                  }
                  return op.getInputs().front();
                })
            .Default([](Operation *) -> std::optional<Value> {
              return std::nullopt;
            });
    if (!nextPtr) {
      return std::nullopt;
    }
    ptr = *nextPtr;
  }
}

struct WritePointerInfo {
  bool isWrite = false;
  std::optional<Value> rootPtr;
};

static WritePointerInfo getKnownWritePointer(Operation *op) {
  return llvm::TypeSwitch<Operation *, WritePointerInfo>(op)
      .Case<triton::StoreOp>([](auto storeOp) {
        return WritePointerInfo{true, getRootPointer(storeOp.getPtr())};
      })
      .Case<triton::AtomicRMWOp>([](auto atomicOp) {
        return WritePointerInfo{true, getRootPointer(atomicOp.getPtr())};
      })
      .Case<triton::AtomicCASOp>([](auto atomicOp) {
        return WritePointerInfo{true, getRootPointer(atomicOp.getPtr())};
      })
      .Case<triton::ascend::IndirectStoreOp>([](auto storeOp) {
        return WritePointerInfo{true, getRootPointer(storeOp.getSrc())};
      })
      .Default([](Operation *) { return WritePointerInfo{}; });
}

static bool isLocalMemRef(Value value) {
  while (auto *defOp = value.getDefiningOp()) {
    if (isa<memref::AllocOp, memref::AllocaOp>(defOp)) {
      return true;
    }
    auto source =
        llvm::TypeSwitch<Operation *, Value>(defOp)
            .Case<memref::ReinterpretCastOp>(
                [](auto op) { return op.getSource(); })
            .Case<memref::SubViewOp>([](auto op) { return op.getSource(); })
            .Case<memref::CastOp>([](auto op) { return op.getSource(); })
            .Default([](Operation *) { return Value(); });
    if (!source) {
      return false;
    }
    value = source;
  }
  return false;
}

static bool mayWriteRoot(Operation *op, Value loadRootPtr) {
  auto effectOp = dyn_cast<MemoryEffectOpInterface>(op);
  if (!effectOp) {
    return !mlir::isMemoryEffectFree(op);
  }

  SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>> effects;
  effectOp.getEffects(effects);
  for (auto &effect : effects) {
    if (!isa<MemoryEffects::Write>(effect.getEffect())) {
      continue;
    }

    Value value = effect.getValue();
    if (!value) {
      return true;
    }
    if (!isa<BaseMemRefType>(value.getType())) {
      return true;
    }

    auto rootPtr = getRootPointer(value);
    if (rootPtr) {
      if (*rootPtr == loadRootPtr) {
        return true;
      }
      continue;
    }
    if (!isLocalMemRef(value)) {
      return true;
    }
  }
  return false;
}

// Keep an indirect load volatile unless its root pointer is proven to have no
// possible prior write. The analysis scans ordered predecessors in the same
// and enclosing blocks, nested writes in predecessor structured-control-flow
// ops, and loop-carried writes where a later store in the loop body may feed a
// following iteration.
bool requiresVolatileIndirectLoad(Value srcPtr, Operation *loadOp) {
  auto loadRootPtr = getRootPointer(srcPtr);
  if (!loadRootPtr) {
    return true;
  }

  auto opMayWriteRoot = [&](Operation *op) {
    // Device-side diagnostics are modeled as GlobalMemory writes in Triton,
    // but they do not write through user GM pointers and must not affect the
    // indirect-load source/root analysis.
    if (isa<triton::AssertOp, triton::PrintOp>(op)) {
      return false;
    }

    auto memRefWriteTarget = llvm::TypeSwitch<Operation *, Value>(op)
                                 .Case<memref::CopyOp>([](auto copyOp) {
                                   return copyOp.getTarget();
                                 })
                                 .Case<memref::StoreOp>([](auto storeOp) {
                                   return storeOp.getMemRef();
                                 })
                                 .Default([](Operation *) { return Value(); });
    if (memRefWriteTarget) {
      auto rootPtr = getRootPointer(memRefWriteTarget);
      if (rootPtr) {
        return *rootPtr == *loadRootPtr;
      }
      return !isLocalMemRef(memRefWriteTarget);
    }

    auto writePtr = getKnownWritePointer(op);
    if (writePtr.isWrite) {
      return !writePtr.rootPtr || *writePtr.rootPtr == *loadRootPtr;
    }

    // For structured control flow, look through regions instead of using the
    // op-level MemoryEffect summary, otherwise unrelated nested writes would
    // make this load volatile.
    if (isa<scf::IfOp>(op) || isa<LoopLikeOpInterface>(op)) {
      return false;
    }

    // Unknown side-effecting ops are conservative: they may write through an
    // alias that is no longer recoverable as a Triton root.
    return mayWriteRoot(op, *loadRootPtr);
  };

  auto nestedMayWriteRoot = [&](Operation *container) {
    bool found = false;
    container->walk<WalkOrder::PreOrder>([&](Operation *nested) {
      if (nested == container) {
        return WalkResult::advance();
      }
      if (opMayWriteRoot(nested)) {
        found = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return found;
  };

  Operation *current = loadOp;

  while (current) {
    Block *block = current->getBlock();
    if (!block) {
      return true;
    }

    // First scan operations that are ordered before the current op in this
    // block. When such an operation owns regions, its nested writes are also
    // considered ordered before this load.
    for (auto it = Block::iterator(current); it != block->begin();) {
      --it;
      Operation *op = &*it;
      if ((op->getNumRegions() > 0 && nestedMayWriteRoot(op)) ||
          opMayWriteRoot(op)) {
        return true;
      }
    }

    Operation *parentOp = block->getParentOp();
    if (!parentOp || isa<ModuleOp>(parentOp) ||
        isa<FunctionOpInterface>(parentOp)) {
      return false;
    }

    // If the load is inside a loop, a store that is textually after the load
    // may still execute before the load in a later iteration. Scan the whole
    // loop body before climbing further out.
    if (isa<LoopLikeOpInterface>(parentOp) && nestedMayWriteRoot(parentOp)) {
      return true;
    }

    current = parentOp;
  }

  return false;
}

SmallVector<int64_t> getBroadcastDims(RankedTensorType src,
                                      RankedTensorType dst) {
  SmallVector<int64_t> broadcastDims;
  auto srcShape = src.getShape();
  auto dstShape = dst.getShape();

  for (size_t i = 0; i < srcShape.size(); ++i) {
    if (dstShape[i] != srcShape[i]) {
      assert(srcShape[i] == 1 &&
             "Size of source broadcast dimension must be 1");
      broadcastDims.push_back(i);
    }
  }
  assert(!broadcastDims.empty() && "Cannot identify broadcast dimension");
  return broadcastDims;
}

// Dimensions of collapesd tensor is all unbroadcast dims
SmallVector<int64_t> getUnbroadcastDims(RankedTensorType src,
                                        RankedTensorType dst) {
  SmallVector<int64_t> unbroadcastDims;
  auto srcShape = src.getShape();
  auto dstShape = dst.getShape();

  for (size_t i = 0; i < srcShape.size(); ++i) {
    if (dstShape[i] == srcShape[i]) {
      unbroadcastDims.emplace_back(srcShape[i]);
    }
  }
  return unbroadcastDims;
}

} // namespace ConverterUtils

namespace triton {

mlir::Operation *
findFirstMatchingOperandDef(mlir::Operation *rootOp,
                            const std::function<bool(Operation *)> &condFn) {
  LLVM_DEBUG(llvm::dbgs() << "[findFirstMatchingOperandDef] Current op: "
                          << *rootOp << "\n");
  mlir::Value lhs = nullptr;
  mlir::Value rhs = nullptr;
  if (auto op = dyn_cast<triton::AddPtrOp>(rootOp)) {
    lhs = op.getPtr();
    rhs = op.getOffset();
  } else if (auto op = dyn_cast<arith::AddIOp>(rootOp)) {
    lhs = op.getLhs();
    rhs = op.getRhs();
  } else if (auto op = dyn_cast<arith::SubIOp>(rootOp)) {
    lhs = op.getLhs();
    rhs = op.getRhs();
  } else if (auto op = dyn_cast<arith::MulIOp>(rootOp)) {
    lhs = op.getLhs();
    rhs = op.getRhs();
  } else if (auto op = dyn_cast<arith::DivSIOp>(rootOp)) {
    lhs = op.getLhs();
    rhs = op.getRhs();
  } else if (auto op = dyn_cast<arith::RemSIOp>(rootOp)) {
    lhs = op.getLhs();
    rhs = op.getRhs();
  } else if (auto op = dyn_cast<triton::SplatOp>(rootOp)) {
    lhs = op.getSrc();
  } else if (auto op = dyn_cast<triton::MakeRangeOp>(rootOp)) {
  } else {
    rootOp->emitRemark("Backtracing encounters unsupported Operation");
    return nullptr;
  }
  // Backtrace operands
  if (!lhs) {
    return nullptr;
  }
  auto lhsDef = lhs.getDefiningOp();
  mlir::Operation *targetOp;
  if (lhsDef) {
    if (condFn(lhsDef)) {
      targetOp = lhsDef;
    } else {
      targetOp = findFirstMatchingOperandDef(lhsDef, condFn);
    }
    if (targetOp) {
      return targetOp;
    }
  }
  if (!rhs) {
    return nullptr;
  }
  auto rhsDef = rhs.getDefiningOp();
  if (rhsDef) {
    if (condFn(rhsDef)) {
      targetOp = rhsDef;
    } else {
      targetOp = findFirstMatchingOperandDef(rhsDef, condFn);
    }
    if (targetOp) {
      return targetOp;
    }
  }
  return nullptr;
}

void traverseBackwardUpdateOperandChainIf(
    Operation *op, std::function<bool(Operation *)> conditionFn,
    std::function<bool(Operation *)> stopFn,
    std::function<void(OpBuilder &, Operation *)> actionFn, OpBuilder &builder,
    DenseSet<Operation *> &handledOperation) {

  if (!op || handledOperation.contains(op))
    return;

  handledOperation.insert(op);

  if (stopFn(op))
    return;

  if (conditionFn(op))
    actionFn(builder, op);

  DenseSet<Value> handledOperand;

  std::function<void(Value)> handler = [&](Value operand) {
    if (handledOperand.contains(operand))
      return;
    handledOperand.insert(operand);
    if (Operation *defOp = operand.getDefiningOp()) {
      traverseBackwardUpdateOperandChainIf(defOp, conditionFn, stopFn, actionFn,
                                           builder, handledOperation);
    } else {
      auto blockArgument = cast<BlockArgument>(operand);
      auto parentOp = blockArgument.getOwner()->getParentOp();
      if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp);
          whileOp && whileOp.getAfterBody() == blockArgument.getOwner()) {
        auto argNum = blockArgument.getArgNumber();
        auto conditionArg = whileOp.getConditionOp().getArgs()[argNum];
        handler(conditionArg);
      } else if (auto loopOp = dyn_cast<LoopLikeOpInterface>(parentOp)) {
        OpOperand *initArgOperand = loopOp.getTiedLoopInit(blockArgument);
        if (!initArgOperand)
          return;
        Value initArg = initArgOperand->get();
        handler(initArg);
        Value yieldedValue =
            loopOp.getTiedLoopYieldedValue(blockArgument)->get();
        if (yieldedValue != blockArgument)
          handler(yieldedValue);
      }
    }
  };

  for (Value operand : op->getOperands()) {
    handler(operand);
  }

  if (auto loopOp = dyn_cast<LoopLikeOpInterface>(op)) {
    for (auto yieldedValue : loopOp.getYieldedValues())
      handler(yieldedValue);
  }
}

// Note: rootOp will also be processed.
void traverseBackwardUpdateOperandChainIf(
    Operation *rootOp, std::function<bool(Operation *)> conditionFn,
    std::function<bool(Operation *)> stopFn,
    std::function<void(OpBuilder &, Operation *)> actionFn) {

  OpBuilder builder(rootOp->getContext());
  DenseSet<Operation *> handledOperation;

  traverseBackwardUpdateOperandChainIf(rootOp, conditionFn, stopFn, actionFn,
                                       builder, handledOperation);
}

static void traverseForwardUpdateUserChainIfImpl(
    Operation *op, std::function<bool(Operation *)> conditionFn,
    std::function<bool(Operation *)> stopFn,
    std::function<void(OpBuilder &, Operation *)> actionFn, OpBuilder &builder,
    llvm::SmallPtrSet<Operation *, 16> &stopOps,
    DenseSet<Operation *> &handledOperations) {

  if (!op || !handledOperations.insert(op).second) {
    return;
  }

  if (stopFn(op)) {
    stopOps.insert(op);
    return;
  }

  if (conditionFn(op)) {
    actionFn(builder, op);
  }

  for (auto res : op->getResults()) {
    for (auto userOp : res.getUsers()) {
      traverseForwardUpdateUserChainIfImpl(userOp, conditionFn, stopFn,
                                           actionFn, builder, stopOps,
                                           handledOperations);
    }
  }
}

void traverseForwardUpdateUserChainIf(
    Operation *op, std::function<bool(Operation *)> conditionFn,
    std::function<bool(Operation *)> stopFn,
    std::function<void(OpBuilder &, Operation *)> actionFn, OpBuilder &builder,
    llvm::SmallPtrSet<Operation *, 16> &stopOps) {
  DenseSet<Operation *> handledOperations;
  traverseForwardUpdateUserChainIfImpl(op, conditionFn, stopFn, actionFn,
                                       builder, stopOps, handledOperations);
}

// Note: rootOp will also be processed.
void traverseForwardUpdateUserChainIf(
    Operation *rootOp, std::function<bool(Operation *)> conditionFn,
    std::function<bool(Operation *)> stopFn,
    std::function<void(OpBuilder &, Operation *)> actionFn,
    llvm::SmallPtrSet<Operation *, 16> &stopOps) {

  OpBuilder builder(rootOp->getContext());

  traverseForwardUpdateUserChainIf(rootOp, conditionFn, stopFn, actionFn,
                                   builder, stopOps);
}

scf::ForOp createNestedLoops(
    OpBuilder &builder, Location loc, unsigned currentDim, unsigned totalDims,
    ValueRange LBs, ValueRange UBs, ValueRange steps, SmallVector<Value> &ivs,
    ValueRange initArgs,
    function_ref<void(OpBuilder &, Location, SmallVector<Value> &, ValueRange)>
        bodyBuilder) {

  if (currentDim >= totalDims) {
    bodyBuilder(builder, loc, ivs, initArgs);
    return nullptr;
  }

  auto loop = builder.create<scf::ForOp>(
      loc, LBs[currentDim], UBs[currentDim], steps[currentDim], initArgs,
      [&](OpBuilder &nestedBuilder, Location nestedLoc, Value iv,
          ValueRange iterArgs) {
        ivs.push_back(iv);
        auto innerLoop = createNestedLoops(nestedBuilder, nestedLoc,
                                           currentDim + 1, totalDims, LBs, UBs,
                                           steps, ivs, iterArgs, bodyBuilder);
        if (innerLoop) {
          nestedBuilder.create<scf::YieldOp>(loc, innerLoop.getResults());
        }
      });

  return loop;
}

ModuleOp getModuleOpFromOperation(Operation *op) {
  Operation *parent = op;
  while (parent != nullptr && !isa<ModuleOp>(parent)) {
    parent = parent->getParentOp(); // 向上查找
  }
  return cast<ModuleOp>(parent); // 如果没找到会抛出异常
}

bool isTensorPtrType(Type type) {
  auto ptrType = dyn_cast<triton::PointerType>(type);
  if (!ptrType)
    return false;
  return isa<RankedTensorType>(ptrType.getPointeeType());
}

} // namespace triton

bool haveSameTypes(TypeRange lhs, TypeRange rhs) {
  return llvm::equal(lhs, rhs);
}

bool isPositionalReduceIndex(Value indexOperand, int64_t axis,
                             int64_t expectedExtent) {
  if (!indexOperand || expectedExtent <= 0) {
    return false;
  }
  auto curType = dyn_cast<RankedTensorType>(indexOperand.getType());
  if (!curType || curType.getEncoding() || axis < 0 ||
      axis >= curType.getRank() || curType.isDynamicDim(axis) ||
      curType.getDimSize(axis) != expectedExtent ||
      !isa<IntegerType>(curType.getElementType())) {
    return false;
  }

  Value cur = indexOperand;
  int64_t trackedDim = axis;
  DenseSet<Value> visited;
  while (cur && visited.insert(cur).second) {
    Operation *defOp = cur.getDefiningOp();
    if (!defOp) {
      return false;
    }
    if (auto rangeOp = dyn_cast<triton::MakeRangeOp>(defOp)) {
      return trackedDim == 0 && rangeOp.getStart() == 0 &&
             rangeOp.getEnd() == expectedExtent;
    }
    if (auto genericOp = dyn_cast<linalg::GenericOp>(defOp)) {
      if (trackedDim != 0 || !genericOp->hasAttr("tt.from_make_range")) {
        return false;
      }
      auto offsetAttr =
          genericOp->getAttrOfType<IntegerAttr>("tt.make_range_offset");
      auto sizeAttr =
          genericOp->getAttrOfType<IntegerAttr>("tt.make_range_size");
      auto outType = dyn_cast<RankedTensorType>(cur.getType());
      auto outInt =
          outType ? dyn_cast<IntegerType>(outType.getElementType()) : nullptr;
      return offsetAttr && sizeAttr && offsetAttr.getInt() == 0 &&
             sizeAttr.getInt() == expectedExtent && outType &&
             !outType.getEncoding() && outType.getRank() == 1 &&
             !outType.isDynamicDim(0) &&
             outType.getDimSize(0) == expectedExtent && outInt &&
             outInt.getWidth() == 32;
    }
    if (auto extSI = dyn_cast<arith::ExtSIOp>(defOp)) {
      auto inType = dyn_cast<RankedTensorType>(extSI.getIn().getType());
      auto inInt =
          inType ? dyn_cast<IntegerType>(inType.getElementType()) : nullptr;
      if (!inType || !inInt || inType.getEncoding() || inInt.getWidth() <= 1) {
        return false;
      }
      const unsigned inWidth = inInt.getWidth();
      if (inWidth < 64 && static_cast<uint64_t>(expectedExtent - 1) >
                              ((uint64_t{1} << (inWidth - 1)) - 1)) {
        return false;
      }
      cur = extSI.getIn();
      continue;
    }
    if (auto extUI = dyn_cast<arith::ExtUIOp>(defOp)) {
      auto inType = dyn_cast<RankedTensorType>(extUI.getIn().getType());
      auto inInt =
          inType ? dyn_cast<IntegerType>(inType.getElementType()) : nullptr;
      if (!inType || !inInt || inType.getEncoding() || inInt.getWidth() == 0) {
        return false;
      }
      const unsigned inWidth = inInt.getWidth();
      if (inWidth < 64 && static_cast<uint64_t>(expectedExtent - 1) >
                              ((uint64_t{1} << inWidth) - 1)) {
        return false;
      }
      cur = extUI.getIn();
      continue;
    }
    if (auto ttBcast = dyn_cast<triton::BroadcastOp>(defOp)) {
      auto inType = dyn_cast<RankedTensorType>(ttBcast.getSrc().getType());
      auto outType = dyn_cast<RankedTensorType>(ttBcast.getType());
      if (!inType || !outType || inType.getEncoding() ||
          inType.getRank() != outType.getRank() ||
          inType.isDynamicDim(trackedDim) ||
          inType.getDimSize(trackedDim) != expectedExtent) {
        return false;
      }
      cur = ttBcast.getSrc();
      continue;
    }
    if (auto linalgBcast = dyn_cast<linalg::BroadcastOp>(defOp)) {
      ArrayRef<int64_t> dims = linalgBcast.getDimensions();
      if (llvm::is_contained(dims, trackedDim)) {
        return false;
      }
      int64_t shift = 0;
      for (int64_t d : dims) {
        if (d < trackedDim) {
          ++shift;
        }
      }
      int64_t nextDim = trackedDim - shift;
      auto inType =
          dyn_cast<RankedTensorType>(linalgBcast.getInput().getType());
      if (!inType || inType.getEncoding() || nextDim < 0 ||
          nextDim >= inType.getRank() || inType.isDynamicDim(nextDim) ||
          inType.getDimSize(nextDim) != expectedExtent) {
        return false;
      }
      trackedDim = nextDim;
      cur = linalgBcast.getInput();
      continue;
    }
    if (auto expandDims = dyn_cast<triton::ExpandDimsOp>(defOp)) {
      int64_t expandAxis = expandDims.getAxis();
      if (expandAxis == trackedDim) {
        return false;
      }
      if (expandAxis < trackedDim) {
        --trackedDim;
      }
      cur = expandDims.getSrc();
      continue;
    }
    if (auto collapseShape = dyn_cast<tensor::CollapseShapeOp>(defOp)) {
      auto srcType = collapseShape.getSrcType();
      auto dstType = collapseShape.getResultType();
      if (!srcType || !dstType || srcType.getEncoding() ||
          dstType.getEncoding()) {
        return false;
      }
      auto reassoc = collapseShape.getReassociationIndices();
      if (trackedDim < 0 || static_cast<size_t>(trackedDim) >= reassoc.size()) {
        return false;
      }
      int64_t nextDim = -1;
      for (int64_t d : reassoc[trackedDim]) {
        if (srcType.isDynamicDim(d)) {
          return false;
        }
        int64_t dimSize = srcType.getDimSize(d);
        if (dimSize == expectedExtent && nextDim < 0) {
          nextDim = d;
        } else if (dimSize != 1) {
          return false;
        }
      }
      if (nextDim < 0) {
        return false;
      }
      trackedDim = nextDim;
      cur = collapseShape.getSrc();
      continue;
    }
    if (auto expandShape = dyn_cast<tensor::ExpandShapeOp>(defOp)) {
      auto outType = dyn_cast<RankedTensorType>(expandShape.getResultType());
      if (!outType || outType.getEncoding()) {
        return false;
      }
      auto reassoc = expandShape.getReassociationIndices();
      int64_t nextDim = -1;
      for (auto [groupIdx, group] : llvm::enumerate(reassoc)) {
        if (!llvm::is_contained(group, trackedDim)) {
          continue;
        }
        for (int64_t d : group) {
          if (d == trackedDim) {
            if (outType.isDynamicDim(d) ||
                outType.getDimSize(d) != expectedExtent) {
              return false;
            }
          } else if (outType.isDynamicDim(d) || outType.getDimSize(d) != 1) {
            return false;
          }
        }
        nextDim = static_cast<int64_t>(groupIdx);
        break;
      }
      if (nextDim < 0) {
        return false;
      }
      trackedDim = nextDim;
      cur = expandShape.getSrc();
      continue;
    }
    return false;
  }
  return false;
}

bool canUsePositionalIndexedReduce(triton::ReduceOp op, int64_t axis,
                                   ValueRange convertedOperands) {
  if (op.getNumOperands() != 2 || op.getNumResults() != 2) {
    return false;
  }
  Value valOperand =
      convertedOperands.size() == 2 ? convertedOperands[0] : op.getOperand(0);
  Value idxOperand =
      convertedOperands.size() == 2 ? convertedOperands[1] : op.getOperand(1);
  auto valType = dyn_cast<RankedTensorType>(valOperand.getType());
  auto idxType = dyn_cast<RankedTensorType>(idxOperand.getType());
  if (!valType || !idxType || valType.getEncoding() || idxType.getEncoding() ||
      valType.getShape() != idxType.getShape() || axis < 0 ||
      axis >= valType.getRank()) {
    return false;
  }
  // When only the integer extremum value is consumed (index result unused),
  // equal integers are bit-identical regardless of label tie-breaking.
  if (op.getResult()[1].use_empty() &&
      isa<IntegerType>(valType.getElementType())) {
    return true;
  }
  if (valType.isDynamicDim(axis) || valType.getDimSize(axis) <= 0) {
    return false;
  }
  const int64_t axisExtent = valType.getDimSize(axis);
  if (isPositionalReduceIndex(idxOperand, axis, axisExtent)) {
    return true;
  }
  return idxOperand != op.getOperand(1) &&
         isPositionalReduceIndex(op.getOperand(1), axis, axisExtent);
}

bool canUseBackendIndexedReduce(triton::ReduceOp op, int64_t axis,
                                ValueRange convertedOperands,
                                ReduceWithIndexParams params) {
  if (params.withIndexType == ReduceWithIndexType::None ||
      !canUsePositionalIndexedReduce(op, axis, convertedOperands)) {
    return false;
  }
  Value valOperand =
      convertedOperands.size() == 2 ? convertedOperands[0] : op.getOperand(0);
  auto valType = dyn_cast<RankedTensorType>(valOperand.getType());
  if (!valType) {
    return false;
  }
  Type valElemType = valType.getElementType();
  if (isa<IntegerType>(valElemType)) {
    // BiShengIR's hfusion.reduce_with_index <maxui/minui> crashes in downstream
    // lowering on unsigned integer source extrema (e.g. i1/i16/i32/i64),
    // whereas signed source extrema (<maxsi/minsi>) and the ordered loop
    // fallback lower cleanly. Check isUnsignedSrc (not isUnsignedIdx) so signed
    // value reductions with unsigned index tie-breaks remain eligible.
    return !params.isUnsignedSrc;
  }
  if (isa<FloatType>(valElemType)) {
    // BiShengIR's ConvertLinalgToHFusion replaces any linalg.reduce carrying
    // reduce_mode = "max_with_index" / "min_with_index" with the fixed
    // hfusion.reduce_with_index op, discarding the linalg.reduce combine body.
    // Only 1D (R) and 2D last-axis (AR) IEEE f16/bf16/f32 reductions with
    // explicit NaN-wins and left tie-breaking match BiShengIR's
    // ReduceR_With_Index / ReduceAR_With_Index NaN-wins semantics; ordered FP
    // comparisons, no-tie/right-tie FP reductions, finite-only FP8, f64, 2D
    // axis-0 (RA), and rank >= 3 reductions must preserve their exact body via
    // ordered loop lowering.
    const bool isSupportedFloatType =
        valElemType.isF16() || valElemType.isBF16() || valElemType.isF32();
    const bool isSupportedRankAndAxis =
        valType.getRank() == 1 || (valType.getRank() == 2 && axis == 1);
    return isSupportedFloatType && isSupportedRankAndAxis &&
           params.hasNaNWins && params.hasTieBreak &&
           params.tieBreakType == TieBreakType::LEFT &&
           canUseIndexedInfinityInit(valElemType, params);
  }
  return false;
}

void addReduceWithIndexAttr(ReduceWithIndexParams params,
                            ConversionPatternRewriter &rewriter,
                            linalg::ReduceOp reduceOp) {
  const StringRef reduceRef = "reduce_mode";
  const StringRef tieBreakLeftRef = "tie_break_left";
  const StringRef unsignedSrcRef = "unsigned_src";

  const StringRef tieBreakStr =
      params.tieBreakType == TieBreakType::LEFT ? "true" : "false";
  const StringRef withIndexStr =
      params.withIndexType == ReduceWithIndexType::MAX ? "max_with_index"
                                                       : "min_with_index";
  const StringRef unsignedSrcStr = params.isUnsignedSrc ? "true" : "false";

  reduceOp->setAttr(reduceRef, rewriter.getStringAttr(withIndexStr));
  reduceOp->setAttr(tieBreakLeftRef, rewriter.getStringAttr(tieBreakStr));
  reduceOp->setAttr(unsignedSrcRef, rewriter.getStringAttr(unsignedSrcStr));
}

namespace {
llvm::FailureOr<SmallVector<Value>>
collectReducedDynamicDimSizes(OpBuilder &builder, Location loc, Value operand,
                              int64_t axis, ArrayRef<int64_t> resultShape) {
  auto opType = dyn_cast<RankedTensorType>(operand.getType());
  if (!opType || axis < 0 || axis >= opType.getRank()) {
    return llvm::failure();
  }
  const bool isScalarReduce = resultShape.empty();
  if (isScalarReduce) {
    if (opType.getRank() != 1) {
      return llvm::failure();
    }
    return SmallVector<Value>{};
  }
  if (opType.getRank() <= 1 ||
      static_cast<int64_t>(resultShape.size()) != opType.getRank() - 1) {
    return llvm::failure();
  }
  SmallVector<Value> dynamicSizes;
  int64_t resDim = 0;
  for (int64_t d = 0; d < opType.getRank(); ++d) {
    if (d == axis) {
      continue;
    }
    if (opType.getDimSize(d) != resultShape[resDim++]) {
      return llvm::failure();
    }
    if (opType.isDynamicDim(d)) {
      dynamicSizes.push_back(
          builder.create<tensor::DimOp>(loc, operand, d).getResult());
    }
  }
  return dynamicSizes;
}
} // namespace

bool canUseIndexedInfinityInit(Type valueType, ReduceWithIndexParams params) {
  auto floatType = dyn_cast<FloatType>(valueType);
  if (!floatType) {
    return false;
  }
  // Finite-only FP8 formats (e.g., F8E4M3FN, F8E4M3FNUZ, F8E5M2FNUZ) turn
  // infinities into NaN, so +/-inf cannot serve as an accumulator identity.
  if (!llvm::APFloat::getInf(floatType.getFloatSemantics()).isInfinity()) {
    return false;
  }
  return params.hasTieBreak && params.hasNaNWins;
}

LogicalResult validateIndexedReduceGeometry(triton::ReduceOp op,
                                            ValueRange operands, int64_t axis,
                                            ArrayRef<int64_t> resultShape) {
  if (operands.size() != 2 || op.getNumResults() != 2) {
    return failure();
  }
  auto op0Type = dyn_cast<RankedTensorType>(operands[0].getType());
  auto op1Type = dyn_cast<RankedTensorType>(operands[1].getType());
  if (!op0Type || !op1Type || op0Type.getEncoding() || op1Type.getEncoding() ||
      op0Type.getShape() != op1Type.getShape() || axis < 0 ||
      axis >= op0Type.getRank()) {
    return failure();
  }

  SmallVector<int64_t> expectedShape;
  if (op0Type.getRank() > 1) {
    expectedShape.reserve(op0Type.getRank() - 1);
    for (int64_t d = 0; d < op0Type.getRank(); ++d) {
      if (d != axis) {
        expectedShape.push_back(op0Type.getDimSize(d));
      }
    }
  }
  if (resultShape != ArrayRef<int64_t>(expectedShape)) {
    return failure();
  }

  const RankedTensorType operandTypes[] = {op0Type, op1Type};
  for (auto [operandType, res] : llvm::zip(operandTypes, op.getResults())) {
    if (op0Type.getRank() == 1) {
      if (res.getType() != operandType.getElementType()) {
        return failure();
      }
    } else {
      auto resType = dyn_cast<RankedTensorType>(res.getType());
      if (!resType || resType.getEncoding() ||
          resType.getElementType() != operandType.getElementType() ||
          resType.getShape() != ArrayRef<int64_t>(expectedShape)) {
        return failure();
      }
    }
  }
  return success();
}

llvm::FailureOr<SmallVector<Value>>
createIndexedReduceInitTensors(OpBuilder &builder, Location loc,
                               Value sampleOperand, int64_t axis,
                               ArrayRef<int64_t> resultShape, Type valueType,
                               Type indexType, ReduceWithIndexParams params) {
  if (params.withIndexType == ReduceWithIndexType::None) {
    return llvm::failure();
  }
  auto dynamicSizesOrErr = collectReducedDynamicDimSizes(
      builder, loc, sampleOperand, axis, resultShape);
  if (failed(dynamicSizesOrErr)) {
    return llvm::failure();
  }

  TypedAttr valueAttr;
  if (isa<FloatType>(valueType)) {
    if (!canUseIndexedInfinityInit(valueType, params)) {
      return llvm::failure();
    }
    const float baseVal = (params.withIndexType == ReduceWithIndexType::MIN)
                              ? std::numeric_limits<float>::infinity()
                              : -std::numeric_limits<float>::infinity();
    valueAttr = builder.getFloatAttr(valueType, baseVal);
  } else if (auto intType = dyn_cast<IntegerType>(valueType)) {
    const unsigned bitWidth = intType.getWidth();
    const APInt baseInt =
        (params.withIndexType == ReduceWithIndexType::MIN)
            ? (params.isUnsignedSrc ? APInt::getMaxValue(bitWidth)
                                    : APInt::getSignedMaxValue(bitWidth))
            : (params.isUnsignedSrc ? APInt::getMinValue(bitWidth)
                                    : APInt::getSignedMinValue(bitWidth));
    valueAttr = builder.getIntegerAttr(intType, baseInt);
  } else {
    return llvm::failure();
  }

  auto idxIntType = dyn_cast<IntegerType>(indexType);
  if (!idxIntType) {
    return llvm::failure();
  }
  const APInt indicesInitValue =
      (params.tieBreakType == TieBreakType::RIGHT)
          ? (params.isUnsignedIdx
                 ? APInt::getMinValue(idxIntType.getWidth())
                 : APInt::getSignedMinValue(idxIntType.getWidth()))
          : (params.isUnsignedIdx
                 ? APInt::getMaxValue(idxIntType.getWidth())
                 : APInt::getSignedMaxValue(idxIntType.getWidth()));

  auto fillInit = [&](Value scalarVal) -> Value {
    Value empty = builder.create<tensor::EmptyOp>(
        loc, resultShape, scalarVal.getType(), *dynamicSizesOrErr);
    return builder
        .create<linalg::FillOp>(loc, ValueRange{scalarVal}, ValueRange{empty})
        .result();
  };
  Value valuesAccBaseVal =
      builder.create<arith::ConstantOp>(loc, valueType, valueAttr);
  Value indicesAccBaseVal = builder.create<arith::ConstantOp>(
      loc, idxIntType, builder.getIntegerAttr(idxIntType, indicesInitValue));
  return SmallVector<Value>{fillInit(valuesAccBaseVal),
                            fillInit(indicesAccBaseVal)};
}

llvm::FailureOr<SmallVector<Value>>
createFirstElementReduceInitTensors(OpBuilder &builder, Location loc,
                                    ValueRange operands, int64_t axis,
                                    ArrayRef<int64_t> resultShape) {
  if (operands.empty()) {
    return llvm::failure();
  }
  const bool isScalarReduce = resultShape.empty();
  for (Value operand : operands) {
    auto opType = dyn_cast<RankedTensorType>(operand.getType());
    if (!opType || opType.getEncoding() || axis < 0 ||
        axis >= opType.getRank() || opType.isDynamicDim(axis) ||
        opType.getDimSize(axis) <= 0) {
      return llvm::failure();
    }
    if (isScalarReduce) {
      if (opType.getRank() != 1) {
        return llvm::failure();
      }
    } else {
      if (opType.getRank() <= 1 ||
          static_cast<int64_t>(resultShape.size()) != opType.getRank() - 1) {
        return llvm::failure();
      }
      int64_t resDim = 0;
      for (int64_t d = 0; d < opType.getRank(); ++d) {
        if (d == axis) {
          continue;
        }
        if (opType.getDimSize(d) != resultShape[resDim++]) {
          return llvm::failure();
        }
      }
    }
  }

  SmallVector<Value> initTensors;
  initTensors.reserve(operands.size());
  if (isScalarReduce) {
    Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
    for (Value operand : operands) {
      auto opType = cast<RankedTensorType>(operand.getType());
      Value firstElem = builder.create<tensor::ExtractOp>(loc, operand, zero);
      auto initType = RankedTensorType::get({}, opType.getElementType());
      initTensors.push_back(
          builder.create<tensor::FromElementsOp>(loc, initType, firstElem));
    }
    return initTensors;
  }

  for (Value operand : operands) {
    auto opType = cast<RankedTensorType>(operand.getType());
    SmallVector<OpFoldResult> offsets(opType.getRank(),
                                      builder.getIndexAttr(0));
    SmallVector<OpFoldResult> strides(opType.getRank(),
                                      builder.getIndexAttr(1));
    SmallVector<OpFoldResult> sizes;
    sizes.reserve(opType.getRank());
    for (int64_t d = 0; d < opType.getRank(); ++d) {
      if (d == axis) {
        sizes.push_back(builder.getIndexAttr(1));
      } else if (opType.isDynamicDim(d)) {
        sizes.push_back(
            builder.create<tensor::DimOp>(loc, operand, d).getResult());
      } else {
        sizes.push_back(builder.getIndexAttr(opType.getDimSize(d)));
      }
    }
    auto sliceType =
        RankedTensorType::get(resultShape, opType.getElementType());
    initTensors.push_back(builder.create<tensor::ExtractSliceOp>(
        loc, sliceType, operand, offsets, sizes, strides));
  }
  return initTensors;
}

llvm::FailureOr<SmallVector<Value>>
extractUnitAxisReduceResults(OpBuilder &builder, Location loc,
                             ValueRange operands, int64_t axis,
                             ArrayRef<int64_t> resultShape) {
  if (operands.empty()) {
    return llvm::failure();
  }
  auto op0Type = dyn_cast<RankedTensorType>(operands.front().getType());
  if (!op0Type || axis < 0 || axis >= op0Type.getRank() ||
      op0Type.isDynamicDim(axis) || op0Type.getDimSize(axis) != 1) {
    return llvm::failure();
  }
  if (!resultShape.empty()) {
    return createFirstElementReduceInitTensors(builder, loc, operands, axis,
                                               resultShape);
  }
  if (op0Type.getRank() != 1) {
    return llvm::failure();
  }
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  SmallVector<Value> results;
  results.reserve(operands.size());
  for (Value operand : operands) {
    auto curType = dyn_cast<RankedTensorType>(operand.getType());
    if (!curType || curType.getEncoding() ||
        curType.getShape() != op0Type.getShape()) {
      return llvm::failure();
    }
    results.push_back(builder.create<tensor::ExtractOp>(loc, operand, zero));
  }
  return results;
}

llvm::FailureOr<SmallVector<Value>> initIndexedReduceAccumulators(
    OpBuilder &builder, Location loc, triton::ReduceOp op, ValueRange operands,
    int64_t axis, ArrayRef<int64_t> resultShape, ReduceWithIndexParams params) {
  if (failed(validateIndexedReduceGeometry(op, operands, axis, resultShape))) {
    return llvm::failure();
  }
  auto valType = cast<RankedTensorType>(operands[0].getType()).getElementType();
  auto idxType = cast<RankedTensorType>(operands[1].getType()).getElementType();
  if (params.hasTieBreak && (isa<IntegerType>(valType) ||
                             canUseIndexedInfinityInit(valType, params))) {
    return createIndexedReduceInitTensors(builder, loc, operands.front(), axis,
                                          resultShape, valType, idxType,
                                          params);
  }
  return createFirstElementReduceInitTensors(builder, loc, operands, axis,
                                             resultShape);
}

SmallVector<Value> cloneTritonReduceBodyToLinalg(Block *tritonReduceBlock,
                                                 ValueRange linalgInputs,
                                                 size_t numOperands,
                                                 OpBuilder &builder) {
  assert(tritonReduceBlock->getNumArguments() == 2 * numOperands);
  assert(linalgInputs.size() == 2 * numOperands);
  IRMapping mapping;
  // Triton combine bodies take (*acc, *cur), whereas linalg.reduce supplies
  // current input elements first and accumulator initializers second.
  mapping.map(tritonReduceBlock->getArguments().take_front(numOperands),
              linalgInputs.take_back(numOperands));
  mapping.map(tritonReduceBlock->getArguments().drop_front(numOperands),
              linalgInputs.take_front(numOperands));
  for (Operation &bodyOp : tritonReduceBlock->without_terminator()) {
    builder.clone(bodyOp, mapping);
  }
  Operation *tritonYield = tritonReduceBlock->getTerminator();
  return llvm::map_to_vector(tritonYield->getOperands(), [&](Value val) {
    return mapping.lookupOrDefault(val);
  });
}

bool hasEncodedReduceType(triton::ReduceOp op, ValueRange operands) {
  auto isEncoded = [](Type type) {
    auto tensorType = dyn_cast<RankedTensorType>(type);
    return tensorType && tensorType.getEncoding() != nullptr;
  };
  return llvm::any_of(operands,
                      [&](Value v) { return isEncoded(v.getType()); }) ||
         llvm::any_of(op.getOperandTypes(), isEncoded) ||
         llvm::any_of(op.getResultTypes(), isEncoded);
}

bool isVerifiedRank1SingletonReduce(triton::ReduceOp op, ValueRange operands) {
  if (operands.empty() || op.getNumResults() != operands.size() ||
      op.getAxis() != 0) {
    return false;
  }
  for (auto [operand, res] : llvm::zip(operands, op.getResults())) {
    auto srcType = dyn_cast<RankedTensorType>(operand.getType());
    if (!srcType || srcType.getRank() != 1 || !srcType.hasStaticShape() ||
        srcType.getShape()[0] != 1 ||
        res.getType() != srcType.getElementType()) {
      return false;
    }
  }
  return true;
}

llvm::FailureOr<ReduceWithIndexParams>
getReduceWithIndexParams(triton::ReduceOp op) {
  auto tritonReduceBlock = op.getBody();
  auto *tritonYield = tritonReduceBlock->getTerminator();
  auto yieldValues = tritonYield->getOperands();
  constexpr int yieldValuesNum = 2;
  if (yieldValues.empty()) {
    return llvm::failure();
  }
  if (yieldValues.size() != yieldValuesNum) {
    return ReduceWithIndexParams{};
  }

  // Unify signed/unsigned and int/float predicate
  enum class Predicate { Undefined = 0, lt = 1, gt = 2, eq = 3 };
  enum class Signedness { NotApplicable = 0, Signed = 1, Unsigned = 2 };
  auto unifyPredicateI =
      [](arith::CmpIPredicate p) -> std::pair<Predicate, Signedness> {
    switch (p) {
    case arith::CmpIPredicate::slt:
      return {Predicate::lt, Signedness::Signed};
    case arith::CmpIPredicate::ult:
      return {Predicate::lt, Signedness::Unsigned};
    case arith::CmpIPredicate::sgt:
      return {Predicate::gt, Signedness::Signed};
    case arith::CmpIPredicate::ugt:
      return {Predicate::gt, Signedness::Unsigned};
    case arith::CmpIPredicate::eq:
      return {Predicate::eq, Signedness::NotApplicable};
    default:
      return {Predicate::Undefined, Signedness::NotApplicable};
    }
  };
  auto unifyPredicateF =
      [](arith::CmpFPredicate p) -> std::pair<Predicate, Signedness> {
    switch (p) {
    case arith::CmpFPredicate::OLT:
      return {Predicate::lt, Signedness::NotApplicable};
    case arith::CmpFPredicate::OGT:
      return {Predicate::gt, Signedness::NotApplicable};
    case arith::CmpFPredicate::OEQ:
      return {Predicate::eq, Signedness::NotApplicable};
    default:
      return {Predicate::Undefined, Signedness::NotApplicable};
    }
  };

  // Composite predicate to pick index of min (or max) element have to be
  // written in following form: (v means value and i means index)
  // For leftmost element:
  //    (new_v == old_v and new_i < old_i) or new_v < old_v
  //    new_v < old_v or (new_v == old_v and new_i < old_i)
  //    new_v < old_v // python3.11 ttir
  //    (new_v == old_v and new_i < old_i) or new_v > old_v
  //    new_v > old_v or (new_v == old_v and new_i < old_i)
  //    new_v > old_v // python3.11 ttir
  // For rightmost element:
  //    (new_v == old_v and new_i > old_i) or new_v < old_v
  //    new_v < old_v or (new_v == old_v and new_i > old_i)
  //    (new_v == old_v and new_i > old_i) or new_v > old_v
  //    new_v > old_v or (new_v == old_v and new_i > old_i)

  if (tritonReduceBlock->getNumArguments() != 4) {
    return ReduceWithIndexParams{};
  }
  Value currValue = tritonReduceBlock->getArgument(0);
  Value currIndex = tritonReduceBlock->getArgument(1);
  Value reduceValue = tritonReduceBlock->getArgument(2);
  Value reduceIndex = tritonReduceBlock->getArgument(3);

  // Indexed reductions track positions with integer indices (at least 8 bits
  // wide) so paired float payloads cannot be misclassified as indices.
  auto currIdxIntType = dyn_cast<IntegerType>(currIndex.getType());
  if (!currIdxIntType || currIdxIntType.getWidth() < 8 ||
      currIndex.getType() != reduceIndex.getType()) {
    return ReduceWithIndexParams{};
  }

  auto valSelect = yieldValues[0].getDefiningOp<arith::SelectOp>();
  auto idxSelect = yieldValues[1].getDefiningOp<arith::SelectOp>();
  if (!valSelect || !idxSelect ||
      valSelect.getCondition() != idxSelect.getCondition()) {
    return ReduceWithIndexParams{};
  }

  bool selectCurrWhenTrue = false;
  if (valSelect.getTrueValue() == currValue &&
      valSelect.getFalseValue() == reduceValue &&
      idxSelect.getTrueValue() == currIndex &&
      idxSelect.getFalseValue() == reduceIndex) {
    selectCurrWhenTrue = true;
  } else if (valSelect.getTrueValue() == reduceValue &&
             valSelect.getFalseValue() == currValue &&
             idxSelect.getTrueValue() == reduceIndex &&
             idxSelect.getFalseValue() == currIndex) {
    selectCurrWhenTrue = false;
  } else {
    return ReduceWithIndexParams{};
  }

  auto flipOrder = [](Predicate p) -> Predicate {
    if (p == Predicate::lt)
      return Predicate::gt;
    if (p == Predicate::gt)
      return Predicate::lt;
    return p;
  };
  auto matchCmp = [&](Operation *opPtr, Value expectedCurr,
                      Value expectedReduce, Predicate &pred,
                      Signedness &sign) -> bool {
    if (!opPtr)
      return false;
    Value lhs;
    Value rhs;
    Predicate tmpPred = Predicate::Undefined;
    Signedness tmpSign = Signedness::NotApplicable;
    if (auto cmpiOp = dyn_cast<arith::CmpIOp>(opPtr)) {
      std::tie(tmpPred, tmpSign) = unifyPredicateI(cmpiOp.getPredicate());
      lhs = cmpiOp.getLhs();
      rhs = cmpiOp.getRhs();
    } else if (auto cmpfOp = dyn_cast<arith::CmpFOp>(opPtr)) {
      std::tie(tmpPred, tmpSign) = unifyPredicateF(cmpfOp.getPredicate());
      lhs = cmpfOp.getLhs();
      rhs = cmpfOp.getRhs();
    } else {
      return false;
    }
    if (tmpPred == Predicate::Undefined)
      return false;
    const bool direct = (lhs == expectedCurr && rhs == expectedReduce);
    const bool swapped = (lhs == expectedReduce && rhs == expectedCurr);
    if (!direct && !swapped)
      return false;
    if (swapped)
      tmpPred = flipOrder(tmpPred);
    if (!selectCurrWhenTrue)
      tmpPred = flipOrder(tmpPred);
    pred = tmpPred;
    sign = tmpSign;
    return true;
  };

  auto matchCommutativeAnd = [&](Value v, auto &&matchA, auto &&matchB,
                                 SmallVectorImpl<Operation *> &ops) -> bool {
    auto andOp = v.getDefiningOp<arith::AndIOp>();
    if (!andOp)
      return false;
    for (int order = 0; order < 2; ++order) {
      Value first = order == 0 ? andOp.getLhs() : andOp.getRhs();
      Value second = order == 0 ? andOp.getRhs() : andOp.getLhs();
      SmallVector<Operation *, 8> subOps;
      if (matchA(first, subOps) && matchB(second, subOps)) {
        ops.push_back(andOp);
        ops.append(subOps.begin(), subOps.end());
        return true;
      }
    }
    return false;
  };

  auto matchNaNCheck = [](Value v, Value expectedArg,
                          SmallVectorImpl<Operation *> &ops) -> bool {
    if (!isa<FloatType>(expectedArg.getType()))
      return false;
    auto cmpfOp = v.getDefiningOp<arith::CmpFOp>();
    if (!cmpfOp)
      return false;
    auto pred = cmpfOp.getPredicate();
    if (pred != arith::CmpFPredicate::UNE &&
        pred != arith::CmpFPredicate::UNO) {
      return false;
    }
    if (cmpfOp.getLhs() != expectedArg || cmpfOp.getRhs() != expectedArg)
      return false;
    ops.push_back(cmpfOp);
    return true;
  };

  auto matchNotNaNCheck = [&](Value v, Value expectedArg,
                              SmallVectorImpl<Operation *> &ops) -> bool {
    if (!isa<FloatType>(expectedArg.getType()))
      return false;
    if (auto cmpfOp = v.getDefiningOp<arith::CmpFOp>()) {
      auto pred = cmpfOp.getPredicate();
      if ((pred == arith::CmpFPredicate::OEQ ||
           pred == arith::CmpFPredicate::ORD) &&
          cmpfOp.getLhs() == expectedArg && cmpfOp.getRhs() == expectedArg) {
        ops.push_back(cmpfOp);
        return true;
      }
      return false;
    }
    auto xorOp = v.getDefiningOp<arith::XOrIOp>();
    if (!xorOp)
      return false;
    for (int order = 0; order < 2; ++order) {
      Value candidate = order == 0 ? xorOp.getLhs() : xorOp.getRhs();
      Value mask = order == 0 ? xorOp.getRhs() : xorOp.getLhs();
      auto cstOp = mask.getDefiningOp<arith::ConstantOp>();
      auto intAttr =
          cstOp ? dyn_cast<IntegerAttr>(cstOp.getValue()) : IntegerAttr{};
      if (!intAttr || intAttr.getValue().getBitWidth() != 1 ||
          !intAttr.getValue().isOne()) {
        continue;
      }
      SmallVector<Operation *, 2> nanOps;
      if (matchNaNCheck(candidate, expectedArg, nanOps)) {
        ops.push_back(xorOp);
        ops.push_back(cstOp);
        ops.append(nanOps.begin(), nanOps.end());
        return true;
      }
    }
    return false;
  };

  Value nanWinnerArg = selectCurrWhenTrue ? currValue : reduceValue;
  Value nanLoserArg = selectCurrWhenTrue ? reduceValue : currValue;

  auto matchValueArm = [&](Value v, Predicate &valPred, Signedness &valSign,
                           bool &valHasNaNWins,
                           SmallVectorImpl<Operation *> &ops) -> bool {
    Predicate tmpPred = Predicate::Undefined;
    Signedness tmpSign = Signedness::NotApplicable;
    if (matchCmp(v.getDefiningOp(), currValue, reduceValue, tmpPred, tmpSign) &&
        (tmpPred == Predicate::lt || tmpPred == Predicate::gt)) {
      valPred = tmpPred;
      valSign = tmpSign;
      valHasNaNWins = false;
      ops.push_back(v.getDefiningOp());
      return true;
    }
    auto orOp = v.getDefiningOp<arith::OrIOp>();
    if (!orOp)
      return false;
    auto checkWin = [&](Value w, SmallVectorImpl<Operation *> &subOps) {
      return matchNaNCheck(w, nanWinnerArg, subOps);
    };
    auto checkLose = [&](Value l, SmallVectorImpl<Operation *> &subOps) {
      return matchNotNaNCheck(l, nanLoserArg, subOps);
    };
    for (int order = 0; order < 2; ++order) {
      Value cmpArm = order == 0 ? orOp.getLhs() : orOp.getRhs();
      Value nanArm = order == 0 ? orOp.getRhs() : orOp.getLhs();
      SmallVector<Operation *, 6> nanOps;
      if (matchCmp(cmpArm.getDefiningOp(), currValue, reduceValue, tmpPred,
                   tmpSign) &&
          (tmpPred == Predicate::lt || tmpPred == Predicate::gt) &&
          matchCommutativeAnd(nanArm, checkWin, checkLose, nanOps)) {
        valPred = tmpPred;
        valSign = tmpSign;
        valHasNaNWins = true;
        ops.push_back(orOp);
        ops.push_back(cmpArm.getDefiningOp());
        ops.append(nanOps.begin(), nanOps.end());
        return true;
      }
    }
    return false;
  };

  auto matchEqArm = [&](Value v, bool &eqHasNaN,
                        SmallVectorImpl<Operation *> &ops) -> bool {
    Predicate eqPred = Predicate::Undefined;
    Signedness tmpSign = Signedness::NotApplicable;
    if (matchCmp(v.getDefiningOp(), currValue, reduceValue, eqPred, tmpSign) &&
        eqPred == Predicate::eq) {
      eqHasNaN = false;
      ops.push_back(v.getDefiningOp());
      return true;
    }
    auto orOp = v.getDefiningOp<arith::OrIOp>();
    if (!orOp)
      return false;
    auto checkCurrNan = [&](Value c, SmallVectorImpl<Operation *> &subOps) {
      return matchNaNCheck(c, currValue, subOps);
    };
    auto checkRedNan = [&](Value r, SmallVectorImpl<Operation *> &subOps) {
      return matchNaNCheck(r, reduceValue, subOps);
    };
    for (int order = 0; order < 2; ++order) {
      Value cmpArm = order == 0 ? orOp.getLhs() : orOp.getRhs();
      Value nanArm = order == 0 ? orOp.getRhs() : orOp.getLhs();
      SmallVector<Operation *, 4> nanOps;
      if (matchCmp(cmpArm.getDefiningOp(), currValue, reduceValue, eqPred,
                   tmpSign) &&
          eqPred == Predicate::eq &&
          matchCommutativeAnd(nanArm, checkCurrNan, checkRedNan, nanOps)) {
        eqHasNaN = true;
        ops.push_back(orOp);
        ops.push_back(cmpArm.getDefiningOp());
        ops.append(nanOps.begin(), nanOps.end());
        return true;
      }
    }
    return false;
  };

  auto matchTieBreak = [&](Value v, Predicate &idxPred, Signedness &idxSign,
                           bool &eqHasNaN,
                           SmallVectorImpl<Operation *> &ops) -> bool {
    Predicate tmpIdxPred = Predicate::Undefined;
    Signedness matchedIdxSign = Signedness::NotApplicable;
    bool tmpEqHasNaN = false;
    auto checkEq = [&](Value eqVal, SmallVectorImpl<Operation *> &subOps) {
      return matchEqArm(eqVal, tmpEqHasNaN, subOps);
    };
    auto checkIdx = [&](Value idxVal, SmallVectorImpl<Operation *> &subOps) {
      Operation *idxOp = idxVal.getDefiningOp();
      Signedness tmpIdxSign = Signedness::NotApplicable;
      if (!isa_and_nonnull<arith::CmpIOp>(idxOp) ||
          !matchCmp(idxOp, currIndex, reduceIndex, tmpIdxPred, tmpIdxSign) ||
          (tmpIdxPred != Predicate::lt && tmpIdxPred != Predicate::gt)) {
        return false;
      }
      matchedIdxSign = tmpIdxSign;
      subOps.push_back(idxOp);
      return true;
    };
    if (!matchCommutativeAnd(v, checkEq, checkIdx, ops))
      return false;
    idxPred = tmpIdxPred;
    idxSign = matchedIdxSign;
    eqHasNaN = tmpEqHasNaN;
    return true;
  };

  Value cond = valSelect.getCondition();
  llvm::SmallPtrSet<Operation *, 16> matchedOps;
  matchedOps.insert(valSelect);
  matchedOps.insert(idxSelect);

  Predicate valPred = Predicate::Undefined;
  Signedness valSign = Signedness::NotApplicable;
  Predicate idxPred = Predicate::Undefined;
  Signedness idxSign = Signedness::NotApplicable;
  bool valHasNaNWins = false;
  bool eqHasNaN = false;
  bool hasTieBreak = false;
  bool matched = false;

  SmallVector<Operation *, 8> valOps;
  if (matchValueArm(cond, valPred, valSign, valHasNaNWins, valOps)) {
    for (Operation *valOp : valOps)
      matchedOps.insert(valOp);
    matched = true;
  } else if (auto orOp = cond.getDefiningOp<arith::OrIOp>()) {
    for (int order = 0; order < 2; ++order) {
      Value valArm = order == 0 ? orOp.getLhs() : orOp.getRhs();
      Value tieArm = order == 0 ? orOp.getRhs() : orOp.getLhs();
      Predicate tmpValPred = Predicate::Undefined;
      Signedness tmpValSign = Signedness::NotApplicable;
      Predicate tmpIdxPred = Predicate::Undefined;
      Signedness tmpIdxSign = Signedness::NotApplicable;
      bool tmpValHasNaN = false;
      bool tmpEqHasNaN = false;
      SmallVector<Operation *, 8> armValOps;
      SmallVector<Operation *, 12> tieOps;
      if (matchValueArm(valArm, tmpValPred, tmpValSign, tmpValHasNaN,
                        armValOps) &&
          matchTieBreak(tieArm, tmpIdxPred, tmpIdxSign, tmpEqHasNaN, tieOps)) {
        valPred = tmpValPred;
        valSign = tmpValSign;
        idxPred = tmpIdxPred;
        idxSign = tmpIdxSign;
        valHasNaNWins = tmpValHasNaN;
        eqHasNaN = tmpEqHasNaN;
        hasTieBreak = true;
        matchedOps.insert(orOp);
        for (Operation *valOp : armValOps)
          matchedOps.insert(valOp);
        for (Operation *tieOp : tieOps)
          matchedOps.insert(tieOp);
        matched = true;
        break;
      }
    }
  }

  if (!matched) {
    return ReduceWithIndexParams{};
  }
  for (Operation &bodyOp : tritonReduceBlock->without_terminator()) {
    if (!matchedOps.contains(&bodyOp)) {
      return ReduceWithIndexParams{};
    }
  }

  const ReduceWithIndexType withIndexType = (valPred == Predicate::lt)
                                                ? ReduceWithIndexType::MIN
                                                : ReduceWithIndexType::MAX;
  // Without an explicit index tie-breaker, equality makes the strict value
  // comparison false and picks the select's false arm. Under Triton's
  // combine_fn(*acc, *cur) convention, currValue/currIndex are the accumulator
  // (leftmost/earlier) and reduceValue/reduceIndex are the incoming element
  // (rightmost/later), so selectCurrWhenTrue selects incoming on ties (RIGHT),
  // whereas !selectCurrWhenTrue retains the accumulator on ties (LEFT).
  const TieBreakType tieBreakType =
      hasTieBreak
          ? ((idxPred == Predicate::gt) ? TieBreakType::RIGHT
                                        : TieBreakType::LEFT)
          : (selectCurrWhenTrue ? TieBreakType::RIGHT : TieBreakType::LEFT);
  const bool isUnsignedSrc =
      isa<IntegerType>(currValue.getType()) && valSign == Signedness::Unsigned;
  const bool isUnsignedIdx = hasTieBreak && idxSign == Signedness::Unsigned;
  const bool hasNaNWins = valHasNaNWins && (!hasTieBreak || eqHasNaN);
  return ReduceWithIndexParams{.withIndexType = withIndexType,
                               .tieBreakType = tieBreakType,
                               .isUnsignedSrc = isUnsignedSrc,
                               .isUnsignedIdx = isUnsignedIdx,
                               .hasTieBreak = hasTieBreak,
                               .hasNaNWins = hasNaNWins};
}

// Specialize the Typeless Value (Zero, Min, Max) into a mlir TypedAttr
FailureOr<TypedAttr> specializeTypelessValueToAttr(TypelessValue value,
                                                   Type type, OpBuilder &b) {
  mlir::Type f16Ty = Float16Type::get(b.getContext());
  mlir::Type bf16Ty = BFloat16Type::get(b.getContext());
  mlir::Type f32Ty = Float32Type::get(b.getContext());
  mlir::Type i8TySL = IntegerType::get(
      b.getContext(), 8, IntegerType::SignednessSemantics::Signless);
  mlir::Type i8TyS = IntegerType::get(b.getContext(), 8,
                                      IntegerType::SignednessSemantics::Signed);
  mlir::Type i8TyU = IntegerType::get(
      b.getContext(), 8, IntegerType::SignednessSemantics::Unsigned);
  mlir::Type i16TySL = IntegerType::get(
      b.getContext(), 16, IntegerType::SignednessSemantics::Signless);
  mlir::Type i16TyS = IntegerType::get(
      b.getContext(), 16, IntegerType::SignednessSemantics::Signed);
  mlir::Type i16TyU = IntegerType::get(
      b.getContext(), 16, IntegerType::SignednessSemantics::Unsigned);
  mlir::Type i32TySL = IntegerType::get(
      b.getContext(), 32, IntegerType::SignednessSemantics::Signless);
  mlir::Type i32TyS = IntegerType::get(
      b.getContext(), 32, IntegerType::SignednessSemantics::Signed);
  mlir::Type i32TyU = IntegerType::get(
      b.getContext(), 32, IntegerType::SignednessSemantics::Unsigned);
  mlir::Type i64TySL = IntegerType::get(
      b.getContext(), 64, IntegerType::SignednessSemantics::Signless);
  mlir::Type i64TyS = IntegerType::get(
      b.getContext(), 64, IntegerType::SignednessSemantics::Signed);
  mlir::Type i64TyU = IntegerType::get(
      b.getContext(), 64, IntegerType::SignednessSemantics::Unsigned);
  llvm::APFloat halfZero = llvm::APFloat::getZero(llvm::APFloat::IEEEhalf());
  llvm::APFloat halfOne(llvm::APFloat::IEEEhalf(), 1);
  llvm::APFloat halfMax = llvm::APFloat::getInf(llvm::APFloat::IEEEhalf());
  llvm::APFloat halfMin =
      llvm::APFloat::getInf(llvm::APFloat::IEEEhalf(), true);
  llvm::APFloat bfloatZero = llvm::APFloat::getZero(llvm::APFloat::BFloat());
  llvm::APFloat bfloatOne(llvm::APFloat::BFloat(), 1);
  llvm::APFloat bfloatMax = llvm::APFloat::getInf(llvm::APFloat::BFloat());
  llvm::APFloat bfloatMin =
      llvm::APFloat::getInf(llvm::APFloat::BFloat(), true);
  llvm::APFloat floatZero = llvm::APFloat::getZero(llvm::APFloat::IEEEsingle());
  llvm::APFloat floatOne(llvm::APFloat::IEEEsingle(), 1);
  llvm::APFloat floatMax = llvm::APFloat::getInf(llvm::APFloat::IEEEsingle());
  llvm::APFloat floatMin =
      llvm::APFloat::getInf(llvm::APFloat::IEEEsingle(), true);
  auto toPtr = [](mlir::Type ty) { return ty.getAsOpaquePointer(); };

  std::map<std::pair<TypelessValue, const void *>,
           std::variant<llvm::APInt, llvm::APFloat>>
      initMap = {
          {{TypelessValue::Zero, toPtr(f16Ty)}, halfZero},
          {{TypelessValue::Zero, toPtr(bf16Ty)}, bfloatZero},
          {{TypelessValue::Zero, toPtr(f32Ty)}, floatZero},
          {{TypelessValue::Zero, toPtr(i8TySL)}, llvm::APInt(8, 0, true)},
          {{TypelessValue::Zero, toPtr(i8TyS)}, llvm::APInt(8, 0, true)},
          {{TypelessValue::Zero, toPtr(i8TyU)}, llvm::APInt(8, 0, false)},
          {{TypelessValue::Zero, toPtr(i16TySL)}, llvm::APInt(16, 0, true)},
          {{TypelessValue::Zero, toPtr(i16TyS)}, llvm::APInt(16, 0, true)},
          {{TypelessValue::Zero, toPtr(i16TyU)}, llvm::APInt(16, 0, false)},
          {{TypelessValue::Zero, toPtr(i32TySL)}, llvm::APInt(32, 0, true)},
          {{TypelessValue::Zero, toPtr(i32TyS)}, llvm::APInt(32, 0, true)},
          {{TypelessValue::Zero, toPtr(i32TyU)}, llvm::APInt(32, 0, false)},
          {{TypelessValue::Zero, toPtr(i64TySL)}, llvm::APInt(64, 0, true)},
          {{TypelessValue::Zero, toPtr(i64TyS)}, llvm::APInt(64, 0, true)},
          {{TypelessValue::Zero, toPtr(i64TyU)}, llvm::APInt(64, 0, false)},
          {{TypelessValue::Min, toPtr(f16Ty)}, halfMin},
          {{TypelessValue::Min, toPtr(bf16Ty)}, bfloatMin},
          {{TypelessValue::Min, toPtr(f32Ty)}, floatMin},
          {{TypelessValue::Min, toPtr(i8TySL)}, llvm::APInt(8, -128, true)},
          {{TypelessValue::Min, toPtr(i8TyS)}, llvm::APInt(8, -128, true)},
          {{TypelessValue::Min, toPtr(i8TyU)}, llvm::APInt(8, 0, false)},
          {{TypelessValue::Min, toPtr(i16TySL)}, llvm::APInt(16, -32768, true)},
          {{TypelessValue::Min, toPtr(i16TyS)}, llvm::APInt(16, -32768, true)},
          {{TypelessValue::Min, toPtr(i16TyU)}, llvm::APInt(16, 0, false)},
          {{TypelessValue::Min, toPtr(i32TySL)},
           llvm::APInt(32, std::numeric_limits<int32_t>::min(), true)},
          {{TypelessValue::Min, toPtr(i32TyS)},
           llvm::APInt(32, std::numeric_limits<int32_t>::min(), true)},
          {{TypelessValue::Min, toPtr(i32TyU)}, llvm::APInt(32, 0, false)},
          {{TypelessValue::Min, toPtr(i64TySL)},
           llvm::APInt(64, std::numeric_limits<int64_t>::min(), true)},
          {{TypelessValue::Min, toPtr(i64TyS)},
           llvm::APInt(64, std::numeric_limits<int64_t>::min(), true)},
          {{TypelessValue::Min, toPtr(i64TyU)}, llvm::APInt(64, 0, false)},
          {{TypelessValue::Max, toPtr(f16Ty)}, halfMax},
          {{TypelessValue::Max, toPtr(bf16Ty)}, bfloatMax},
          {{TypelessValue::Max, toPtr(f32Ty)}, floatMax},
          {{TypelessValue::Max, toPtr(i8TySL)}, llvm::APInt(8, 127, true)},
          {{TypelessValue::Max, toPtr(i8TyS)}, llvm::APInt(8, 127, true)},
          {{TypelessValue::Max, toPtr(i8TyU)}, llvm::APInt::getAllOnes(8)},
          {{TypelessValue::Max, toPtr(i16TySL)}, llvm::APInt(16, 32767, true)},
          {{TypelessValue::Max, toPtr(i16TyS)}, llvm::APInt(16, 32767, true)},
          {{TypelessValue::Max, toPtr(i16TyU)}, llvm::APInt::getAllOnes(16)},
          {{TypelessValue::Max, toPtr(i32TySL)},
           llvm::APInt(32, std::numeric_limits<int32_t>::max(), true)},
          {{TypelessValue::Max, toPtr(i32TyS)},
           llvm::APInt(32, std::numeric_limits<int32_t>::max(), true)},
          {{TypelessValue::Max, toPtr(i32TyU)}, llvm::APInt::getAllOnes(32)},
          {{TypelessValue::Max, toPtr(i64TySL)},
           llvm::APInt(64, std::numeric_limits<int64_t>::max(), true)},
          {{TypelessValue::Max, toPtr(i64TyS)},
           llvm::APInt(64, std::numeric_limits<int64_t>::max(), true)},
          {{TypelessValue::Max, toPtr(i64TyU)}, llvm::APInt::getAllOnes(64)},
      };

  std::pair<TypelessValue, const void *> key =
      std::make_pair(value, toPtr(type));
  if (initMap.find(key) == initMap.end())
    return failure();
  if (auto intType = dyn_cast<IntegerType>(type))
    return success(
        IntegerAttr::get(intType, std::get<llvm::APInt>(initMap.at(key))));
  if (isa<Float16Type>(type))
    return success(
        FloatAttr::get(f16Ty, std::get<llvm::APFloat>(initMap.at(key))));
  if (isa<BFloat16Type>(type))
    return success(
        FloatAttr::get(bf16Ty, std::get<llvm::APFloat>(initMap.at(key))));
  if (isa<Float32Type>(type))
    return success(
        FloatAttr::get(f32Ty, std::get<llvm::APFloat>(initMap.at(key))));
  return failure();
}

// Specialize the Typeless Value (Zero, Min, Max) into a mlir constant value
FailureOr<Value> specializeTypelessValueToConstant(TypelessValue value,
                                                   Type type, Location loc,
                                                   OpBuilder &b) {
  std::function<mlir::Type(mlir::Type)> getElemType = [&](mlir::Type ty) {
    if (auto ptrType = dyn_cast<triton::PointerType>(getElementTypeOrSelf(ty)))
      return getElemType(ptrType.getPointeeType());
    if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(ty))
      return getElemType(tensorType.getElementType());
    return ty;
  };

  if (value == TypelessValue::Undefined)
    return failure();
  if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
    auto elemType = getElemType(tensorType);
    FailureOr<TypedAttr> typedAttr =
        specializeTypelessValueToAttr(value, elemType, b);
    if (failed(typedAttr))
      return failure();
    auto otherTensorType =
        RankedTensorType::get(tensorType.getShape(), elemType);
    auto denseAttr = DenseElementsAttr::get(otherTensorType, *typedAttr);
    return b.create<mlir::arith::ConstantOp>(loc, denseAttr).getResult();
  }
  if (mlir::isa<mlir::FloatType>(type) || mlir::isa<mlir::IntegerType>(type)) {
    FailureOr<TypedAttr> typedAttr =
        specializeTypelessValueToAttr(value, type, b);
    if (failed(typedAttr))
      return failure();
    return b.create<mlir::arith::ConstantOp>(loc, *typedAttr).getResult();
  }
  return failure();
}

bool checkStructureAnnotated(Operation *op, RewriterBase &rewriter) {
  return llvm::any_of(op->getUsers(), [&rewriter](Operation *user) {
    auto annotationOp = dyn_cast<annotation::MarkOp>(user);
    if (annotationOp &&
        annotationOp->hasAttr(ConverterUtils::continuousAttrName)) {
      rewriter.eraseOp(annotationOp);
      return true;
    }
    return false;
  });
}

bool isDistributedTypeCustomOp(Operation *op) {
  return op->hasAttr("hivm.is_distributed") &&
         (llvm::isa<hivm::CustomOp>(op) || llvm::isa<hivm::CustomMacroOp>(op));
}
} // namespace mlir
