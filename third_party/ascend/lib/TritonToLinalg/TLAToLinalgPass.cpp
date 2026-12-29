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

#include "ascend/include/TritonToLinalg/TLAToLinalgPass.h"

#include "ascend/include/TritonMemoryAccess/OpFoldResultUtils.h"
#include "ascend/include/TritonToLinalg/LoadStoreConverter.h"
#include "ascend/include/TritonToLinalg/MemoryPointer.h"
#include "ascend/include/TritonToLinalg/TritonOpConverter.h"
#include "ascend/include/Utils/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace {

// Assign slots after inlining. Each helper invocation has its own allocations,
// while whole-buffer reinterprets share the address of their source.
static LogicalResult lowerTlaSsbuf(triton::FuncOp kernel) {
  constexpr int64_t maxBytes = 3 * 1024;
  int64_t offset = 0;
  DenseMap<Value, Value> addresses;
  auto lowerOp = [&](Operation *op) -> WalkResult {
    if (!isa<memref::AllocOp, UnrealizedConversionCastOp>(op) ||
        op->getNumResults() != 1)
      return WalkResult::advance();

    auto type = dyn_cast<MemRefType>(op->getResult(0).getType());
    if (!type ||
        hivm::getOptionalHIVMAddressSpace(type) != hivm::AddressSpace::SSBUF)
      return WalkResult::advance();

    OpBuilder builder(op);
    Value address;
    if (isa<memref::AllocOp>(op)) {
      int64_t bytes = type.getElementTypeBitWidth() / 8;
      for (int64_t dim : type.getShape()) {
        if (dim <= 0 || bytes > (maxBytes - offset) / dim)
          return op->emitError("SSBUF allocation exceeds capacity");
        bytes *= dim;
      }
      address = builder.create<arith::ConstantIntOp>(op->getLoc(), offset, 64);
      offset += llvm::alignTo(bytes, 32);
    } else {
      if (op->getNumOperands() != 1)
        return WalkResult::advance();
      address = addresses.lookup(op->getOperand(0));
      if (!address)
        return op->emitError("reinterpret requires a whole SSBUF allocation");
    }
    auto ptr = builder.create<hivm::PointerCastOp>(op->getLoc(), type, address);
    addresses[ptr.getResult()] = address;
    op->getResult(0).replaceAllUsesWith(ptr.getResult());
    op->erase();
    return WalkResult::skip();
  };
  return failure(kernel.walk<WalkOrder::PreOrder>(lowerOp).wasInterrupted());
}

static MemRefType getPointerMemRef(triton::PointerType pointer,
                                   ArrayRef<int64_t> shape) {
  Type elementType = pointer.getPointeeType();
  if (isa<triton::PointerType, ShapedType>(elementType))
    return {};
  // Match convertPointerType in the generic adapter: boolean pointers
  // use a byte-sized backing memref in the kernel ABI.
  if (elementType.isInteger(1))
    elementType = IntegerType::get(pointer.getContext(), 8);
  return MemRefType::get(shape, elementType);
}

static bool isTLASimtScope(scope::ScopeOp scopeOp) {
  auto mode = scopeOp->getAttrOfType<hivm::VFModeAttr>("hivm.vf_mode");
  auto vectorMode = scopeOp->getAttrOfType<StringAttr>("vector_mode");
  return mode && mode.getValue() == hivm::VFMode::SIMT && vectorMode &&
         vectorMode.getValue() == "simt";
}

static scope::ScopeOp getTLASimtScope(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp())
    if (auto scopeOp = dyn_cast<scope::ScopeOp>(parent))
      if (isTLASimtScope(scopeOp))
        return scopeOp;
  return {};
}

// Signature conversion and explicit Buffer access both use pointer bridges.
// Localize the bridges consumed by a SIMT VF so outlining captures memrefs
// rather than pointers. Other conversion casts belong to their own lowering.
static LogicalResult localizeSimtPointerBridges(ModuleOp module) {
  SmallVector<UnrealizedConversionCastOp> bridges;
  WalkResult collected = module.walk([&](UnrealizedConversionCastOp bridge) {
    if (getTLASimtScope(bridge))
      return WalkResult::advance();
    if (bridge.getInputs().size() != 1 || bridge.getNumResults() != 1 ||
        !isa<MemRefType>(bridge.getInputs().front().getType()) ||
        !isa<triton::PointerType>(bridge.getResult(0).getType()))
      return WalkResult::advance();
    if (llvm::none_of(bridge.getResult(0).getUsers(), [](Operation *user) {
          return getTLASimtScope(user) != nullptr;
        }))
      return WalkResult::advance();
    auto memref = cast<MemRefType>(bridge.getInputs().front().getType());
    // Identity layout guarantees zero offset and contiguous row-major data.
    if (!memref.getLayout().isIdentity()) {
      bridge.emitError(
          "TLA SIMT pointer bridge requires a zero-offset identity layout");
      return WalkResult::interrupt();
    }
    bridges.push_back(bridge);
    return WalkResult::advance();
  });
  if (collected.wasInterrupted())
    return failure();

  for (auto bridge : bridges) {
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : bridge.getResult(0).getUses())
      uses.push_back(&use);
    DenseMap<Operation *, Value> scopeBridges;
    for (OpOperand *use : uses) {
      auto scopeOp = getTLASimtScope(use->getOwner());
      if (!scopeOp)
        continue;
      Value &local = scopeBridges[scopeOp.getOperation()];
      if (!local) {
        OpBuilder builder(&scopeOp.getRegion().front(),
                          scopeOp.getRegion().front().begin());
        local = builder
                    .create<UnrealizedConversionCastOp>(
                        bridge.getLoc(), bridge.getResult(0).getType(),
                        bridge.getInputs())
                    .getResult(0);
      }
      use->set(local);
    }
    if (!bridge.getResult(0).use_empty())
      return bridge.emitError("TLA conversion bridge remains outside SIMT VF");
    bridge.erase();
  }
  return success();
}

class TLATypeConverter final : public TypeConverter {
public:
  TLATypeConverter() {
    addConversion([](Type type) { return type; });
    addSourceMaterialization([](OpBuilder &builder, triton::PointerType pointer,
                                ValueRange inputs, Location loc) -> Value {
      if (inputs.size() != 1)
        return {};
      Type element = pointer.getPointeeType();
      if (isa<triton::PointerType, ShapedType>(element))
        return {};
      if (element.isInteger(1))
        element = builder.getI8Type();
      if (inputs.front().getType() !=
          MemRefType::get({ShapedType::kDynamic}, element))
        return {};
      return builder.create<UnrealizedConversionCastOp>(loc, pointer, inputs)
          .getResult(0);
    });
    addConversion([](triton::PointerType pointer) -> Type {
      return getPointerMemRef(pointer, {ShapedType::kDynamic});
    });
    addConversion([](RankedTensorType tensor) -> Type {
      if (auto pointer = dyn_cast<triton::PointerType>(tensor.getElementType()))
        return getPointerMemRef(pointer, tensor.getShape());
      return tensor;
    });
  }
};

static void lowerPointerIf(scf::IfOp branch, IRRewriter &rewriter) {
  for (OpResult result : branch.getResults()) {
    auto pointer = dyn_cast<triton::PointerType>(result.getType());
    if (!pointer || !getPointerMemRef(pointer, {ShapedType::kDynamic}))
      continue;
    unsigned index = result.getResultNumber();
    for (scf::YieldOp yield : {branch.thenYield(), branch.elseYield()}) {
      rewriter.setInsertionPoint(yield);
      Value address = rewriter.create<triton::PtrToIntOp>(
          yield.getLoc(), rewriter.getI64Type(), yield.getOperand(index));
      yield.setOperand(index, address);
    }
    result.setType(rewriter.getI64Type());
    rewriter.setInsertionPointAfter(branch);
    auto restored =
        rewriter.create<triton::IntToPtrOp>(branch.getLoc(), pointer, result);
    rewriter.replaceAllUsesExcept(result, restored.getResult(), restored);
  }
}

static void finalizeScalarPointers(ModuleOp module) {
  OpBuilder builder(module.getContext());
  module.walk([&](hivm::PointerCastOp pointer) {
    if (!pointer->hasAttr(triton::kScalarPointerCarrierAttr) ||
        pointer->use_empty())
      return;
    builder.setInsertionPointAfter(pointer);
    auto mark = builder.create<annotation::MarkOp>(pointer.getLoc(),
                                                   pointer.getResult());
    mark->setAttr(hivm::AddressSpaceAttr::getMnemonic(),
                  hivm::AddressSpaceAttr::get(builder.getContext(),
                                              hivm::AddressSpace::GM));
    pointer->removeAttr(triton::kScalarPointerCarrierAttr);
  });
}

class TLAKernelEntryConversion final
    : public OpConversionPattern<triton::FuncOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::FuncOp source, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *typeConverter = getTypeConverter();
    TypeConverter::SignatureConversion signature(source.getNumArguments());
    auto runtimeArg =
        MemRefType::get({ShapedType::kDynamic}, rewriter.getI8Type());
    const bool device = source->hasAttr("export_device");
    if (!device)
      signature.addInputs({runtimeArg, runtimeArg});
    if (failed(typeConverter->convertSignatureArgs(
            source.getFunctionType().getInputs(), signature)))
      return rewriter.notifyMatchFailure(
          source, "TLA kernel arguments require scalar pointees");
    if (!device)
      signature.addInputs(SmallVector<Type>(6, rewriter.getI32Type()));

    auto target = rewriter.create<func::FuncOp>(
        source.getLoc(), source.getName(),
        rewriter.getFunctionType(signature.getConvertedTypes(), {}));
    SmallVector<DictionaryAttr> argAttrs;
    source.getAllArgAttrs(argAttrs);
    for (auto [i, attrs] : llvm::enumerate(argAttrs))
      target.setArgAttrs(i + (device ? 0 : 2), attrs);
    if (device) {
      target->setAttr("export_device", rewriter.getUnitAttr());
      target->setAttr(hacc::HACCFuncTypeAttr::name,
                      hacc::HACCFuncTypeAttr::get(getContext(),
                                                  hacc::HACCFuncType::DEVICE));
    } else {
      target->setAttr("global_kernel", rewriter.getStringAttr("local"));
      target->setAttr("SyncBlockLockArgIdx", rewriter.getI64IntegerAttr(0));
      target->setAttr("WorkspaceArgIdx", rewriter.getI64IntegerAttr(1));
    }
    target->setAttr("mix_mode", rewriter.getStringAttr("aiv"));
    bool hasSimt = false;
    if (auto module = source->getParentOfType<ModuleOp>())
      module.walk(
          [&](scope::ScopeOp scopeOp) { hasSimt |= isTLASimtScope(scopeOp); });
    target->setAttr("parallel_mode",
                    rewriter.getStringAttr(hasSimt ? "mix_simd_simt" : "simd"));
    if (hasSimt)
      target->setAttr(
          "hivm.vf_mode",
          hivm::VFModeAttr::get(rewriter.getContext(), hivm::VFMode::MIX));

    rewriter.inlineRegionBefore(source.getBody(), target.getBody(),
                                target.getBody().end());
    Block *body = rewriter.applySignatureConversion(&target.getBody().front(),
                                                    signature, typeConverter);
    for (BlockArgument arg : body->getArguments())
      if (!device && (arg.getArgNumber() < 2 ||
                      arg.getArgNumber() >= body->getNumArguments() - 6))
        arg.setLoc(source.getLoc());
    rewriter.eraseOp(source);
    return success();
  }
};

// TLA dynamic views carry their full displacement in the scalar base.
class TLAMakeTensorPtrConverter final
    : public TTOpConverters::MakeTensorPtrConverter {
public:
  using MakeTensorPtrConverter::MakeTensorPtrConverter;

  LogicalResult
  matchAndRewrite(triton::MakeTensorPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op->hasAttr("tla.gm_view"))
      return MakeTensorPtrConverter::matchAndRewrite(op, adaptor, rewriter);

    auto blockType =
        cast<RankedTensorType>(triton::getPointeeType(op.getType()));
    if (adaptor.getShape().size() != static_cast<size_t>(blockType.getRank()))
      return rewriter.notifyMatchFailure(op,
                                         "expected one size per GM view axis");
    if (!llvm::all_of(adaptor.getOffsets(), [](Value offset) {
          return isConstantIntValue(offset, 0);
        }))
      return rewriter.notifyMatchFailure(op,
                                         "expected zero GM view block offsets");

    Value base = adaptor.getBase();
    auto baseType = dyn_cast<MemRefType>(base.getType());
    if (!baseType || baseType.getElementType() != blockType.getElementType())
      return rewriter.notifyMatchFailure(op, "incompatible converted GM base");

    // reinterpret_cast reuses the underlying pointers and replaces the offset.
    OpFoldResult offset;
    if (auto cast = base.getDefiningOp<memref::ReinterpretCastOp>()) {
      offset = cast.getConstifiedMixedOffset();
    } else {
      SmallVector<int64_t> baseStrides;
      int64_t staticOffset;
      if (failed(baseType.getStridesAndOffset(baseStrides, staticOffset)) ||
          ShapedType::isDynamic(staticOffset))
        return rewriter.notifyMatchFailure(op,
                                           "expected a known GM base offset");
      offset = rewriter.getIndexAttr(staticOffset);
    }
    if (auto constant = getConstantIntValue(offset); constant && *constant < 0)
      offset = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), *constant)
                   .getResult();

    // For a TLA view the shape operands describe the block itself.
    auto foldLayout = [&](Value value) {
      return getOpFoldResultOfLayoutInfo(value, rewriter);
    };
    auto sizes = llvm::map_to_vector(adaptor.getShape(), foldLayout);
    auto strides = llvm::map_to_vector(adaptor.getStrides(), foldLayout);
    rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(op, base, offset,
                                                           sizes, strides);
    return success();
  }
};

// The frontend's block-pointer-to-buffer bridge carries no address arithmetic.
// Resolve it only after standard make_tensor_ptr lowering supplies a
// descriptor.
class TLABufferBridgeConversion final
    : public OpConversionPattern<UnrealizedConversionCastOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op->hasAttr("tla.gm_view"))
      return failure();
    if (adaptor.getOperands().size() != 1 || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(
          op, "expected a one-to-one GM view bridge");
    Value source = adaptor.getOperands().front();
    auto sourceType = dyn_cast<MemRefType>(source.getType());
    auto resultType = dyn_cast<MemRefType>(op->getResult(0).getType());
    if (!sourceType || !resultType ||
        !memref::CastOp::areCastCompatible(sourceType, resultType))
      return rewriter.notifyMatchFailure(
          op,
          "block pointer did not lower to a compatible GM buffer descriptor");
    if (source.getType() == resultType)
      rewriter.replaceOp(op, source);
    else
      rewriter.replaceOpWithNewOp<memref::CastOp>(op, resultType, source);
    return success();
  }
};

class TLABitcastConversion final
    : public OpConversionPattern<triton::BitcastOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = op.getSrc().getType();
    Type dstType = op.getType();
    if (isa<triton::PointerType>(srcType) &&
        isa<triton::PointerType>(dstType)) {
      auto descriptor = dyn_cast<MemRefType>(adaptor.getSrc().getType());
      Type element = cast<triton::PointerType>(dstType).getPointeeType();
      if (element.isInteger(1))
        element = rewriter.getI8Type();
      // Forward only storage-preserving casts (including ABI i1 -> i8).
      // Reusing a descriptor with a different element size would change addptr.
      if (!descriptor || descriptor.getElementType() != element)
        return rewriter.notifyMatchFailure(
            op, "TLA pointer bitcast must preserve the backing element type");
      rewriter.replaceOp(op, adaptor.getSrc());
      return success();
    }
    if (!srcType.isIntOrFloat() || !dstType.isIntOrFloat())
      return rewriter.notifyMatchFailure(
          op, "TLA bitcast requires scalar numeric values or scalar pointers");
    rewriter.replaceOpWithNewOp<arith::BitcastOp>(op, dstType,
                                                  adaptor.getSrc());
    return success();
  }
};

// Program information and the entry terminator use the TLA kernel ABI.
class TLAProgramIdConversion final
    : public OpConversionPattern<triton::GetProgramIdOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::GetProgramIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    unsigned axis = static_cast<unsigned>(op.getAxis());
    auto entry = op->getParentOfType<func::FuncOp>();
    if (!entry || axis >= 3)
      return rewriter.notifyMatchFailure(op, "invalid TLA program ID axis");
    if (entry->hasAttr("export_device"))
      return op.emitOpError("requires a kernel launch grid in TLA");
    rewriter.replaceOp(op,
                       entry.getArgument(entry.getNumArguments() - 3 + axis));
    return success();
  }
};

class TLANumProgramsConversion final
    : public OpConversionPattern<triton::GetNumProgramsOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::GetNumProgramsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    unsigned axis = static_cast<unsigned>(op.getAxis());
    auto entry = op->getParentOfType<func::FuncOp>();
    if (!entry || axis >= 3)
      return rewriter.notifyMatchFailure(op, "invalid TLA program count axis");
    if (entry->hasAttr("export_device"))
      return op.emitOpError("requires a kernel launch grid in TLA");
    rewriter.replaceOp(op,
                       entry.getArgument(entry.getNumArguments() - 6 + axis));
    return success();
  }
};

class TLAReturnConversion final : public OpConversionPattern<triton::ReturnOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

class TLAOverflowAssertConversion final
    : public OpConversionPattern<triton::AssertOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::AssertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op->hasAttr("tt.auto_overflow_assert"))
      return rewriter.notifyMatchFailure(op, "user assertions are unsupported");
    // Match the generic TritonToLinalg handling of frontend-generated
    // overflow checks, while leaving user assertions unsupported.
    rewriter.eraseOp(op);
    return success();
  }
};

static bool hasPointerType(Type type) {
  return isa<triton::PointerType>(getElementTypeOrSelf(type));
}

static bool hasPointerSignature(Operation *op) {
  return llvm::any_of(op->getOperandTypes(), hasPointerType) ||
         llvm::any_of(op->getResultTypes(), hasPointerType);
}

template <typename CustomOp>
class TLACustomOpConversion final : public OpConversionPattern<CustomOp> {
public:
  using OpConversionPattern<CustomOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(CustomOp op, typename CustomOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto sources = op->template getAttrOfType<DenseI32ArrayAttr>(
        ConverterUtils::customSrcPtrIndexAttrName);
    SmallVector<Type> types(op->getResultTypes());
    llvm::SmallBitVector mappedOuts(op.getOutputs().size());
    SmallVector<annotation::MarkOp> continuousMarks;
    for (auto [index, type] : llvm::enumerate(types)) {
      if (auto pointer = dyn_cast<triton::PointerType>(type)) {
        type = getPointerMemRef(pointer, {ShapedType::kDynamic});
        if (!type)
          return rewriter.notifyMatchFailure(op, "unsupported pointer result");
        continue;
      }
      auto tensor = dyn_cast<RankedTensorType>(type);
      if (!tensor || !hasPointerType(tensor))
        continue;
      auto previousMarkCount = continuousMarks.size();
      for (OpOperand &use : op->getResult(index).getUses()) {
        auto mark = dyn_cast<annotation::MarkOp>(use.getOwner());
        if (mark && &use == &mark.getSrcMutable() &&
            mark->hasAttr(ConverterUtils::continuousAttrName))
          continuousMarks.push_back(mark);
      }
      if (continuousMarks.size() == previousMarkCount)
        return op.emitOpError() << "pointer tensor result #" << index
                                << " requires annotation.mark with "
                                << ConverterUtils::continuousAttrName;
      if (!sources)
        return op.emitOpError("pointer tensor result requires SrcPtrIndex");
      if (index >= static_cast<size_t>(sources.size()) || sources[index] < 0 ||
          static_cast<unsigned>(sources[index]) >= op.getInputs().size())
        return op.emitOpError("invalid SrcPtrIndex for pointer tensor result");
      unsigned input = sources[index];
      auto view = dyn_cast<MemRefType>(adaptor.getInputs()[input].getType());
      if (op.getInputs()[input].getType() != tensor || !view ||
          view.getShape() != tensor.getShape())
        return op.emitOpError(
            "SrcPtrIndex must name a matching pointer tensor input");
      if (index >= mappedOuts.size() ||
          op.getOutputs()[index].getType() != tensor)
        return op.emitOpError("expected a tied out for pointer tensor result");
      type = view;
      mappedOuts.set(index);
    }
    SmallVector<Value> outputs;
    for (auto [index, output] : llvm::enumerate(adaptor.getOutputs())) {
      if (mappedOuts.test(index))
        continue;
      if (isa<TensorType>(output.getType()) && outputs.size() != index)
        return op.emitOpError(
            "removing a mapped out would untie a tensor result");
      outputs.push_back(output);
    }
    if (llvm::any_of(adaptor.getInputs().getTypes(), hasPointerType) ||
        llvm::any_of(adaptor.getTempBuffers().getTypes(), hasPointerType) ||
        llvm::any_of(outputs,
                     [](Value out) { return hasPointerType(out.getType()); }))
      return rewriter.notifyMatchFailure(op, "expected a converted pointer");
    auto replacement = cast<CustomOp>(rewriter.clone(*op));
    replacement->setOperands(adaptor.getOperands());
    replacement.getOutputsMutable().assign(outputs);
    for (auto [result, type] :
         llvm::zip_equal(replacement->getResults(), types))
      result.setType(type);
    for (auto mark : continuousMarks)
      rewriter.eraseOp(mark);
    rewriter.replaceOp(op, replacement->getResults());
    return success();
  }
};

class TLAToLinalgPass final
    : public PassWrapper<TLAToLinalgPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TLAToLinalgPass)

  StringRef getArgument() const final { return "tla-to-linalg"; }
  StringRef getDescription() const final {
    return "Adapt explicit TLA IR to the affinity memref kernel ABI";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<annotation::AnnotationDialect, arith::ArithDialect,
                func::FuncDialect, hacc::HACCDialect, hivm::HIVMDialect,
                memref::MemRefDialect, scf::SCFDialect, scope::ScopeDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<triton::FuncOp> functions;
    module.walk([&](triton::FuncOp func) { functions.push_back(func); });
    if (functions.size() != 1 || functions.front().isDeclaration() ||
        functions.front().getSymVisibility() != "public") {
      module.emitError("TLA adapter expects one public tt.func definition");
      signalPassFailure();
      return;
    }
    triton::FuncOp source = functions.front();
    if (source.getFunctionType().getNumResults() != 0 ||
        !source.getBody().hasOneBlock()) {
      source.emitError("TLA adapter requires a single-block void kernel");
      signalPassFailure();
      return;
    }

    if (failed(lowerTlaSsbuf(source))) {
      signalPassFailure();
      return;
    }

    IRRewriter rewriter(&getContext());
    source.walk([&](scf::IfOp branch) { lowerPointerIf(branch, rewriter); });

    TLATypeConverter typeConverter;
    RewritePatternSet patterns(&getContext());
    patterns.add<TLAKernelEntryConversion>(typeConverter, &getContext());
    patterns.add<TTOpConverters::IntToPtrConverter>(typeConverter,
                                                    &getContext());
    ConversionTarget target(getContext());
    target.addLegalOp<tensor::EmptyOp>();
    patterns.add<TLACustomOpConversion<hivm::CustomOp>,
                 TLACustomOpConversion<hivm::CustomMacroOp>>(&getContext());
    target.addDynamicallyLegalOp<hivm::CustomOp, hivm::CustomMacroOp>(
        [&](Operation *op) { return !hasPointerSignature(op); });
    patterns.add<TLABufferBridgeConversion, TLABitcastConversion,
                 TLAProgramIdConversion, TLANumProgramsConversion,
                 TLAReturnConversion, TLAOverflowAssertConversion>(
        &getContext());
    // Reuse descriptor-based pointer lowering without changing the generic
    // adapter's pipeline or registering TLA-specific patterns in it.
    patterns.add<LoadStoreConverter::AddPtrConverter,
                 LoadStoreConverter::LoadConverter, TLAMakeTensorPtrConverter,
                 TTOpConverters::PtrToIntConverter,
                 TTOpConverters::ClampFConverter>(&getContext());

    target.addDynamicallyLegalOp<scope::ScopeOp>(
        [&](scope::ScopeOp scopeOp) { return typeConverter.isLegal(scopeOp); });
    target.markOpRecursivelyLegal<scope::ScopeOp>(isTLASimtScope);
    // Convert only the operations owned by this pass, not the entire Triton
    // dialect. Other pointer-free operations may be handled by later stages.
    // Explicit SIMT scope bodies are preserved for their own lowering pipeline.
    target.addIllegalOp<
        triton::FuncOp, triton::ReturnOp, triton::AddPtrOp, triton::PtrToIntOp,
        triton::IntToPtrOp, triton::GetProgramIdOp, triton::GetNumProgramsOp,
        triton::AssertOp, triton::LoadOp, triton::StoreOp,
        triton::MakeTensorPtrOp, triton::BitcastOp, triton::ClampFOp>();
    target.addDynamicallyLegalOp<UnrealizedConversionCastOp>(
        [&](Operation *op) { return !op->hasAttr("tla.gm_view"); });
    // Unsupported main-module pointer uses still need a conversion.
    target.markUnknownOpDynamicallyLegal(
        [&](Operation *op) { return typeConverter.isLegal(op); });
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      module.emitError(
          "unsupported TTIR or pointer use in TLA affinity module");
      signalPassFailure();
      return;
    }
    if (failed(localizeSimtPointerBridges(module))) {
      signalPassFailure();
      return;
    }
    finalizeScalarPointers(module);
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> mlir::triton::createTLAToLinalgPass() {
  return std::make_unique<TLAToLinalgPass>();
}
