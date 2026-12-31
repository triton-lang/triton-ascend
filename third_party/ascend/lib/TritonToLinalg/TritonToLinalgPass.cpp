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

#include "TritonMemoryAccess/Postprocessing/MemoryPostprocess.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/ArgMinMaxConverter.h"
#include "ascend/include/TritonToLinalg/CanonicalizeDebugLocationsPass.h"
#include "ascend/include/TritonToLinalg/DeduplicateDebugNopsPass.h"
#include "ascend/include/TritonToLinalg/DevicePrintRewrite.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "ascend/include/TritonToLinalg/TritonAscendOpConverter.h"
#include "ascend/include/TritonToLinalg/TritonOpConverter.h"
#include "ascend/include/TritonToLinalg/TritonToLinalgPass.h"

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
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
#include "llvm/ADT/DenseMap.h"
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

namespace {

static Type normalizeMemoryElementType(Type elementType, MLIRContext *context) {
  if (auto intType = dyn_cast<IntegerType>(elementType);
      intType && intType.getWidth() == 1)
    return IntegerType::get(context, 8);
  return elementType;
}

static bool isTritonMemoryType(Type type) {
  return isa<triton::PointerType, triton::TensorDescType>(
      getElementTypeOrSelf(type));
}

} // namespace

TritonTypeConverter::TritonTypeConverter() {
  addConversion(
      [](Type type) { return isTritonMemoryType(type) ? Type{} : type; });
  addConversion([](TensorType tensorType) -> Type {
    if (isTritonMemoryType(tensorType))
      return {};
    Type elemType = tensorType.getElementType();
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

  // A legal tensor user can survive the function ABI conversion. A boolean
  // argument occupies one byte per lane in memory and one bit in tensor SSA.
  addSourceMaterialization([](OpBuilder &builder, RankedTensorType resultType,
                              ValueRange inputs, Location loc) -> Value {
    if (inputs.size() != 1 || resultType.getEncoding() ||
        isa<triton::PointerType>(resultType.getElementType()))
      return nullptr;

    auto inputType = dyn_cast<MemRefType>(inputs.front().getType());
    if (!inputType || !inputType.getLayout().isIdentity() ||
        inputType.getMemorySpace())
      return nullptr;

    Type physical = normalizeMemoryElementType(resultType.getElementType(),
                                               resultType.getContext());
    if (inputType != MemRefType::get(resultType.getShape(), physical))
      return nullptr;

    auto tensorType = resultType.clone(physical);
    Value tensor = builder.create<bufferization::ToTensorOp>(
        loc, tensorType, inputs.front(), /*restrict=*/false,
        /*writable=*/false);
    if (tensorType != resultType)
      tensor = builder.create<arith::TruncIOp>(loc, resultType, tensor);
    return tensor;
  });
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
    if (auto ratio = func->getAttr("hivm.core_ratio"))
      funcFunc->setAttr("hivm.core_ratio", ratio);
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

  target.addDynamicallyLegalDialect<triton::TritonDialect,
                                    triton::ascend::TritonAscendDialect>(
      [](Operation *op) -> std::optional<bool> {
        if (llvm::any_of(op->getOperandTypes(), isTritonMemoryType) ||
            llvm::any_of(op->getResultTypes(), isTritonMemoryType))
          return false;
        return std::nullopt;
      });
  target.addDynamicallyLegalOp<triton::FuncOp>([&](triton::FuncOp op) {
    auto type = op.getFunctionType();
    return !op.isExternal() && llvm::all_of(type.getInputs(), [&](Type arg) {
      return tritonTypeConverter.isLegal(arg);
    }) && llvm::none_of(type.getResults(), isTritonMemoryType);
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

  auto controlFlowTerminatorLegal = [](Operation *op) {
    return llvm::all_of(op->getOperandTypes(), [](Type t) {
      if (auto shapedType = dyn_cast<ShapedType>(t))
        return shapedType.getElementType().isIntOrFloat();
      return t.isIntOrIndexOrFloat();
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

void TritonToLinalgPass::populateTritonToLinalgConversionPatterns(
    TypeConverter &typeConverter, RewritePatternSet &patterns) {
  nd2nzFlag = this->enableNd2nzOnVector;
  FunctionConverter::populateSignaturePatterns(typeConverter, patterns);
  patterns.add<FunctionConverter::GetProgramIDConverter>(patterns.getContext());
  patterns.add<FunctionConverter::GetNumProgramsConverter>(
      patterns.getContext());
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
  patterns.add<TTOpConverters::BitcastConverter>(patterns.getContext());
  patterns.add<TTOpConverters::DeviceAssertConverter>(patterns.getContext());
  patterns.add<TTOpConverters::DevicePrintConverter>(patterns.getContext());
  patterns.add<TTOpConverters::MatmulConverter>(patterns.getContext());
  patterns.add<TritonAscendOpConverters::DotConverter>(patterns.getContext());
  patterns.add<TTOpConverters::DotScaledConverter>(patterns.getContext());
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

  if (!this->namedOps) {
    linalg::populateElementwiseToLinalgConversionPatterns(patterns);
  }
}

void TritonToLinalgPass::getDependentDialects(DialectRegistry &registry) const {
  registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                  linalg::LinalgDialect, affine::AffineDialect, scf::SCFDialect,
                  cf::ControlFlowDialect, ub::UBDialect, tensor::TensorDialect,
                  bufferization::BufferizationDialect, memref::MemRefDialect,
                  hfusion::HFusionDialect, hivm::HIVMDialect,
                  annotation::AnnotationDialect, LLVM::LLVMDialect,
                  triton::ascend::TritonAscendDialect, scope::ScopeDialect>();
}

// The launch ABI ends in grid sizes (x, y, z) followed by program IDs (x, y,
// z).
static LogicalResult addProgramInfo(ModuleOp module, bool globalKernel) {
  constexpr unsigned count = 2 * (getMaxEnumValForProgramIDDim() + 1);
  Builder builder(module.getContext());
  auto walk = module.walk([&](triton::FuncOp func) {
    if (func.isExternal())
      return WalkResult::advance();
    SmallVector<unsigned, count> indices(count, func.getNumArguments());
    SmallVector<Type, count> types(count, builder.getI32Type());
    SmallVector<Location, count> locations(count, func.getLoc());
    if (failed(func.insertArguments(indices, types, {}, locations))) {
      func.emitError("cannot add launch grid arguments");
      return WalkResult::interrupt();
    }
    if (func.getSymVisibility() == "public")
      func->setAttr(globalKernelAttr,
                    builder.getStringAttr(globalKernel ? "" : "local"));
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

static LogicalResult prepareComputations(ModuleOp module, bool compileOn91095) {
  RewritePatternSet patterns(module.getContext());
  patterns.add<TTOpConverters::SelectCanonicalizer>(patterns.getContext(),
                                                    compileOn91095);
  patterns.add<TTOpConverters::FpToFpCanonicalizer>(patterns.getContext());
  patterns.add<TTOpConverters::ScalarMathCanonicalizer<math::AbsFOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::CeilOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::CosOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::ErfOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::ExpOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::Exp2Op>,
               TTOpConverters::ScalarMathCanonicalizer<math::FloorOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::LogOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::Log2Op>,
               TTOpConverters::ScalarMathCanonicalizer<math::RsqrtOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::SinOp>,
               TTOpConverters::ScalarMathCanonicalizer<math::SqrtOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::AddFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::SubFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MulFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::NegFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::RemFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MaxNumFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MaximumFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MinNumFOp>,
               TTOpConverters::ScalarMathCanonicalizer<arith::MinimumFOp>>(
      patterns.getContext());
  patterns.add<TTOpConverters::ReduceSingleCanonicalizer>(
      patterns.getContext());
  if (failed(applyPatternsGreedily(module, std::move(patterns))))
    return failure();
  if (compileOn91095)
    return success();

  // A2/A3 vector predicates use packed bits, but scalar memref<i1> loads use
  // byte indices. After BubbleUp, expand each remaining scalar-read predicate
  // once at its definition so all extracts share a byte-per-lane value.
  SmallVector<tensor::ExtractOp> extracts;
  module.walk([&](tensor::ExtractOp op) {
    if (op.getType().isInteger(1))
      extracts.push_back(op);
  });
  IRRewriter rewriter(module.getContext());
  DenseMap<Value, Value> bytePredicates;
  for (tensor::ExtractOp extract : extracts) {
    Value source = extract.getTensor();
    Value &bytes = bytePredicates[source];
    Location loc = extract.getLoc();
    if (!bytes) {
      rewriter.setInsertionPointAfterValue(source);
      auto type =
          cast<RankedTensorType>(source.getType()).clone(rewriter.getI8Type());
      bytes = rewriter.create<arith::ExtUIOp>(loc, type, source);
    }
    rewriter.setInsertionPoint(extract);
    auto lane =
        rewriter.create<tensor::ExtractOp>(loc, bytes, extract.getIndices());
    lane->setAttrs(extract->getAttrs());
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(extract, rewriter.getI1Type(),
                                                 lane);
  }
  return success();
}

void TritonToLinalgPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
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

  compileOn91095Flag = compileOn91095;
  bool hasCubeOps = FunctionConverter::requiresCube(moduleOp);
  bool hasSimtOps = FunctionConverter::requiresSimt(moduleOp);
  if (failed(FunctionConverter::inlineDeviceCalls(moduleOp)) ||
      failed(addProgramInfo(moduleOp, globalKernel)) ||
      failed(prepareComputations(moduleOp, compileOn91095)) ||
      failed(convertRemainingComputations(moduleOp)) ||
      failed(finalizeLoweredModule(moduleOp, hasCubeOps, hasSimtOps)))
    return signalPassFailure();
  if (inputHasSourceLocation)
    repairUnknownLocations(moduleOp);
}

LogicalResult
TritonToLinalgPass::convertRemainingComputations(ModuleOp moduleOp) {
  RewritePatternSet patterns(&getContext());
  ConversionTarget target(getContext());
  TritonTypeConverter tritonTypeConverter{};
  this->addDynamicLegal(target, tritonTypeConverter);

  auto loopOpLegalFn = [](LoopLikeOpInterface loopOp) { return true; };

  target.addIllegalOp<triton::GetProgramIdOp, triton::GetNumProgramsOp,
                      triton::CallOp, triton::ScanOp>();
  target.addIllegalOp<triton::MapElementwiseOp>();
  target.addDynamicallyLegalOp<scf::ForOp>(loopOpLegalFn);
  target.addDynamicallyLegalOp<scf::WhileOp>(loopOpLegalFn);
  this->populateTritonToLinalgConversionPatterns(tritonTypeConverter, patterns);

  if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
    moduleOp->emitError("failed to convert remaining Triton operations");
    return failure();
  }
  return success();
}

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

  memory_access::optimizeLoadCopies(moduleOp);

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

  if (failed(memory_access::finalizeMemoryViews(moduleOp)))
    return failure();
  memory_access::optimizeInterleavedStores(moduleOp);

  return addRuntimeWorkspaceArguments(moduleOp);
}

// Public kernels take the runtime lock and workspace before user arguments.
LogicalResult
TritonToLinalgPass::addRuntimeWorkspaceArguments(ModuleOp module) {
  Builder builder(module.getContext());
  auto bufferType =
      MemRefType::get({ShapedType::kDynamic}, builder.getI8Type());
  auto walk = module.walk([&](func::FuncOp func) {
    if (!func->hasAttr(globalKernelAttr) || func.isPrivate() ||
        (func->hasAttr("SyncBlockLockArgIdx") &&
         func->hasAttr("WorkspaceArgIdx")))
      return WalkResult::advance();
    if (failed(func.insertArguments({0, 0}, {bufferType, bufferType}, {},
                                    {func.getLoc(), func.getLoc()}))) {
      func.emitError("cannot add runtime workspace arguments");
      return WalkResult::interrupt();
    }
    func->setAttr("SyncBlockLockArgIdx", builder.getI64IntegerAttr(0));
    func->setAttr("WorkspaceArgIdx", builder.getI64IntegerAttr(1));
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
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
                                 bool compileOn91095) {
  return std::make_unique<TritonToLinalgPass>(
      globalKernel, namedOps, enableNd2nzOnVector, compileOn91095);
}

std::unique_ptr<OperationPass<ModuleOp>> triton::createTritonToLinalgPass() {
  return std::make_unique<TritonToLinalgPass>();
}
