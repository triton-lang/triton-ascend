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

#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "ascend/include/Utils/DebugUtils.h"

#include "Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "TritonToLinalg/TritonToLinalgPass.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "triton-kernel-abi"

namespace FunctionConverter {
using namespace mlir;
using namespace triton;

LogicalResult GetProgramIDConverter::matchAndRewrite(
    triton::GetProgramIdOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto axis = (uint32_t)op.getAxis();
  assert(axis < GetProgramIDConverter::LAUNCH_GRID_RANK &&
         "Invalid axis for GetProgramIdOp");
  auto func = op->getParentOfType<triton::FuncOp>();
  if (!func)
    return rewriter.notifyMatchFailure(op, "expected a Triton function");
  auto numArgs = func.getNumArguments();
  auto id = func.getArgument(numArgs - GetProgramIDConverter::LAUNCH_GRID_RANK +
                             axis);

  Location pidLoc = op.getLoc();
  insertDebugNop(pidLoc, rewriter);
  rewriter.replaceOp(op, id);
  return success();
}

LogicalResult GetNumProgramsConverter::matchAndRewrite(
    triton::GetNumProgramsOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto axis = (uint32_t)op.getAxis();
  assert(axis < GetNumProgramsConverter::LAUNCH_GRID_RANK &&
         "Invalid axis for GetNumProgramsOp");
  auto func = op->getParentOfType<triton::FuncOp>();
  if (!func)
    return rewriter.notifyMatchFailure(op, "expected a Triton function");
  auto numArgs = func.getNumArguments();
  auto id = func.getArgument(
      numArgs - GetNumProgramsConverter::LAUNCH_GRID_RANK * 2 + axis);

  Location numProgsLoc = op.getLoc();
  insertDebugNop(numProgsLoc, rewriter);
  rewriter.replaceOp(op, id);
  return success();
}

namespace {

/// Preserve numerical tensor results. Their return operands stay in tensor
/// SSA until bufferization materializes the destination.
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
      if (auto tensor = dyn_cast<RankedTensorType>(resultType);
          tensor && !isa<triton::PointerType>(tensor.getElementType())) {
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
    if (op.isExternal()) {
      auto type = FunctionType::get(getContext(), sigConv.getConvertedTypes(),
                                    resultTypes);
      auto decl =
          rewriter.create<func::FuncOp>(op.getLoc(), op.getName(), type);
      decl.setPrivate();
      rewriter.eraseOp(op);
      return success();
    }
    rewriter.applySignatureConversion(&op.getBody().front(), sigConv,
                                      typeConverter);
    rewriter.modifyOpInPlace(op, [&] {
      op.setType(FunctionType::get(getContext(), sigConv.getConvertedTypes(),
                                   resultTypes));
    });
    return success();
  }
};

} // namespace

void populateSignaturePatterns(const TypeConverter &converter,
                               RewritePatternSet &patterns) {
  patterns.add<TritonFuncOpSignaturePattern>(converter, patterns.getContext());
}

LogicalResult inlineDeviceCalls(ModuleOp module) {
  SmallVector<triton::CallOp> calls;
  module.walk([&](triton::CallOp call) { calls.push_back(call); });
  llvm::SmallSetVector<triton::FuncOp, 8> inlined;
  while (!calls.empty()) {
    SmallVector<triton::CallOp> pending;
    for (auto call : calls) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<triton::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee || callee.isExternal())
        return call.emitError(
            "cannot inline a declaration-only Triton device function");
      // Inline leaf callees first so no call is cloned before its own callee
      // is resolved. A cycle has no leaf.
      if (callee.walk([](triton::CallOp) { return WalkResult::interrupt(); })
              .wasInterrupted()) {
        pending.push_back(call);
        continue;
      }

      // Merge CFG return paths before mapping this call's results. SCF keeps
      // branch-local memory effects inside the original control condition.
      if (!callee.getBody().hasOneBlock()) {
        ControlFlowToSCFTransformation toSCF;
        DominanceInfo dominance(callee);
        if (failed(transformCFGToSCF(callee.getBody(), toSCF, dominance)) ||
            !callee.getBody().hasOneBlock())
          return call.emitError(
              "cannot structure device function control flow");
      }
      Block &entry = callee.getBody().front();
      auto ret = dyn_cast<triton::ReturnOp>(entry.getTerminator());
      if (!ret || entry.getNumArguments() != call.getNumOperands() ||
          ret.getNumOperands() != call.getNumResults())
        return call.emitError("incompatible Triton device function signature");
      if (auto attr = callee->getAttrOfType<BoolAttr>("noinline");
          attr && attr.getValue())
        call.emitWarning(
            "Ascend has no device-side calling convention, so the "
            "noinline attribute is not honored; inlining the callee");

      IRMapping mapping;
      mapping.map(entry.getArguments(), call.getOperands());
      OpBuilder builder(call);
      for (Operation &op : entry.without_terminator())
        builder.clone(op, mapping);
      SmallVector<Value> results;
      for (Value value : ret.getOperands())
        results.push_back(mapping.lookupOrDefault(value));
      call->replaceAllUsesWith(results);
      call.erase();
      inlined.insert(callee);
    }
    if (pending.size() == calls.size())
      return pending.front().emitError(
          "recursive Triton device calls cannot be inlined");
    calls.swap(pending);
  }
  for (auto callee : inlined)
    if (callee.getSymVisibility() != "public" &&
        SymbolTable::symbolKnownUseEmpty(callee, callee->getParentOp()))
      callee.erase();
  return success();
}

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
  if (auto call = dyn_cast<func::CallOp>(op)) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    if (!callee)
      return false;
    if (auto mode =
            callee->getAttrOfType<hivm::VFModeAttr>(hivm::VFModeAttr::name))
      return mode.getValue() == hivm::VFMode::SIMT ||
             mode.getValue() == hivm::VFMode::MIX;
    if (!callee.isExternal() || !callee.isPrivate())
      return false;
    // The adapter disambiguates overloaded runtime symbols with _<number>.
    StringRef name = call.getCallee();
    auto [base, suffix] = name.rsplit('_');
    if (!suffix.empty() && llvm::all_of(suffix, llvm::isDigit))
      name = base;
    return llvm::StringSwitch<bool>(name)
        .Cases("triton_indirect_load", "triton_indirect_store", true)
        .Cases("triton_stride_load", "triton_stride_store", true)
        .Cases("triton__gather_out_to_ub", "triton_scatter_ub_to_out", true)
        .Case("triton_index_put", true)
        .Default(false);
  }
  auto isSimtCustom = [](auto custom) {
    return custom.getCoreType() == hivm::TCoreType::VECTOR &&
           custom.getVFMode() == hivm::VFMode::SIMT;
  };
  if (auto custom = dyn_cast<hivm::CustomOp>(op))
    return isSimtCustom(custom);
  if (auto macro = dyn_cast<hivm::CustomMacroOp>(op))
    return isSimtCustom(macro);

  if (isa<triton::GatherOp>(op) && compileOn91095Flag) {
    return true;
  }

  if (isa<triton::HistogramOp>(op) && compileOn91095Flag) {
    return true;
  }

  // Route supported cumsum and cumprod shapes through the SIMT scan templates.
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

  return false;
}

// Inspect the input before normalization: implicit-permute and load lowering
// use this module-wide CUBE requirement, as does the final mix_mode attribute.
bool requiresCube(ModuleOp moduleOp) {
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
            triton::ascend::Conv1dOp, triton::ascend::Conv2dOp,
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
bool requiresSimt(ModuleOp moduleOp) {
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

} // namespace FunctionConverter
