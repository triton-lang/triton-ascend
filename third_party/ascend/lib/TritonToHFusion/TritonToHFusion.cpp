/*
 * Copyright (c) Huawei Technologies Co.
 * Licensed under the MIT license.
 */

#include "TritonToHFusion/Passes.h"

#include "Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/Tensor/IR/TensorImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include <optional>

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_TRITONTOHFUSION
#include "ascend/include/TritonToHFusion/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace hfusion;

namespace {
FailureOr<Value> decomposeMaskedHistogram(OpBuilder &b,
                                          hfusion::HistogramOp op) {
  Value input = op.getInput();
  Value mask = op.getMask();
  if (!mask)
    return failure();

  auto inTy = dyn_cast<RankedTensorType>(input.getType());
  auto outTy = dyn_cast<RankedTensorType>(op.getOutput().getType());
  auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
  if (!inTy || !outTy || !maskTy || inTy.getRank() != 1 ||
      outTy.getRank() != 1 || !isa<IntegerType>(inTy.getElementType()) ||
      !isa<IntegerType>(outTy.getElementType()))
    return failure();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(op);

  Location loc = op.getLoc();
  auto inputBins = static_cast<int64_t>(op.getNumBins());
  Type outEltTy = outTy.getElementType();
  Type idxTy = b.getIndexType();

  auto cstIdx = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  auto cstOut = [&](int64_t v) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(outEltTy, v));
  };
  auto cstInZero = [&](Value src) -> Value {
    auto ty = cast<IntegerType>(src.getType());
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(ty, 0));
  };

  Value c0 = cstIdx(0);
  Value c1 = cstIdx(1);
  Value bins = cstIdx(inputBins);
  Value oneOut = cstOut(1);
  Value zeroOut = cstOut(0);

  Value histEmpty = b.create<tensor::EmptyOp>(loc, outTy.getShape(), outEltTy);
  Value histInit =
      b.create<linalg::FillOp>(loc, zeroOut, histEmpty).getResult(0);

  // Vector predicates can have a packed representation on Ascend. Materialize
  // one integer per input element before extracting predicates in the loop.
  SmallVector<Value> dynamicSizes;
  for (int64_t dim = 0; dim < maskTy.getRank(); ++dim) {
    if (maskTy.isDynamicDim(dim))
      dynamicSizes.push_back(b.create<tensor::DimOp>(loc, mask, dim));
  }
  Value maskEmpty = b.create<tensor::EmptyOp>(loc, maskTy.getShape(),
                                              b.getI32Type(), dynamicSizes);
  Value zeroMask = b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(0));
  Value oneMask = b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(1));
  Value zeros = b.create<linalg::FillOp>(loc, zeroMask, maskEmpty).getResult(0);
  Value ones = b.create<linalg::FillOp>(loc, oneMask, maskEmpty).getResult(0);
  Value maskAsInt = b.create<arith::SelectOp>(loc, mask, ones, zeros);

  Value ub = inTy.hasStaticShape() ? cstIdx(inTy.getDimSize(0))
                                   : b.create<tensor::DimOp>(loc, input, 0);

  auto forOp = b.create<scf::ForOp>(loc, c0, ub, c1, ValueRange{histInit});
  {
    OpBuilder::InsertionGuard bodyGuard(b);
    b.setInsertionPointToStart(forOp.getBody());

    Value i = forOp.getInductionVar();
    Value hist = forOp.getRegionIterArg(0);

    Value elem = b.create<tensor::ExtractOp>(loc, input, ValueRange{i});
    Value isNeg = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, elem,
                                          cstInZero(elem));
    Value elemIdx = b.create<arith::IndexCastUIOp>(loc, idxTy, elem);
    Value posIdx = b.create<arith::SelectOp>(loc, isNeg, c0, elemIdx);
    Value outRange =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, posIdx, bins);
    Value safeIdx = b.create<arith::SelectOp>(loc, outRange, c0, posIdx);

    Value maskElement =
        b.create<tensor::ExtractOp>(loc, maskAsInt, ValueRange{i});
    Value maskCond = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                             maskElement, zeroMask);

    Value skipCond = b.create<arith::OrIOp>(loc, isNeg, outRange);
    Value trueVal = b.create<arith::ConstantOp>(loc, b.getBoolAttr(true));
    Value writeMask = b.create<arith::AndIOp>(
        loc, maskCond, b.create<arith::XOrIOp>(loc, skipCond, trueVal));

    Value oldVal = b.create<tensor::ExtractOp>(loc, hist, ValueRange{safeIdx});
    Value newVal = b.create<arith::AddIOp>(loc, oldVal, oneOut);

    // Select the bin value before insertion so there is only one loop-carried
    // histogram buffer and a masked element performs an unchanged write.
    Value selectedVal =
        b.create<arith::SelectOp>(loc, writeMask, newVal, oldVal);
    Value resultHist =
        b.create<tensor::InsertOp>(loc, selectedVal, hist, ValueRange{safeIdx});

    b.create<scf::YieldOp>(loc, resultHist);
  }

  return forOp.getResult(0);
}

struct TritonModToHFusionConversion : OpRewritePattern<triton::ascend::ModOp> {
  using OpRewritePattern<triton::ascend::ModOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::ascend::ModOp op,
                                PatternRewriter &rewriter) const final {
    auto lhsType = dyn_cast<RankedTensorType>(op.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(op.getRhs().getType());
    if (!lhsType || !rhsType) {
      return failure();
    }

    auto emptyTensor = rewriter.create<tensor::EmptyOp>(
        op.getLoc(), lhsType.getShape(), lhsType.getElementType());
    auto newOp =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, op.getLoc(), hfusion::BinaryFn::mod,
            ValueRange({op.getLhs(), op.getRhs()}),
            ValueRange({emptyTensor.getResult()}));

    rewriter.replaceOp(op, newOp->getResult(0));
    return success();
  }
};

struct TritonHistogramToHFusionConversion
    : OpRewritePattern<triton::HistogramOp> {
  using OpRewritePattern<triton::HistogramOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::HistogramOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();
    Value input = op.getSrc();
    Value mask = op.getMask();
    auto resultType = op.getResult().getType();

    int64_t numBins = 256; // 256 is default fallback.
    if (auto rankedTy = dyn_cast<RankedTensorType>(resultType))
      if (rankedTy.hasStaticShape() && rankedTy.getNumElements() > 0)
        numBins = rankedTy.getNumElements();

    auto numBinsAttr = rewriter.getI64IntegerAttr(numBins);

    auto newOp = rewriter.create<hfusion::HistogramOp>(loc, resultType, input,
                                                       numBinsAttr, mask);

    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

struct TritonFpToFpToHFusionConversion : OpRewritePattern<triton::FpToFpOp> {
  using OpRewritePattern<triton::FpToFpOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::FpToFpOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();
    Value input = op.getSrc();
    auto resultType = op.getResult().getType();

    // RTNE (default) rounding is handled by TritonToLinalg using
    // arith.truncf/extf. Check this before querying tensor-only properties:
    // scalar fp_to_fp operations are valid Triton IR too.
    auto roundingMode = op.getRounding();
    const bool isHiF8 =
        isa<HiFloat8Type>(getElementTypeOrSelf(input.getType())) ||
        isa<HiFloat8Type>(getElementTypeOrSelf(resultType));
    if (!isHiF8 && (!roundingMode.has_value() ||
                    roundingMode.value() == triton::RoundingMode::RTNE)) {
      // RTNE or no rounding mode specified: let TritonToLinalg handle it
      return failure();
    }

    // HFusion owns only non-RTNE tensor conversions. Keep the tensor
    // precondition checked here; a scalar must not silently fall through.
    auto srcType = dyn_cast<TensorType>(input.getType());
    auto dstType = dyn_cast<TensorType>(resultType);
    if (!srcType || !dstType)
      return rewriter.notifyMatchFailure(op,
                                         "HFusion conversion requires tensors");
    if (!srcType.getElementType().isIntOrFloat() ||
        !dstType.getElementType().isIntOrFloat()) {
      return failure();
    }

    // Map non-RTNE rounding modes to HFusion rounding mode
    hfusion::RoundMode hfusionRoundMode;
    switch (roundingMode.value_or(triton::RoundingMode::RTA)) {
    case triton::RoundingMode::RTA:
      hfusionRoundMode = hfusion::RoundMode::ROUND;
      break;
    case triton::RoundingMode::HYBRID:
      hfusionRoundMode = hfusion::RoundMode::HYBRID;
      break;
    case triton::RoundingMode::RTZ:
      hfusionRoundMode = hfusion::RoundMode::TRUNC;
      break;
    default:
      return op.emitError("Unsupported rounding mode for HFusion conversion");
    }
    // Note: Only RTZ (and potential future non-RTNE modes) reach here

    // Get or create destination tensor (destination-style)
    SmallVector<Value> dsts;
    if (failed(tensor::getOrCreateDestinations(rewriter, loc, op, dsts)))
      return failure();

    // Create the HFusion cast operation with round_mode attribute
    auto roundModeAttr =
        hfusion::RoundModeAttr::get(rewriter.getContext(), hfusionRoundMode);
    auto modeAttr = rewriter.getNamedAttr("round_mode", roundModeAttr);

    rewriter.replaceOpWithNewOp<hfusion::CastOp>(
        op, ValueRange{input}, ValueRange{dsts}, ArrayRef{modeAttr});

    return success();
  }
};

struct TritonConv1dToHFusionConversion
    : OpRewritePattern<triton::ascend::Conv1dOp> {
  using OpRewritePattern<triton::ascend::Conv1dOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::ascend::Conv1dOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();

    Value input = op.getInput();
    Value weight = op.getWeight();
    Value biasValue = op.getBias();
    int64_t stride = op.getStride();
    int64_t dilation = op.getDilation();
    int64_t groups = op.getGroups();

    // Parse padding: an integer (uniform scalar) or a 2-element
    // [pad_left, pad_right] array.
    auto parseParam =
        [](Attribute attr) -> std::optional<SmallVector<int64_t>> {
      if (auto intAttr = dyn_cast<IntegerAttr>(attr))
        return SmallVector<int64_t>{intAttr.getInt()};
      if (auto arrayAttr = dyn_cast<DenseI32ArrayAttr>(attr)) {
        SmallVector<int64_t> values;
        for (int32_t v : arrayAttr.asArrayRef())
          values.push_back(static_cast<int64_t>(v));
        return values;
      }
      return std::nullopt;
    };
    auto padding = parseParam(op.getPadding());
    if (!padding || padding->empty() || padding->size() > 2) {
      return failure();
    }

    auto inputType = mlir::cast<RankedTensorType>(input.getType());
    auto weightType = mlir::cast<RankedTensorType>(weight.getType());
    if (!inputType.hasStaticShape() || !weightType.hasStaticShape()) {
      return failure();
    }

    ArrayRef<int64_t> inputShape = inputType.getShape();
    ArrayRef<int64_t> weightShape = weightType.getShape();

    bool isBatched = inputShape.size() == 3;
    int64_t N;
    if (isBatched)
      N = inputShape[0];
    int64_t L_in = inputShape[isBatched ? 2 : 1];
    int64_t C_out = weightShape[0];
    int64_t kernel_size = weightShape[2];

    // Expand padding to [pad_left, pad_right].
    SmallVector<int64_t> pads;
    if (padding->size() == 1) {
      pads.assign(2, (*padding)[0]);
    } else {
      pads.assign(padding->begin(), padding->end());
    }

    if (stride == 0) {
      return failure();
    }
    // pads = [pad_left, pad_right]
    int64_t L_out =
        (L_in + pads[0] + pads[1] - dilation * (kernel_size - 1) - 1) / stride +
        1;

    auto resultType = mlir::cast<RankedTensorType>(op.getResult().getType());
    Type resultElementType = resultType.getElementType();

    constexpr int64_t dim2 = 2;
    constexpr int64_t dim3 = 3;
    Value initTensor;
    if (isBatched) {
      SmallVector<int64_t, dim3> outputShape{N, C_out, L_out};
      initTensor =
          rewriter.create<tensor::EmptyOp>(loc, outputShape, resultElementType);
    } else {
      SmallVector<int64_t, dim2> outputShape{C_out, L_out};
      initTensor =
          rewriter.create<tensor::EmptyOp>(loc, outputShape, resultElementType);
    }

    SmallVector<Value, dim3> ins;
    ins.push_back(input);
    ins.push_back(weight);
    if (biasValue) {
      ins.push_back(biasValue);
    }

    // Preserve the user's form: an integer stays a scalar IntegerAttr, a
    // 2-element sequence stays [pad_left, pad_right]. `pads` (the 2-element
    // expansion) is only used for the output-dim computation above.
    Attribute paddingAttr;
    if (padding->size() == 1)
      paddingAttr = rewriter.getI64IntegerAttr((*padding)[0]);
    else
      paddingAttr = rewriter.getDenseI64ArrayAttr(*padding);

    auto newOp = rewriter.create<hfusion::Conv1DOp>(
        loc, ins, initTensor, stride, paddingAttr, dilation, groups);

    rewriter.replaceOp(op, newOp.getResult());

    return success();
  }
};

struct TritonConv2dToHFusionConversion
    : OpRewritePattern<triton::ascend::Conv2dOp> {
  using OpRewritePattern<triton::ascend::Conv2dOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::ascend::Conv2dOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();

    Value input = op.getInput();
    Value weight = op.getWeight();
    Value biasValue = op.getBias();
    int64_t groups = op.getGroups();

    // Parse an integer (uniform scalar) or integer array attribute.
    auto parseParam =
        [](Attribute attr) -> std::optional<SmallVector<int64_t>> {
      if (auto intAttr = dyn_cast<IntegerAttr>(attr))
        return SmallVector<int64_t>{intAttr.getInt()};
      if (auto arrayAttr = dyn_cast<DenseI32ArrayAttr>(attr)) {
        SmallVector<int64_t> values;
        for (int32_t v : arrayAttr.asArrayRef())
          values.push_back(static_cast<int64_t>(v));
        return values;
      }
      return std::nullopt;
    };
    auto stride = parseParam(op.getStride());
    auto padding = parseParam(op.getPadding());
    auto dilation = parseParam(op.getDilation());
    if (!stride || !padding || !dilation) {
      return failure();
    }

    auto inputType = mlir::cast<RankedTensorType>(input.getType());
    auto weightType = mlir::cast<RankedTensorType>(weight.getType());
    if (!inputType.hasStaticShape() || !weightType.hasStaticShape()) {
      return failure();
    }

    ArrayRef<int64_t> inputShape = inputType.getShape();
    ArrayRef<int64_t> weightShape = weightType.getShape();

    bool isBatched = inputShape.size() == 4;
    int64_t N;
    if (isBatched)
      N = inputShape[0];
    int64_t H_in = inputShape[isBatched ? 2 : 1];
    int64_t W_in = inputShape[isBatched ? 3 : 2];
    int64_t C_out = weightShape[0];
    int64_t kH = weightShape[2];
    int64_t kW = weightShape[3];

    auto computeOutDim = [](int64_t in_size, int64_t pad_before,
                            int64_t pad_after, int64_t dil, int64_t k,
                            int64_t str) -> int64_t {
      return (in_size + pad_before + pad_after - dil * (k - 1) - 1) / str + 1;
    };

    // Expand padding to [pad_top, pad_bottom, pad_left, pad_right].
    SmallVector<int64_t> pads;
    if (padding->size() == 1) {
      pads.assign(4, (*padding)[0]);
    } else if (padding->size() == 2) {
      pads = {(*padding)[0], (*padding)[0], (*padding)[1], (*padding)[1]};
    } else {
      pads.assign(padding->begin(), padding->end());
    }
    // Uniform scalar or pair: front/back covers both forms.
    int64_t strideH = stride->front();
    int64_t strideW = stride->back();
    int64_t dilH = dilation->front();
    int64_t dilW = dilation->back();

    // pads = [pad_top, pad_bottom, pad_left, pad_right]
    int64_t H_out = computeOutDim(H_in, pads[0], pads[1], dilH, kH, strideH);
    int64_t W_out = computeOutDim(W_in, pads[2], pads[3], dilW, kW, strideW);

    auto resultType = mlir::cast<RankedTensorType>(op.getResult().getType());
    Type resultElementType = resultType.getElementType();

    constexpr int64_t dim3 = 3;
    constexpr int64_t dim4 = 4;
    Value initTensor;
    if (isBatched) {
      SmallVector<int64_t, dim4> outputShape{N, C_out, H_out, W_out};
      initTensor =
          rewriter.create<tensor::EmptyOp>(loc, outputShape, resultElementType);
    } else {
      SmallVector<int64_t, dim3> outputShape{C_out, H_out, W_out};
      initTensor =
          rewriter.create<tensor::EmptyOp>(loc, outputShape, resultElementType);
    }

    SmallVector<Value, dim3> ins;
    ins.push_back(input);
    ins.push_back(weight);
    if (biasValue) {
      ins.push_back(biasValue);
    }

    // Preserve the user's form: an integer stays a scalar IntegerAttr, a
    // 2-element sequence stays [pad_h, pad_w], a 4-element sequence stays
    // [pad_top, pad_bottom, pad_left, pad_right]. `pads` (the 4-element
    // expansion) is only used for the output-dim computation above.
    auto buildParamAttr = [&](const SmallVector<int64_t> &values) -> Attribute {
      if (values.size() == 1)
        return rewriter.getI64IntegerAttr(values[0]);
      return rewriter.getDenseI64ArrayAttr(values);
    };
    Attribute strideAttr = buildParamAttr(*stride);
    Attribute dilationAttr = buildParamAttr(*dilation);
    Attribute paddingAttr = buildParamAttr(*padding);

    auto newOp = rewriter.create<hfusion::Conv2DOp>(
        loc, ins, initTensor, strideAttr, paddingAttr, dilationAttr,
        static_cast<int32_t>(groups));

    rewriter.replaceOp(op, newOp.getResult());

    return success();
  }
};
} // namespace

namespace {
struct TritonToHFusionPass
    : public mlir::triton::impl::TritonToHFusionBase<TritonToHFusionPass> {
  bool compileOn91095 = false;
  void runOnOperation() override;
};
} // namespace

void TritonToHFusionPass::runOnOperation() {
  auto module = getOperation();

  // Use greedy pattern rewriter for simpler pattern matching
  // Patterns decide themselves whether to convert (via returning
  // success/failure)
  RewritePatternSet patterns(&getContext());
  // On 950 (910B4/91095), histogram is handled by
  // TTOpConverters::HistogramConverter in TritonToLinalg pass. On other
  // targets, use the HFusion lowering path.
  if (!compileOn91095) {
    patterns.add<TritonHistogramToHFusionConversion>(patterns.getContext());
  }
  patterns.add<TritonFpToFpToHFusionConversion>(patterns.getContext());
  patterns.add<TritonModToHFusionConversion>(patterns.getContext());
  patterns.add<TritonConv1dToHFusionConversion>(patterns.getContext());
  patterns.add<TritonConv2dToHFusionConversion>(patterns.getContext());

  // Apply patterns with greedy rewriting
  // This allows patterns to return failure() without causing pass failure
  if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
    signalPassFailure();
    return;
  }

  // Decompose masked histograms directly in TritonToHFusion before handing
  // them to external CANN compilers that may not support masked
  // hfusion.histogram lowering.
  IRRewriter rewriter(&getContext());
  auto result = module.walk([&](hfusion::HistogramOp op) {
    if (!op.getMask())
      return WalkResult::advance();
    auto decomposed = decomposeMaskedHistogram(rewriter, op);
    if (failed(decomposed)) {
      op.emitError("failed to decompose masked histogram");
      return WalkResult::interrupt();
    }
    rewriter.replaceOp(op, *decomposed);
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    signalPassFailure();
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTritonToHFusionPass(bool compileOn91095) {
  auto pass = std::make_unique<TritonToHFusionPass>();
  pass->compileOn91095 = compileOn91095;
  return pass;
}
