#include "TritonBufferOpt/BufferOptimizations.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <limits>
#include <optional>

using namespace mlir;

namespace mlir::triton::bufferopt {

namespace {

struct PendingFold {
  tensor::ExtractOp extract;
  tensor::ReshapeOp reshape;
  linalg::BroadcastOp broadcast;
  tensor::EmptyOp init;
  arith::ConstantOp shape;
  int64_t innerDim;
  int64_t broadcastDim;
};

int64_t signedMaximum(unsigned indexBits) {
  return indexBits >= 64 ? std::numeric_limits<int64_t>::max()
                         : (int64_t{1} << (indexBits - 1)) - 1;
}

std::optional<PendingFold> matchFold(tensor::ExtractOp extract,
                                     int64_t indexLimit) {
  auto reshape = extract.getTensor().getDefiningOp<tensor::ReshapeOp>();
  if (!reshape || extract.getIndices().size() != 1)
    return std::nullopt;

  auto resultType = dyn_cast<RankedTensorType>(reshape.getResult().getType());
  if (!resultType || resultType.getRank() != 1 ||
      !resultType.hasStaticShape() || resultType.getDimSize(0) <= 0)
    return std::nullopt;

  Value reshapeSource = reshape.getSource();
  auto broadcast = reshapeSource.getDefiningOp<linalg::BroadcastOp>();
  if (!broadcast || broadcast->getNumResults() != 1 ||
      broadcast->getResult(0) != reshapeSource)
    return std::nullopt;

  auto inputType = dyn_cast<RankedTensorType>(broadcast.getInput().getType());
  auto outputType =
      dyn_cast<RankedTensorType>(broadcast->getResult(0).getType());
  if (!inputType || !outputType || inputType.getRank() != 1 ||
      outputType.getRank() != 2 || !inputType.hasStaticShape() ||
      !outputType.hasStaticShape())
    return std::nullopt;

  ArrayRef<int64_t> dimensions = broadcast.getDimensions();
  if (dimensions.size() != 1 || (dimensions[0] != 0 && dimensions[0] != 1))
    return std::nullopt;

  int64_t outerDim = outputType.getDimSize(0);
  int64_t innerDim = outputType.getDimSize(1);
  int64_t inputDim = inputType.getDimSize(0);
  if (outerDim <= 0 || innerDim <= 0 || inputDim <= 0)
    return std::nullopt;
  if ((dimensions[0] == 0 && innerDim != inputDim) ||
      (dimensions[0] == 1 && outerDim != inputDim))
    return std::nullopt;
  if (innerDim > indexLimit || outerDim > indexLimit / innerDim)
    return std::nullopt;
  if (resultType.getDimSize(0) != outerDim * innerDim)
    return std::nullopt;

  Value index = extract.getIndices()[0];
  if (!index.getType().isIndex())
    return std::nullopt;

  tensor::EmptyOp init;
  if (Value initValue = broadcast.getInit())
    init = initValue.getDefiningOp<tensor::EmptyOp>();
  arith::ConstantOp shape;
  if (Value shapeValue = reshape.getShape())
    shape = shapeValue.getDefiningOp<arith::ConstantOp>();
  return PendingFold{extract, reshape,  broadcast,    init,
                     shape,   innerDim, dimensions[0]};
}

} // namespace

void foldIndexBroadcast(ModuleOp module) {
  IRRewriter rewriter(module.getContext());
  unsigned indexBits = DataLayout(module)
                           .getTypeSizeInBits(rewriter.getIndexType())
                           .getFixedValue();
  int64_t indexLimit = signedMaximum(indexBits);

  SmallVector<PendingFold> folds;
  module.walk([&](tensor::ExtractOp extract) {
    if (std::optional<PendingFold> fold = matchFold(extract, indexLimit))
      folds.push_back(*fold);
  });
  if (folds.empty())
    return;

  SmallPtrSet<Operation *, 8> reshapes;
  SmallPtrSet<Operation *, 8> broadcasts;
  SmallPtrSet<Operation *, 8> inits;
  SmallPtrSet<Operation *, 8> shapes;
  for (PendingFold &fold : folds) {
    rewriter.setInsertionPoint(fold.extract);
    Location loc = fold.extract.getLoc();
    Value divisor = rewriter.create<arith::ConstantIndexOp>(loc, fold.innerDim);
    Value linearIndex;
    if (fold.broadcastDim == 0) {
      linearIndex = rewriter
                        .create<arith::RemUIOp>(
                            loc, fold.extract.getIndices()[0], divisor)
                        .getResult();
    } else {
      linearIndex = rewriter
                        .create<arith::DivUIOp>(
                            loc, fold.extract.getIndices()[0], divisor)
                        .getResult();
    }
    auto newExtract = rewriter.create<tensor::ExtractOp>(
        loc, fold.broadcast.getInput(), ValueRange{linearIndex});
    newExtract->setAttrs(fold.extract->getAttrs());
    rewriter.replaceOp(fold.extract, newExtract.getResult());

    reshapes.insert(fold.reshape.getOperation());
    broadcasts.insert(fold.broadcast.getOperation());
    if (fold.init)
      inits.insert(fold.init.getOperation());
    if (fold.shape)
      shapes.insert(fold.shape.getOperation());
  }

  for (Operation *reshape : reshapes)
    if (reshape->use_empty())
      rewriter.eraseOp(reshape);
  for (Operation *broadcast : broadcasts)
    if (broadcast->use_empty())
      rewriter.eraseOp(broadcast);
  for (Operation *init : inits)
    if (init->use_empty())
      rewriter.eraseOp(init);
  for (Operation *shape : shapes)
    if (shape->use_empty())
      rewriter.eraseOp(shape);
}

} // namespace mlir::triton::bufferopt
