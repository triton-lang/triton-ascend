#include <cstdint>
#include <optional>

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Support/LLVM.h"

#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "ascend/include/DynamicCVPipeline/PlanComputeBlock/Common.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

static constexpr const char *DEBUG_TYPE = "dynamic-cv-pipeline-utils";
#define DBGS(...) LLVM_DEBUG(llvm::dbgs() << __VA_ARGS__)
#define LOG_DEBUG(...) DBGS("[" << DEBUG_TYPE << "] " << __VA_ARGS__)

namespace mlir {
namespace CVPipeline {

static bool g_enableUBRefineOpt = false;

CoreType getOpCoreType(Operation *op) {
  if (!op) {
    return CoreType::UNDETERMINED;
  }
  if (auto a = op->getAttrOfType<StringAttr>(kCoreType)) {
    return fromStrCoreType(a.getValue());
  }
  return CoreType::UNDETERMINED;
}

llvm::LogicalResult verifyOpBlockId(Operation *op) {
  if (!op) {
    return llvm::failure();
  }

  auto blockId = op->getAttrOfType<IntegerAttr>(kBlockId);
  if (blockId && blockId.getInt() < 0) {
    std::string_view errorPass = "previous passes";
    auto diag = op->emitError()
                << "block id should not be negative! Please report to ";
    switch (getOpCoreType(op)) {
    case CoreType::CUBE_ONLY:
      diag << "PlanCubePass";
      break;
    case CoreType::VECTOR_ONLY:
      diag << "PlanVectorPass";
      break;
    default:
      diag << "previous passes";
    }
    return llvm::failure();
  }

  return llvm::success();
}

std::optional<int> getOpBlockId(Operation *op) {
  if (!op) {
    return std::nullopt;
  }
  auto blockIdAttr = op->getAttrOfType<IntegerAttr>(kBlockId);
  if (!blockIdAttr) {
    return std::nullopt;
  }

  return blockIdAttr.getInt();
}

int getAvailableBlockId(ModuleOp module) {
  int maxBlockId = -1;
  module.walk([&](Operation *op) {
    auto blockIdOpt = getOpBlockId(op);
    if (blockIdOpt) {
      int currentId = *blockIdOpt;
      if (currentId > maxBlockId) {
        maxBlockId = currentId;
      }
    }
  });
  return maxBlockId + 1;
}

void setFallbackAttr(ModuleOp module, int errorCode) {
  OpBuilder builder(module.getContext());
  module->setAttr(CVPipeline::ERRCODE_ATTR,
                  builder.getI32IntegerAttr(errorCode));
}

bool usesLegacyLoadPipeline(Operation *op) {
  auto module = dyn_cast<ModuleOp>(op);
  if (!module) {
    module = op->getParentOfType<ModuleOp>();
  }
  return module && module->hasAttr(kLegacyLoadPipeline);
}

bool hasFallbackAttr(ModuleOp module) {
  return module->hasAttr(CVPipeline::ERRCODE_ATTR);
}

static bool isTensorComputeOpLegacy(Operation *op) {
  if (llvm::isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp,
                tensor::EmptyOp>(op)) {
    return false;
  }
  bool allOperandsTensor = llvm::all_of(op->getOperands(), [](Value operand) {
    return llvm::isa<RankedTensorType>(operand.getType());
  });
  bool allResultsTensor = llvm::all_of(op->getResults(), [](Value result) {
    return llvm::isa<RankedTensorType>(result.getType());
  });
  return allOperandsTensor && allResultsTensor;
}

// Keep this whitelist aligned with NPUIR ArithToHFusion and InlineBrc.
// The dynamic CV pipeline targets regbase; do not look through casts here.
static bool isDirectInlineBrcArithUser(Operation *op) {
  if (!llvm::all_of(op->getOperandTypes(),
                    [](Type type) { return isa<RankedTensorType>(type); }) ||
      op->getNumResults() != 1) {
    return false;
  }
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  // Static shapes guarantee a fresh tensor.empty destination during lowering.
  if (!resultType || !resultType.hasStaticShape()) {
    return false;
  }

  if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
    switch (cmp.getPredicate()) {
    case arith::CmpFPredicate::ORD:
    case arith::CmpFPredicate::UNO:
    case arith::CmpFPredicate::AlwaysTrue:
    case arith::CmpFPredicate::AlwaysFalse:
      return false;
    default:
      return true;
    }
  }
  if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
    // Ordered i1 comparisons introduce casts; only accept direct lowering.
    // Since we disscuss about fill's user, operands in op are allways
    // RankedTensorType, so we can safely use getElementTypeOrSelf to get the
    // element type.
    return !getElementTypeOrSelf(cmp.getLhs().getType()).isInteger(1) ||
           cmp.getPredicate() == arith::CmpIPredicate::eq ||
           cmp.getPredicate() == arith::CmpIPredicate::ne;
  }
  return isa<arith::AddFOp, arith::AddIOp, arith::SubFOp, arith::SubIOp,
             arith::MulFOp, arith::MulIOp, arith::DivFOp, arith::DivSIOp,
             arith::DivUIOp, arith::MaxSIOp, arith::MaxUIOp, arith::MinSIOp,
             arith::MinUIOp, arith::NegFOp, arith::AndIOp, arith::OrIOp,
             arith::XOrIOp, arith::MinNumFOp, arith::MinimumFOp,
             arith::MaxNumFOp, arith::MaximumFOp, arith::RemFOp, arith::RemSIOp,
             arith::RemUIOp, arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp,
             arith::FloorDivSIOp, arith::CeilDivSIOp, arith::CeilDivUIOp,
             arith::SelectOp>(op);
}

static bool isFillEliminableByInlineBrc(linalg::FillOp fillOp) {
  if (fillOp->getNumResults() != 1 || fillOp.getInputs().size() != 1 ||
      !fillOp.getInputs().front().getType().isIntOrFloat() ||
      !isa<RankedTensorType>(fillOp->getResult(0).getType())) {
    return false;
  }

  // Every use must disappear before the fill can be excluded from the count.
  // Arith users have no DPS inits and lower to fresh destinations above.
  return llvm::all_of(fillOp->getResult(0).getUsers(),
                      isDirectInlineBrcArithUser);
}

bool isTensorComputeOp(Operation *op) {
  auto funcOp = op->getParentOfType<func::FuncOp>();
  if (funcOp) {
    constexpr llvm::StringLiteral legacyFuncNames[]{"pcb10_tc01_kernel"};
    if (llvm::is_contained(legacyFuncNames, funcOp.getSymName())) {
      return isTensorComputeOpLegacy(op);
    }
  }
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    if (linalg::isaCopyOpInterface(linalgOp)) {
      return false;
    }
    auto genericOp = dyn_cast<linalg::GenericOp>(op);
    if (genericOp && linalg::isaBroadcastOpInterface(genericOp).has_value()) {
      return false;
    }
    if (auto fillOp = dyn_cast<linalg::FillOp>(op)) {
      auto input = fillOp.getInputs()[0];
      auto constantOp = input.getDefiningOp<arith::ConstantOp>();
      if (constantOp) {
        return false;
      }
      if (isFillEliminableByInlineBrc(fillOp)) {
        return false;
      }
    }
    return true;
  }

  if (op->hasTrait<mlir::OpTrait::Elementwise>()) {
    return llvm::any_of(op->getResultTypes(),
                        [](Type t) { return isa<RankedTensorType>(t); });
  }
  return false;
}

bool isVectorOnlyOp(Operation *op) {
  if (!op) {
    return false;
  }

  return llvm::TypeSwitch<Operation *, bool>(op)
      .Case([](linalg::ReduceOp) { return true; })
      .Case<arith::SelectOp, math::FloorOp, math::CeilOp>([](Operation *op) {
        return isa<RankedTensorType>(op->getResult(0).getType());
      })
      .Default([](auto) { return false; });
}

bool isSyncOp(Operation *op) {
  return isa<gpu::BarrierOp, hivm::SyncBlockOp, hivm::SyncBlockWaitOp,
             hivm::SyncBlockSetOp>(op);
}

bool isExternalSyncOp(Operation *op) {
  return isSyncOp(op) &&
         op->getAttrOfType<IntegerAttr>(CVPipeline::kExternalSync);
}

void setSubBlockId(Operation *op, int subBlockId) {
  OpBuilder builder(op->getContext());
  op->setAttr(CVPipeline::kSubBlock, builder.getI32IntegerAttr(subBlockId));
}

bool isScfOp(Operation *op) {
  return llvm::isa<scf::SCFDialect>(op->getDialect());
}

// Check nextOp is only user of preOp
bool isOnlyDirectlyUse(Operation *preOp, Operation *nextOp,
                       const CVPipeline::MemoryDependenceGraph &memGraph) {
  if (!preOp || !nextOp) {
    return false;
  }
  SmallVector<Operation *> allusers;
  allusers.append(preOp->getUsers().begin(), preOp->getUsers().end());
  for (auto memUser : memGraph.getExecAfter(preOp)) {
    allusers.push_back(memUser);
  }
  if (allusers.size() != 1) {
    return false;
  }
  return (*allusers.begin()) == nextOp;
}

static CoreType getCoreTypeOfSimpleOpOrCfImpl(Operation *op) {
  if (!llvm::isa<RegionBranchOpInterface>(op)) {
    return getOpCoreType(op);
  }

  CoreType coreType = CoreType::UNDETERMINED;
  Operation *failingOp = nullptr;

  const bool legacy = usesLegacyLoadPipeline(op);
  // Recurse through control flow, but keep packed scopes atomic: they do
  // implement RegionBranchOpInterface, yet only their shell is classified.
  op->walk<WalkOrder::PreOrder>([&](Operation *subOp) -> WalkResult {
    if ((llvm::isa<RegionBranchOpInterface>(subOp) &&
         (legacy || !llvm::isa<scope::ScopeOp>(subOp))) ||
        subOp->hasTrait<OpTrait::IsTerminator>()) {
      return WalkResult::advance();
    }

    CoreType currCoreType = getOpCoreType(subOp);
    // we have met a simple op without core type
    if (currCoreType == CoreType::UNDETERMINED) {
      coreType = CoreType::UNDETERMINED;
      failingOp = subOp;
      return WalkResult::interrupt();
    }

    if (coreType == CoreType::UNDETERMINED) {
      coreType = currCoreType;
    } else if (currCoreType != coreType) {
      // some ops have different core type
      coreType = CoreType::CUBE_AND_VECTOR;
      return WalkResult::interrupt();
    }

    // skip sub-op
    return WalkResult::skip();
  });

  (void)failingOp;
  LOG_DEBUG("CoreType of RegionBranchOp is " << coreType << ": " << *op
                                             << "\n");
  LLVM_DEBUG({
    if (coreType == CoreType::UNDETERMINED && failingOp != nullptr) {
      llvm::dbgs() << "\nCoreType is UNDETERMINED due to " << *failingOp;
    }
  });
  return coreType;
}

CoreType getCoreTypeOfSimpleOpOrCf(Operation *op) {
  if (op == nullptr) {
    return CoreType::UNDETERMINED;
  }
  // A packed scope is an atomic unit carrying its authoritative core type;
  // never re-derive it by walking the (deliberately unclassified) body.
  if (llvm::isa<scope::ScopeOp>(op)) {
    return getOpCoreType(op);
  }
  if (!llvm::isa<RegionBranchOpInterface>(op)) {
    return getOpCoreType(op);
  }
  auto funcOp = op->getParentOfType<func::FuncOp>();
  if (funcOp) {
    constexpr llvm::StringLiteral regionalDisabledOps[1]{""};
    if (llvm::is_contained(regionalDisabledOps, funcOp.getSymName())) {
      return CoreType::UNDETERMINED;
    }
  }
  return getCoreTypeOfSimpleOpOrCfImpl(op);
}

/** Determines if a value is "scalar-like" based on the following criteria:
 1. True scalar types (integer, index, or float)
 2. Tensor types with empty shape (e.g., tensor<f32>)
 3. Constant tensors where all elements have the same value (splat constants)
 4. Tensors with shape where all dimensions equal 1 (single-element tensors)
 */
bool isScalarLike(Value value) {
  Type type = value.getType();
  auto shapedType = dyn_cast<ShapedType>(type);

  // 1. true scalar (int / index / float)
  if (!shapedType) {
    return type.isIntOrIndexOrFloat();
  }

  // 2. tensor with empty shape (e.g. tensor<f32>)
  ArrayRef<int64_t> shape = shapedType.getShape();
  if (shape.empty()) {
    return true;
  }

  // 3. splat constant tensor (all elements identical)
  Attribute attr;
  if (matchPattern(value, m_Constant(&attr))) {
    auto denseAttr = dyn_cast<DenseIntOrFPElementsAttr>(attr);
    return denseAttr && denseAttr.isSplat() &&
           denseAttr.getElementType().isIntOrIndexOrFloat();
  }

  // 4. single-element tensor (all dims == 1)
  return llvm::all_of(shape, [](int64_t dim) { return dim == 1; });
}

bool isStoreLike(mlir::Operation *op) {
  if (isa<bufferization::MaterializeInDestinationOp, hivm::StoreOp>(op)) {
    return true;
  }
  return false;
}

bool isViewLike(mlir::Operation *op) {
  if (isa<tensor::ExtractSliceOp, ViewLikeOpInterface>(op)) {
    return true;
  }
  return false;
}

bool isZeroFillValue(mlir::Value v) {
  auto fill = v.getDefiningOp<linalg::FillOp>();
  if (!fill) {
    return false;
  }
  if (fill.getInputs().empty()) {
    return false;
  }
  Value insVal = fill.getInputs()[0];
  auto constOp = insVal.getDefiningOp<arith::ConstantOp>();
  if (!constOp) {
    return false;
  }
  Attribute value = constOp.getValue();
  if (auto intAttr = dyn_cast<IntegerAttr>(value)) {
    return intAttr.getValue().isZero();
  }
  if (auto fpAttr = dyn_cast<FloatAttr>(value)) {
    return fpAttr.getValue().isZero();
  }
  return false;
}

bool isZeroAdd(mlir::Operation *op) {
  if (isa<arith::AddFOp, arith::AddIOp>(op)) {
    Value lhs = op->getOperand(0);
    Value rhs = op->getOperand(1);
    if (isZeroFillValue(lhs) || isZeroFillValue(rhs)) {
      return true;
    }
    return false;
  }
  return false;
}

// Read the `hivm.tightly_coupled_buffer<N>` id attached to a `memref.alloc`
// via its `annotation.mark` user. Returns nullopt when no annotation with
// a concrete id is present, or when `allocVal` is null.
std::optional<int> getTightlyCoupledBufferId(Value allocVal) {
  if (!allocVal) {
    return std::nullopt;
  }
  for (Operation *user : allocVal.getUsers()) {
    if (auto tcbAttr = user->getAttrOfType<hivm::HIVMTightlyCoupledBufferAttr>(
            CVPipeline::kTightlyCoupledBufferAttr)) {
      auto id = tcbAttr.getId();
      if (id.has_value()) {
        return id;
      }
    }
  }
  return std::nullopt;
}

// Walk back through opaque memref casts to recover the underlying
// `memref.alloc` that backs a `bufferization.to_tensor`'s source.
Value traceBackToMemrefAlloc(Value v) {
  while (true) {
    if (auto cast = v.getDefiningOp<memref::MemorySpaceCastOp>()) {
      v = cast.getSource();
      continue;
    }
    if (auto cast = v.getDefiningOp<memref::CastOp>()) {
      v = cast.getSource();
      continue;
    }
    break;
  }
  return v;
}

bool allResultHasOneUser(Operation *op) {
  bool ret = true;
  for (Value result : op->getResults()) {
    if (!result.hasOneUse()) {
      ret = false;
      break;
    }
  }
  return ret;
}

int64_t getBTSizeFromValidBroadcastOp(linalg::BroadcastOp broadcastOp) {
  auto insType =
      dyn_cast<RankedTensorType>(broadcastOp.getDpsInputs()[0].getType());
  auto outsType =
      dyn_cast<RankedTensorType>(broadcastOp.getDpsInits()[0].getType());
  if (!insType || !outsType) {
    return -1;
  }
  // Only match 1D -> 2D broadcast
  if (insType.getRank() != 1 || outsType.getRank() != 2) {
    return -1;
  }
  // Must be static shape to compute size
  if (!insType.hasStaticShape()) {
    return -1;
  }
  // Only match broadcast along dimension 0 (dimensions = [0])
  // This means output dimension 0 is broadcast, so input dimension 0 maps to
  // output dimension 1, creating a [N] -> [M, N] broadcast (typical matmul bias
  // usage where each row has the same bias)
  auto dimensions = broadcastOp.getDimensions();
  if (dimensions.size() != 1 || dimensions[0] != 0) {
    return -1;
  }
  // Verify output shape[1] == input shape[0] for correct broadcast semantics
  auto outShape = outsType.getShape();
  auto inShape = insType.getShape();
  if (outShape[1] != inShape[0]) {
    return -1;
  }
  // Check if the source data fits within the cache table buffer (4KB)
  constexpr int64_t CACHE_TABLE_BUFFER_SIZE = 4096;
  int64_t numElements = 1;
  for (int64_t dim : inShape) {
    numElements *= dim;
  }
  int64_t sizeBytes =
      numElements * (insType.getElementTypeBitWidth() / BYTE_SIZE);
  return sizeBytes;
}

Block *MainLoop::getBody() const { return body; }

Operation *MainLoop::getOperation() const { return op; }

MLIRContext *MainLoop::getContext() const { return op->getContext(); }

Location MainLoop::getLoc() const { return op->getLoc(); }

Block *MainLoop::getBlock() const { return op->getBlock(); }

Block::iterator MainLoop::getIterator() const { return op->getIterator(); }

Operation *MainLoop::operator->() const { return op; }

bool MainLoop::isWhile() const { return isa<scf::WhileOp>(op); }

SmallVector<Value> MainLoop::getIterArgs() const {
  SmallVector<Value> result;
  if (auto f = dyn_cast<scf::ForOp>(op)) {
    result.append(f.getRegionIterArgs().begin(), f.getRegionIterArgs().end());
  } else if (auto w = dyn_cast<scf::WhileOp>(op)) {
    Block::BlockArgListType args = w.getAfterBody()->getArguments();
    result.append(args.begin(), args.end());
  }
  return result;
}

SmallVector<Value> MainLoop::getBeforeIterArgs() const {
  SmallVector<Value> result;
  if (auto w = dyn_cast<scf::WhileOp>(op)) {
    Block::BlockArgListType args = w.getBeforeBody()->getArguments();
    result.append(args.begin(), args.end());
  }
  return result;
}

MainLoop::MainLoop(Operation *loopOp) {
  op = loopOp;
  if (auto f = dyn_cast<scf::ForOp>(loopOp)) {
    body = f.getBody();
  } else if (auto w = dyn_cast<scf::WhileOp>(loopOp)) {
    body = w.getAfterBody();
  }
}

scf::YieldOp MainLoop::getLoopYieldOp(Operation *loopOp) {
  if (auto forOp = dyn_cast<scf::ForOp>(loopOp)) {
    return dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(loopOp)) {
    return dyn_cast<scf::YieldOp>(whileOp.getAfter().front().getTerminator());
  }
  return {};
}

int getLoopCarriedArgIndex(Value argValue, Block *block) {
  if (!block || !block->mightHaveTerminator()) {
    return -1;
  }

  auto barg = dyn_cast_if_present<BlockArgument>(argValue);
  if (!barg || barg.getOwner() != block) {
    return -1;
  }

  auto *parentOp = block->getParentOp();
  if (!isa<scf::ForOp, scf::WhileOp>(parentOp)) {
    return -1;
  }

  auto *terminator = block->getTerminator();
  if (!llvm::isa_and_present<scf::YieldOp>(terminator)) {
    return -1;
  }

  int numArgs = block->getNumArguments();
  int numYieldOperands = terminator->getNumOperands();
  int offset = numArgs - numYieldOperands;
  int argIdx = barg.getArgNumber() - offset;

  if (argIdx < 0 || argIdx >= numYieldOperands) {
    return -1;
  }

  return argIdx;
}

OpOperand *getLoopCarriedUpdateOperand(Value value, Block *loopBlock) {
  int index = getLoopCarriedArgIndex(value, loopBlock);
  if (index == -1) {
    return nullptr;
  }
  auto *yieldOp = loopBlock->getTerminator();
  if (yieldOp == nullptr || !isa<scf::YieldOp>(yieldOp)) {
    return nullptr;
  }
  return &yieldOp->getOpOperand(index);
}

int getTensorIterArgIndex(Value v, ArrayRef<Value> iterArgs) {
  for (unsigned i = 0; i < iterArgs.size(); ++i) {
    if (v == iterArgs[i] && isa<RankedTensorType>(iterArgs[i].getType())) {
      return i;
    }
  }
  return -1;
}

std::optional<hivm::FixpipePreQuantMode> getFixpipePreQuantMode(Operation *op) {
  if (!isa<arith::TruncFOp, arith::TruncIOp>(op)) {
    return std::nullopt;
  }

  // Exclude scalars: only shaped types are valid for fixpipe pre_quant.
  auto resultType = dyn_cast<ShapedType>(op->getResult(0).getType());
  if (!resultType) {
    return std::nullopt;
  }

  Type inElemType =
      cast<ShapedType>(op->getOperand(0).getType()).getElementType();
  Type outElemType = resultType.getElementType();

  if (isa<Float32Type>(inElemType) && isa<BFloat16Type>(outElemType)) {
    return hivm::FixpipePreQuantMode::F322BF16;
  }
  if (isa<Float32Type>(inElemType) && isa<Float16Type>(outElemType)) {
    return hivm::FixpipePreQuantMode::F322F16;
  }
  if (inElemType.isInteger(32) && outElemType.isInteger(8)) {
    return hivm::FixpipePreQuantMode::S322I8;
  }
  return std::nullopt;
}

bool isFixpipeQuantScaleHint(Operation *op) {
  return isa<annotation::MarkOp>(op) && op->hasAttr(kInlinableQuantScaleAttr);
}

std::optional<FixpipeOutputCastInfo> matchFixpipeOutputCast(Operation *castOp) {
  if (!castOp)
    return std::nullopt;
  auto preQuantMode = getFixpipePreQuantMode(castOp);
  if (!preQuantMode || *preQuantMode != hivm::FixpipePreQuantMode::F322F16)
    return std::nullopt;

  auto castOutputType =
      dyn_cast<RankedTensorType>(castOp->getResult(0).getType());
  if (!castOutputType || !castOutputType.hasStaticShape())
    return std::nullopt;

  Value producerValue = castOp->getOperand(0);
  SmallVector<Operation *, 4> foldedOps{castOp};
  bool writesNZ = false;
  linalg::FillOp scaleSplatOp;
  Value quantScale;

  // FIXPIPE accepts one scalar f32 scale. Tensor lowering represents that scale
  // as linalg.fill(scalar) followed by a no-fastmath elementwise multiply.
  auto matchScalarSplat =
      [](Value value) -> std::optional<std::pair<linalg::FillOp, Value>> {
    auto fill = value.getDefiningOp<linalg::FillOp>();
    if (!fill)
      return std::nullopt;
    Value scalar = fill.getInputs()[0];
    if (!scalar.getType().isF32())
      return std::nullopt;
    return std::make_pair(fill, scalar);
  };

  // Layout conversion and scalar scaling commute for this FIXPIPE operation, so
  // accept either ordering while allowing at most one of each operation.
  for (unsigned i = 0; i != 2; ++i) {
    if (!quantScale) {
      if (auto mul = producerValue.getDefiningOp<arith::MulFOp>()) {
        if (mul.getFastmath() != arith::FastMathFlags::none ||
            !llvm::any_of(mul->getUsers(), isFixpipeQuantScaleHint))
          return std::nullopt;
        auto lhsScale = matchScalarSplat(mul.getLhs());
        auto rhsScale = matchScalarSplat(mul.getRhs());
        if (lhsScale.has_value() == rhsScale.has_value())
          return std::nullopt;
        auto scale = lhsScale ? *lhsScale : *rhsScale;
        foldedOps.push_back(mul);
        scaleSplatOp = scale.first;
        quantScale = scale.second;
        producerValue = lhsScale ? mul.getRhs() : mul.getLhs();
        continue;
      }
    }

    if (!writesNZ) {
      if (auto convert = producerValue.getDefiningOp<hivm::ConvertLayoutOp>()) {
        auto srcType =
            dyn_cast<RankedTensorType>(convert.getSource().getType());
        auto dstType = dyn_cast<RankedTensorType>(convert.getType());
        auto fractalSizes = convert.getDstLayout().getFractalSizes();
        if (!srcType || !dstType || !srcType.hasStaticShape() ||
            !dstType.hasStaticShape() || srcType.getRank() != 2 ||
            dstType.getRank() != 4 ||
            convert.getSrcLayout().getTransposeValue().value_or(false) ||
            convert.getDstLayout().getTransposeValue().value_or(false) ||
            convert.getSrcLayout().getDataLayout() != hivm::DataLayout::ND ||
            convert.getDstLayout().getDataLayout() !=
                hivm::DataLayout::Fractal ||
            !fractalSizes ||
            fractalSizes.asArrayRef() != ArrayRef<int64_t>({16, 16}))
          return std::nullopt;

        int64_t m = srcType.getDimSize(0);
        int64_t n = srcType.getDimSize(1);
        if (m % 16 != 0 || n % 16 != 0 ||
            dstType.getShape() != ArrayRef<int64_t>({n / 16, m / 16, 16, 16}))
          return std::nullopt;

        writesNZ = true;
        foldedOps.push_back(convert);
        producerValue = convert.getSource();
        continue;
      }
    }
    break;
  }

  auto matmulOp = producerValue.getDefiningOp<linalg::MatmulOp>();
  auto matmulType =
      matmulOp ? dyn_cast<RankedTensorType>(matmulOp.getResult(0).getType())
               : RankedTensorType{};
  if (!matmulOp || !matmulType || !matmulType.hasStaticShape() ||
      matmulType.getRank() != 2)
    return std::nullopt;

  if (quantScale) {
    auto module = castOp->getParentOfType<ModuleOp>();
    if (!module || !hacc::utils::isAscend950(module))
      return std::nullopt;
    preQuantMode = hivm::FixpipePreQuantMode::QF322F16_PRE;
    foldedOps.push_back(scaleSplatOp);
  }

  return FixpipeOutputCastInfo{matmulOp, std::move(foldedOps), quantScale,
                               *preQuantMode, writesNZ};
}

Operation *getSourceThroughCIntermediateOps(Value operand) {
  auto isIntermediateOp = [](Operation *op) {
    return getFixpipePreQuantMode(op).has_value();
  };
  Operation *defOp = operand.getDefiningOp();
  while (defOp && isIntermediateOp(defOp)) {
    defOp = defOp->getOperand(0).getDefiningOp();
  }
  return defOp;
}

CoreType getValueCoreType(Value value) {
  auto result = llvm::dyn_cast_if_present<OpResult>(value);
  if (!result) {
    return UNDETERMINED;
  }
  Operation *defOp = result.getOwner();
  if (defOp->getNumResults() == 1) {
    return getOpCoreType(defOp);
  }
  auto attr = defOp->getAttrOfType<StringAttr>(kCoreType);
  if (!attr) {
    return UNDETERMINED;
  }
  llvm::SmallVector<llvm::StringRef> coreTypeStrs;
  attr.getValue().split(coreTypeStrs, ", ");
  auto resultIdx = result.getResultNumber();
  if (coreTypeStrs.size() <= resultIdx) {
    return UNDETERMINED;
  }
  return fromStrCoreType(coreTypeStrs[resultIdx]);
}

Value getAliasSource(Value value) {
  if (auto barg = dyn_cast<BlockArgument>(value)) {
    auto parentOp = barg.getOwner()->getParentOp();
    if (isa<func::FuncOp>(parentOp)) {
      return nullptr;
    }
    LOG_DEBUG("Warning: " << *parentOp << " carries memref bargs!" << "\n");
    return nullptr;
  }
  return llvm::TypeSwitch<Operation *, Value>(value.getDefiningOp())
      .Case([](ViewLikeOpInterface viewOp) { return viewOp.getViewSource(); })
      .Case([](bufferization::ToTensorOp toTensor) {
        return toTensor.getBuffer();
      })
      .Default([](auto) { return nullptr; });
}

Block *getFirstLoopBlock(Block *block) {
  while (block) {
    Region *parentRegion = block->getParent();
    if (!parentRegion) {
      return nullptr;
    }
    Operation *parentOp = parentRegion->getParentOp();
    if (!parentOp) {
      return nullptr;
    }
    if (isa<scf::ForOp, scf::WhileOp>(parentOp)) {
      return block;
    }
    // Move to the block containing the parent operation.
    block = parentOp->getBlock();
  }

  return nullptr;
}

// op's index-th operation operand is in the same loop block as op, then push it
// to work.
static bool appendOperand(Operation *op, unsigned index, Block *block,
                          SmallVectorImpl<Value> &work) {
  if (!op || index >= op->getNumOperands()) {
    // index errors!
    return false;
  }
  auto nextValue = op->getOperand(index);
  if (auto def = nextValue.getDefiningOp()) {
    if (def->getBlock() == block) {
      work.push_back(nextValue);
      return true;
    }
  }
  return true;
}

Operation *getCommonAncestor(Operation *lhs, Operation *rhs) {
  for (Operation *ancestor = lhs; ancestor;
       ancestor = ancestor->getParentOp()) {
    for (Operation *other = rhs; other; other = other->getParentOp()) {
      if (ancestor == other) {
        return ancestor;
      }
    }
  }
  return nullptr;
}

// Follow SCF forwarding edges, stopping at ordinary defining operations.
Operation *getLoopCarriedOrigin(Value incoming) {
  SmallVector<Value> work{incoming};
  Operation *origin = nullptr;
  while (!work.empty()) {
    Value current = work.pop_back_val();
    auto result = dyn_cast<OpResult>(current);
    if (!result) {
      return nullptr;
    }
    Operation *def = result.getOwner();
    unsigned index = result.getResultNumber();
    if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
      for (Region &region : ifOp->getRegions()) {
        if (region.empty() || !appendOperand(region.front().getTerminator(),
                                             index, &region.front(), work)) {
          return nullptr;
        }
      }
    } else if (auto forOp = dyn_cast<scf::ForOp>(def)) {
      if (!appendOperand(forOp.getBody()->getTerminator(), index,
                         forOp.getBody(), work)) {
        return nullptr;
      }
    } else if (auto whileOp = dyn_cast<scf::WhileOp>(def)) {
      auto condition =
          dyn_cast<scf::ConditionOp>(whileOp.getBeforeBody()->getTerminator());
      if (!condition || index >= condition.getArgs().size()) {
        return nullptr;
      }
      work.push_back(condition.getArgs()[index]);
    } else {
      origin = origin ? getCommonAncestor(origin, def) : def;
      if (!origin) {
        return nullptr;
      }
    }
  }
  return origin;
}

Operation *getLoopCarriedDefOp(Value argValue, Block *block) {
  auto arg = dyn_cast_if_present<BlockArgument>(argValue);
  auto loopBlock = getFirstLoopBlock(block);
  if (!arg || !loopBlock || arg.getOwner() != loopBlock) {
    return nullptr;
  }

  OpOperand *updateOperand = getLoopCarriedUpdateOperand(argValue, loopBlock);
  if (!updateOperand) {
    return nullptr;
  }

  Operation *origin = getLoopCarriedOrigin(updateOperand->get());
  return origin ? getAncestorInBlock(origin, block) : nullptr;
}

} // namespace CVPipeline
} // namespace mlir
