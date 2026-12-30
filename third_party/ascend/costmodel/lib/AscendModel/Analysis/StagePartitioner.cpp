//===- StagePartitioner.cpp - Build semantic Stage IR -------------------===//

#include "AscendModel/Analysis/StagePartitioner.h"
#include "AscendModel/Analysis/LoopWorkloadAnalysis.h"
#include "AscendModel/Analysis/StageMemoryPatternAnalysis.h"
#include "AscendModel/RouteModel/Reduction/ReductionAnalysis.h"
#include "ascend/include/Utils/SuperBlockFactor.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <system_error>
#include <utility>

using namespace mlir;
using namespace mlir::ascend;

namespace {

static double getTypeElementCount(Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type)) {
    if (!shaped.hasStaticShape())
      return 1.0;
    return static_cast<double>(std::max<int64_t>(1, shaped.getNumElements()));
  }
  return 1.0;
}

static Type getScalarElementType(Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type))
    return shaped.getElementType();
  return type;
}

static std::string typeToString(Type type) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  stream << type;
  stream.flush();
  return text;
}

static bool isPointerLikeType(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    type = tensor.getElementType();
  return llvm::StringRef(typeToString(type)).contains("!tt.ptr");
}

static std::optional<unsigned> getMemoryMaskOperandIndex(Operation *operation);
static bool isMemoryMaskOnlyValue(Value value);
/// Shared only while partitioning one immutable TTIR module.
class PartitionLoops {
public:
  struct TripFacts {
    int64_t workloadTripCount;
    bool workloadUsesUpperBound;
    bool workloadUsesFallback;
    bool knownAtMostOne;
  };

  TripFacts tripFacts(Operation *loop, int64_t logicalProgramCountHint) {
    auto key = std::make_pair(loop, logicalProgramCountHint);
    auto it = tripCounts.find(key);
    if (it != tripCounts.end())
      return it->second;

    // Keep the caller-specific fallback and estimate counters out of the cache.
    const auto info = analyzeLoopTripCount(loop, logicalProgramCountHint);
    const auto exact = info.constantTripCount ? info.constantTripCount
                                              : info.launchBoundTripCount;
    TripFacts facts{info.workloadTripCount, info.workloadUsesUpperBound,
                    info.workloadUsesFallback, exact && *exact <= 1};
    tripCounts.try_emplace(key, facts);
    return facts;
  }

  bool shouldSplitLoopBodyIntoStages(Operation *operation);

private:
  llvm::DenseMap<std::pair<Operation *, int64_t>, TripFacts> tripCounts;
  llvm::DenseMap<Operation *, bool> splitDecisions;
};
static bool isGridStrideLoop(Operation *operation);

static bool isAddressOnlyLoopValue(Value root) {
  llvm::SmallVector<Value, 8> worklist{root};
  llvm::DenseSet<Value> visited;
  bool reachesAddressUse = false;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      const llvm::StringRef name = user->getName().getStringRef();
      if (name == "scf.yield" || name == "scf.condition")
        continue;
      if ((name == "tt.load" || name == "tt.store" ||
           name.starts_with("tt.atomic")) &&
          use.getOperandNumber() == 0) {
        reachesAddressUse = true;
        continue;
      }
      if (name == "arith.cmpi" || name == "arith.cmpf") {
        // A comparison feeding only memory masks is addressing boundary
        // logic, rather than a data recurrence.
        if (!llvm::all_of(user->getResults(), isMemoryMaskOnlyValue))
          return false;
        reachesAddressUse = true;
        continue;
      }
      const bool addressForwarding =
          name == "tt.addptr" || name == "tt.advance" || name == "tt.splat" ||
          name == "tt.broadcast" || name == "tt.expand_dims" ||
          name == "arith.addi" || name == "arith.subi" ||
          name == "arith.muli" || name == "arith.index_cast";
      if (!addressForwarding)
        return false;
      if (name == "tt.addptr" || name == "tt.advance")
        reachesAddressUse = true;
      llvm::append_range(worklist, user->getResults());
    }
  }
  return reachesAddressUse;
}

static int64_t getScalarBitWidth(Type type) {
  type = getScalarElementType(type);
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth();
  if (auto floating = dyn_cast<FloatType>(type))
    return floating.getWidth();
  if (isa<IndexType>(type))
    return 64;
  return 0;
}

static double getValueBytes(Value value) {
  const int64_t bits = getScalarBitWidth(value.getType());
  return bits > 0 ? getTypeElementCount(value.getType()) *
                        static_cast<double>(bits) / 8.0
                  : 0.0;
}

static double getOperationElements(Operation *operation) {
  // Histogram result width is the number of bins, while the helper consumes
  // every source element.
  if (operation->getName().getStringRef() == "tt.histogram" &&
      operation->getNumOperands() > 0)
    return getTypeElementCount(operation->getOperand(0).getType());
  double elements = 1.0;
  for (Type type : operation->getResultTypes())
    elements = std::max(elements, getTypeElementCount(type));
  if (operation->getNumResults() == 0)
    for (Value value : operation->getOperands())
      elements = std::max(elements, getTypeElementCount(value.getType()));
  return elements;
}

static std::optional<PartialContinuousTile>
getPartialContinuousTile(Operation *operation,
                         const StageMemoryPatternAnalysis *memoryPatterns) {
  if (!operation || operation->getNumOperands() == 0)
    return std::nullopt;
  if (memoryPatterns)
    return memoryPatterns->lookup(operation);
  ModuleOp module = operation->getParentOfType<ModuleOp>();
  if (!module)
    return std::nullopt;
  return StageMemoryPatternAnalysis(module).lookup(operation);
}

static bool
isIndirectMemoryOperation(Operation *operation,
                          const StageMemoryPatternAnalysis *memoryPatterns) {
  if (memoryPatterns)
    if (auto known = memoryPatterns->hasUnstructuredAxes(operation))
      return *known;
  return isLoadedIndexDependentMemoryOp(operation);
}

static bool hasTensorResult(Operation *operation) {
  return llvm::any_of(operation->getResultTypes(),
                      [](Type type) { return isa<ShapedType>(type); });
}

static bool isDotOperationName(llvm::StringRef name) {
  return name == "tt.dot" || name == "tt.dot_scaled";
}

static bool isSaturatedComputeFallback(Operation *operation) {
  if (!operation)
    return false;
  const llvm::StringRef name = operation->getName().getStringRef();
  if (name == "arith.constant" || name == "arith.cmpi" ||
      name == "arith.cmpf" || name == "arith.select" ||
      name == "arith.bitcast" || name == "tt.bitcast" ||
      name == "tt.int_to_ptr" || name == "tt.ptr_to_int" ||
      name == "tt.addptr" || name == "tt.advance" || name == "tt.splat" ||
      name == "tt.unsplat" || name == "tt.broadcast" ||
      name == "tt.expand_dims" || name == "tt.reshape" || name == "tt.cat" ||
      name == "tt.join" || name == "tt.split" || name == "tt.make_range" ||
      name == "tt.get_program_id" || name == "tt.get_num_programs" ||
      name == "tt.make_tensor_ptr" || name == "tt.make_tensor_descriptor" ||
      name == "tt.load" || name == "tt.store" || name == "tt.gather" ||
      name == "tt.atomic_rmw" || name == "tt.atomic_cas" || name == "tt.dot" ||
      name == "tt.dot_scaled" || name == "tt.reduce" || name == "tt.scan" ||
      name == "tt.histogram" || name == "tt.trans" ||
      name == "tt.descriptor_load" || name == "tt.descriptor_store" ||
      name == "tt.descriptor_reduce" || name == "tt.descriptor_gather" ||
      name == "tt.descriptor_scatter")
    return false;

  const bool hasNumericResult =
      llvm::any_of(operation->getResultTypes(), [](Type type) {
        Type scalar = getScalarElementType(type);
        return isa<FloatType, IntegerType, IndexType>(scalar);
      });
  const bool hasNumericOperand =
      llvm::any_of(operation->getOperandTypes(), [](Type type) {
        Type scalar = getScalarElementType(type);
        return isa<FloatType, IntegerType, IndexType>(scalar);
      });

  // Arithmetic and math dialect operations with a numeric result are executable
  // ALU work.
  if (name.starts_with("arith.") || name.starts_with("math."))
    return hasNumericResult;

  // Triton elementwise operations that survive into TTIR.
  if (name == "tt.mulhiui" || name == "tt.extern_elementwise")
    return hasNumericResult;
  if (name == "tt.elementwise_inline_asm")
    return hasNumericResult ||
           (operation->getNumResults() == 0 && hasNumericOperand);

  // Registered elementwise numeric ops and future TTIR numeric ops both keep a
  // non-zero execution floor; pointer-valued operations remain excluded.
  if (!operation->hasTrait<OpTrait::Elementwise>())
    // Keep future TTIR numeric execution visible even when the new operation
    // does not declare Elementwise.
    return name.starts_with("tt.") && hasNumericResult;
  return hasNumericResult;
}

static std::string getProfileOperationName(Operation *operation) {
  const llvm::StringRef name = operation->getName().getStringRef();
  // Tensor remainder keeps one rate per signedness across widths.
  if (name == "arith.remsi" || name == "arith.remui")
    return name == "arith.remsi" ? "srem" : "urem";
  if (name == "tt.histogram") {
    for (Type type : operation->getResultTypes())
      if (getScalarBitWidth(type) == 32)
        return "histogram.i32";
  }
  if (name == "tt.extern_elementwise") {
    // Extern elementwise is a transport op: the symbol carries the actual
    // numerical semantics.
    if (auto symbol = operation->getAttrOfType<StringAttr>("symbol")) {
      const llvm::StringRef value = symbol.getValue();
      if (value.contains("relu"))
        return "f32.relu";
      if (value.contains("isinf") || value.contains("isnan") ||
          value.contains("finite"))
        return "predicate.cmp";
      if (value.contains("fast_divide") || value.contains("recip") ||
          value.contains("rcp_") || value.contains("div_r"))
        return "f32.div";
      if (value.contains("sqrt_"))
        return "f32.sqrt";
      if (value.contains("fast_exp") || value.contains("exp10"))
        return "f32.exp";
      if (value.contains("log1p") || value.contains("fast_log"))
        return "f32.log";
      if (value.contains("fast_cos"))
        return "f32.cos";
      if (value.contains("saturate"))
        return "f32.clamp";
      if (value.contains("add_r"))
        return "f32.add";
      if (value.contains("sub_r"))
        return "f32.sub";
      if (value.contains("mul_r"))
        return "f32.mul";
      return (llvm::Twine("fp32.saturated.tt.extern_elementwise.") + value)
          .str();
    }
    return "fp32.saturated.tt.extern_elementwise";
  }
  return llvm::StringSwitch<std::string>(name)
      .Cases("arith.addf", "tt.add", "f32.add")
      .Case("arith.subf", "f32.sub")
      .Case("arith.mulf", "f32.mul")
      .Case("arith.divf", "f32.div")
      .Cases("arith.maximumf", "arith.maxnumf", "arith.minimumf",
             "arith.minnumf", "f32.max")
      .Cases("math.absf", "tt.abs", "f32.abs")
      .Cases("math.exp", "tt.exp", "f32.exp")
      .Cases("math.log", "tt.log", "f32.log")
      .Cases("math.sqrt", "tt.precise_sqrt", "f32.sqrt")
      .Case("tt.precise_divf", "f32.div")
      .Case("math.cos", "f32.cos")
      .Cases("math.isfinite", "math.isnan", "math.isinf", "predicate.cmp")
      .Case("arith.select", "predicate.select")
      .Case("tt.clampf", "f32.clamp")
      .Cases("arith.extf", "arith.truncf", "arith.sitofp", "arith.uitofp",
             "convert.cast")
      .Cases("arith.fptosi", "arith.fptoui", "arith.extsi", "arith.extui",
             "arith.trunci", "arith.index_cast", "arith.index_castui",
             "tt.fp_to_fp", "convert.cast")
      .Case("tt.trans", "layout.transpose")
      .Default(isSaturatedComputeFallback(operation)
                   ? (llvm::Twine("fp32.saturated.") + name).str()
                   : std::string("generic.issue"));
}

static RankedTensorType getRepresentativeTensorType(Operation *operation) {
  RankedTensorType representative;
  int64_t maximumElements = -1;
  auto consider = [&](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor || !tensor.hasStaticShape())
      return;
    const int64_t elements = tensor.getNumElements();
    if (elements > maximumElements) {
      representative = tensor;
      maximumElements = elements;
    }
  };
  for (Type type : operation->getResultTypes())
    consider(type);
  if (!representative)
    for (Value operand : operation->getOperands())
      consider(operand.getType());
  return representative;
}

/// Project the dense static subset of HIVM's pointwise reassociation.
static int64_t getPostFlattenPointwiseRun(Operation *operation,
                                          RankedTensorType outputType) {
  SmallVector<int64_t> activeAxes;
  for (int64_t axis = 0; axis < outputType.getRank(); ++axis)
    if (outputType.getDimSize(axis) > 1)
      activeAxes.push_back(axis);
  if (activeAxes.empty())
    return 1;
  SmallVector<bool> mergeWithPrevious(activeAxes.size(), true);
  for (Value operand : operation->getOperands()) {
    if (Operation *producer = operand.getDefiningOp()) {
      const llvm::StringRef producerName = producer->getName().getStringRef();
      if (producerName == "tt.broadcast" && producer->getNumOperands() == 1)
        operand = producer->getOperand(0);
    }
    auto input = dyn_cast<RankedTensorType>(operand.getType());
    if (!input || !input.hasStaticShape() ||
        input.getRank() != outputType.getRank())
      continue;
    if (input.getNumElements() == 1)
      continue;
    for (size_t i = 1; i < activeAxes.size(); ++i) {
      const int64_t left = activeAxes[i - 1];
      const int64_t right = activeAxes[i];
      if (input.getDimSize(left) != outputType.getDimSize(left) ||
          input.getDimSize(right) != outputType.getDimSize(right))
        mergeWithPrevious[i] = false;
    }
  }
  int64_t run = outputType.getDimSize(activeAxes.back());
  for (size_t i = activeAxes.size() - 1; i > 0 && mergeWithPrevious[i]; --i)
    run *= outputType.getDimSize(activeAxes[i - 1]);
  return run;
}

static void accumulateTensorOperationWorkload(
    Operation *operation, llvm::StringRef profileName, double elements,
    StageWorkload &work, RankedTensorType mappedTensor = {}) {
  RankedTensorType tensor =
      mappedTensor ? mappedTensor : getRepresentativeTensorType(operation);
  if (!tensor || tensor.getRank() == 0 || !tensor.hasStaticShape())
    return;
  int64_t elementBits =
      mappedTensor && operation->getNumResults() > 0
          ? getScalarBitWidth(operation->getResult(0).getType())
          : getScalarBitWidth(tensor.getElementType());
  if (profileName == "predicate.cmp")
    for (Value operand : operation->getOperands())
      elementBits = std::max(elementBits, getScalarBitWidth(operand.getType()));
  const bool knownPointwise =
      mappedTensor || operation->hasTrait<OpTrait::Elementwise>();
  const int64_t contiguousElements =
      knownPointwise ? getPostFlattenPointwiseRun(operation, tensor)
                     : tensor.getShape().back();
  if (elementBits <= 0 || contiguousElements <= 0)
    return;
  const double segments = elements / static_cast<double>(contiguousElements);
  if (segments <= 0.0 || segments != std::floor(segments))
    return;
  for (TensorOperationWorkload &group : work.tensorOperationWorkloads) {
    if (group.operation == profileName &&
        group.elementBitWidth == elementBits &&
        group.contiguousElementsPerSegment == contiguousElements) {
      group.logicalElements += elements;
      group.segmentCount += segments;
      return;
    }
  }
  work.tensorOperationWorkloads.push_back(
      {profileName.str(), elementBits, elements, segments, contiguousElements});
}

static std::optional<std::string> describeDotOperandPath(Operation *operation);

static void accumulateDotWorkload(Operation *operation, StageWorkload &work) {
  if (operation->getNumOperands() < 2)
    return;
  auto lhs = dyn_cast<ShapedType>(operation->getOperand(0).getType());
  auto rhs = dyn_cast<ShapedType>(operation->getOperand(1).getType());
  if (!lhs || !rhs || !lhs.hasStaticShape() || !rhs.hasStaticShape() ||
      lhs.getRank() < 2 || rhs.getRank() < 2)
    return;
  int64_t m = lhs.getShape()[lhs.getRank() - 2];
  int64_t k = lhs.getShape()[lhs.getRank() - 1];
  int64_t n = rhs.getShape()[rhs.getRank() - 1];
  if (operation->getNumResults() > 0) {
    auto result = dyn_cast<ShapedType>(operation->getResult(0).getType());
    if (result && result.hasStaticShape() && result.getRank() >= 2) {
      // The dot_scaled result always carries logical M/N even when an E2M1
      // input physically packs two FP4 values into one i8 dimension.
      m = result.getShape()[result.getRank() - 2];
      n = result.getShape()[result.getRank() - 1];
    }
  }
  if (auto scaled = dyn_cast<triton::DotScaledOp>(operation)) {
    if (scaled.getAElemType() == triton::ScaleDotElemType::E2M1 &&
        scaled.getLhsKPack()) {
      if (k > std::numeric_limits<int64_t>::max() / 2)
        return;
      k *= 2;
    }
  }
  double batch = 1.0;
  for (int64_t dim : lhs.getShape().drop_back(2))
    batch *= static_cast<double>(dim);
  int64_t batchShape = 1;
  for (int64_t dim : lhs.getShape().drop_back(2)) {
    if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / batchShape) {
      batchShape = 0;
      break;
    }
    batchShape *= dim;
  }
  if (m > 0 && n > 0 && k > 0) {
    // Keep the shape key exact.  Do not let a malformed or merely enormous
    // static tensor wrap the FLOP key and turn a non-tiny dot into a tiny one.
    const __int128 product = static_cast<__int128>(2) * m * n * k;
    if (product > std::numeric_limits<int64_t>::max())
      return;
    const int64_t flopsPerMatrix = static_cast<int64_t>(product);
    work.dotOperations += batch;
    work.dotFlopCounts[flopsPerMatrix] += batch;
    work.dotFlops += static_cast<double>(flopsPerMatrix) * batch;
    if (batchShape > 0) {
      Type accumulatorType;
      if (operation->getNumOperands() > 2)
        accumulatorType =
            getScalarElementType(operation->getOperand(2).getType());
      else if (operation->getNumResults() > 0)
        accumulatorType =
            getScalarElementType(operation->getResult(0).getType());
      std::string precision = "unknown";
      if (auto dot = dyn_cast<triton::DotOp>(operation))
        precision =
            triton::stringifyInputPrecision(dot.getInputPrecision()).str();
      const auto shape = std::make_tuple(
          m, n, k, batchShape, typeToString(lhs.getElementType()),
          typeToString(rhs.getElementType()),
          accumulatorType ? typeToString(accumulatorType) : "unknown",
          std::move(precision));
      work.dotShapeCounts[shape] += 1.0;
    }
    if (auto path = describeDotOperandPath(operation)) {
      auto &entry = work.dotOperandPaths[*path];
      entry.first = flopsPerMatrix;
      entry.second += batch;
    }
  }
}

/// Classify a scan from the operation that directly defines each tt.scan.return
/// operand.
static std::string classifyScanCombine(Operation *scan) {
  if (!scan || scan->getName().getStringRef() != "tt.scan" ||
      scan->getNumRegions() == 0)
    return "other";
  std::optional<std::string> result;
  for (Region &region : scan->getRegions()) {
    if (region.empty())
      return "other";
    for (Block &block : region) {
      Operation *terminator = block.getTerminator();
      if (!terminator ||
          terminator->getName().getStringRef() != "tt.scan.return" ||
          terminator->getNumOperands() == 0)
        return "other";
      for (Value returned : terminator->getOperands()) {
        Operation *combine = returned.getDefiningOp();
        if (!combine)
          return "other";
        const llvm::StringRef name = combine->getName().getStringRef();
        std::string kind;
        if (name == "arith.addf" || name == "arith.addi")
          kind = "add";
        else if (name == "arith.mulf" || name == "arith.muli")
          kind = "mul";
        else if (name == "arith.ori" || name == "arith.andi" ||
                 name == "arith.xori")
          kind = "bitwise";
        else if (name == "arith.maximumf" || name == "arith.minimumf" ||
                 name == "arith.maxnumf" || name == "arith.minnumf" ||
                 name == "arith.maxsi" || name == "arith.maxui" ||
                 name == "arith.minsi" || name == "arith.minui")
          kind = "minmax";
        else
          return "other";
        if (result && *result != kind)
          return "other";
        result = std::move(kind);
      }
    }
  }
  return result.value_or("other");
}

static std::string classifyReductionCombine(Operation *reduce) {
  if (!reduce || reduce->getName().getStringRef() != "tt.reduce" ||
      reduce->getNumRegions() == 0)
    return "other";
  std::optional<std::string> result;
  for (Region &region : reduce->getRegions()) {
    if (region.empty())
      return "other";
    for (Block &block : region) {
      Operation *terminator = block.getTerminator();
      if (!terminator ||
          terminator->getName().getStringRef() != "tt.reduce.return" ||
          terminator->getNumOperands() == 0)
        return "other";
      for (Value returned : terminator->getOperands()) {
        Operation *combine = returned.getDefiningOp();
        if (!combine)
          return "other";
        const llvm::StringRef name = combine->getName().getStringRef();
        std::string kind;
        if (name == "arith.addf" || name == "arith.addi")
          kind = "add";
        else if (name == "arith.mulf" || name == "arith.muli")
          kind = "mul";
        else if (name == "arith.maximumf" || name == "arith.minimumf" ||
                 name == "arith.maxnumf" || name == "arith.minnumf" ||
                 name == "arith.maxsi" || name == "arith.minsi" ||
                 name == "arith.maxui" || name == "arith.minui")
          kind = "minmax";
        else
          return "other";
        if (result && *result != kind)
          return "other";
        result = std::move(kind);
      }
    }
  }
  return result.value_or("other");
}

static std::optional<int64_t>
getConstantInteger(Value value, bool allowRuntimeValues = true);

static bool isZeroConstant(Value value) {
  Operation *definition = value.getDefiningOp();
  if (!definition || definition->getName().getStringRef() != "arith.constant")
    return false;
  Attribute attribute = definition->getAttr("value");
  if (auto integer = dyn_cast_or_null<IntegerAttr>(attribute))
    return integer.getValue().isZero();
  if (auto floating = dyn_cast_or_null<FloatAttr>(attribute))
    return floating.getValue().isZero();
  auto dense = dyn_cast_or_null<DenseElementsAttr>(attribute);
  if (!dense || !dense.isSplat())
    return false;
  if (isa<IntegerType>(dense.getElementType()))
    return dense.getSplatValue<APInt>().isZero();
  if (isa<FloatType>(dense.getElementType()))
    return dense.getSplatValue<APFloat>().isZero();
  return false;
}

static bool valueDependsOn(Value value, Value dependency, unsigned depth = 0) {
  if (value == dependency)
    return true;
  Operation *definition = value.getDefiningOp();
  if (!definition || depth >= 24)
    return false;
  return llvm::any_of(definition->getOperands(), [&](Value operand) {
    return valueDependsOn(operand, dependency, depth + 1);
  });
}

static bool valueTreeHasOperation(Value value, llvm::StringRef operationName,
                                  unsigned depth = 0) {
  Operation *definition = value.getDefiningOp();
  if (!definition || depth >= 24)
    return false;
  if (definition->getName().getStringRef() == operationName)
    return true;
  return llvm::any_of(definition->getOperands(), [&](Value operand) {
    return valueTreeHasOperation(operand, operationName, depth + 1);
  });
}

static bool maskProvesPrefixBound(Value mask, Value bound, unsigned depth = 0) {
  Operation *definition = mask.getDefiningOp();
  if (!definition || depth >= 16)
    return false;
  if (auto conjunction = dyn_cast<arith::AndIOp>(definition))
    return maskProvesPrefixBound(conjunction.getLhs(), bound, depth + 1) ||
           maskProvesPrefixBound(conjunction.getRhs(), bound, depth + 1);
  if ((definition->getName().getStringRef() == "tt.broadcast" ||
       definition->getName().getStringRef() == "tt.expand_dims") &&
      definition->getNumOperands() == 1)
    return maskProvesPrefixBound(definition->getOperand(0), bound, depth + 1);
  auto comparison = dyn_cast<arith::CmpIOp>(definition);
  if (!comparison)
    return false;
  const bool lhsIsRange =
      valueTreeHasOperation(comparison.getLhs(), "tt.make_range");
  const bool rhsIsRange =
      valueTreeHasOperation(comparison.getRhs(), "tt.make_range");
  const bool lhsIsBound = valueDependsOn(comparison.getLhs(), bound);
  const bool rhsIsBound = valueDependsOn(comparison.getRhs(), bound);
  switch (comparison.getPredicate()) {
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::ult:
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::ule:
    return lhsIsRange && rhsIsBound;
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::ugt:
  case arith::CmpIPredicate::sge:
  case arith::CmpIPredicate::uge:
    return lhsIsBound && rhsIsRange;
  default:
    return false;
  }
}

struct MaskedAccumulatorDerivation {
  bool valid = false;
  bool hasMatchingLoad = false;
};

static MaskedAccumulatorDerivation
analyzeMaskedAccumulatorContribution(Value value, Value bound,
                                     unsigned depth = 0) {
  if (depth >= 24)
    return {};
  Operation *definition = value.getDefiningOp();
  if (!definition)
    return {};
  const llvm::StringRef name = definition->getName().getStringRef();
  if (name == "arith.constant")
    return {true, false};
  if (name == "tt.load") {
    auto maskIndex = getMemoryMaskOperandIndex(definition);
    if (!maskIndex || *maskIndex >= definition->getNumOperands() ||
        definition->getNumOperands() <= *maskIndex + 1 ||
        !maskProvesPrefixBound(definition->getOperand(*maskIndex), bound) ||
        !isZeroConstant(
            definition->getOperand(definition->getNumOperands() - 1)))
      return {};
    return {true, true};
  }
  const bool allowed = name.starts_with("arith.") || name == "tt.splat" ||
                       name == "tt.broadcast" || name == "tt.expand_dims" ||
                       name == "tt.reshape" || name == "tt.trans";
  if (!allowed || definition->getNumOperands() == 0)
    return {};
  MaskedAccumulatorDerivation result{true, false};
  for (Value operand : definition->getOperands()) {
    auto child =
        analyzeMaskedAccumulatorContribution(operand, bound, depth + 1);
    if (!child.valid)
      return {};
    result.hasMatchingLoad |= child.hasMatchingLoad;
  }
  return result;
}

static std::optional<int64_t>
getOneTripMaskedAccumulatorExtent(Operation *reduction,
                                  int64_t physicalExtent) {
  if (!reduction || reduction->getNumOperands() == 0 || physicalExtent <= 1)
    return std::nullopt;
  auto loopResult = dyn_cast<OpResult>(reduction->getOperand(0));
  if (!loopResult)
    return std::nullopt;
  Operation *loop = loopResult.getOwner();
  if (!loop || loop->getName().getStringRef() != "scf.for" ||
      loop->getNumOperands() < 4 || loop->getNumRegions() != 1 ||
      loop->getRegion(0).empty())
    return std::nullopt;
  const unsigned resultNumber = loopResult.getResultNumber();
  if (3 + resultNumber >= loop->getNumOperands() ||
      !isZeroConstant(loop->getOperand(3 + resultNumber)))
    return std::nullopt;
  const auto lower = getConstantInteger(loop->getOperand(0));
  const auto upper = getConstantInteger(loop->getOperand(1));
  const auto step = getConstantInteger(loop->getOperand(2));
  if (!lower || !upper || !step || *step <= 0 || *upper <= *lower)
    return std::nullopt;
  const uint64_t distance = uint64_t(*upper) - uint64_t(*lower);
  if (distance > uint64_t(*step) || distance > uint64_t(physicalExtent))
    return std::nullopt;
  Block &body = loop->getRegion(0).front();
  Operation *yield = body.getTerminator();
  if (!yield || yield->getName().getStringRef() != "scf.yield" ||
      resultNumber >= yield->getNumOperands() ||
      1 + resultNumber >= body.getNumArguments())
    return std::nullopt;
  Value yielded = yield->getOperand(resultNumber);
  Operation *addition = yielded.getDefiningOp();
  if (!addition ||
      (addition->getName().getStringRef() != "arith.addf" &&
       addition->getName().getStringRef() != "arith.addi") ||
      addition->getNumOperands() != 2)
    return std::nullopt;
  Value carried = body.getArgument(1 + resultNumber);
  Value contribution;
  if (addition->getOperand(0) == carried)
    contribution = addition->getOperand(1);
  else if (addition->getOperand(1) == carried)
    contribution = addition->getOperand(0);
  else
    return std::nullopt;
  auto derivation =
      analyzeMaskedAccumulatorContribution(contribution, loop->getOperand(1));
  if (!derivation.valid || !derivation.hasMatchingLoad)
    return std::nullopt;
  return static_cast<int64_t>(distance);
}

static void accumulateReductionWorkload(Operation *operation,
                                        StageWorkload &work) {
  if (operation->getNumOperands() == 0)
    return;
  auto input = dyn_cast<ShapedType>(operation->getOperand(0).getType());
  auto axis = operation->getAttrOfType<IntegerAttr>("axis");
  if (!input || !input.hasStaticShape() || !axis || input.getRank() == 0)
    return;
  int64_t dimension = axis.getInt();
  if (dimension < 0)
    dimension += input.getRank();
  if (dimension < 0 || dimension >= input.getRank())
    return;
  const int64_t extent = input.getShape()[dimension];
  if (extent <= 1)
    return;
  if (operation->getName().getStringRef() == "tt.scan") {
    const int64_t totalElements = input.getNumElements();
    const int64_t independentSequences = totalElements / extent;
    int64_t axisStride = 1;
    for (int64_t axisIndex = dimension + 1; axisIndex < input.getRank();
         ++axisIndex)
      axisStride *= input.getShape()[axisIndex];
    const auto reverse = operation->getAttrOfType<mlir::BoolAttr>("reverse");
    std::string exactCombine;
    bool simpleBinary = false;
    if (operation->getNumRegions() == 1 &&
        llvm::hasSingleElement(operation->getRegion(0))) {
      Block &body = operation->getRegion(0).front();
      Operation *terminator = body.getTerminator();
      if (terminator && terminator->getNumOperands() == 1) {
        Operation *combine = terminator->getOperand(0).getDefiningOp();
        if (combine) {
          exactCombine = combine->getName().getStringRef().str();
          simpleBinary =
              body.getNumArguments() == 2 && combine->getNumOperands() == 2 &&
              combine->getNumResults() == 1 &&
              combine->getOperand(0) == body.getArgument(0) &&
              combine->getOperand(1) == body.getArgument(1) &&
              combine->getResult(0).getType() == input.getElementType();
        }
      }
    }
    if (independentSequences > 0)
      work.prefixScanCounts[{
          extent, independentSequences, axisStride,
          static_cast<int64_t>(operation->getNumResults()),
          reverse && reverse.getValue(), classifyScanCombine(operation),
          typeToString(input.getElementType()), input.getRank(), dimension,
          getScalarBitWidth(input.getElementType()),
          std::vector<int64_t>(input.getShape().begin(),
                               input.getShape().end()),
          exactCombine, simpleBinary}] += 1.0;
    return;
  }
  const int64_t independentRows = input.getNumElements() / extent;
  int64_t effectiveExtent = extent;
  if (auto active = getOneTripMaskedAccumulatorExtent(operation, extent)) {
    effectiveExtent = *active;
    work.oneTripMaskedAccumulatorReductionExtents[{extent, effectiveExtent}] +=
        1.0;
  }
  const double depth =
      effectiveExtent > 1
          ? std::ceil(std::log2(static_cast<double>(effectiveExtent)))
          : 0.0;
  if (auto reduction = analyzeReduction(operation))
    work.reductionWorkloads.push_back(std::move(*reduction));
  work.reductionOperations += 1.0;
  if (operation->getName().getStringRef() == "tt.reduce")
    work.reductionCombineClassCounts[classifyReductionCombine(operation)] +=
        1.0;
  work.shuffleLaneSteps += static_cast<double>(independentRows) *
                           static_cast<double>(effectiveExtent) * depth;
  const int64_t elementBits = getScalarBitWidth(input.getElementType());
  if (independentRows > 0 && elementBits > 0) {
    work.reductionGeometryCounts[{independentRows, extent, elementBits}] += 1.0;
    if (operation->getName().getStringRef() == "tt.reduce" &&
        operation->getNumResults() > 1)
      work.scalarizedMultiResultReductionCounts[{
          independentRows, extent,
          static_cast<int64_t>(operation->getNumResults()), elementBits}] +=
          1.0;
  }
}

class SimtAxisInfoAnalyzer;
static bool blockPointerCanUseFlatMemoryCurve(Value pointer, Type valueType);
static StageMemoryAccess
describeMemoryAccess(Operation *operation, Value pointer, Type valueType,
                     bool store, SimtAxisInfoAnalyzer *axisAnalyzer = nullptr);

static double getNonNegativeNumericAttr(Operation *operation,
                                        llvm::ArrayRef<llvm::StringRef> names) {
  for (llvm::StringRef name : names) {
    Attribute attr = operation->getAttr(name);
    if (auto integer = dyn_cast_or_null<IntegerAttr>(attr))
      return std::max(0.0, static_cast<double>(integer.getInt()));
    if (auto floating = dyn_cast_or_null<FloatAttr>(attr))
      return std::max(0.0, floating.getValueAsDouble());
  }
  return 0.0;
}

static bool hasNumericAttr(Operation *operation,
                           llvm::ArrayRef<llvm::StringRef> names) {
  for (llvm::StringRef name : names)
    if (operation->hasAttr(name))
      return true;
  return false;
}

static void accumulateGeneratedTraffic(Operation *operation,
                                       StageWorkload &work) {
  work.sharedLocalLoadInstructions += getNonNegativeNumericAttr(
      operation, {"ascend.simt.shared_local_load_instructions",
                  "ascend.simt.shared_local_load_warp_instructions"});
  work.sharedLocalStoreInstructions += getNonNegativeNumericAttr(
      operation, {"ascend.simt.shared_local_store_instructions",
                  "ascend.simt.shared_local_store_warp_instructions"});
  work.privateStackLoadInstructions += getNonNegativeNumericAttr(
      operation, {"ascend.simt.private_stack_load_instructions",
                  "ascend.simt.private_stack_load_warp_instructions"});
  work.privateStackStoreInstructions += getNonNegativeNumericAttr(
      operation, {"ascend.simt.private_stack_store_instructions",
                  "ascend.simt.private_stack_store_warp_instructions"});
}

static bool isScalarLoadOperation(Operation *operation);
static bool isScalarStoreOperation(Operation *operation);

static std::string getAtomicEnumName(Operation *operation,
                                     llvm::StringRef attribute,
                                     llvm::ArrayRef<llvm::StringRef> names) {
  auto value = operation->getAttrOfType<IntegerAttr>(attribute);
  if (!value || value.getInt() < 0 ||
      static_cast<size_t>(value.getInt()) >= names.size() ||
      names[value.getInt()].empty())
    return "unknown";
  return names[value.getInt()].str();
}

static AtomicWorkload getAtomicWorkload(Operation *operation) {
  static const llvm::StringRef rmwNames[] = {"",     "and",  "or",  "xor",
                                             "add",  "fadd", "max", "min",
                                             "umax", "umin", "exch"};
  static const llvm::StringRef semanticNames[] = {"", "relaxed", "acquire",
                                                  "release", "acq_rel"};
  static const llvm::StringRef scopeNames[] = {"", "gpu", "cta", "sys"};
  const llvm::StringRef name = operation->getName().getStringRef();
  AtomicWorkload atomic;
  atomic.kind = name == "tt.atomic_cas"
                    ? "cas"
                    : getAtomicEnumName(operation, "atomic_rmw_op", rmwNames);
  atomic.memorySemantic = getAtomicEnumName(operation, "sem", semanticNames);
  atomic.memoryScope = getAtomicEnumName(operation, "scope", scopeNames);
  const unsigned valueOperand = name == "tt.atomic_cas" ? 2 : 1;
  Value value = operation->getNumOperands() > valueOperand
                    ? operation->getOperand(valueOperand)
                    : Value{};
  Type elementType = value ? getScalarElementType(value.getType()) : Type{};
  atomic.dataType = elementType ? typeToString(elementType) : "unknown";
  atomic.logicalElements = value ? getTypeElementCount(value.getType()) : 0.0;
  atomic.logicalOperationInstances = 1.0;
  atomic.resultUsed =
      operation->getNumResults() > 0 && !operation->getResult(0).use_empty();
  atomic.addressDependsOnLoadedIndex =
      isLoadedIndexDependentMemoryOp(operation);
  if (operation->getNumOperands() > 0 && value) {
    const StageMemoryAccess access = describeMemoryAccess(
        operation, operation->getOperand(0), value.getType(), /*store=*/true);
    atomic.provenContiguousRunWidth =
        static_cast<double>(access.provenContiguousElements());
  }
  atomic.contentionUnknown = true;
  return atomic;
}

static bool isDiagnosticAssertionSink(Operation *operation) {
  if (!operation)
    return false;
  const llvm::StringRef name = operation->getName().getStringRef();
  return name == "tt.assert" || name == "cf.assert";
}

static bool isDiagnosticAssertionSupport(Operation *operation) {
  if (!operation || operation->getNumRegions() != 0)
    return false;
  return llvm::StringSwitch<bool>(operation->getName().getStringRef())
      .Cases("arith.constant", "arith.extsi", "arith.extui", true)
      .Cases("arith.trunci", "arith.index_cast", "arith.index_castui", true)
      .Cases("arith.addi", "arith.subi", "arith.muli", true)
      .Cases("arith.cmpi", "arith.andi", "arith.ori", true)
      .Cases("arith.xori", "arith.select", "tt.splat", true)
      .Case("tt.broadcast", true)
      .Default(false);
}

static bool isElidedDiagnosticOnlyOperationImpl(
    Operation *operation, llvm::SmallPtrSetImpl<Operation *> &visiting) {
  if (isDiagnosticAssertionSink(operation))
    return true;
  if (!isDiagnosticAssertionSupport(operation) ||
      operation->getNumResults() == 0 || !visiting.insert(operation).second)
    return false;

  bool hasUse = false;
  for (Value result : operation->getResults()) {
    for (OpOperand &use : result.getUses()) {
      hasUse = true;
      if (!isElidedDiagnosticOnlyOperationImpl(use.getOwner(), visiting)) {
        visiting.erase(operation);
        return false;
      }
    }
  }
  visiting.erase(operation);
  return hasUse;
}

static bool isElidedDiagnosticOnlyOperation(Operation *operation) {
  llvm::SmallPtrSet<Operation *, 16> visiting;
  return isElidedDiagnosticOnlyOperationImpl(operation, visiting);
}

struct FoldedAddressProof {
  bool valid = false;
  bool reachesFlatMemory = false;
};

static bool isStaticAddressForwardingOperation(Operation *operation) {
  if (!operation || operation->getNumRegions() != 0)
    return false;
  return llvm::StringSwitch<bool>(operation->getName().getStringRef())
      .Cases("arith.constant", "arith.extsi", "arith.extui", true)
      .Cases("arith.trunci", "arith.index_cast", "arith.index_castui", true)
      .Cases("arith.addi", "arith.subi", "arith.muli", true)
      .Cases("tt.make_range", "tt.splat", "tt.broadcast", true)
      .Cases("tt.expand_dims", "tt.addptr", "tt.advance", true)
      .Default(false);
}

/// Prove that a TTIR value is only static affine address scaffolding for a flat
/// contiguous transfer.
static FoldedAddressProof
proveFoldedFlatAddressUses(Operation *operation,
                           llvm::SmallPtrSetImpl<Operation *> &visiting) {
  if (!isStaticAddressForwardingOperation(operation) ||
      operation->getNumResults() == 0 || !visiting.insert(operation).second)
    return {};

  bool hasUse = false;
  bool reachesFlatMemory = false;
  for (Value result : operation->getResults()) {
    for (OpOperand &use : result.getUses()) {
      hasUse = true;
      Operation *user = use.getOwner();
      const llvm::StringRef name = user->getName().getStringRef();
      if (isElidedDiagnosticOnlyOperation(user))
        continue;
      if ((name == "tt.load" || name == "tt.store") &&
          use.getOperandNumber() == 0) {
        Type valueType;
        const bool store = name == "tt.store";
        if (store && user->getNumOperands() > 1)
          valueType = user->getOperand(1).getType();
        else if (!store && user->getNumResults() > 0)
          valueType = user->getResult(0).getType();
        if (!valueType) {
          visiting.erase(operation);
          return {};
        }
        const StageMemoryAccess access =
            describeMemoryAccess(user, user->getOperand(0), valueType, store);
        if (access.addressDependsOnLoadedIndex || !access.isFlatContiguous()) {
          visiting.erase(operation);
          return {};
        }
        reachesFlatMemory = true;
        continue;
      }
      const FoldedAddressProof child =
          proveFoldedFlatAddressUses(user, visiting);
      if (!child.valid) {
        visiting.erase(operation);
        return {};
      }
      reachesFlatMemory |= child.reachesFlatMemory;
    }
  }
  visiting.erase(operation);
  return {hasUse && reachesFlatMemory, reachesFlatMemory};
}

static bool isFoldedFlatAddressScaffolding(Operation *operation) {
  llvm::SmallPtrSet<Operation *, 16> visiting;
  return proveFoldedFlatAddressUses(operation, visiting).valid;
}

static bool isDirectSimdCubeDotRhsTranspose(Operation *transOp,
                                            RankedTensorType input,
                                            llvm::ArrayRef<int32_t> order) {
  if (!transOp || transOp->getNumResults() != 1 || !input ||
      !input.hasStaticShape() || input.getRank() != 2)
    return false;
  if (order.size() != 2 || order[0] != 1 || order[1] != 0)
    return false;
  // Verified Cube RHS absorption covers 16-bit floating-point inputs only;
  // FP32 and other dtypes stay on conservative fallback.
  const Type elemTy = input.getElementType();
  if (!elemTy.isF16() && !elemTy.isBF16())
    return false;
  Region *transRegion = transOp->getParentRegion();
  if (!transRegion)
    return false;
  Value result = transOp->getResult(0);
  if (result.use_empty())
    return false;
  for (OpOperand &use : result.getUses()) {
    Operation *consumer = use.getOwner();
    if (!consumer)
      return false;
    Region *consumerRegion = consumer->getParentRegion();
    if (!consumerRegion || !transRegion->isAncestor(consumerRegion))
      return false;
    // Restrict absorption strictly to plain `tt.dot` RHS (operand #1),
    // excluding `tt.dot_scaled` without changing shared `isDotOperationName`.
    if (consumer->getName().getStringRef() != "tt.dot")
      return false;
    if (use.getOperandNumber() != 1)
      return false;
  }
  return true;
}

static Operation *producer(Value v, StringRef name) {
  Operation *op = v ? v.getDefiningOp() : nullptr;
  return op && op->getName().getStringRef() == name ? op : nullptr;
}

static Value inputOf(Value v, StringRef name, unsigned i = 0) {
  Operation *op = producer(v, name);
  return op && i < op->getNumOperands() ? op->getOperand(i) : Value();
}

static Operation *onlyUser(Value v, StringRef name) {
  if (!v || !v.hasOneUse())
    return nullptr;
  Operation *op = *v.getUsers().begin();
  return op->getName().getStringRef() == name ? op : nullptr;
}
static Value expandedAxis(Value v, int64_t axis) {
  auto *op = producer(v, "tt.expand_dims");
  if (!op)
    return {};
  auto a = op->getAttrOfType<IntegerAttr>("axis");
  return a && a.getInt() == axis ? op->getOperand(0) : Value();
}
static bool isPlainCubeBody(Operation *trans, Operation *dot,
                            Operation *store) {
  Block *body = trans->getBlock();
  auto loop = trans->getOperand(0).getDefiningOp<scf::ForOp>();
  if ((loop ? loop->getBlock() != body || loop.getBody() != dot->getBlock()
            : dot->getBlock() != body) ||
      store->getBlock() != body)
    return false;
  Operation *parent = body->getParentOp();
  if (isa<scf::ForOp>(parent) && parent->hasAttr("ta.auto_blockify_v1.loop"))
    parent = parent->getParentOp();
  if (!isa<FunctionOpInterface>(parent))
    return false;

  SmallVector<Block *> blocks{body};
  if (loop)
    blocks.push_back(loop.getBody());
  for (auto *block : blocks)
    for (Operation &op : *block) {
      if ((loop && &op == loop.getOperation()) || &op == trans || &op == dot ||
          &op == store || op.hasTrait<OpTrait::IsTerminator>())
        continue;
      llvm::StringRef name = op.getName().getStringRef();
      if (name == "tt.trans" && op.getNumResults() == 1 &&
          llvm::all_of(op.getResult(0).getUsers(),
                       [&](Operation *user) { return user == dot; }))
        continue;
      if (name == "tt.load" && op.getNumOperands() == 1)
        continue;
      if (!llvm::StringSwitch<bool>(name)
               .Cases("tt.get_program_id", "tt.get_num_programs", true)
               .Cases("tt.make_range", "tt.expand_dims", "tt.broadcast", true)
               .Cases("tt.addptr", "tt.splat", "arith.constant", true)
               .Cases("arith.addi", "arith.muli", "arith.divui", true)
               .Cases("arith.remui", "arith.minui", "arith.ceildivui", true)
               .Default(false))
        return false;
    }
  return true;
}

static bool isDirectFixpipeStore(Operation *trans, RankedTensorType input) {
  // Measured FP32 output tiles, aligned on both axes. Casts, tails and
  // non-contiguous or indirect destinations retain independent pricing.
  if (!input.getElementType().isF32() || input.getEncoding() ||
      trans->getNumOperands() != 1 || input.getNumElements() > 8192 ||
      !llvm::all_of(input.getShape(), [](int64_t extent) {
        return extent >= 32 && extent <= 128 && extent % 32 == 0;
      }))
    return false;
  Value value = trans->getOperand(0);
  auto loop = value.getDefiningOp<scf::ForOp>();
  Operation *dot = value.getDefiningOp();
  if (!loop)
    return false;
  if (loop) {
    if (loop.getNumResults() != 1 || !loop.getRegionIterArgs()[0].hasOneUse())
      return false;
    Value yielded = loop.getBody()->getTerminator()->getOperand(0);
    dot = producer(yielded, "tt.dot");
    if (!dot || !yielded.hasOneUse() ||
        dot->getOperand(2) != loop.getRegionIterArgs()[0])
      return false;
  }
  Value output = trans->getResult(0);
  if (!dot || dot->getName().getStringRef() != "tt.dot" ||
      dot->getNumOperands() != 3 || !value.hasOneUse() || !output.hasOneUse())
    return false;
  auto a = dyn_cast<RankedTensorType>(dot->getOperand(0).getType());
  auto b = dyn_cast<RankedTensorType>(dot->getOperand(1).getType());
  if (!a || !b || !a.hasStaticShape() || !b.hasStaticShape() ||
      a.getRank() != 2 || b.getRank() != 2 || a.getEncoding() ||
      b.getEncoding() || a.getElementType() != b.getElementType() ||
      (!a.getElementType().isF16() && !a.getElementType().isBF16()))
    return false;
  auto init = (loop ? loop.getInitArgs()[0] : dot->getOperand(2))
                  .getDefiningOp<arith::ConstantOp>();
  if (!init)
    return false;
  auto values = dyn_cast<DenseFPElementsAttr>(init.getValue());
  if (!values || !values.isSplat() ||
      !values.getSplatValue<APFloat>().isPosZero())
    return false;

  Operation *store = *output.getUsers().begin();
  if (store->getName().getStringRef() != "tt.store" ||
      store->getNumOperands() != 2 || store->getOperand(1) != output ||
      !isPlainCubeBody(trans, dot, store))
    return false;
  Value ptr = store->getOperand(0);
  auto pointers = dyn_cast<RankedTensorType>(ptr.getType());
  if (!pointers || pointers.getEncoding())
    return false;
  auto element = dyn_cast<triton::PointerType>(pointers.getElementType());
  if (!element || element.getAddressSpace() != 1)
    return false;
  auto access = describeMemoryAccess(store, ptr, output.getType(), true);
  return access.isFlatContiguous() && !access.addressDependsOnLoadedIndex &&
         !access.addressHasNonAffineTensorComputation &&
         !access.addressHasTensorControlFlowSelection;
}
// A transpose survives as a view up to the first consumer which requires a
// different layout. A rank-one broadcast is flexible. An unrelated matrix,
// a loop-carried value or a second consumer is a separate layout constraint.
// Return the scalar offset in range(0, extent) + splat(offset).
static Value tileStart(Value indices, int64_t extent) {
  auto *add = producer(indices, "arith.addi");
  if (!add)
    return {};
  for (unsigned i : {0u, 1u}) {
    auto *range = producer(add->getOperand(i), "tt.make_range");
    if (!range)
      continue;
    auto start = range->getAttrOfType<IntegerAttr>("start");
    auto end = range->getAttrOfType<IntegerAttr>("end");
    if (start && end && start.getInt() == 0 && end.getInt() == extent)
      return inputOf(add->getOperand(1 - i), "tt.splat");
  }
  return {};
}

// A multiple of K alone does not establish a full tile. Require the
// actual induction variable, a zero-based unit-step loop and no offset.
static int64_t lastInnerExtent(Operation *load, Operation *cmp, int64_t k,
                               int64_t bound) {
  auto loop = dyn_cast_or_null<scf::ForOp>(load->getParentOp());
  // An unrolled range(0, K) < c can prove a short read by itself.
  if (auto *range = producer(cmp->getOperand(0), "tt.make_range")) {
    auto start = range->getAttrOfType<IntegerAttr>("start");
    auto end = range->getAttrOfType<IntegerAttr>("end");
    return start && end && start.getInt() == 0 && end.getInt() == k && bound > 0
               ? std::min(bound, k)
               : 0;
  }
  auto *mul = producer(tileStart(cmp->getOperand(0), k), "arith.muli");
  if (!loop || !mul || k <= 0 || bound <= 0 ||
      getConstantInteger(loop.getLowerBound()) != 0 ||
      getConstantInteger(loop.getStep()) != 1 ||
      getConstantInteger(loop.getUpperBound()) != 1 + (bound - 1) / k ||
      mul->getOperand(0) != loop.getInductionVar() ||
      getConstantInteger(mul->getOperand(1)) != k)
    return 0;
  // The generated index covers the padded tile even when the load is
  // masked. Reject a signed overflow before interpreting the predicate.
  auto ty = dyn_cast<IntegerType>(mul->getResult(0).getType());
  if (!ty || ty.getWidth() > 64 ||
      (bound - 1) / k * k >
          APInt::getSignedMaxValue(ty.getWidth()).getSExtValue() - (k - 1))
    return 0;
  return 1 + (bound - 1) % k;
}

// Collect strict bounds implied by incoming edges. Stop at joins: a
// comparison on just one predecessor is not a proof for this load.
static bool fullRowTile(Operation *load, Operation *cmp, int64_t n) {
  Value limit = inputOf(cmp->getOperand(1), "tt.splat");
  Value start = tileStart(cmp->getOperand(0), n);
  if (!start || !limit)
    return false;
  using Relation = std::pair<Value, Value>;
  SmallVector<Relation> less;
  llvm::SmallPtrSet<Block *, 8> seen;
  for (Block *b = load->getBlock(); b && seen.insert(b).second;) {
    Block *pred = b->getSinglePredecessor();
    if (!pred) {
      if (!b->hasNoPredecessors() || !isa<scf::ForOp>(b->getParentOp()))
        break;
      b = b->getParentOp()->getBlock();
      continue;
    }
    Operation *br = pred->getTerminator();
    if (br->getName().getStringRef() == "cf.cond_br" &&
        br->getSuccessor(0) != br->getSuccessor(1)) {
      auto test = br->getOperand(0).getDefiningOp<arith::CmpIOp>();
      if (test) {
        bool yes = br->getSuccessor(0) == b;
        using P = arith::CmpIPredicate;
        P p = test.getPredicate();
        if (p == (yes ? P::slt : P::sge))
          less.emplace_back(test.getLhs(), test.getRhs());
        if (p == (yes ? P::sgt : P::sle))
          less.emplace_back(test.getRhs(), test.getLhs());
      }
    }
    b = pred;
  }
  auto unextend = [](Value v) {
    Value x = inputOf(v, "arith.extsi");
    return x ? x : v;
  };
  // Canonical index round trips in the pointer and mask expressions.
  if (auto x = inputOf(start, "arith.trunci"))
    start = x;
  else if (auto x =
               inputOf(inputOf(start, "arith.index_cast"), "arith.index_cast"))
    start = x;
  // For valid non-wrapping buffer indices i<j and base+j*n<end
  // imply base+i*n+[0,n) is in range.
  auto tile = [&](Value v) -> Relation {
    if (auto *sum = producer(v, "arith.addi"))
      for (unsigned i : {0u, 1u})
        if (auto *mul = producer(unextend(sum->getOperand(i)), "arith.muli"))
          for (unsigned j : {0u, 1u})
            if (getConstantInteger(mul->getOperand(j)) == n)
              return {sum->getOperand(1 - i), mul->getOperand(1 - j)};
    return {};
  };
  auto [base, index] = tile(start);
  if (!base)
    return false;
  for (auto [lhs, rhs] : less) {
    if (unextend(rhs) != limit)
      continue;
    auto [other, next] = tile(lhs);
    if (base == other && llvm::is_contained(less, Relation{index, next}))
      return true;
  }
  return false;
}

static bool fullMask(Value mask, Operation *load, RankedTensorType input,
                     int64_t &inner) {
  if (auto *both = producer(mask, "arith.andi")) {
    bool x = fullMask(both->getOperand(0), load, input, inner);
    bool y = fullMask(both->getOperand(1), load, input, inner);
    return x && y;
  }
  if (auto c = mask.getDefiningOp<arith::ConstantOp>()) {
    auto splat = dyn_cast<DenseIntElementsAttr>(c.getValue());
    return splat && splat.isSplat() && splat.getSplatValue<APInt>().isOne();
  }
  Value expanded = inputOf(mask, "tt.broadcast");
  if (!expanded)
    expanded = mask;
  for (unsigned i : {0u, 1u}) {
    auto *op = producer(expandedAxis(expanded, 1 - i), "arith.cmpi");
    if (!op ||
        cast<arith::CmpIOp>(op).getPredicate() != arith::CmpIPredicate::slt)
      continue;
    int64_t width = input.getDimSize(i);
    if (auto *c = producer(op->getOperand(1), "arith.constant")) {
      auto attr = c->getAttrOfType<DenseIntElementsAttr>("value");
      if (!attr || !attr.isSplat() ||
          attr.getElementType().getIntOrFloatBitWidth() > 64)
        return false;
      int64_t extent = lastInnerExtent(
          load, op, width, attr.getSplatValue<APInt>().getSExtValue());
      if (i == 1)
        inner = std::min(inner, extent);
      return extent == width;
    }
    return fullRowTile(load, op, width);
  }
  return false;
}

static bool pointwise(Operation *op) {
  return op && op->getNumResults() == 1 && !op->getNumRegions() &&
         op->hasTrait<OpTrait::Elementwise>();
}

// The view itself has no SIMT instructions. All its downstream users
// and the other inputs of each operation must accept the same layout.
static bool flexibleInput(Value v, Operation *root,
                          llvm::DenseSet<Value> &seen) {
  if (!seen.insert(v).second)
    return true;
  if (producer(v, "tt.splat"))
    return true;
  if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
    auto a = dyn_cast<DenseElementsAttr>(c.getValue());
    return a && a.isSplat();
  }
  if (Value axis = inputOf(v, "tt.broadcast")) {
    auto ty = dyn_cast<RankedTensorType>(axis.getType());
    return ty && ty.getRank() == 2 &&
           (ty.getDimSize(0) == 1 || ty.getDimSize(1) == 1);
  }
  auto *op = v.getDefiningOp();
  if (!op || op->getBlock() != root->getBlock())
    return false;
  if (op == root)
    return true;
  if (producer(v, "tt.trans"))
    return v.hasOneUse() && op->getOperand(0).hasOneUse() &&
           producer(op->getOperand(0), "tt.load") &&
           op->getAttr("order") == root->getAttr("order") &&
           cast<RankedTensorType>(op->getOperand(0).getType()).getShape() ==
               cast<RankedTensorType>(root->getOperand(0).getType()).getShape();
  return pointwise(op) && v.hasOneUse() &&
         llvm::all_of(op->getOperands(),
                      [&](Value in) { return flexibleInput(in, root, seen); });
}

static bool layoutFlowsToDot(Value v, Operation *root,
                             llvm::DenseSet<Value> &seen) {
  if (v.use_empty())
    return false;
  if (!seen.insert(v).second)
    return true;
  for (auto &edge : v.getUses()) {
    auto *op = edge.getOwner();
    if (op->getBlock() != root->getBlock())
      return false;
    if (op->getName().getStringRef() == "tt.dot") {
      if (edge.getOperandNumber() > 1 || v == root->getResult(0))
        return false;
      continue;
    }
    if (!pointwise(op))
      return false;
    llvm::DenseSet<Value> peers;
    for (auto input : op->getOperands())
      if (input != v && !flexibleInput(input, root, peers))
        return false;
    if (!layoutFlowsToDot(op->getResult(0), root, seen))
      return false;
  }
  return true;
}

// The deferred vectorization pipeline needs both a Cube and a vector
// region. A plain AIV store is not evidence for this pipeline. A reused
// pointwise value may feed several dots, but must not escape to another
// consumer layout or a synchronization region.
static Value vectorInput(Value v, bool &rhs) {
  Block *block = v.getParentBlock();
  Value start = v;
  while (v.hasOneUse() && pointwise(*v.getUsers().begin())) {
    auto *op = *v.getUsers().begin();
    if (op->getBlock() != block)
      return {};
    v = op->getResult(0);
  }
  if (v == start || v.use_empty())
    return {};
  if (auto *store = onlyUser(v, "tt.store")) {
    if (store->getBlock() != block || store->getNumOperands() != 2 ||
        store->getOperand(1) != v || !llvm::any_of(*block, [](Operation &op) {
          return op.getName().getStringRef() == "tt.dot";
        }))
      return {};
  } else {
    for (auto &edge : v.getUses()) {
      auto *op = edge.getOwner();
      if (op->getBlock() != block || op->getName().getStringRef() != "tt.dot" ||
          edge.getOperandNumber() >= 2)
        return {};
      rhs = v.hasOneUse() && edge.getOperandNumber() == 1;
    }
  }
  return v;
}

static bool uninterrupted(Operation *load, Value end) {
  if (load->getBlock() != end.getParentBlock())
    return false;
  for (auto *op = load->getNextNode(); op; op = op->getNextNode()) {
    if (op == end.getDefiningOp())
      return true;
    auto name = op->getName().getStringRef();
    if (op->getNumRegions() || name.contains("wait") ||
        name.contains("barrier") || name.contains("sync") ||
        name.contains("fence") || name.contains("atomic") ||
        name == "tt.store" || name == "tt.dot" ||
        name == "tt.inline_asm_elementwise" || name == "tt.call")
      return false;
  }
  return false;
}

static bool vectorEpilogue(Value v) {
  auto ty = cast<RankedTensorType>(v.getType());
  Block *block = v.getParentBlock();
  bool work = false;
  while (v.hasOneUse()) {
    auto *op = *v.getUsers().begin();
    if (op->getBlock() != block)
      return false;
    if (op->getName().getStringRef() == "tt.store")
      return work && op->getNumOperands() == 2 && op->getOperand(1) == v;
    if (!pointwise(op) || op->getResult(0).getType() != ty)
      return false;
    work = true;
    v = op->getResult(0);
  }
  return false;
}

static void describeHostCandidates(Operation *trans, RankedTensorType input,
                                   const StageMemoryPatternAnalysis *patterns,
                                   TransposeWorkload &t) {
  if (input.getRank() != 2 || input.getEncoding() ||
      !(input.getElementType().isF32() || input.getElementType().isF16() ||
        input.getElementType().isBF16()) ||
      t.order != std::vector<int32_t>{1, 0} ||
      !trans->getOperand(0).hasOneUse())
    return;
  Value source = trans->getOperand(0), result = trans->getResult(0);
  if (auto *dot = producer(source, "tt.dot")) {
    if (!input.getElementType().isF32() ||
        dot->getBlock() != trans->getBlock() || !vectorEpilogue(result))
      return;
    auto init = dot->getOperand(2).getDefiningOp<arith::ConstantOp>();
    auto acc = init ? dyn_cast<DenseFPElementsAttr>(init.getValue())
                    : DenseFPElementsAttr();
    auto elem =
        cast<RankedTensorType>(dot->getOperand(0).getType()).getElementType();
    if (acc && acc.isSplat() && acc.getSplatValue<APFloat>().isPosZero() &&
        (elem.isF16() || elem.isBF16()))
      t.simdCandidate = SimdHostCandidate::FixpipeUB;
    return;
  }
  auto *load = producer(source, "tt.load");
  if (!load || load->getBlock() != trans->getBlock() || !patterns)
    return;
  const auto *facts = patterns->lookupSummary(load);
  if (!facts || facts->ttirLoadOrdinal < 0)
    return;
  t.loadOrdinal = facts->ttirLoadOrdinal;
  t.implicitRead = trans->hasAttr("implicit_load_permute") &&
                   load->hasAttr("ImplicitPermuteHandled");
  int64_t inner = input.getDimSize(1);
  if (load->getNumOperands() != 1 &&
      ((load->getNumOperands() == 3 && !isZeroConstant(load->getOperand(2))) ||
       !fullMask(load->getOperand(1), load, input, inner))) {
    if (inner < input.getDimSize(1))
      t.lastInnerExtent = inner;
    return;
  }
  t.lastInnerExtent = inner;
  llvm::DenseSet<Value> visited;
  if (layoutFlowsToDot(result, trans, visited))
    t.simtCandidate = SimtHostCandidate::PointwiseDot;

  if (facts->dependsOnLoadedValue || facts->axes.size() != 2 ||
      facts->axes[1].knownStride != 1 ||
      facts->axes[0].knownStride.value_or(0) < inner ||
      load->hasAttr("left_padding_num") || load->hasAttr("right_padding_num"))
    return;
  t.simdCandidate = SimdHostCandidate::TransposeRead;
  Value sink = vectorInput(result, t.soleDotRhs);
  t.mixedVectorUse = bool(sink);
  if (!sink)
    return;
  t.groupOrdinal = t.loadOrdinal;
  // A straight-line BF16 expression widened after arithmetic can be
  // outlined in a separate vector function with its own MTE2 event.
  // Do not infer one completion from a common final use in that case.
  const auto loop = load->getParentOfType<scf::ForOp>();
  const bool straight = !loop || loop->hasAttr("ta.auto_blockify_v1.loop");
  bool separateVector = false;
  // A peer needs the same notification only if it feeds this expression.
  for (Operation &op : *trans->getBlock()) {
    if (op.getName().getStringRef() != "tt.trans")
      continue;
    bool rhs = false;
    if (vectorInput(op.getResult(0), rhs) != sink)
      continue;
    auto *src = producer(op.getOperand(0), "tt.load");
    if (!src)
      continue; // e.g. a separate materialized transpose in the same expression
    if (straight && input.getElementType().isBF16()) {
      Value v = op.getResult(0);
      while (v != sink && v.hasOneUse()) {
        Operation *consumer = *v.getUsers().begin();
        if (consumer->getName().getStringRef() == "arith.extf") {
          separateVector |= v != op.getResult(0);
          break;
        }
        v = consumer->getResult(0);
      }
    }
    if (!uninterrupted(src, sink)) {
      t.groupOrdinal = -1;
      return;
    }
    auto *f = patterns->lookupSummary(src);
    if (!f || f->ttirLoadOrdinal < 0 || !op.getOperand(0).hasOneUse()) {
      t.groupOrdinal = -1;
      return;
    }
    ++t.groupSize;
    t.groupOrdinal = std::min(t.groupOrdinal, f->ttirLoadOrdinal);
  }
  if (t.groupSize > 1 && separateVector)
    t.groupOrdinal = -1;
}

static void accumulateOneOperation(
    Operation *operation, StageWorkload &work,
    RankedTensorType mappedTensor = {},
    const StageMemoryPatternAnalysis *memoryPatterns = nullptr,
    const llvm::DenseSet<Operation *> *disallowedCubeTransposes = nullptr,
    SimtAxisInfoAnalyzer *axisAnalyzer = nullptr) {
  if (!operation || operation->hasTrait<OpTrait::IsTerminator>())
    return;
  const llvm::StringRef name = operation->getName().getStringRef();
  if (name.ends_with(".return") || name.ends_with(".yield"))
    return;
  if (isElidedDiagnosticOnlyOperation(operation))
    return;
  accumulateGeneratedTraffic(operation, work);
  if (name == "tt.reshape" || name == "tt.expand_dims" ||
      name == "tt.map_elementwise")
    return;
  const double elements = getOperationElements(operation);
  const double executionElements =
      mappedTensor ? static_cast<double>(mappedTensor.getNumElements())
                   : elements;
  if (isFoldedFlatAddressScaffolding(operation)) {
    work.operationCounts["simd.folded_flat_address"]
                        [static_cast<int64_t>(elements)] += 1.0;
    return;
  }

  // Some post-layout IRs expose shared/local traffic directly.
  const double localWarpInstructions = std::ceil(elements / 32.0);
  if ((name == "ttg.local_load" || name == "hivm.hir.local_load") &&
      !hasNumericAttr(operation,
                      {"ascend.simt.shared_local_load_instructions",
                       "ascend.simt.shared_local_load_warp_instructions"})) {
    work.sharedLocalLoadInstructions += localWarpInstructions;
    return;
  }
  if ((name == "ttg.local_store" || name == "hivm.hir.local_store") &&
      !hasNumericAttr(operation,
                      {"ascend.simt.shared_local_store_instructions",
                       "ascend.simt.shared_local_store_warp_instructions"})) {
    work.sharedLocalStoreInstructions += localWarpInstructions;
    return;
  }

  if ((name == "tt.load" || name == "tt.gather") &&
      operation->getNumResults() > 0) {
    Value result = operation->getResult(0);
    if (isScalarLoadOperation(operation)) {
      work.scalarLoadCount += 1.0;
      return;
    }
    const int64_t warpInstructions =
        static_cast<int64_t>(std::ceil(elements / 32.0));
    const double bytes = getValueBytes(result);
    work.loadBytes += bytes;
    work.loadOperations += 1.0;
    const auto partial = getPartialContinuousTile(operation, memoryPatterns);
    const double logicalMemoryGroups = warpInstructions;
    // Keep #2528's tensor-wide instruction accounting for resource pricing;
    // row geometry below is diagnostic, not a different execution count.
    work.loadWarpInstructions += warpInstructions;
    if (partial) {
      work.partialContinuousLoadRows += partial->rows;
      work.partialContinuousLoadBytes += bytes;
      work.partialContinuousLoadWarpInstructions += logicalMemoryGroups;
    } else if (name == "tt.gather" ||
               isIndirectMemoryOperation(operation, memoryPatterns)) {
      work.indirectLoadBytes += bytes;
      work.indirectLoadTransactions += logicalMemoryGroups;
    }
    work.memoryAccesses.push_back(
        describeMemoryAccess(operation, operation->getOperand(0),
                             result.getType(), /*store=*/false, axisAnalyzer));
    if (memoryPatterns && name == "tt.load" && onlyUser(result, "tt.trans"))
      if (const auto *p = memoryPatterns->lookupSummary(operation))
        work.memoryAccesses.back().transposeSourceOrdinal = p->ttirLoadOrdinal;
    // Credit a load only if all consumers use a supported dot operand path
    // in the same dynamic region. An escape or non-dot use retains GM cost.
    auto &paths = work.memoryAccesses.back().dotConsumerPaths;
    for (OpOperand &use : result.getUses()) {
      Operation *consumer = use.getOwner();
      auto path = describeDotOperandPath(consumer);
      if (consumer->getBlock() != operation->getBlock() ||
          use.getOperandNumber() >= 2 || !path) {
        paths.clear();
        break;
      }
      paths.push_back(*path);
    }
    const bool indirect =
        name == "tt.gather" || isLoadedIndexDependentMemoryOp(operation);
    work.memoryAccesses.back().addressDependsOnLoadedIndex = indirect;
    const int64_t contiguousElements =
        work.memoryAccesses.back().provenContiguousElements();
    if (indirect && contiguousElements > 1) {
      const std::tuple<int64_t, int64_t, int64_t> segmentedKey{
          static_cast<int64_t>(std::llround(bytes)),
          static_cast<int64_t>(elements), contiguousElements};
      work.segmentedIndirectLoadCounts[segmentedKey] += 1.0;
      const auto &segmentedAccess = work.memoryAccesses.back();
      bool unitStrideOnInnerAxis = false;
      for (size_t axis = 0; axis < segmentedAccess.shape.size(); ++axis)
        if (segmentedAccess.shape[axis] > 1 && segmentedAccess.strides[axis] &&
            *segmentedAccess.strides[axis] == 1)
          unitStrideOnInnerAxis = (axis + 1 == segmentedAccess.shape.size());
      if (!unitStrideOnInnerAxis)
        work.transposedSegmentedIndirectLoadCounts[segmentedKey] += 1.0;
    } else if (indirect)
      work.indirectLoadCounts[{static_cast<int64_t>(std::llround(bytes)),
                               static_cast<int64_t>(elements)}] += 1.0;
    else if (blockPointerCanUseFlatMemoryCurve(operation->getOperand(0),
                                               result.getType()))
      work.continuousLoadCounts[{static_cast<int64_t>(std::llround(bytes)),
                                 static_cast<int64_t>(elements)}] += 1.0;
    return;
  }
  if (name == "tt.store" && operation->getNumOperands() > 1) {
    Value value = operation->getOperand(1);
    if (isScalarStoreOperation(operation)) {
      work.scalarStoreCount += 1.0;
      return;
    }
    work.storeBytes += getValueBytes(value);
    work.storeOperations += 1.0;
    const int64_t warpInstructions = static_cast<int64_t>(
        std::ceil(getTypeElementCount(value.getType()) / 32.0));
    const auto partial = getPartialContinuousTile(operation, memoryPatterns);
    const double logicalMemoryGroups = warpInstructions;
    work.storeWarpInstructions += warpInstructions;
    if (partial) {
      work.partialContinuousStoreRows += partial->rows;
      work.partialContinuousStoreBytes += getValueBytes(value);
      work.partialContinuousStoreWarpInstructions += logicalMemoryGroups;
    } else if (isIndirectMemoryOperation(operation, memoryPatterns)) {
      work.indirectStoreBytes += getValueBytes(value);
      work.indirectStoreTransactions += logicalMemoryGroups;
    }
    work.memoryAccesses.push_back(
        describeMemoryAccess(operation, operation->getOperand(0),
                             value.getType(), /*store=*/true, axisAnalyzer));
    const bool indirect = isLoadedIndexDependentMemoryOp(operation);
    work.memoryAccesses.back().addressDependsOnLoadedIndex = indirect;
    const int64_t contiguousElements =
        work.memoryAccesses.back().provenContiguousElements();
    const int64_t bytes =
        static_cast<int64_t>(std::llround(getValueBytes(value)));
    const int64_t valueElements =
        static_cast<int64_t>(getTypeElementCount(value.getType()));
    if (indirect && contiguousElements > 1)
      work.segmentedIndirectStoreCounts[{bytes, valueElements,
                                         contiguousElements}] += 1.0;
    else if (indirect)
      work.indirectStoreCounts[{bytes, valueElements}] += 1.0;
    else if (blockPointerCanUseFlatMemoryCurve(operation->getOperand(0),
                                               value.getType()))
      work.continuousStoreCounts[{bytes, valueElements}] += 1.0;
    return;
  }
  if (name.starts_with("tt.atomic")) {
    work.atomicWorkloads.push_back(getAtomicWorkload(operation));
    return;
  }
  if (isDotOperationName(name)) {
    accumulateDotWorkload(operation, work);
    return;
  }
  if (name == "tt.reduce" || name == "tt.scan") {
    accumulateReductionWorkload(operation, work);
    if (name == "tt.scan")
      return;
  }
  if (name == "ascend.sort" && operation->getNumOperands() == 1) {
    auto input = dyn_cast<ShapedType>(operation->getOperand(0).getType());
    auto axis = operation->getAttrOfType<IntegerAttr>("dim");
    if (input && input.hasStaticShape() && axis && input.getRank() > 0) {
      int64_t dimension = axis.getInt();
      if (dimension < 0)
        dimension += input.getRank();
      if (dimension >= 0 && dimension < input.getRank()) {
        const int64_t extent = input.getShape()[dimension];
        const int64_t rows = extent > 0 ? input.getNumElements() / extent : 0;
        const int64_t bits = getScalarBitWidth(input.getElementType());
        if (rows > 0 && extent > 1 && bits > 0)
          work.sortCounts[{rows, extent, bits}] += 1.0;
      }
    }
  }
  if (name == "arith.cmpi" || name == "arith.cmpf" || name == "math.isfinite" ||
      name == "math.isnan" || name == "math.isinf") {
    work.predicateCounts[static_cast<int64_t>(executionElements)] += 1.0;
    accumulateTensorOperationWorkload(operation, "predicate.cmp",
                                      executionElements, work, mappedTensor);
    return;
  }
  if (name == "scf.for" || name == "scf.if" || name == "scf.while")
    return;

  if (name == "tt.trans" && operation->getNumOperands() > 0) {
    auto input = dyn_cast<RankedTensorType>(operation->getOperand(0).getType());
    auto orderAttr = operation->getAttrOfType<DenseI32ArrayAttr>("order");
    if (input) {
      // Empty static tensors perform zero data movement.
      if (input.hasStaticShape() && input.getNumElements() == 0)
        return;

      const int64_t rank = input.getRank();
      bool validPermutation =
          orderAttr && static_cast<int64_t>(orderAttr.size()) == rank;
      bool identity = validPermutation;
      if (validPermutation) {
        llvm::SmallVector<bool, 4> seen(rank, false);
        for (auto indexed : llvm::enumerate(orderAttr.asArrayRef())) {
          const int32_t dim = indexed.value();
          if (dim < 0 || dim >= rank || seen[dim]) {
            validPermutation = false;
            identity = false;
            break;
          }
          seen[dim] = true;
          identity &= (dim == static_cast<int32_t>(indexed.index()));
        }
      }
      auto inversePair = [](Operation *a, Operation *b) {
        if (!a || !b || !a->getResult(0).hasOneUse() ||
            a->getBlock() != b->getBlock() ||
            a->getOperand(0).getType() != b->getResult(0).getType())
          return false;
        auto x = a->getAttrOfType<DenseI32ArrayAttr>("order");
        auto y = b->getAttrOfType<DenseI32ArrayAttr>("order");
        if (!x || !y || x.size() != y.size())
          return false;
        for (int64_t i = 0; i < x.size(); ++i)
          if (y[i] < 0 || y[i] >= x.size() || x[y[i]] != i)
            return false;
        return true;
      };
      if (validPermutation && !input.getEncoding() &&
          (inversePair(operation,
                       onlyUser(operation->getResult(0), "tt.trans")) ||
           inversePair(producer(operation->getOperand(0), "tt.trans"),
                       operation)))
        return;
      // Identity permutations ([0], [0,1], [0,1,2], ...) perform no exchange.
      if (identity)
        return;

      TransposeWorkload transpose;
      transpose.elementBits = getScalarBitWidth(input.getElementType());
      transpose.count = 1.0;
      if (validPermutation) {
        transpose.order.assign(orderAttr.asArrayRef().begin(),
                               orderAttr.asArrayRef().end());
        transpose.preservesInnermostAxis =
            rank > 0 &&
            transpose.order.back() == static_cast<int32_t>(rank - 1);
      }
      if (input.hasStaticShape() && rank > 1 && validPermutation) {
        transpose.inputShape.assign(input.getShape().begin(),
                                    input.getShape().end());
        transpose.logicalElements = input.getNumElements();
        transpose.legacyInnermostExtent = input.getDimSize(rank - 1);
        transpose.hasStaticGeometry = transpose.logicalElements > 0 &&
                                      transpose.legacyInnermostExtent > 0;
        if (transpose.hasStaticGeometry &&
            (!disallowedCubeTransposes ||
             !disallowedCubeTransposes->contains(operation)))
          transpose.directSimdCubeDotRhsOnly = isDirectSimdCubeDotRhsTranspose(
              operation, input, transpose.order);
        if (transpose.hasStaticGeometry &&
            !transpose.directSimdCubeDotRhsOnly) {
          transpose.loopFixpipeGM =
              transpose.order == std::vector<int32_t>{1, 0} &&
              (!disallowedCubeTransposes ||
               !disallowedCubeTransposes->contains(operation)) &&
              isDirectFixpipeStore(operation, input);
          if (!transpose.loopFixpipeGM)
            describeHostCandidates(operation, input, memoryPatterns, transpose);
        }
      } else {
        // Dynamic shapes or unrecognized permutations retain logical element
        // fallback counts without inflating by an unknown innermost extent.
        transpose.logicalElements =
            std::max<int64_t>(1, static_cast<int64_t>(executionElements));
        transpose.legacyInnermostExtent = 1;
        transpose.hasStaticGeometry = false;
      }
      if (transpose.logicalElements > 0) {
        // Record true logical elements here; pricing layers explicitly apply
        // `legacy_materialized_fallback` weights where materialized.
        work.operationCounts["layout.transpose"][transpose.logicalElements] +=
            1.0;
        work.transposeWorkloads.push_back(std::move(transpose));
      }
      return;
    }
  }

  const std::string profileName = getProfileOperationName(operation);
  const bool hasTensorExecutionGeometry =
      hasTensorResult(operation) ||
      (profileName != "generic.issue" &&
       static_cast<bool>(getRepresentativeTensorType(operation)));
  if (!mappedTensor && !hasTensorExecutionGeometry) {
    if (profileName != "generic.issue")
      work.operationCounts[profileName][1] += 1.0;
    else
      work.scalarOperations += 1.0;
    return;
  }
  work.operationCounts[profileName][static_cast<int64_t>(executionElements)] +=
      1.0;
  accumulateTensorOperationWorkload(operation, profileName, executionElements,
                                    work, mappedTensor);
}

static std::optional<int64_t> getConstantInteger(Value value,
                                                 bool allowRuntimeValues) {
  for (unsigned depth = 0; depth < 8 && value; ++depth) {
    if (allowRuntimeValues) {
      if (auto argument = dyn_cast<BlockArgument>(value)) {
        if (auto function = dyn_cast_or_null<FunctionOpInterface>(
                argument.getOwner()->getParentOp()))
          if (auto attribute = function.getArgAttrOfType<IntegerAttr>(
                  argument.getArgNumber(), "ascend.costmodel.runtime_value"))
            return attribute.getInt();
      }
    }
    Operation *definition = value.getDefiningOp();
    if (!definition)
      return std::nullopt;
    const llvm::StringRef opName = definition->getName().getStringRef();
    if ((opName == "arith.extsi" || opName == "arith.extui" ||
         opName == "arith.trunci" || opName == "arith.index_cast" ||
         opName == "arith.index_castui") &&
        definition->getNumOperands() == 1) {
      value = definition->getOperand(0);
      continue;
    }
    auto attribute = definition->getAttrOfType<IntegerAttr>("value");
    if (!attribute || attribute.getValue().getBitWidth() > 64)
      return std::nullopt;
    return attribute.getInt();
  }
  return std::nullopt;
}

static std::optional<int64_t>
getSplatConstantInteger(Value value, bool allowRuntimeValues = true) {
  Operation *definition = value.getDefiningOp();
  if (!definition)
    return getConstantInteger(value, allowRuntimeValues);
  if (definition->getName().getStringRef() == "tt.splat" &&
      definition->getNumOperands() == 1)
    return getConstantInteger(definition->getOperand(0), allowRuntimeValues);
  Attribute attribute = definition->getAttr("value");
  if (auto integer = dyn_cast_or_null<IntegerAttr>(attribute))
    return integer.getInt();
  if (auto dense = dyn_cast_or_null<DenseIntElementsAttr>(attribute)) {
    if (!dense.isSplat())
      return std::nullopt;
    return dense.getSplatValue<APInt>().getSExtValue();
  }
  return std::nullopt;
}

using TensorAffineStrides = llvm::SmallVector<std::optional<int64_t>, 4>;

static TensorAffineStrides
makeUnknownTensorStrides(RankedTensorType outputType) {
  TensorAffineStrides result;
  result.reserve(outputType.getRank());
  for (int64_t extent : outputType.getShape())
    result.push_back(extent == 1 ? std::optional<int64_t>(int64_t(0))
                                 : std::nullopt);
  return result;
}

/// Infer the coefficient of each tensor index in a tensor-of-pointer offset.
static std::optional<TensorAffineStrides>
inferTensorAffineStrides(Value value, unsigned depth = 0,
                         bool allowRuntimeValues = true) {
  auto outputType = dyn_cast<RankedTensorType>(value.getType());
  if (!outputType || !outputType.hasStaticShape())
    return std::nullopt;
  if (depth >= 32)
    return makeUnknownTensorStrides(outputType);
  const int64_t rank = outputType.getRank();
  Operation *definition = value.getDefiningOp();
  if (!definition)
    return makeUnknownTensorStrides(outputType);
  const llvm::StringRef name = definition->getName().getStringRef();

  if (name == "tt.make_range") {
    if (rank != 1)
      return makeUnknownTensorStrides(outputType);
    return TensorAffineStrides{int64_t(1)};
  }
  if (name == "tt.splat" || name == "arith.constant")
    return TensorAffineStrides(rank, int64_t(0));
  if (name == "tt.load" || name == "tt.gather")
    return makeUnknownTensorStrides(outputType);

  const bool shapePreservingCast =
      name == "arith.extsi" || name == "arith.extui" ||
      name == "arith.trunci" || name == "arith.index_cast" ||
      name == "arith.index_castui" || name == "arith.sitofp" ||
      name == "arith.uitofp" || name == "arith.fptosi" ||
      name == "arith.fptoui";
  if (shapePreservingCast && definition->getNumOperands() == 1) {
    auto input =
        dyn_cast<RankedTensorType>(definition->getOperand(0).getType());
    if (!input || input.getShape() != outputType.getShape())
      return makeUnknownTensorStrides(outputType);
    return inferTensorAffineStrides(definition->getOperand(0), depth + 1,
                                    allowRuntimeValues);
  }

  if (name == "tt.expand_dims" && definition->getNumOperands() == 1) {
    auto axis = definition->getAttrOfType<IntegerAttr>("axis");
    auto input = inferTensorAffineStrides(definition->getOperand(0), depth + 1,
                                          allowRuntimeValues);
    if (!axis || !input || static_cast<int64_t>(input->size()) + 1 != rank ||
        axis.getInt() < 0 || axis.getInt() >= rank)
      return makeUnknownTensorStrides(outputType);
    input->insert(input->begin() + axis.getInt(), int64_t(0));
    return input;
  }

  if (name == "tt.broadcast" && definition->getNumOperands() == 1) {
    auto inputType =
        dyn_cast<RankedTensorType>(definition->getOperand(0).getType());
    auto input = inferTensorAffineStrides(definition->getOperand(0), depth + 1,
                                          allowRuntimeValues);
    if (!inputType || !inputType.hasStaticShape() || !input ||
        inputType.getRank() != rank)
      return makeUnknownTensorStrides(outputType);
    for (int64_t axis = 0; axis < rank; ++axis) {
      const int64_t from = inputType.getDimSize(axis);
      const int64_t to = outputType.getDimSize(axis);
      if (from == to)
        continue;
      if (from != 1 || to <= 0)
        return makeUnknownTensorStrides(outputType);
      (*input)[axis] = int64_t(0);
    }
    return input;
  }

  auto combine = [&](bool subtract) -> std::optional<TensorAffineStrides> {
    if (definition->getNumOperands() != 2)
      return makeUnknownTensorStrides(outputType);
    auto lhs = inferTensorAffineStrides(definition->getOperand(0), depth + 1,
                                        allowRuntimeValues);
    auto rhs = inferTensorAffineStrides(definition->getOperand(1), depth + 1,
                                        allowRuntimeValues);
    if (!lhs || !rhs || lhs->size() != rhs->size() ||
        static_cast<int64_t>(lhs->size()) != rank)
      return makeUnknownTensorStrides(outputType);
    TensorAffineStrides result;
    result.reserve(rank);
    for (int64_t axis = 0; axis < rank; ++axis) {
      if (!(*lhs)[axis] || !(*rhs)[axis]) {
        result.push_back(std::nullopt);
        continue;
      }
      const int64_t left = *(*lhs)[axis];
      const int64_t right = *(*rhs)[axis];
      int64_t coefficient = 0;
      if (subtract ? llvm::SubOverflow(left, right, coefficient)
                   : llvm::AddOverflow(left, right, coefficient))
        result.push_back(std::nullopt);
      else
        result.push_back(coefficient);
    }
    return result;
  };
  if (name == "arith.addi" || name == "tt.addptr")
    return combine(false);
  if (name == "arith.subi")
    return combine(true);

  if (name == "arith.muli" && definition->getNumOperands() == 2) {
    std::optional<int64_t> scale =
        getSplatConstantInteger(definition->getOperand(0), allowRuntimeValues);
    Value varying = definition->getOperand(1);
    if (!scale) {
      scale = getSplatConstantInteger(definition->getOperand(1),
                                      allowRuntimeValues);
      varying = definition->getOperand(0);
    }
    auto input =
        inferTensorAffineStrides(varying, depth + 1, allowRuntimeValues);
    if (scale && input && static_cast<int64_t>(input->size()) == rank) {
      for (auto &coefficient : *input) {
        if (!coefficient)
          continue;
        int64_t product = 0;
        if (llvm::MulOverflow(*coefficient, *scale, product))
          coefficient = std::nullopt;
        else
          coefficient = product;
      }
      return input;
    }

    auto lhs = inferTensorAffineStrides(definition->getOperand(0), depth + 1,
                                        allowRuntimeValues);
    auto rhs = inferTensorAffineStrides(definition->getOperand(1), depth + 1,
                                        allowRuntimeValues);
    auto isUniform = [rank](const auto &coefficients) {
      return coefficients &&
             static_cast<int64_t>(coefficients->size()) == rank &&
             llvm::all_of(*coefficients, [](const auto &coefficient) {
               return coefficient && *coefficient == 0;
             });
    };
    const TensorAffineStrides *varyingCoefficients = nullptr;
    if (isUniform(lhs) && rhs && static_cast<int64_t>(rhs->size()) == rank)
      varyingCoefficients = &*rhs;
    else if (isUniform(rhs) && lhs && static_cast<int64_t>(lhs->size()) == rank)
      varyingCoefficients = &*lhs;
    if (!varyingCoefficients) {
      TensorAffineStrides result = makeUnknownTensorStrides(outputType);
      if (lhs && rhs && static_cast<int64_t>(lhs->size()) == rank &&
          static_cast<int64_t>(rhs->size()) == rank) {
        for (int64_t axis = 0; axis < rank; ++axis)
          if ((*lhs)[axis] && *(*lhs)[axis] == 0 && (*rhs)[axis] &&
              *(*rhs)[axis] == 0)
            result[axis] = int64_t(0);
      }
      return result;
    }
    TensorAffineStrides result;
    result.reserve(rank);
    for (const auto &coefficient : *varyingCoefficients)
      result.push_back(coefficient && *coefficient == 0
                           ? std::optional<int64_t>(int64_t(0))
                           : std::nullopt);
    return result;
  }

  // Elementwise ops preserve axis invariance (stride 0) when every same-shape
  // tensor operand is invariant along that axis; any other tensor op still
  // retains rank and size-1 axes so unknown outer offsets do not erase proven
  // inner-axis contiguity.
  if (definition->getNumRegions() == 0 &&
      (definition->hasTrait<OpTrait::Elementwise>() ||
       name == "arith.select")) {
    TensorAffineStrides result(rank, int64_t(0));
    bool sawTensorOperand = false;
    for (Value operand : definition->getOperands()) {
      auto operandType = dyn_cast<RankedTensorType>(operand.getType());
      if (!operandType)
        continue;
      sawTensorOperand = true;
      if (!operandType.hasStaticShape() ||
          operandType.getShape() != outputType.getShape())
        return makeUnknownTensorStrides(outputType);
      auto operandStrides = inferTensorAffineStrides(operand, depth + 1);
      if (!operandStrides ||
          static_cast<int64_t>(operandStrides->size()) != rank)
        return makeUnknownTensorStrides(outputType);
      for (int64_t axis = 0; axis < rank; ++axis)
        if (outputType.getDimSize(axis) != 1 &&
            (!(*operandStrides)[axis] || *(*operandStrides)[axis] != 0))
          result[axis] = std::nullopt;
    }
    return sawTensorOperand ? result : makeUnknownTensorStrides(outputType);
  }
  return makeUnknownTensorStrides(outputType);
}

/// Detect address expressions that the SIMD backend currently expands into a
/// scalar lane loop.
static bool addressHasNonAffineTensorComputation(
    Value value, llvm::SmallPtrSetImpl<Operation *> &visited,
    unsigned depth = 0) {
  if (depth >= 32)
    return false;
  Operation *definition = value.getDefiningOp();
  if (!definition || !visited.insert(definition).second)
    return false;
  const llvm::StringRef name = definition->getName().getStringRef();
  if (name == "tt.load" || name == "tt.gather")
    return false;

  const bool tensorResult = llvm::any_of(definition->getResults(), [](Value r) {
    return isa<RankedTensorType>(r.getType());
  });
  if (tensorResult &&
      (name == "math.floor" || name == "math.ceil" || name == "math.round" ||
       name == "tt.clampf" || name == "arith.mulf" || name == "arith.divf" ||
       name == "arith.remf" || name == "arith.fptosi" ||
       name == "arith.fptoui"))
    return true;

  return llvm::any_of(definition->getOperands(), [&](Value operand) {
    return addressHasNonAffineTensorComputation(operand, visited, depth + 1);
  });
}

static bool addressHasNonAffineTensorComputation(Value value) {
  llvm::SmallPtrSet<Operation *, 32> visited;
  return addressHasNonAffineTensorComputation(value, visited);
}

static bool addressHasTensorControlFlowSelection(
    Value value, llvm::SmallPtrSetImpl<Operation *> &visited,
    unsigned depth = 0) {
  if (depth >= 32)
    return false;
  Operation *definition = value.getDefiningOp();
  if (!definition || !visited.insert(definition).second)
    return false;
  const llvm::StringRef name = definition->getName().getStringRef();
  if (name == "tt.load" || name == "tt.gather")
    return false;
  const bool tensorResult = llvm::any_of(definition->getResults(), [](Value r) {
    return isa<RankedTensorType>(r.getType());
  });
  if (tensorResult && name == "scf.if")
    return true;
  return llvm::any_of(definition->getOperands(), [&](Value operand) {
    return addressHasTensorControlFlowSelection(operand, visited, depth + 1);
  });
}

static bool addressHasTensorControlFlowSelection(Value value) {
  llvm::SmallPtrSet<Operation *, 32> visited;
  return addressHasTensorControlFlowSelection(value, visited);
}

static int64_t getElementBits(Type type) {
  type = getScalarElementType(type);
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth();
  if (auto floating = dyn_cast<FloatType>(type))
    return floating.getWidth();
  if (type.isIndex())
    return 64;
  return 0;
}

static bool isPredicateType(Type type) {
  type = getScalarElementType(type);
  auto integer = dyn_cast<IntegerType>(type);
  return integer && integer.getWidth() == 1;
}

/// A shape-preserving elementwise operation inherits its nonconstant tensor
/// inputs' layout.
static bool fromDotAccumulator(Value value, unsigned depth = 0) {
  Operation *producer = value.getDefiningOp();
  if (!producer || depth >= 16)
    return false;
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  if (!tensor || !tensor.hasStaticShape())
    return false;
  llvm::StringRef name = producer->getName().getStringRef();
  if (isDotOperationName(name))
    return true;
  if (name != "arith.addf" && name != "arith.subf" && name != "arith.mulf" &&
      name != "arith.negf")
    return false;
  bool foundDot = false;
  for (Value input : producer->getOperands()) {
    if (!isa<RankedTensorType>(input.getType()))
      continue;
    if (input.getType() != value.getType())
      return false;
    Operation *definition = input.getDefiningOp();
    if (definition && definition->getName().getStringRef() == "arith.constant")
      continue;
    if (!fromDotAccumulator(input, depth + 1))
      return false;
    foundDot = true;
  }
  return foundDot;
}

static Value stripPredicateShapeOps(Value value) {
  for (unsigned depth = 0; depth < 16; ++depth) {
    Operation *definition = value.getDefiningOp();
    if (!definition || definition->getNumOperands() != 1)
      break;
    const llvm::StringRef name = definition->getName().getStringRef();
    if (name != "tt.broadcast" && name != "tt.expand_dims" &&
        name != "tt.splat")
      break;
    value = definition->getOperand(0);
  }
  return value;
}

static std::optional<std::pair<int64_t, int64_t>> getStaticRange(Value value) {
  Operation *definition = stripPredicateShapeOps(value).getDefiningOp();
  if (!definition || definition->getName().getStringRef() != "tt.make_range")
    return std::nullopt;
  auto start = definition->getAttrOfType<IntegerAttr>("start");
  auto end = definition->getAttrOfType<IntegerAttr>("end");
  if (!start || !end || end.getInt() <= start.getInt())
    return std::nullopt;
  return std::make_pair(start.getInt(), end.getInt());
}

static std::optional<int64_t> getStaticSplatInteger(Value value) {
  Operation *definition = stripPredicateShapeOps(value).getDefiningOp();
  if (!definition || definition->getName().getStringRef() != "arith.constant")
    return std::nullopt;
  Attribute attribute = definition->getAttr("value");
  if (auto integer = dyn_cast_or_null<IntegerAttr>(attribute))
    return integer.getInt();
  auto dense = dyn_cast_or_null<DenseIntElementsAttr>(attribute);
  if (!dense || !dense.isSplat())
    return std::nullopt;
  return dense.getSplatValue<llvm::APInt>().getSExtValue();
}

static arith::CmpIPredicate reversePredicate(arith::CmpIPredicate predicate) {
  switch (predicate) {
  case arith::CmpIPredicate::eq:
  case arith::CmpIPredicate::ne:
    return predicate;
  case arith::CmpIPredicate::slt:
    return arith::CmpIPredicate::sgt;
  case arith::CmpIPredicate::sle:
    return arith::CmpIPredicate::sge;
  case arith::CmpIPredicate::sgt:
    return arith::CmpIPredicate::slt;
  case arith::CmpIPredicate::sge:
    return arith::CmpIPredicate::sle;
  case arith::CmpIPredicate::ult:
    return arith::CmpIPredicate::ugt;
  case arith::CmpIPredicate::ule:
    return arith::CmpIPredicate::uge;
  case arith::CmpIPredicate::ugt:
    return arith::CmpIPredicate::ult;
  case arith::CmpIPredicate::uge:
    return arith::CmpIPredicate::ule;
  }
  llvm_unreachable("unknown integer comparison predicate");
}

static int64_t countActiveInInterval(int64_t start, int64_t end, int64_t bound,
                                     arith::CmpIPredicate predicate) {
  const int64_t count = end - start;
  if (count <= 0)
    return 0;
  switch (predicate) {
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::ult:
    return std::clamp(bound - start, int64_t(0), count);
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::ule:
    return std::clamp(bound - start + 1, int64_t(0), count);
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::ugt:
    return std::clamp(end - bound - 1, int64_t(0), count);
  case arith::CmpIPredicate::sge:
  case arith::CmpIPredicate::uge:
    return std::clamp(end - bound, int64_t(0), count);
  case arith::CmpIPredicate::eq:
    return bound >= start && bound < end ? 1 : 0;
  case arith::CmpIPredicate::ne:
    return count - (bound >= start && bound < end ? 1 : 0);
  }
  llvm_unreachable("unknown integer comparison predicate");
}

static std::optional<std::tuple<int64_t, int64_t, int64_t>>
getStaticPeriodicRange(Value value) {
  Operation *def = stripPredicateShapeOps(value).getDefiningOp();
  if (!def || def->getNumOperands() != 2)
    return std::nullopt;
  auto extractRangeForMod =
      [](Value v,
         int64_t modulus) -> std::optional<std::pair<int64_t, int64_t>> {
    if (auto r = getStaticRange(v))
      return r;
    Operation *addDef = stripPredicateShapeOps(v).getDefiningOp();
    if (addDef && addDef->getName().getStringRef() == "arith.addi" &&
        addDef->getNumOperands() == 2) {
      if (auto r = getStaticRange(addDef->getOperand(0));
          r && (r->second - r->first) % modulus == 0)
        return r;
      if (auto r = getStaticRange(addDef->getOperand(1));
          r && (r->second - r->first) % modulus == 0)
        return r;
    }
    return std::nullopt;
  };

  const llvm::StringRef nm = def->getName().getStringRef();
  if (nm == "arith.remsi" || nm == "arith.remui") {
    auto modVal = getStaticSplatInteger(def->getOperand(1));
    if (!modVal || *modVal < 2)
      return std::nullopt;
    auto r = extractRangeForMod(def->getOperand(0), *modVal);
    if (!r || r->first < 0)
      return std::nullopt;
    return std::make_tuple(r->first, r->second, *modVal);
  }
  if (nm == "arith.andi") {
    auto tryBitMask = [&](Value expr, Value maskVal)
        -> std::optional<std::tuple<int64_t, int64_t, int64_t>> {
      auto mask = getStaticSplatInteger(maskVal);
      if (!mask || *mask < 1 || ((*mask) & (*mask + 1)) != 0)
        return std::nullopt;
      const int64_t modulus = *mask + 1;
      auto r = extractRangeForMod(expr, modulus);
      if (!r || r->first < 0)
        return std::nullopt;
      return std::make_tuple(r->first, r->second, modulus);
    };
    if (auto res = tryBitMask(def->getOperand(0), def->getOperand(1)))
      return res;
    if (auto res = tryBitMask(def->getOperand(1), def->getOperand(0)))
      return res;
  }
  return std::nullopt;
}

static std::optional<double> staticPredicateTrueRatio(Value value,
                                                      unsigned depth = 0) {
  if (depth >= 16)
    return std::nullopt;
  Operation *definition = value.getDefiningOp();
  if (!definition)
    return std::nullopt;
  const llvm::StringRef name = definition->getName().getStringRef();
  if ((name == "tt.broadcast" || name == "tt.expand_dims") &&
      definition->getNumOperands() == 1)
    return staticPredicateTrueRatio(definition->getOperand(0), depth + 1);
  if (auto conjunction = dyn_cast<arith::AndIOp>(definition)) {
    auto left = staticPredicateTrueRatio(conjunction.getLhs(), depth + 1);
    auto right = staticPredicateTrueRatio(conjunction.getRhs(), depth + 1);
    if (left && right)
      return std::min(*left, *right);
    return left ? left : right;
  }
  auto comparison = dyn_cast<arith::CmpIOp>(definition);
  if (!comparison)
    return std::nullopt;
  auto range = getStaticRange(comparison.getLhs());
  auto bound = getStaticSplatInteger(comparison.getRhs());
  arith::CmpIPredicate predicate = comparison.getPredicate();
  if (!range || !bound) {
    range = getStaticRange(comparison.getRhs());
    bound = getStaticSplatInteger(comparison.getLhs());
    predicate = reversePredicate(predicate);
  }
  if (range && bound) {
    const auto [start, end] = *range;
    const int64_t count = end - start;
    const int64_t active = countActiveInInterval(start, end, *bound, predicate);
    return static_cast<double>(active) / static_cast<double>(count);
  }

  // Discrete periodic stride mask: `(range % M) <pred> k` or
  // `(range & (M - 1)) <pred> k`.
  auto periodic = getStaticPeriodicRange(comparison.getLhs());
  bound = getStaticSplatInteger(comparison.getRhs());
  predicate = comparison.getPredicate();
  if (!periodic || !bound) {
    periodic = getStaticPeriodicRange(comparison.getRhs());
    bound = getStaticSplatInteger(comparison.getLhs());
    predicate = reversePredicate(predicate);
  }
  if (!periodic || !bound)
    return std::nullopt;
  const auto [start, end, modulus] = *periodic;
  const int64_t count = end - start;
  if (count <= 0 || modulus < 2)
    return std::nullopt;
  const int64_t fullPeriods = count / modulus;
  const int64_t rem = count % modulus;
  const int64_t activePerPeriod =
      countActiveInInterval(0, modulus, *bound, predicate);
  int64_t active = fullPeriods * activePerPeriod;
  if (rem > 0) {
    const int64_t s0 = start % modulus;
    const int64_t seg1End = std::min(modulus, s0 + rem);
    active += countActiveInInterval(s0, seg1End, *bound, predicate);
    const int64_t wrap = (s0 + rem) - modulus;
    if (wrap > 0)
      active += countActiveInInterval(0, wrap, *bound, predicate);
  }
  return static_cast<double>(active) / static_cast<double>(count);
}

static bool
valueDependsOnLoadWithExactMask(Value value, Value mask,
                                llvm::SmallPtrSetImpl<Operation *> &visited,
                                unsigned depth = 0) {
  if (depth >= 32)
    return false;
  Operation *definition = value.getDefiningOp();
  if (!definition || !visited.insert(definition).second)
    return false;
  const llvm::StringRef name = definition->getName().getStringRef();
  if (name == "tt.load") {
    auto maskIndex = getMemoryMaskOperandIndex(definition);
    return maskIndex && *maskIndex < definition->getNumOperands() &&
           definition->getOperand(*maskIndex) == mask;
  }
  if (name == "tt.store" || name.starts_with("tt.atomic"))
    return false;
  return llvm::any_of(definition->getOperands(), [&](Value operand) {
    return valueDependsOnLoadWithExactMask(operand, mask, visited, depth + 1);
  });
}

static bool valueDependsOnLoadWithExactMask(Value value, Value mask) {
  llvm::SmallPtrSet<Operation *, 32> visited;
  return valueDependsOnLoadWithExactMask(value, mask, visited);
}

static bool valueDependsOnAnyLoad(Value value,
                                  llvm::SmallPtrSetImpl<Operation *> &visited,
                                  unsigned depth = 0) {
  if (depth >= 32 || !value)
    return false;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    Operation *parent =
        arg.getOwner() ? arg.getOwner()->getParentOp() : nullptr;
    if (parent && parent->getName().getStringRef() == "scf.for") {
      const unsigned idx = arg.getArgNumber();
      if (idx >= 1) {
        // Check yield operand feeding this loop-carried iter_arg.
        Block &body = parent->getRegion(0).front();
        Operation *term = body.getTerminator();
        if (term && idx - 1 < term->getNumOperands() &&
            visited.insert(term).second) {
          if (valueDependsOnAnyLoad(term->getOperand(idx - 1), visited,
                                    depth + 1))
            return true;
        }
        if (2 + idx < parent->getNumOperands())
          return valueDependsOnAnyLoad(parent->getOperand(2 + idx), visited,
                                       depth + 1);
      }
    }
    return false;
  }
  Operation *def = value.getDefiningOp();
  if (!def || !visited.insert(def).second)
    return false;
  const llvm::StringRef name = def->getName().getStringRef();
  if (name == "tt.load" || name == "tt.gather")
    return true;
  if (name == "tt.store" || name.starts_with("tt.atomic"))
    return false;
  return llvm::any_of(def->getOperands(), [&](Value operand) {
    return valueDependsOnAnyLoad(operand, visited, depth + 1);
  });
}

static bool valueDependsOnAnyLoad(Value value) {
  llvm::SmallPtrSet<Operation *, 32> visited;
  return valueDependsOnAnyLoad(value, visited);
}

static uint64_t computeBasePointerId(Value ptr) {
  llvm::SmallPtrSet<const void *, 32> visited;
  Value current = ptr;
  for (unsigned depth = 0; depth < 32 && current; ++depth) {
    if (!visited.insert(current.getAsOpaquePointer()).second)
      break;
    if (auto arg = dyn_cast<BlockArgument>(current)) {
      Operation *parent =
          arg.getOwner() ? arg.getOwner()->getParentOp() : nullptr;
      if (parent && parent->getName().getStringRef() == "scf.for") {
        // scf.for block args: [iv, iter_arg0, ...]; init_args start at
        // operand 3.
        const unsigned idx = arg.getArgNumber();
        if (idx >= 1 && 2 + idx < parent->getNumOperands()) {
          current = parent->getOperand(2 + idx);
          continue;
        }
      }
      if (parent && parent->getName().getStringRef() == "tt.func")
        return static_cast<uint64_t>(arg.getArgNumber() + 1);
      return 0x10000ULL ^ static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
                              current.getAsOpaquePointer()));
    }
    Operation *def = current.getDefiningOp();
    if (!def || def->getNumOperands() == 0)
      break;
    const llvm::StringRef name = def->getName().getStringRef();
    if (name == "tt.addptr" || name == "tt.splat" || name == "tt.broadcast" ||
        name == "tt.advance" || name == "tt.make_tensor_ptr" ||
        name == "tt.bitcast" || name == "tt.expand_dims" ||
        name == "tt.reshape" || name == "tt.trans" ||
        name == "unrealized_conversion_cast") {
      current = def->getOperand(0);
      continue;
    }
    break;
  }
  return current
             ? (0x20000ULL ^ static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
                                 current.getAsOpaquePointer())))
             : 0;
}

static void analyzeLoopAddressDependence(Operation *memOp, Value pointer,
                                         bool &variesAcrossLoop,
                                         bool &dependsOnLoopCarriedData) {
  variesAcrossLoop = false;
  dependsOnLoopCarriedData = false;
  if (!memOp || !pointer)
    return;
  llvm::SmallPtrSet<Operation *, 4> enclosingLoops;
  for (Operation *parent = memOp->getParentOp(); parent;
       parent = parent->getParentOp()) {
    const llvm::StringRef pname = parent->getName().getStringRef();
    if ((pname == "scf.for" || pname == "scf.while") &&
        !parent->hasAttr("ta.auto_blockify_v1.loop"))
      enclosingLoops.insert(parent);
  }
  if (enclosingLoops.empty())
    return;

  auto insideEnclosingLoop = [&](Operation *op) {
    for (Operation *p = op; p; p = p->getParentOp())
      if (enclosingLoops.contains(p))
        return true;
    return false;
  };

  // Worklist items carry (value, tracedThroughPointerBackedge).
  llvm::SmallVector<std::pair<Value, bool>, 32> worklist;
  llvm::SmallPtrSet<Value, 32> visitedDirect;
  llvm::SmallPtrSet<Value, 32> visitedBackedge;
  worklist.push_back({pointer, false});
  visitedDirect.insert(pointer);

  unsigned steps = 0;
  while (!worklist.empty() && steps < 128) {
    ++steps;
    auto [cur, viaBackedge] = worklist.pop_back_val();
    if (auto arg = dyn_cast<BlockArgument>(cur)) {
      Operation *ownerOp =
          arg.getOwner() ? arg.getOwner()->getParentOp() : nullptr;
      if (!ownerOp || !enclosingLoops.contains(ownerOp))
        continue;
      const llvm::StringRef oname = ownerOp->getName().getStringRef();
      if (oname == "scf.for" && arg.getArgNumber() == 0) {
        variesAcrossLoop = true;
        continue;
      }
      const bool isPtrOrAddr =
          isPointerLikeType(arg.getType()) || isAddressOnlyLoopValue(arg);
      if (!isPtrOrAddr) {
        // Pointer depends on a loop-carried data value (e.g., previous
        // iteration's reduction result).
        dependsOnLoopCarriedData = true;
        variesAcrossLoop = true;
        continue;
      }
      // Pointer/address iter_arg: inspect its scf.yield update to see whether
      // it advances across iterations and whether the update depends on
      // loop-carried data or a reduction/load in the loop body.
      const unsigned firstCarried = oname == "scf.for" ? 1 : 0;
      if (arg.getArgNumber() >= firstCarried) {
        const unsigned yieldIdx = arg.getArgNumber() - firstCarried;
        Operation *term = arg.getOwner()->getTerminator();
        if (term && term->getName().getStringRef() == "scf.yield" &&
            yieldIdx < term->getNumOperands()) {
          Value yieldVal = term->getOperand(yieldIdx);
          if (yieldVal != cur) {
            variesAcrossLoop = true;
            if (visitedBackedge.insert(yieldVal).second)
              worklist.push_back({yieldVal, true});
          }
        }
      }
      continue;
    }

    Operation *def = cur.getDefiningOp();
    if (!def || !insideEnclosingLoop(def))
      continue;
    const llvm::StringRef dname = def->getName().getStringRef();
    if (dname == "tt.advance")
      variesAcrossLoop = true;
    if (viaBackedge && (dname == "tt.reduce" || dname == "linalg.reduce" ||
                        dname == "tt.load" || dname == "tt.gather")) {
      dependsOnLoopCarriedData = true;
      variesAcrossLoop = true;
      continue;
    }
    auto &visitedSet = viaBackedge ? visitedBackedge : visitedDirect;
    for (Value operand : def->getOperands())
      if (visitedSet.insert(operand).second)
        worklist.push_back({operand, viaBackedge});
  }
}

struct SimtAxisSummary {
  llvm::SmallVector<int64_t, 4> contiguity;
  llvm::SmallVector<int64_t, 4> divisibility;
  llvm::SmallVector<int64_t, 4> constancy;
  std::optional<int64_t> constantValue;

  static constexpr int64_t kMaxDiv = 1LL << 30;

  static SimtAxisSummary pessimistic(int64_t rank, int64_t defaultDiv = 1) {
    SimtAxisSummary s;
    const int64_t r = std::max<int64_t>(1, rank);
    s.contiguity.assign(r, 1);
    s.divisibility.assign(r, std::max<int64_t>(1, defaultDiv));
    s.constancy.assign(r, 1);
    return s;
  }

  static int64_t highestPow2(int64_t v) {
    if (v == 0)
      return kMaxDiv;
    const uint64_t u = static_cast<uint64_t>(v);
    const uint64_t p = u & (~u + 1ULL);
    return static_cast<int64_t>(
        std::min<uint64_t>(p, static_cast<uint64_t>(kMaxDiv)));
  }

  static int64_t gcdPos(int64_t a, int64_t b) {
    const int64_t aa = std::max<int64_t>(1, a);
    const int64_t bb = std::max<int64_t>(1, b);
    return std::gcd(aa, bb);
  }

  static int64_t mulDiv(int64_t a, int64_t b) {
    const int64_t aa = std::max<int64_t>(1, a);
    const int64_t bb = std::max<int64_t>(1, b);
    if (aa >= kMaxDiv || bb >= kMaxDiv || aa > kMaxDiv / bb)
      return kMaxDiv;
    return aa * bb;
  }
};

class SimtAxisInfoAnalyzer {
public:
  explicit SimtAxisInfoAnalyzer(FunctionOpInterface func)
      : hasJitDivisibilityMetadata_(detectJitDivisibilityMetadata(func)) {}

  std::pair<int64_t, int64_t>
  inferAlignmentBytes(Operation *operation, Value origPointer,
                      int64_t elementBits,
                      llvm::ArrayRef<int64_t> accessShape) {
    const int64_t elemBytes = std::max<int64_t>(1, (elementBits + 7) / 8);
    constexpr int64_t kMaxVecBytes = 16;
    const int64_t maxVecElems = std::max<int64_t>(1, kMaxVecBytes / elemBytes);
    if (elemBytes >= 8)
      return {kMaxVecBytes, kMaxVecBytes};

    int64_t ptrVecBytes = kMaxVecBytes;
    int64_t maskVecBytes = kMaxVecBytes;

    auto [curPtr, advanceInnerDivElems] =
        unwrapBlockPointerAdvance(origPointer, accessShape, elemBytes);
    Operation *ptrDef = curPtr ? curPtr.getDefiningOp() : nullptr;

    const int64_t rank =
        std::max<int64_t>(1, static_cast<int64_t>(accessShape.size()));
    const int64_t innerDim = rank - 1;
    const int64_t innerExtent =
        accessShape.empty() ? 1 : std::max<int64_t>(1, accessShape.back());

    if (ptrDef && ptrDef->getName().getStringRef() == "tt.make_tensor_ptr" &&
        ptrDef->getNumOperands() == 1 + 3 * rank) {
      auto baseInfo = evalAxis(ptrDef->getOperand(0), 0, elemBytes);
      int64_t ptrDivBytes = baseInfo.divisibility[0];
      auto offInfo =
          evalAxis(ptrDef->getOperand(1 + 2 * rank + innerDim), 0, elemBytes);
      const int64_t offDivElems = SimtAxisSummary::gcdPos(
          offInfo.divisibility[0], advanceInnerDivElems);
      ptrDivBytes = SimtAxisSummary::gcdPos(
          ptrDivBytes, SimtAxisSummary::mulDiv(offDivElems, elemBytes));
      for (int64_t d = 0; d < innerDim; ++d) {
        if (accessShape[d] > 1) {
          auto strideInfo =
              evalAxis(ptrDef->getOperand(1 + rank + d), 0, elemBytes);
          ptrDivBytes = SimtAxisSummary::gcdPos(
              ptrDivBytes,
              SimtAxisSummary::mulDiv(strideInfo.divisibility[0], elemBytes));
        }
      }
      const int64_t maxMultiple = std::max<int64_t>(1, ptrDivBytes / elemBytes);
      const int64_t vecElems =
          std::min({maxVecElems, maxMultiple,
                    SimtAxisSummary::highestPow2(innerExtent)});
      ptrVecBytes =
          std::clamp<int64_t>(vecElems * elemBytes, elemBytes, kMaxVecBytes);

      bool innerChecked = false;
      for (llvm::StringRef attrName : {"boundaryCheck", "boundary_check"}) {
        if (auto bc = operation->getAttrOfType<DenseI32ArrayAttr>(attrName)) {
          for (int32_t dim : bc.asArrayRef())
            if (dim == innerDim)
              innerChecked = true;
        }
      }
      if (innerChecked) {
        auto shapeInfo =
            evalAxis(ptrDef->getOperand(1 + innerDim), 0, elemBytes);
        const int64_t maskConstElems = SimtAxisSummary::gcdPos(
            SimtAxisSummary::highestPow2(innerExtent),
            SimtAxisSummary::gcdPos(shapeInfo.divisibility[0], offDivElems));
        const int64_t maskElems = std::min(maxVecElems, maskConstElems);
        maskVecBytes =
            std::clamp<int64_t>(maskElems * elemBytes, elemBytes, kMaxVecBytes);
      }
    } else if (curPtr && isa<RankedTensorType>(curPtr.getType())) {
      auto ptrInfo = evalAxis(curPtr, 0, elemBytes);
      const int64_t dim = std::max<int64_t>(
          0, static_cast<int64_t>(ptrInfo.divisibility.size()) - 1);
      const int64_t ptrDivBytes = ptrInfo.divisibility[dim];
      const int64_t ptrContig = std::max<int64_t>(1, ptrInfo.contiguity[dim]);
      const int64_t maxMultiple = std::max<int64_t>(1, ptrDivBytes / elemBytes);
      const int64_t vecElems = std::min({maxVecElems, maxMultiple, ptrContig});
      ptrVecBytes =
          std::clamp<int64_t>(vecElems * elemBytes, elemBytes, kMaxVecBytes);

      if (auto maskIdx = getMemoryMaskOperandIndex(operation);
          maskIdx && *maskIdx < operation->getNumOperands() &&
          isPredicateType(operation->getOperand(*maskIdx).getType())) {
        Value maskVal = operation->getOperand(*maskIdx);
        if (isa<RankedTensorType>(maskVal.getType())) {
          auto maskInfo = evalAxis(maskVal, 0, elemBytes);
          const int64_t mDim = std::max<int64_t>(
              0, static_cast<int64_t>(maskInfo.constancy.size()) - 1);
          const int64_t maskConstElems =
              std::max<int64_t>(1, maskInfo.constancy[mDim]);
          const int64_t maskElems = std::min(maxVecElems, maskConstElems);
          maskVecBytes = std::clamp<int64_t>(maskElems * elemBytes, elemBytes,
                                             kMaxVecBytes);
        }
      }
    }

    return {ptrVecBytes, maskVecBytes};
  }

private:
  bool hasJitDivisibilityMetadata_ = false;
  llvm::DenseMap<Value, SimtAxisSummary> cache_;
  llvm::SmallPtrSet<Value, 32> visiting_;

  static bool detectJitDivisibilityMetadata(FunctionOpInterface func) {
    // All Triton JIT functions emit `noinline` and/or `tt.divisibility` arg
    // attrs. Synthetic handwritten MLIR UTs omit both, so their unannotated
    // function arguments default to aligned (16).
    if (!func)
      return false;
    if (func->hasAttr("noinline"))
      return true;
    for (unsigned i = 0; i < func.getNumArguments(); ++i)
      if (func.getArgAttr(i, "tt.divisibility"))
        return true;
    return false;
  }

  static int64_t getValueRank(Value v) {
    if (auto rTy = dyn_cast<RankedTensorType>(v.getType()))
      return std::max<int64_t>(1, rTy.getRank());
    return 1;
  }

  static void applyOpHints(Operation *op, SimtAxisSummary &s) {
    auto applyHint = [&](llvm::StringRef attrName,
                         llvm::SmallVector<int64_t, 4> &dst) {
      Attribute attr = op->getDiscardableAttr(attrName);
      if (!attr)
        return;
      if (auto intAttr = dyn_cast<IntegerAttr>(attr)) {
        const int64_t val =
            std::max<int64_t>(1, intAttr.getValue().getZExtValue());
        dst.assign(dst.size(), val);
      } else if (auto denseAttr = dyn_cast<DenseElementsAttr>(attr)) {
        if (denseAttr.getElementType().isIntOrIndex()) {
          llvm::SmallVector<int64_t, 4> vals;
          for (const APInt &ap : denseAttr.getValues<APInt>())
            vals.push_back(std::max<int64_t>(1, ap.getZExtValue()));
          if (vals.size() == dst.size())
            dst = std::move(vals);
        }
      }
    };
    applyHint("tt.contiguity", s.contiguity);
    applyHint("tt.divisibility", s.divisibility);
    applyHint("tt.constancy", s.constancy);
  }

  // Unwrap tt.advance chains (both straight-line and scf.for iter_args) back
  // to tt.make_tensor_ptr while accumulating the GCD of inner-dim advance
  // offsets. Bounded by kMaxAdvanceDepth + seenPtrs to prevent cycles.
  std::pair<Value, int64_t>
  unwrapBlockPointerAdvance(Value origPointer,
                            llvm::ArrayRef<int64_t> accessShape,
                            int64_t elemBytes) {
    constexpr unsigned kMaxAdvanceDepth = 32;
    const int64_t shapeRank = static_cast<int64_t>(accessShape.size());
    int64_t advanceInnerDivElems = SimtAxisSummary::kMaxDiv;
    llvm::SmallPtrSet<Value, 16> seenPtrs;

    auto recordAdvanceOp = [&](Operation *advOp) {
      if (shapeRank > 0 && advOp->getNumOperands() == 1 + shapeRank) {
        auto advInfo = evalAxis(advOp->getOperand(shapeRank), 0, elemBytes);
        advanceInnerDivElems = SimtAxisSummary::gcdPos(advanceInnerDivElems,
                                                       advInfo.divisibility[0]);
      }
    };

    Value curPtr = origPointer;
    for (unsigned step = 0; step < kMaxAdvanceDepth && curPtr; ++step) {
      if (!seenPtrs.insert(curPtr).second)
        break;
      if (Operation *ptrDef = curPtr.getDefiningOp()) {
        if (ptrDef->getName().getStringRef() == "tt.advance" &&
            ptrDef->getNumOperands() >= 1) {
          recordAdvanceOp(ptrDef);
          curPtr = ptrDef->getOperand(0);
          continue;
        }
        break;
      }
      auto arg = dyn_cast<BlockArgument>(curPtr);
      if (!arg || !arg.getOwner())
        break;
      auto forOp = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
      if (!forOp || arg == forOp.getInductionVar())
        break;
      OpOperand *initOp = forOp.getTiedLoopInit(arg);
      if (!initOp)
        break;
      // Track any loop-carried tt.advance chain feeding this iter_arg's yield.
      if (auto yieldOp =
              dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator())) {
        const unsigned iterIdx = arg.getArgNumber() - 1;
        if (iterIdx < yieldOp.getNumOperands()) {
          Value yPtr = yieldOp.getOperand(iterIdx);
          llvm::SmallPtrSet<Value, 8> seenYield;
          for (unsigned yStep = 0;
               yStep < kMaxAdvanceDepth && yPtr && yPtr != curPtr; ++yStep) {
            if (!seenYield.insert(yPtr).second)
              break;
            Operation *yDef = yPtr.getDefiningOp();
            if (!yDef || yDef->getName().getStringRef() != "tt.advance" ||
                yDef->getNumOperands() < 1)
              break;
            recordAdvanceOp(yDef);
            yPtr = yDef->getOperand(0);
          }
        }
      }
      curPtr = initOp->get();
    }
    return {curPtr, advanceInnerDivElems};
  }

  SimtAxisSummary evalBlockArgument(BlockArgument arg, int64_t rank, int depth,
                                    int64_t fallbackElemBytes) {
    Operation *parent =
        arg.getOwner() ? arg.getOwner()->getParentOp() : nullptr;
    if (auto func = dyn_cast_or_null<FunctionOpInterface>(parent)) {
      const int64_t defaultDiv = hasJitDivisibilityMetadata_ ? 1 : 16;
      auto res = SimtAxisSummary::pessimistic(rank, defaultDiv);
      const unsigned idx = arg.getArgNumber();
      if (auto attr =
              func.getArgAttrOfType<IntegerAttr>(idx, "tt.divisibility"))
        res.divisibility.assign(
            rank, std::max<int64_t>(1, attr.getValue().getZExtValue()));
      if (auto attr = func.getArgAttrOfType<IntegerAttr>(idx, "tt.contiguity"))
        res.contiguity.assign(
            rank, std::max<int64_t>(1, attr.getValue().getZExtValue()));
      if (auto attr = func.getArgAttrOfType<IntegerAttr>(idx, "tt.constancy"))
        res.constancy.assign(
            rank, std::max<int64_t>(1, attr.getValue().getZExtValue()));
      return res;
    }
    if (auto forOp = dyn_cast_or_null<scf::ForOp>(parent)) {
      if (arg == forOp.getInductionVar()) {
        auto lb = evalAxis(forOp.getLowerBound(), depth + 1, fallbackElemBytes);
        auto step = evalAxis(forOp.getStep(), depth + 1, fallbackElemBytes);
        auto res = SimtAxisSummary::pessimistic(1);
        res.divisibility[0] =
            SimtAxisSummary::gcdPos(lb.divisibility[0], step.divisibility[0]);
        return res;
      }
      if (auto *initOp = forOp.getTiedLoopInit(arg)) {
        auto initInfo = evalAxis(initOp->get(), depth + 1, fallbackElemBytes);
        if (auto yieldOp =
                dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator())) {
          const unsigned iterIdx = arg.getArgNumber() - 1;
          if (iterIdx < yieldOp.getNumOperands()) {
            Value yVal = yieldOp.getOperand(iterIdx);
            if (Operation *yDef = yVal.getDefiningOp()) {
              const llvm::StringRef yName = yDef->getName().getStringRef();
              if ((yName == "tt.addptr" || yName == "arith.addi" ||
                   yName == "arith.subi") &&
                  yDef->getNumOperands() >= 2 && yDef->getOperand(0) == arg) {
                auto stepInfo =
                    evalAxis(yDef->getOperand(1), depth + 1, fallbackElemBytes);
                int64_t stepScale = 1;
                if (yName == "tt.addptr") {
                  Type pTy = yDef->getOperand(0).getType();
                  if (auto rTy = dyn_cast<RankedTensorType>(pTy))
                    pTy = rTy.getElementType();
                  if (auto ptrTy = dyn_cast<triton::PointerType>(pTy))
                    stepScale = std::max<int64_t>(
                        1, (getElementBits(ptrTy.getPointeeType()) + 7) / 8);
                  else
                    stepScale = fallbackElemBytes;
                }
                for (int64_t d = 0;
                     d < rank &&
                     d < static_cast<int64_t>(stepInfo.divisibility.size());
                     ++d) {
                  const int64_t sDiv = SimtAxisSummary::mulDiv(
                      stepInfo.divisibility[d], stepScale);
                  initInfo.divisibility[d] =
                      SimtAxisSummary::gcdPos(initInfo.divisibility[d], sDiv);
                }
              }
            }
          }
        }
        return initInfo;
      }
    }
    return SimtAxisSummary::pessimistic(rank);
  }

  std::optional<SimtAxisSummary> evalConstantOrRange(Operation *def, Value v,
                                                     int64_t rank) {
    const llvm::StringRef name = def->getName().getStringRef();
    if (auto constOp = dyn_cast<arith::ConstantOp>(def)) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      Attribute valAttr = constOp.getValue();
      if (auto intAttr = dyn_cast<IntegerAttr>(valAttr)) {
        const int64_t cv = intAttr.getValue().getSExtValue();
        res.divisibility[0] = SimtAxisSummary::highestPow2(cv);
        res.constantValue = cv;
      } else if (auto splat = dyn_cast<SplatElementsAttr>(valAttr)) {
        if (auto intAttr =
                dyn_cast<IntegerAttr>(splat.getSplatValue<Attribute>())) {
          const int64_t cv = intAttr.getValue().getSExtValue();
          auto rTy = dyn_cast<RankedTensorType>(v.getType());
          res.contiguity.assign(rank, 1);
          res.divisibility.assign(rank, SimtAxisSummary::highestPow2(cv));
          res.constancy.clear();
          for (int64_t d = 0; d < rank; ++d)
            res.constancy.push_back(
                (rTy && rTy.hasStaticShape())
                    ? std::max<int64_t>(1, rTy.getDimSize(d))
                    : 1);
          res.constantValue = cv;
        }
      }
      return res;
    }
    if (name == "tt.make_range") {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto startAttr = def->getAttrOfType<IntegerAttr>("start");
      auto endAttr = def->getAttrOfType<IntegerAttr>("end");
      if (startAttr && endAttr) {
        const int64_t start = startAttr.getInt();
        const int64_t end = endAttr.getInt();
        res.contiguity[0] = std::max<int64_t>(1, end - start);
        res.divisibility[0] = SimtAxisSummary::highestPow2(start);
        res.constancy[0] = 1;
      }
      return res;
    }
    return std::nullopt;
  }

  std::optional<SimtAxisSummary> evalShapeTransform(Operation *def, Value v,
                                                    int64_t rank, int depth,
                                                    int64_t fallbackElemBytes) {
    const llvm::StringRef name = def->getName().getStringRef();
    if (name == "tt.splat" && def->getNumOperands() >= 1) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto opInfo = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto rTy = dyn_cast<RankedTensorType>(v.getType());
      res.contiguity.assign(rank, 1);
      res.divisibility.assign(rank, opInfo.divisibility[0]);
      res.constancy.clear();
      for (int64_t d = 0; d < rank; ++d)
        res.constancy.push_back((rTy && rTy.hasStaticShape())
                                    ? std::max<int64_t>(1, rTy.getDimSize(d))
                                    : 1);
      res.constantValue = opInfo.constantValue;
      return res;
    }
    if (name == "tt.expand_dims" && def->getNumOperands() >= 1) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto opInfo = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto axisAttr = def->getAttrOfType<IntegerAttr>("axis");
      const int64_t axis = axisAttr ? axisAttr.getInt() : 0;
      int64_t newDiv = 1;
      if (opInfo.constantValue.has_value()) {
        newDiv = SimtAxisSummary::highestPow2(*opInfo.constantValue);
      } else if (!opInfo.divisibility.empty()) {
        newDiv = opInfo.contiguity[0] > 1 ? 1 : opInfo.divisibility[0];
        for (size_t d = 1; d < opInfo.divisibility.size(); ++d)
          newDiv = SimtAxisSummary::gcdPos(
              newDiv, opInfo.contiguity[d] > 1 ? 1 : opInfo.divisibility[d]);
      }
      res.contiguity = opInfo.contiguity;
      res.divisibility = opInfo.divisibility;
      res.constancy = opInfo.constancy;
      const int64_t pos = std::clamp<int64_t>(
          axis, 0, static_cast<int64_t>(res.divisibility.size()));
      res.contiguity.insert(res.contiguity.begin() + pos, 1);
      res.divisibility.insert(res.divisibility.begin() + pos, newDiv);
      res.constancy.insert(res.constancy.begin() + pos, 1);
      res.constantValue = opInfo.constantValue;
      return res;
    }
    if (name == "tt.broadcast" && def->getNumOperands() >= 1) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto opInfo = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto retTy = dyn_cast<RankedTensorType>(v.getType());
      auto opTy = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
      if (retTy && opTy && retTy.hasStaticShape() && opTy.hasStaticShape() &&
          retTy.getRank() == opTy.getRank()) {
        res.contiguity.clear();
        res.divisibility.clear();
        res.constancy.clear();
        for (int64_t d = 0; d < rank; ++d) {
          const bool bcastDim = opTy.getDimSize(d) == 1;
          res.contiguity.push_back(bcastDim ? 1 : opInfo.contiguity[d]);
          res.divisibility.push_back(opInfo.divisibility[d]);
          res.constancy.push_back(
              bcastDim ? std::max<int64_t>(1, retTy.getDimSize(d))
                       : opInfo.constancy[d]);
        }
        res.constantValue = opInfo.constantValue;
      }
      return res;
    }
    if ((name == "arith.extsi" || name == "arith.extui" ||
         name == "arith.trunci" || name == "arith.index_cast" ||
         name == "tt.bitcast" || name == "unrealized_conversion_cast") &&
        def->getNumOperands() >= 1) {
      return evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
    }
    return std::nullopt;
  }

  std::optional<SimtAxisSummary> evalArithmetic(Operation *def, Value v,
                                                int64_t rank, int depth,
                                                int64_t fallbackElemBytes) {
    const llvm::StringRef name = def->getName().getStringRef();
    if ((name == "arith.addi" || name == "arith.subi" || name == "tt.addptr") &&
        def->getNumOperands() >= 2) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto lhs = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto rhs = evalAxis(def->getOperand(1), depth + 1, fallbackElemBytes);
      int64_t rhsScale = 1;
      if (name == "tt.addptr") {
        Type pTy = def->getOperand(0).getType();
        if (auto rTy = dyn_cast<RankedTensorType>(pTy))
          pTy = rTy.getElementType();
        if (auto ptrTy = dyn_cast<triton::PointerType>(pTy))
          rhsScale = std::max<int64_t>(
              1, (getElementBits(ptrTy.getPointeeType()) + 7) / 8);
        else
          rhsScale = fallbackElemBytes;
      }
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t ld =
            d < static_cast<int64_t>(lhs.divisibility.size()) ? d : 0;
        const int64_t rd =
            d < static_cast<int64_t>(rhs.divisibility.size()) ? d : 0;
        const int64_t rDiv =
            SimtAxisSummary::mulDiv(rhs.divisibility[rd], rhsScale);
        res.divisibility[d] =
            SimtAxisSummary::gcdPos(lhs.divisibility[ld], rDiv);
        res.constancy[d] =
            SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.constancy[rd]);
        if (name == "arith.subi") {
          res.contiguity[d] =
              SimtAxisSummary::gcdPos(lhs.contiguity[ld], rhs.constancy[rd]);
        } else {
          res.contiguity[d] = std::max(
              SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.contiguity[rd]),
              SimtAxisSummary::gcdPos(lhs.contiguity[ld], rhs.constancy[rd]));
        }
      }
      if (lhs.constantValue && rhs.constantValue) {
        if (name == "arith.addi")
          res.constantValue = *lhs.constantValue + *rhs.constantValue;
        else if (name == "arith.subi")
          res.constantValue = *lhs.constantValue - *rhs.constantValue;
        else
          res.constantValue =
              *lhs.constantValue + (*rhs.constantValue) * rhsScale;
      }
      return res;
    }
    if (name == "arith.muli" && def->getNumOperands() >= 2) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto lhs = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto rhs = evalAxis(def->getOperand(1), depth + 1, fallbackElemBytes);
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t ld =
            d < static_cast<int64_t>(lhs.divisibility.size()) ? d : 0;
        const int64_t rd =
            d < static_cast<int64_t>(rhs.divisibility.size()) ? d : 0;
        const bool rhsIs1 = rhs.constantValue && *rhs.constantValue == 1;
        const bool lhsIs1 = lhs.constantValue && *lhs.constantValue == 1;
        const int64_t lDiv =
            (lhs.contiguity[ld] > 1 && !rhsIs1) ? 1 : lhs.divisibility[ld];
        const int64_t rDiv =
            (rhs.contiguity[rd] > 1 && !lhsIs1) ? 1 : rhs.divisibility[rd];
        res.divisibility[d] = SimtAxisSummary::mulDiv(lDiv, rDiv);
        res.constancy[d] =
            SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.constancy[rd]);
        res.contiguity[d] = std::max(rhsIs1 ? lhs.contiguity[ld] : 1,
                                     lhsIs1 ? rhs.contiguity[rd] : 1);
      }
      if (lhs.constantValue && rhs.constantValue)
        res.constantValue = (*lhs.constantValue) * (*rhs.constantValue);
      return res;
    }
    if (name == "arith.shli" && def->getNumOperands() >= 2) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto lhs = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto rhs = evalAxis(def->getOperand(1), depth + 1, fallbackElemBytes);
      const int64_t shift = (rhs.constantValue && *rhs.constantValue >= 0 &&
                             *rhs.constantValue < 30)
                                ? *rhs.constantValue
                                : 0;
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t ld =
            d < static_cast<int64_t>(lhs.divisibility.size()) ? d : 0;
        const int64_t lDiv =
            (lhs.contiguity[ld] > 1 && shift > 0) ? 1 : lhs.divisibility[ld];
        res.divisibility[d] = SimtAxisSummary::mulDiv(lDiv, 1LL << shift);
        res.contiguity[d] = (shift == 0) ? lhs.contiguity[ld] : 1;
        res.constancy[d] =
            SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.constancy[0]);
      }
      return res;
    }
    if ((name == "arith.divsi" || name == "arith.divui" ||
         name == "arith.shrsi" || name == "arith.shrui") &&
        def->getNumOperands() >= 2) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto lhs = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto rhs = evalAxis(def->getOperand(1), depth + 1, fallbackElemBytes);
      auto rTy = dyn_cast<RankedTensorType>(v.getType());
      int64_t pow2Div = 0;
      if (rhs.constantValue) {
        if (name == "arith.shrsi" || name == "arith.shrui") {
          if (*rhs.constantValue >= 0 && *rhs.constantValue < 30)
            pow2Div = 1LL << *rhs.constantValue;
        } else if (*rhs.constantValue > 0 &&
                   llvm::isPowerOf2_64(
                       static_cast<uint64_t>(*rhs.constantValue))) {
          pow2Div = *rhs.constantValue;
        }
      }
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t ld =
            d < static_cast<int64_t>(lhs.divisibility.size()) ? d : 0;
        const int64_t rd =
            d < static_cast<int64_t>(rhs.divisibility.size()) ? d : 0;
        const int64_t dimSize =
            (rTy && rTy.hasStaticShape()) ? rTy.getDimSize(d) : 1;
        if (pow2Div > 0 && lhs.contiguity[ld] == 1)
          res.divisibility[d] =
              std::max<int64_t>(1, lhs.divisibility[ld] / pow2Div);
        int64_t cHint =
            SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.constancy[rd]);
        if (lhs.contiguity[ld] == dimSize && rhs.constancy[rd] == dimSize) {
          const int64_t rDivEff =
              (name == "arith.shrsi" || name == "arith.shrui")
                  ? std::max<int64_t>(1, pow2Div)
                  : rhs.divisibility[rd];
          cHint = std::max(cHint, SimtAxisSummary::gcdPos(
                                      lhs.contiguity[ld],
                                      SimtAxisSummary::gcdPos(
                                          lhs.divisibility[ld], rDivEff)));
        }
        res.constancy[d] = cHint;
      }
      return res;
    }
    if ((name == "arith.remsi" || name == "arith.remui") &&
        def->getNumOperands() >= 2) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto lhs = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto rhs = evalAxis(def->getOperand(1), depth + 1, fallbackElemBytes);
      auto rTy = dyn_cast<RankedTensorType>(v.getType());
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t ld =
            d < static_cast<int64_t>(lhs.divisibility.size()) ? d : 0;
        const int64_t rd =
            d < static_cast<int64_t>(rhs.divisibility.size()) ? d : 0;
        const int64_t dimSize =
            (rTy && rTy.hasStaticShape()) ? rTy.getDimSize(d) : 1;
        if (rhs.constancy[rd] > 1)
          res.divisibility[d] = SimtAxisSummary::gcdPos(lhs.divisibility[ld],
                                                        rhs.divisibility[rd]);
        if (lhs.contiguity[ld] == dimSize && rhs.constancy[rd] == dimSize)
          res.contiguity[d] = SimtAxisSummary::gcdPos(
              lhs.contiguity[ld],
              SimtAxisSummary::gcdPos(lhs.divisibility[ld],
                                      rhs.divisibility[rd]));
        res.constancy[d] =
            SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.constancy[rd]);
      }
      return res;
    }
    return std::nullopt;
  }

  std::optional<SimtAxisSummary>
  evalBitwiseOrPredicate(Operation *def, Value v, int64_t rank, int depth,
                         int64_t fallbackElemBytes) {
    const llvm::StringRef name = def->getName().getStringRef();
    if (auto cmpOp = dyn_cast<arith::CmpIOp>(def)) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto lhs = evalAxis(cmpOp.getLhs(), depth + 1, fallbackElemBytes);
      auto rhs = evalAxis(cmpOp.getRhs(), depth + 1, fallbackElemBytes);
      auto rTy = dyn_cast<RankedTensorType>(v.getType());
      const auto pred = cmpOp.getPredicate();
      const bool isLtOrGe = pred == arith::CmpIPredicate::slt ||
                            pred == arith::CmpIPredicate::ult ||
                            pred == arith::CmpIPredicate::sge ||
                            pred == arith::CmpIPredicate::uge;
      const bool isGtOrLe = pred == arith::CmpIPredicate::sgt ||
                            pred == arith::CmpIPredicate::ugt ||
                            pred == arith::CmpIPredicate::sle ||
                            pred == arith::CmpIPredicate::ule;
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t ld =
            d < static_cast<int64_t>(lhs.constancy.size()) ? d : 0;
        const int64_t rd =
            d < static_cast<int64_t>(rhs.constancy.size()) ? d : 0;
        const int64_t dimSize =
            (rTy && rTy.hasStaticShape()) ? rTy.getDimSize(d) : 1;
        int64_t cHint =
            SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.constancy[rd]);
        if (isLtOrGe && lhs.contiguity[ld] == dimSize &&
            rhs.constancy[rd] == dimSize) {
          cHint = std::max(cHint,
                           SimtAxisSummary::gcdPos(
                               lhs.contiguity[ld],
                               SimtAxisSummary::gcdPos(lhs.divisibility[ld],
                                                       rhs.divisibility[rd])));
        } else if (isGtOrLe && lhs.constancy[ld] == dimSize &&
                   rhs.contiguity[rd] == dimSize) {
          cHint = std::max(cHint,
                           SimtAxisSummary::gcdPos(
                               rhs.contiguity[rd],
                               SimtAxisSummary::gcdPos(lhs.divisibility[ld],
                                                       rhs.divisibility[rd])));
        }
        res.constancy[d] = cHint;
      }
      return res;
    }
    if ((name == "arith.andi" || name == "arith.ori" || name == "arith.xori") &&
        def->getNumOperands() >= 2) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto lhs = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto rhs = evalAxis(def->getOperand(1), depth + 1, fallbackElemBytes);
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t ld =
            d < static_cast<int64_t>(lhs.constancy.size()) ? d : 0;
        const int64_t rd =
            d < static_cast<int64_t>(rhs.constancy.size()) ? d : 0;
        res.constancy[d] =
            SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.constancy[rd]);
      }
      return res;
    }
    if (name == "arith.select" && def->getNumOperands() >= 3) {
      SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
      auto cond = evalAxis(def->getOperand(0), depth + 1, fallbackElemBytes);
      auto lhs = evalAxis(def->getOperand(1), depth + 1, fallbackElemBytes);
      auto rhs = evalAxis(def->getOperand(2), depth + 1, fallbackElemBytes);
      const bool i1Cond = isa<IntegerType>(def->getOperand(0).getType());
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t ld =
            d < static_cast<int64_t>(lhs.constancy.size()) ? d : 0;
        const int64_t rd =
            d < static_cast<int64_t>(rhs.constancy.size()) ? d : 0;
        const int64_t cd =
            d < static_cast<int64_t>(cond.constancy.size()) ? d : 0;
        res.constancy[d] =
            i1Cond
                ? SimtAxisSummary::gcdPos(lhs.constancy[ld], rhs.constancy[rd])
                : SimtAxisSummary::gcdPos(
                      cond.constancy[cd],
                      SimtAxisSummary::gcdPos(lhs.constancy[ld],
                                              rhs.constancy[rd]));
        res.divisibility[d] =
            SimtAxisSummary::gcdPos(lhs.divisibility[ld], rhs.divisibility[rd]);
      }
      return res;
    }
    return std::nullopt;
  }

  SimtAxisSummary evalAxis(Value v, int depth, int64_t fallbackElemBytes) {
    if (!v || depth > 64)
      return SimtAxisSummary::pessimistic(v ? getValueRank(v) : 1);
    if (auto it = cache_.find(v); it != cache_.end())
      return it->second;
    const int64_t rank = getValueRank(v);
    if (!visiting_.insert(v).second)
      return SimtAxisSummary::pessimistic(rank);

    auto finish = [&](SimtAxisSummary res) -> SimtAxisSummary {
      visiting_.erase(v);
      cache_[v] = res;
      return res;
    };

    if (auto arg = dyn_cast<BlockArgument>(v))
      return finish(evalBlockArgument(arg, rank, depth, fallbackElemBytes));

    Operation *def = v.getDefiningOp();
    if (!def)
      return finish(SimtAxisSummary::pessimistic(rank));

    SimtAxisSummary res = SimtAxisSummary::pessimistic(rank);
    if (auto r = evalConstantOrRange(def, v, rank))
      res = std::move(*r);
    else if (auto r =
                 evalShapeTransform(def, v, rank, depth, fallbackElemBytes))
      res = std::move(*r);
    else if (auto r = evalArithmetic(def, v, rank, depth, fallbackElemBytes))
      res = std::move(*r);
    else if (auto r =
                 evalBitwiseOrPredicate(def, v, rank, depth, fallbackElemBytes))
      res = std::move(*r);

    applyOpHints(def, res);
    return finish(res);
  }
};

static StageMemoryAccess
describeMemoryAccess(Operation *operation, Value pointer, Type valueType,
                     bool store, SimtAxisInfoAnalyzer *axisAnalyzer) {
  StageMemoryAccess access;
  access.store = store;
  analyzeLoopAddressDependence(operation, pointer,
                               access.addressVariesAcrossLoop,
                               access.addressDependsOnLoopCarriedData);
  access.basePointerId = computeBasePointerId(pointer);
  const Value origPointer = pointer;
  if (store && operation->getNumOperands() > 1)
    access.storeDependsOnLoad = valueDependsOnAnyLoad(operation->getOperand(1));
  else
    access.storeDependsOnLoad = false;
  Type elemTy = valueType;
  if (auto shaped = dyn_cast<ShapedType>(valueType))
    elemTy = shaped.getElementType();
  access.isFloatElement = isa<FloatType>(elemTy);
  access.isBf16Element = elemTy.isBF16();
  access.addressDependsOnLoadedIndex =
      operation->getName().getStringRef() == "tt.gather" ||
      isLoadedIndexDependentMemoryOp(operation);
  access.fromDotAccumulator =
      store && operation->getName().getStringRef() == "tt.store" &&
      fromDotAccumulator(operation->getOperand(1));
  access.elementBits = getElementBits(valueType);
  if (auto shaped = dyn_cast<ShapedType>(valueType))
    if (shaped.hasStaticShape())
      access.shape.assign(shaped.getShape().begin(), shaped.getShape().end());
  if (access.shape.empty())
    access.shape.push_back(1);

  Operation *definition = pointer.getDefiningOp();
  while (definition && definition->getName().getStringRef() == "tt.advance") {
    pointer = definition->getOperand(0);
    definition = pointer.getDefiningOp();
  }
  const int64_t rank = static_cast<int64_t>(access.shape.size());
  access.strides.resize(access.shape.size());
  bool hasCompleteAffineStrideProof = false;
  if (definition &&
      definition->getName().getStringRef() == "tt.make_tensor_ptr" &&
      definition->getNumOperands() == 1 + 3 * rank) {
    for (int64_t axis = 0; axis < rank; ++axis)
      access.strides[axis] =
          getConstantInteger(definition->getOperand(1 + rank + axis));
    hasCompleteAffineStrideProof = llvm::all_of(
        access.strides, [](const auto &stride) { return stride.has_value(); });
    if (rank > 0) {
      access.innerStrideIsCompileTimeConst =
          getConstantInteger(definition->getOperand(1 + rank + (rank - 1)),
                             /*allowRuntimeValues=*/false)
              .has_value();
    }
  } else if (auto tiled = matchTiledRange2DAccess(operation)) {
    access.shape.assign({tiled->rows, tiled->cols});
    access.strides.assign({tiled->rowStride, tiled->colStride});
    hasCompleteAffineStrideProof =
        tiled->rowStride.has_value() && tiled->colStride.has_value();
  } else if (auto inferred = inferTensorAffineStrides(pointer)) {
    if (static_cast<int64_t>(inferred->size()) == rank) {
      access.strides.assign(inferred->begin(), inferred->end());
      hasCompleteAffineStrideProof =
          llvm::all_of(access.strides,
                       [](const auto &stride) { return stride.has_value(); });
      if (auto staticInferred = inferTensorAffineStrides(
              pointer, /*depth=*/0, /*allowRuntimeValues=*/false);
          staticInferred &&
          static_cast<int64_t>(staticInferred->size()) == rank && rank > 0) {
        access.innerStrideIsCompileTimeConst =
            (*staticInferred)[rank - 1].has_value();
      } else {
        access.innerStrideIsCompileTimeConst = false;
      }
    }
  }
  // Extract constant element offset parity (offset & 1) for EVEN/ODD S=2 store
  // pairing
  {
    std::function<std::optional<int64_t>(Value, unsigned)> inferOffsetMod2 =
        [&](Value v, unsigned depth) -> std::optional<int64_t> {
      if (!v || depth > 16)
        return std::nullopt;
      if (auto c = getSplatConstantInteger(v, /*allowRuntimeValues=*/false))
        return (*c) & 1;
      Operation *def = v.getDefiningOp();
      if (!def)
        return std::nullopt;
      llvm::StringRef nm = def->getName().getStringRef();
      if (nm == "tt.make_range")
        return 0;
      if ((nm == "arith.extsi" || nm == "arith.extui" || nm == "tt.broadcast" ||
           nm == "tt.expand_dims") &&
          def->getNumOperands() == 1)
        return inferOffsetMod2(def->getOperand(0), depth + 1);
      if (nm == "arith.muli" && def->getNumOperands() == 2) {
        auto s0 = getSplatConstantInteger(def->getOperand(0), false);
        auto s1 = getSplatConstantInteger(def->getOperand(1), false);
        if ((s0 && (*s0 % 2 == 0)) || (s1 && (*s1 % 2 == 0)))
          return 0;
        return std::nullopt;
      }
      if ((nm == "arith.addi" || nm == "tt.addptr") &&
          def->getNumOperands() == 2) {
        auto lhs = inferOffsetMod2(def->getOperand(0), depth + 1);
        auto rhs = inferOffsetMod2(def->getOperand(1), depth + 1);
        if (lhs && rhs)
          return (*lhs ^ *rhs) & 1;
        if (nm == "tt.addptr" && rhs)
          return *rhs;
        if (auto c0 = getSplatConstantInteger(def->getOperand(0), false);
            c0 && rhs)
          return ((*c0) ^ (*rhs)) & 1;
        if (auto c1 = getSplatConstantInteger(def->getOperand(1), false);
            c1 && lhs)
          return ((*c1) ^ (*lhs)) & 1;
      }
      return std::nullopt;
    };
    access.constantBaseOffsetMod2 = inferOffsetMod2(pointer, 0);
  }
  access.addressHasNonAffineTensorComputation =
      !hasCompleteAffineStrideProof &&
      addressHasNonAffineTensorComputation(pointer);
  access.addressHasTensorControlFlowSelection =
      !hasCompleteAffineStrideProof &&
      addressHasTensorControlFlowSelection(pointer);
  access.masked = llvm::any_of(operation->getOperands(), [](Value operand) {
    return isPredicateType(operand.getType());
  });
  if (auto boundary =
          operation->getAttrOfType<DenseI32ArrayAttr>("boundaryCheck"))
    access.masked |= !boundary.empty();
  if (auto boundary =
          operation->getAttrOfType<DenseI32ArrayAttr>("boundary_check"))
    access.masked |= !boundary.empty();
  if (auto mask = getMemoryMaskOperandIndex(operation);
      mask && *mask < operation->getNumOperands() &&
      isPredicateType(operation->getOperand(*mask).getType())) {
    Value maskValue = operation->getOperand(*mask);
    if (auto ratio = staticPredicateTrueRatio(maskValue)) {
      access.activeElementRatio = std::clamp(*ratio, 0.0, 1.0);
      access.isDynamicMask = false;
    } else {
      access.isDynamicMask = true;
    }
    // Detect discrete / non-interval mask (e.g. `(c % 2) == 0` or `(c & 1) ==
    // 0`). Use a visited set to avoid redundant DAG traversal and stop at
    // `tt.splat` because scalar modulo splatted to a uniform predicate does not
    // create element-wise discrete holes.
    {
      llvm::SmallPtrSet<Operation *, 16> discreteVisited;
      std::function<bool(Value, unsigned)> hasDiscreteOp =
          [&](Value v, unsigned depth) -> bool {
        if (!v || depth > 12 || !isa<RankedTensorType>(v.getType()))
          return false;
        Operation *def = v.getDefiningOp();
        if (!def || !discreteVisited.insert(def).second)
          return false;
        llvm::StringRef nm = def->getName().getStringRef();
        if (nm == "tt.splat")
          return false;
        if (nm == "arith.remsi" || nm == "arith.remui")
          return true;
        if (nm == "arith.andi") {
          auto ty = dyn_cast<RankedTensorType>(v.getType());
          if (ty && !ty.getElementType().isInteger(1))
            return true;
        }
        for (Value operand : def->getOperands())
          if (hasDiscreteOp(operand, depth + 1))
            return true;
        return false;
      };
      access.isDiscreteMask = hasDiscreteOp(maskValue, 0);
      // Detect whether a 2D+ mask constrains the innermost (column) axis.
      // Outer-only guards (e.g. `row < rows` broadcast across the inner axis)
      // leave every active row full-width and do not emit per-row partial
      // fills. Conservatively treat `tt.trans`/`tt.reshape` as inner-varying
      // since axis permutations or flattens may map non-trivial axes into the
      // innermost dimension.
      if (access.shape.size() >= 2) {
        llvm::SmallPtrSet<Operation *, 16> innerVisited;
        std::function<bool(Value, unsigned)> variesAlongInner =
            [&](Value v, unsigned depth) -> bool {
          if (!v || depth > 12)
            return false;
          auto ty = dyn_cast<RankedTensorType>(v.getType());
          if (!ty)
            return false;
          Operation *def = v.getDefiningOp();
          if (!def || !innerVisited.insert(def).second)
            return false;
          llvm::StringRef nm = def->getName().getStringRef();
          if (nm == "tt.make_range" || nm == "tt.trans" || nm == "tt.reshape")
            return true;
          if (nm == "tt.splat")
            return false;
          if (nm == "arith.cmpi" || nm == "arith.cmpf") {
            if (auto r = staticPredicateTrueRatio(v); r && *r >= 1.0 - 1.0e-9)
              return false;
          }
          if (nm == "tt.broadcast") {
            auto srcTy =
                dyn_cast<RankedTensorType>(def->getOperand(0).getType());
            if (srcTy && !srcTy.getShape().empty() &&
                srcTy.getShape().back() == 1)
              return false;
          }
          if (nm == "tt.expand_dims") {
            if (auto axis = def->getAttrOfType<IntegerAttr>("axis")) {
              if (axis.getInt() == static_cast<int64_t>(ty.getRank()) - 1)
                return false;
            }
          }
          for (Value operand : def->getOperands())
            if (variesAlongInner(operand, depth + 1))
              return true;
          return false;
        };
        access.maskDependsOnInnerAxis = variesAlongInner(maskValue, 0);
      }
    }
    if (!store && operation->getName().getStringRef() == "tt.load" &&
        operation->getNumOperands() > *mask + 1) {
      access.hasMaskOther = true;
      Value otherVal = operation->getOperand(*mask + 1);
      if (Operation *otherDef = otherVal.getDefiningOp()) {
        llvm::StringRef onm = otherDef->getName().getStringRef();
        if (onm == "arith.constant" || onm == "tt.splat")
          access.hasScalarMaskOther = true;
      }
    }
    access.maskedStoreHasMatchingLoadDependency =
        store && operation->getNumOperands() > 1 &&
        valueDependsOnLoadWithExactMask(operation->getOperand(1), maskValue);
  } else if (access.masked) {
    access.isDynamicMask = true;
  }
  std::optional<SimtAxisInfoAnalyzer> fallbackAnalyzer;
  SimtAxisInfoAnalyzer *analyzer = axisAnalyzer;
  if (!analyzer) {
    fallbackAnalyzer.emplace(operation->getParentOfType<FunctionOpInterface>());
    analyzer = &*fallbackAnalyzer;
  }
  auto [ptrVecBytes, maskVecBytes] = analyzer->inferAlignmentBytes(
      operation, origPointer, access.elementBits, access.shape);
  access.simtPtrVecBytes = ptrVecBytes;
  access.simtMaskVecBytes = maskVecBytes;
  return access;
}

/// Provenance at the TTIR boundary, not a claim that arbitrary values reside in
/// shared memory.
static std::optional<std::string> describeDotOperandPath(Operation *operation) {
  if (operation->getName().getStringRef() != "tt.dot" ||
      operation->getNumOperands() != 3 || operation->getNumResults() != 1)
    return std::nullopt;
  auto lhs = dyn_cast<RankedTensorType>(operation->getOperand(0).getType());
  auto rhs = dyn_cast<RankedTensorType>(operation->getOperand(1).getType());
  auto out = dyn_cast<RankedTensorType>(operation->getResult(0).getType());
  if (!lhs || !rhs || !out || lhs.getRank() != 2 || rhs.getRank() != 2 ||
      out.getRank() != 2 || !lhs.hasStaticShape() || !rhs.hasStaticShape() ||
      !lhs.getElementType().isF32() || !rhs.getElementType().isF32() ||
      !out.getElementType().isF32() || lhs.getDimSize(1) != rhs.getDimSize(0))
    return std::nullopt;
  auto operandKey = [&](Value operand) -> std::optional<std::string> {
    Operation *producer = operand.getDefiningOp();
    if (!producer || producer->getBlock() != operation->getBlock())
      return std::nullopt;
    llvm::StringRef name = producer->getName().getStringRef();
    if (name == "tt.load") {
      auto access = describeMemoryAccess(producer, producer->getOperand(0),
                                         operand.getType(), false);
      if (!access.hasStaticLayout() || !access.hasUnitInnerStride())
        return std::nullopt;
      return "gm{" + access.layoutKey() + "}";
    }
    if (isDotOperationName(name) || name == "arith.addf" ||
        name == "arith.subf" || name == "arith.mulf" ||
        name == "arith.select" || name == "scf.for")
      return std::string("computed");
    return std::nullopt;
  };
  auto left = operandKey(operation->getOperand(0));
  auto right = operandKey(operation->getOperand(1));
  if (!left || !right)
    return std::nullopt;
  return "f32:" + std::to_string(lhs.getDimSize(0)) + "x" +
         std::to_string(rhs.getDimSize(1)) + "x" +
         std::to_string(lhs.getDimSize(1)) + ":lhs=" + *left + ":rhs=" + *right;
}

/// A unit inner stride does not make a rectangular block a flat transfer.
static bool blockPointerCanUseFlatMemoryCurve(Value pointer, Type valueType) {
  Operation *definition = pointer.getDefiningOp();
  while (definition && definition->getName().getStringRef() == "tt.advance") {
    pointer = definition->getOperand(0);
    definition = pointer.getDefiningOp();
  }
  // Plain pointers and tensor-of-pointer accesses do not carry a complete
  // rectangular descriptor.
  if (!definition ||
      definition->getName().getStringRef() != "tt.make_tensor_ptr")
    return false;
  auto type = dyn_cast<RankedTensorType>(valueType);
  if (!type || !type.hasStaticShape())
    return false;
  const int64_t rank = type.getRank();
  // make_tensor_ptr operands: base, rank shapes, rank strides, rank offsets.
  if (definition->getNumOperands() != 1 + 3 * rank)
    return false;
  std::vector<std::pair<int64_t, int64_t>> dimensions;
  for (int64_t axis = 0; axis < rank; ++axis) {
    const int64_t extent = type.getDimSize(axis);
    if (extent == 1)
      continue;
    auto stride = getConstantInteger(definition->getOperand(1 + rank + axis));
    if (!stride || *stride <= 0 || extent <= 0)
      return false;
    dimensions.emplace_back(*stride, extent);
  }
  llvm::sort(dimensions);
  __int128 expectedStride = 1;
  for (auto [stride, extent] : dimensions) {
    if (stride != expectedStride)
      return false;
    expectedStride *= extent;
  }
  return true;
}

static int64_t getLoopTripCount(PartitionLoops &loops, Operation *operation,
                                int64_t stageIterationCount,
                                StageModelFeatures *estimates = nullptr,
                                int64_t logicalProgramCountHint = 0) {
  const llvm::StringRef name = operation->getName().getStringRef();
  if (name != "scf.for" && name != "scf.while")
    return 1;
  const auto solution = loops.tripFacts(operation, logicalProgramCountHint);
  if (estimates && solution.workloadUsesUpperBound)
    ++estimates->upperBoundLoopCount;
  if (estimates && solution.workloadUsesFallback)
    ++estimates->unknownTripCountLoopCount;
  return solution.workloadUsesFallback
             ? std::max<int64_t>(1, stageIterationCount)
             : solution.workloadTripCount;
}

static bool hasKnownAtMostOneIteration(Operation *operation,
                                       PartitionLoops &loops) {
  return operation && loops.tripFacts(operation, 0).knownAtMostOne;
}

/// Only row-uniform masks qualify: a full contiguous row contains complete
/// warps, so disjoint row predicates also bound active warp memory service.
static Value getRowMask(Value mask, int64_t rows) {
  Operation *op = mask.getDefiningOp();
  while (op && op->getName().getStringRef() == "tt.broadcast") {
    mask = op->getOperand(0);
    op = mask.getDefiningOp();
  }
  auto type = dyn_cast<RankedTensorType>(mask.getType());
  if (!op || !type || type.getRank() != 2 || type.getShape()[0] != rows ||
      type.getShape()[1] != 1 ||
      op->getName().getStringRef() != "tt.expand_dims")
    return {};
  auto axis = op->getAttrOfType<IntegerAttr>("axis");
  return axis && axis.getInt() == 1 ? op->getOperand(0) : Value{};
}

// Bound the active prefix only for a full row range compared against a
// constant. In an AND, each proven prefix bounds the entire conjunction.
static int64_t activeRowPrefixBound(Value mask, int64_t rows,
                                    unsigned depth = 0) {
  if (depth >= 8)
    return rows;
  if (auto op = mask.getDefiningOp<arith::AndIOp>())
    return std::min(activeRowPrefixBound(op.getLhs(), rows, depth + 1),
                    activeRowPrefixBound(op.getRhs(), rows, depth + 1));
  auto compare = mask.getDefiningOp<arith::CmpIOp>();
  if (!compare || (compare.getPredicate() != arith::CmpIPredicate::slt &&
                   compare.getPredicate() != arith::CmpIPredicate::ult))
    return rows;
  auto range = getStaticRange(compare.getLhs());
  auto limit = getStaticSplatInteger(compare.getRhs());
  if (!range || range->first != 0 || range->second != rows || !limit ||
      (compare.getPredicate() == arith::CmpIPredicate::ult && *limit < 0))
    return rows;
  return std::clamp(*limit, int64_t(0), rows);
}

static std::optional<int64_t>
disjointRowMaskUnionBound(Value a, Value b, int64_t rows, unsigned depth = 0) {
  if (!a || !b || depth > 8)
    return std::nullopt;
  auto lhs = a.getDefiningOp<arith::CmpIOp>();
  auto rhs = b.getDefiningOp<arith::CmpIOp>();
  if (lhs && rhs && lhs.getLhs() == rhs.getLhs() &&
      lhs.getRhs() == rhs.getRhs() &&
      arith::invertPredicate(lhs.getPredicate()) == rhs.getPredicate())
    return rows;
  auto leftAnd = a.getDefiningOp<arith::AndIOp>();
  auto rightAnd = b.getDefiningOp<arith::AndIOp>();
  if (leftAnd && rightAnd)
    for (unsigned i : {0u, 1u})
      for (unsigned j : {0u, 1u}) {
        Value shared = leftAnd->getOperand(i);
        if (shared != rightAnd->getOperand(j))
          continue;
        if (auto unionBound = disjointRowMaskUnionBound(
                leftAnd->getOperand(1 - i), rightAnd->getOperand(1 - j), rows,
                depth + 1))
          return std::min(*unionBound, activeRowPrefixBound(shared, rows));
      }
  return std::nullopt;
}

struct ComplementaryLoadContext {
  struct Pending {
    Type type;
    Value rowMask;
    StageMemoryAccess access;
    double multiplicity;
    int64_t activeRows;
  };
  SmallVector<Pending> pending;

  void record(Operation *op, StageWorkload &work, double multiplicity,
              const StageMemoryPatternAnalysis *memoryPatterns,
              SimtAxisInfoAnalyzer *axisAnalyzer = nullptr) {
    if (op->getName().getStringRef() != "tt.load" || op->getNumResults() != 1)
      return;
    auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto maskIndex = getMemoryMaskOperandIndex(op);
    if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
        type.getShape()[1] < 32 || type.getShape()[1] % 32 != 0 || !maskIndex ||
        *maskIndex >= op->getNumOperands())
      return;
    Value rowMask = getRowMask(op->getOperand(*maskIndex), type.getShape()[0]);
    if (!rowMask)
      return;
    StageMemoryAccess access = describeMemoryAccess(
        op, op->getOperand(0), type, /*store=*/false, axisAnalyzer);
    const auto tile = getPartialContinuousTile(op, memoryPatterns);
    const bool contiguousRows =
        access.provenContiguousElements() >= type.getShape()[1] ||
        (tile && tile->rows == type.getShape()[0] &&
         tile->elementsPerRow == type.getShape()[1]);
    if (access.addressDependsOnLoadedIndex || !contiguousRows)
      return;
    const int64_t rows = type.getShape()[0];
    const int64_t activeRows = activeRowPrefixBound(rowMask, rows);
    const double rowWork = (type.getShape()[1] / 32) * multiplicity;
    for (auto it = pending.begin(); it != pending.end(); ++it) {
      if (it->type != type ||
          it->access.layoutClass() != access.layoutClass() ||
          it->multiplicity != multiplicity)
        continue;
      auto unionBound = disjointRowMaskUnionBound(it->rowMask, rowMask, rows);
      if (!unionBound)
        continue;
      work.complementaryLoadBytesCredit +=
          getValueBytes(op->getResult(0)) * multiplicity;
      work.complementaryLoadWarpServiceCredit += rows * rowWork;
      // Replace the first load's individual credit with a credit on the
      // union. The complementary credit already removes the second full tile.
      work.inactiveRowLoadWarpServiceCredit +=
          (it->activeRows - *unionBound) * rowWork;
      pending.erase(it);
      return;
    }
    work.inactiveRowLoadWarpServiceCredit += (rows - activeRows) * rowWork;
    pending.push_back({type, rowMask, access, multiplicity, activeRows});
  }
};

/// Accumulate dynamic work, not merely the number of syntactic TTIR ops.
static void accumulateDynamicOperationTree(
    PartitionLoops &loops, Operation *operation, StageWorkload &work,
    double multiplicity, int64_t fallbackLoopTripCount,
    StageModelFeatures &estimates, int64_t logicalProgramCountHint,
    RankedTensorType mappedTensor = {}, bool skipReductionBodies = false,
    std::vector<StageWorkload> *reductions = nullptr,
    const StageMemoryPatternAnalysis *memoryPatterns = nullptr,
    ComplementaryLoadContext *complementaryLoads = nullptr,
    const llvm::DenseSet<Operation *> *disallowedCubeTransposes = nullptr,
    SimtAxisInfoAnalyzer *axisAnalyzer = nullptr) {
  if (!operation)
    return;
  std::optional<SimtAxisInfoAnalyzer> localAxisAnalyzer;
  if (!axisAnalyzer) {
    localAxisAnalyzer.emplace(
        operation->getParentOfType<FunctionOpInterface>());
    axisAnalyzer = &*localAxisAnalyzer;
  }
  const auto operationName = operation->getName().getStringRef();
  if (operationName == "tt.reduce") {
    if (skipReductionBodies)
      return;
    if (reductions) {
      StageWorkload contribution;
      auto ignored = estimates;
      accumulateDynamicOperationTree(
          loops, operation, contribution, multiplicity, fallbackLoopTripCount,
          ignored, logicalProgramCountHint, mappedTensor, false, nullptr,
          memoryPatterns, nullptr, disallowedCubeTransposes, axisAnalyzer);
      reductions->push_back(std::move(contribution));
    }
  }
  if (complementaryLoads)
    complementaryLoads->record(operation, work, multiplicity, memoryPatterns,
                               axisAnalyzer);
  StageWorkload local;
  accumulateOneOperation(operation, local, mappedTensor, memoryPatterns,
                         disallowedCubeTransposes, axisAnalyzer);
  const llvm::StringRef name = operation->getName().getStringRef();
  const bool schedulingLoop = operation->hasAttr("ta.auto_blockify_v1.loop");
  const double trips = schedulingLoop
                           ? 1.0
                           : static_cast<double>(getLoopTripCount(
                                 loops, operation, fallbackLoopTripCount,
                                 &estimates, logicalProgramCountHint));
  if (name == "scf.for" || name == "scf.while")
    local.loopBackedges = trips;
  if (name == "scf.if" || name == "cf.cond_br")
    local.conditionalBranches = local.divergentBranches = 1.0;
  if (name.contains("barrier") || name.contains("sync"))
    local.synchronizations = 1.0;
  // Record the scan's combine-region work separately, per occurrence.
  // Formula evaluation decides whether to omit it or restore it on fallback.
  const bool hasScanRegion =
      name == "tt.scan" && local.prefixScanCounts.size() == 1;
  if (hasScanRegion) {
    StageWorkload regionWork;
    for (Region &region : operation->getRegions())
      for (Block &block : region)
        for (Operation &nested : block.getOperations())
          accumulateDynamicOperationTree(
              loops, &nested, regionWork, 1.0, fallbackLoopTripCount, estimates,
              logicalProgramCountHint, mappedTensor, skipReductionBodies,
              nullptr, memoryPatterns, nullptr, disallowedCubeTransposes,
              axisAnalyzer);
    local.prefixScanCombineWorkloads.emplace(
        local.prefixScanCounts.begin()->first, std::move(regionWork));
  }
  local.scale(multiplicity);
  work.merge(std::move(local));

  // Retain the region separately until a candidate's fitted cost is known.
  if (schedulingLoop || hasScanRegion)
    return;
  // A split loop shell owns only control and carried-state overhead; its body
  // operations are separate roots and must not be double-counted.
  if (loops.shouldSplitLoopBodyIntoStages(operation))
    return;
  if (trips == 0)
    return;
  const double childMultiplicity = multiplicity * trips;
  RankedTensorType childMappedTensor = mappedTensor;
  if (name == "tt.map_elementwise")
    childMappedTensor = getRepresentativeTensorType(operation);
  for (Region &region : operation->getRegions())
    for (Block &block : region)
      for (Operation &nested : block.getOperations())
        accumulateDynamicOperationTree(
            loops, &nested, work, childMultiplicity, fallbackLoopTripCount,
            estimates, logicalProgramCountHint, childMappedTensor,
            skipReductionBodies, reductions, memoryPatterns, complementaryLoads,
            disallowedCubeTransposes, axisAnalyzer);
}

static int64_t countAlgorithmLoops(const LogicalStage &stage) {
  int64_t count = 0;
  for (Operation *root : stage.operations) {
    if (!root || root->hasAttr("ta.auto_blockify_v1.loop"))
      continue;
    root->walk([&](Operation *operation) {
      const llvm::StringRef name = operation->getName().getStringRef();
      if ((name == "scf.for" || name == "scf.while") &&
          !operation->hasAttr("ta.auto_blockify_v1.loop"))
        ++count;
    });
  }
  return count;
}

static void makePerIteration(LogicalStage &stage) {
  const double count =
      static_cast<double>(std::max<int64_t>(1, stage.iterationCount));
  stage.workload.scale(1.0 / count);
}

static Operation *getTopLevelSemanticRoot(Operation *operation);
static Operation *getPartitionSemanticRoot(PartitionLoops &loops,
                                           Operation *operation);

static bool stageOwnsAnchor(PartitionLoops &loops, const LogicalStage &stage,
                            const SimtAnchorDescriptor &anchor) {
  if (!anchor.materializable || !stage.localSimtMaterializable)
    return false;
  auto owns = [&](Operation *operation) {
    Operation *root = getPartitionSemanticRoot(loops, operation);
    return root && llvm::is_contained(stage.operations, root);
  };
  if (anchor.scopeOperations.empty())
    return owns(anchor.operation);
  return llvm::all_of(anchor.scopeOperations, owns);
}

static void attachExactAnchorOwnership(PartitionLoops &loops,
                                       StagePartition &partition,
                                       const SimtAnchorPlan &anchorPlan) {
  for (LogicalStage &stage : partition.stages) {
    if (!stage.localSimtMaterializable)
      continue;
    stage.simtAnchorIndices.clear();
    stage.localSuperblockMaterializable = false;
    bool allAnchorsDirectlyOwnedByV1Loop = true;
    for (auto indexedAnchor : llvm::enumerate(anchorPlan.anchors)) {
      const SimtAnchorDescriptor &anchor = indexedAnchor.value();
      if (anchor.materializable && stageOwnsAnchor(loops, stage, anchor)) {
        stage.simtAnchorIndices.push_back(
            static_cast<unsigned>(indexedAnchor.index()));
        Operation *insertionPoint = anchor.scopeOperations.size() > 1
                                        ? anchor.scopeInsertionPoint
                                        : anchor.operation;
        Operation *blockOwner = insertionPoint && insertionPoint->getBlock()
                                    ? insertionPoint->getBlock()->getParentOp()
                                    : nullptr;
        allAnchorsDirectlyOwnedByV1Loop &=
            blockOwner && blockOwner->hasAttr("ta.auto_blockify_v1.loop");
      }
    }
    stage.localSimtMaterializable = !stage.simtAnchorIndices.empty();
    stage.localSuperblockMaterializable =
        stage.simtAnchorIndices.size() == 1 && allAnchorsDirectlyOwnedByV1Loop;
    if (!stage.localSimtMaterializable)
      stage.localSimtFactors.clear();
  }
}

static bool isFunctionLikeTTIROp(Operation *operation) {
  if (!operation)
    return false;
  const llvm::StringRef name = operation->getName().getStringRef();
  return name == "tt.func" || name == "func.func";
}

static Operation *getTopLevelSemanticRoot(Operation *operation) {
  if (!operation)
    return nullptr;
  Operation *root = operation;
  while (Operation *parent = root->getParentOp()) {
    const llvm::StringRef parentName = parent->getName().getStringRef();
    // AutoBlockify V1 may wrap a multi-block original function body in a newly
    // created scf.execute_region.
    if (isFunctionLikeTTIROp(parent) ||
        parent->hasAttr("ta.auto_blockify_v1.loop") ||
        (parentName == "scf.execute_region" &&
         parent->hasAttr("ta.auto_blockify_v1.schedule")))
      return root;
    root = parent;
  }
  return nullptr;
}

static bool isInsideAutoBlockifyV1Loop(Operation *operation) {
  if (!operation || operation->hasAttr("ta.auto_blockify_v1.loop"))
    return false;
  for (Operation *parent = operation->getParentOp(); parent;
       parent = parent->getParentOp())
    if (parent->hasAttr("ta.auto_blockify_v1.loop"))
      return true;
  return false;
}

static std::vector<Operation *> collectTopLevelSemanticRoots(ModuleOp module) {
  std::vector<Operation *> result;
  auto appendOps = [&](auto &&self, Block &block, bool insideV1Loop) -> void {
    for (Operation &nested : block.getOperations()) {
      if (nested.hasTrait<OpTrait::IsTerminator>())
        continue;

      const llvm::StringRef name = nested.getName().getStringRef();
      const bool isV1Loop = nested.hasAttr("ta.auto_blockify_v1.loop");
      // AutoBlockify V1 wraps a multi-block original function body in a new
      // scf.execute_region.
      const bool isV1ExecuteRegion =
          insideV1Loop && name == "scf.execute_region" &&
          nested.hasAttr("ta.auto_blockify_v1.schedule");
      if (isV1ExecuteRegion) {
        for (Region &region : nested.getRegions())
          for (Block &body : region)
            self(self, body, insideV1Loop);
        continue;
      }

      result.push_back(&nested);
      // AutoBlockify V1's scf.for is a scheduling shell.
      if (!isV1Loop || nested.getNumRegions() == 0)
        continue;
      for (Region &region : nested.getRegions())
        for (Block &body : region)
          self(self, body, /*insideV1Loop=*/true);
    }
  };
  for (Operation &operation : module.getBody()->getOperations()) {
    if (!isFunctionLikeTTIROp(&operation) || operation.getNumRegions() == 0)
      continue;
    for (Block &block : operation.getRegion(0))
      appendOps(appendOps, block, /*insideV1Loop=*/false);
  }
  return result;
}

static bool operationTreeContainsName(Operation *root, llvm::StringRef name) {
  bool found = root && root->getName().getStringRef() == name;
  if (!root || found)
    return found;
  root->walk([&](Operation *nested) {
    found |= nested->getName().getStringRef() == name;
  });
  return found;
}

static bool hasAllDAddressPattern(const StageWorkload &work) {
  return llvm::any_of(work.addressPatterns, [](const AddressPatternSummary &p) {
    return (p.memoryOp == "tt.load" || p.memoryOp == "tt.store") &&
           !p.axes.empty() &&
           llvm::all_of(p.axes, [](const AddressAxisSummary &a) {
             return a.offsetAxisInfo == "unstructured";
           });
  });
}

static bool
operationTreeContainsAllDMemory(Operation *root,
                                const StageMemoryPatternAnalysis *patterns) {
  if (!root || !patterns)
    return false;
  bool found = false;
  root->walk([&](Operation *op) {
    const auto name = op->getName().getStringRef();
    if (name != "tt.load" && name != "tt.store")
      return;
    const auto *p = patterns->lookupSummary(op);
    found |= p && !p->axes.empty() &&
             llvm::all_of(p->axes, [](const AddressAxisSummary &a) {
               return a.offsetAxisInfo == "unstructured";
             });
  });
  return found;
}

static bool isMixedAxisMemory(Operation *op,
                              const StageMemoryPatternAnalysis *patterns) {
  const auto *p = patterns ? patterns->lookupSummary(op) : nullptr;
  if (!p || p->axes.empty())
    return false;
  const llvm::StringRef innerAxis = p->axes.back().offsetAxisInfo;
  if (innerAxis != "structured" && innerAxis != "scalar" &&
      innerAxis != "scalarlike")
    return false;
  bool structured = false, unstructured = false;
  for (const auto &axis : p->axes) {
    if (axis.offsetAxisInfo == "structured" ||
        axis.offsetAxisInfo == "scalar" || axis.offsetAxisInfo == "scalarlike")
      structured = true;
    else if (axis.offsetAxisInfo == "unstructured")
      unstructured = true;
    else
      return false;
  }
  return structured && unstructured;
}

static bool operationTreeHasOnlyPartialContinuousMemory(
    Operation *root, const StageMemoryPatternAnalysis *memoryPatterns) {
  if (!root)
    return false;
  bool hasPartial = false;
  bool hasOtherIndirect = false;
  root->walk([&](Operation *operation) {
    const llvm::StringRef name = operation->getName().getStringRef();
    if (name == "tt.gather") {
      hasOtherIndirect = true;
      return;
    }
    if (name != "tt.load" && name != "tt.store")
      return;
    if (isMixedAxisMemory(operation, memoryPatterns))
      hasPartial = true;
    else if (isIndirectMemoryOperation(operation, memoryPatterns))
      hasOtherIndirect = true;
  });
  return hasPartial && !hasOtherIndirect;
}

static bool loopHasTrueCarriedDataDependency(PartitionLoops &loops,
                                             Operation *operation) {
  if (!operation || operation->hasAttr("ta.auto_blockify_v1.loop"))
    return false;
  const llvm::StringRef name = operation->getName().getStringRef();
  if ((name != "scf.for" && name != "scf.while") ||
      operation->getNumRegions() == 0 || operation->getRegion(0).empty() ||
      hasKnownAtMostOneIteration(operation, loops))
    return false;
  Block &body = operation->getRegion(0).front();
  const unsigned firstCarriedArgument = name == "scf.for" ? 1 : 0;
  for (unsigned index = firstCarriedArgument; index < body.getNumArguments();
       ++index) {
    BlockArgument argument = body.getArgument(index);
    if (!argument.use_empty() && !isPointerLikeType(argument.getType()) &&
        !isAddressOnlyLoopValue(argument))
      return true;
  }
  return false;
}

static bool operationTreeHasTrueLoopCarriedDependency(PartitionLoops &loops,
                                                      Operation *root) {
  bool found = false;
  if (root)
    root->walk([&](Operation *operation) {
      found |= loopHasTrueCarriedDataDependency(loops, operation);
    });
  return found;
}

static bool operationTreeHasAnyName(Operation *root,
                                    llvm::ArrayRef<llvm::StringRef> names) {
  return llvm::any_of(names, [&](llvm::StringRef name) {
    return operationTreeContainsName(root, name);
  });
}

/// A scalar GM access has a non-shaped value/result; tile accesses are shaped.
static bool isScalarLoadOperation(Operation *operation) {
  return operation && operation->getName().getStringRef() == "tt.load" &&
         operation->getNumResults() > 0 &&
         !isa<ShapedType>(operation->getResult(0).getType());
}

static bool isScalarStoreOperation(Operation *operation) {
  return operation && operation->getName().getStringRef() == "tt.store" &&
         operation->getNumOperands() > 1 &&
         !isa<ShapedType>(operation->getOperand(1).getType());
}

static bool operationTreeHasScalarMemory(Operation *root, bool wantStore) {
  auto matches = [&](Operation *operation) {
    return wantStore ? isScalarStoreOperation(operation)
                     : isScalarLoadOperation(operation);
  };
  bool found = matches(root);
  if (found || !root)
    return found;
  root->walk([&](Operation *nested) {
    if (!found)
      found = matches(nested);
  });
  return found;
}

static bool operationTreeHasVectorCompute(Operation *root) {
  bool found = false;
  root->walk([&](Operation *operation) {
    // A one-element tensor is still vector work; a scalar arith.subf is not.
    found |= hasTensorResult(operation) &&
             operation->hasTrait<OpTrait::Elementwise>() &&
             !operation->hasTrait<OpTrait::ConstantLike>();
  });
  return found;
}

/// Operand index of the optional mask predicate of a memory operation.
static std::optional<unsigned> getMemoryMaskOperandIndex(Operation *operation) {
  const llvm::StringRef name = operation->getName().getStringRef();
  if (name == "tt.load")
    return 1u;
  if (name == "tt.store" || name.starts_with("tt.atomic"))
    return 2u;
  return std::nullopt;
}

/// True when every use of `value` is a memory mask, allowing forwarding
/// through shape helpers and predicate boolean algebra.
static bool isMemoryMaskOnlyValue(Value value) {
  llvm::SmallVector<Value, 8> worklist{value};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!visited.insert(current).second)
      continue;
    for (OpOperand &use : current.getUses()) {
      Operation *user = use.getOwner();
      const std::optional<unsigned> maskOperand =
          getMemoryMaskOperandIndex(user);
      if (maskOperand && use.getOperandNumber() == *maskOperand)
        continue;
      const llvm::StringRef name = user->getName().getStringRef();
      const bool maskForwarding =
          name == "tt.splat" || name == "tt.broadcast" ||
          name == "tt.expand_dims" || name == "arith.andi" ||
          name == "arith.ori" || name == "arith.xori";
      if (!maskForwarding)
        return false;
      llvm::append_range(worklist, user->getResults());
    }
  }
  return true;
}

/// A structured algorithmic loop with no true loop-carried dependency.
static bool isIndependentStructuredLoop(PartitionLoops &loops,
                                        Operation *operation) {
  if (!operation || operation->hasAttr("ta.auto_blockify_v1.loop"))
    return false;
  const llvm::StringRef name = operation->getName().getStringRef();
  if ((name != "scf.for" && name != "scf.while") ||
      operation->getNumRegions() == 0 || operation->getRegion(0).empty())
    return false;
  return !operationTreeHasTrueLoopCarriedDependency(loops, operation);
}

/// Follow scalar cast/shape helpers to a Triton launch builtin.
static bool valueComesFrom(Value value, llvm::StringRef operationName) {
  llvm::SmallVector<Value, 8> worklist{value};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!visited.insert(current).second)
      continue;
    Operation *definition = current.getDefiningOp();
    if (!definition)
      continue;
    if (definition->getName().getStringRef() == operationName)
      return true;
    const llvm::StringRef name = definition->getName().getStringRef();
    if (name == "arith.index_cast" || name == "arith.bitcast" ||
        name == "arith.extsi" || name == "arith.extui" ||
        name == "arith.trunci" || name == "arith.addi" ||
        name == "arith.subi" || name == "arith.muli" || name == "arith.divsi" ||
        name == "arith.divui" || name == "arith.remsi" || name == "arith.remui")
      llvm::append_range(worklist, definition->getOperands());
  }
  return false;
}

static bool isGridStrideLoop(Operation *operation) {
  if (!operation || operation->getName().getStringRef() != "scf.for" ||
      operation->getNumOperands() < 3 ||
      operation->hasAttr("ta.auto_blockify_v1.loop"))
    return false;
  Value lower = operation->getOperand(0);
  const bool directProgramId = valueComesFrom(lower, "tt.get_program_id");
  // AutoBlockify rewrites the resident program id to a remainder modulo the
  // original program count.
  Operation *lowerDefinition = lower.getDefiningOp();
  const bool remappedProgramId =
      lowerDefinition &&
      (lowerDefinition->getName().getStringRef() == "arith.remui" ||
       lowerDefinition->getName().getStringRef() == "arith.remsi") &&
      valueComesFrom(lower, "tt.get_num_programs");
  bool autoBlockifyProgramId = false;
  if (auto blockArgument = llvm::dyn_cast<BlockArgument>(lower)) {
    Block *owner = blockArgument.getOwner();
    Operation *blockOwner = owner ? owner->getParentOp() : nullptr;
    autoBlockifyProgramId =
        blockOwner && blockOwner->hasAttr("ta.auto_blockify_v1.loop");
  }
  return (directProgramId || remappedProgramId || autoBlockifyProgramId) &&
         valueComesFrom(operation->getOperand(2), "tt.get_num_programs");
}

static bool isInsideGridStrideLoop(Operation *operation) {
  for (Operation *parent = operation ? operation->getParentOp() : nullptr;
       parent; parent = parent->getParentOp())
    if (isGridStrideLoop(parent))
      return true;
  return false;
}

/// True when one structured loop owns dominant structures that cannot share a
/// leaf Stage cost formula.  Real recurrence is kept on the loop shell while
/// dot/reduction/memory work is exposed as body roots.  Restrict recurrence
/// splitting to scf.for for now: scf.while has separate before/after regions
/// whose execution order cannot be represented by the current flat root list.
static bool loopRequiresDominantStructureSplit(Operation *operation) {
  if (!operation || operation->hasAttr("ta.auto_blockify_v1.loop") ||
      operation->getName().getStringRef() != "scf.for" ||
      operation->getNumRegions() == 0 || operation->getRegion(0).empty())
    return false;

  const bool hasDot = operationTreeHasAnyName(
      operation, {"tt.dot", "linalg.matmul", "linalg.batch_matmul"});
  if (!hasDot)
    return false;
  const bool hasReduction = operationTreeHasAnyName(
      operation, {"tt.reduce", "tt.scan", "linalg.reduce"});
  const bool hasAtomicMemory =
      operationTreeHasAnyName(operation, {"tt.atomic_rmw", "tt.atomic_cas"});
  return hasReduction || hasAtomicMemory;
}

/// PR #2112 splits independent loops only when a body SIMT anchor needs exact
/// ownership.  Also split an scf.for whose transitive operation tree would
/// otherwise fail StageKindClassifier with `requires_split`.  This is a
/// structural, conservative split: cross-iteration overlap remains a later
/// schedule-model concern.
bool PartitionLoops::shouldSplitLoopBodyIntoStages(Operation *operation) {
  if (!operation)
    return false;
  const auto name = operation->getName().getStringRef();
  if (name != "scf.for" && name != "scf.while")
    return false;
  auto it = splitDecisions.find(operation);
  if (it != splitDecisions.end())
    return it->second;
  const bool split = loopRequiresDominantStructureSplit(operation) ||
                     (isIndependentStructuredLoop(*this, operation) &&
                      hasSimtAnchorInBody(operation));
  splitDecisions.try_emplace(operation, split);
  return split;
}

static Operation *getEnclosingSplitLoop(PartitionLoops &loops,
                                        Operation *operation) {
  if (!operation)
    return nullptr;
  for (Operation *parent = operation->getParentOp(); parent;
       parent = parent->getParentOp())
    if (loops.shouldSplitLoopBodyIntoStages(parent))
      return parent;
  return nullptr;
}

static Operation *getPartitionSemanticRoot(PartitionLoops &loops,
                                           Operation *operation) {
  Operation *topLevelRoot = getTopLevelSemanticRoot(operation);
  if (!topLevelRoot)
    return topLevelRoot;

  Operation *root = operation;
  while (root != topLevelRoot) {
    Operation *parent = root->getParentOp();
    if (loops.shouldSplitLoopBodyIntoStages(parent))
      return root;
    root = parent;
  }
  return topLevelRoot;
}

static void appendSplitLoopBodyRoots(PartitionLoops &loops,
                                     Operation *operation,
                                     std::vector<Operation *> &roots) {
  if (!loops.shouldSplitLoopBodyIntoStages(operation) ||
      operation->hasAttr("ta.auto_blockify_v1.loop"))
    return;

  for (Region &region : operation->getRegions()) {
    for (Block &block : region) {
      for (Operation &nested : block.getOperations()) {
        if (nested.hasTrait<OpTrait::IsTerminator>())
          continue;
        roots.push_back(&nested);
        appendSplitLoopBodyRoots(loops, &nested, roots);
      }
    }
  }
}

static std::vector<Operation *>
collectPartitionSemanticRoots(PartitionLoops &loops, ModuleOp module) {
  std::vector<Operation *> roots = collectTopLevelSemanticRoots(module);
  std::vector<Operation *> expandedRoots;
  for (Operation *root : roots) {
    expandedRoots.push_back(root);
    appendSplitLoopBodyRoots(loops, root, expandedRoots);
  }
  return expandedRoots;
}

/// Trip count of the split structured loops enclosing `root`. Nested loop
/// bodies execute by the product of their enclosing trip counts, not the
/// maximum.
static int64_t multiplyTripCounts(int64_t left, int64_t right) {
  if (left == 0 || right == 0)
    return 0;
  if (left > std::numeric_limits<int64_t>::max() / right)
    return std::numeric_limits<int64_t>::max();
  return left * right;
}

static int64_t enclosingSplitLoopTripCount(PartitionLoops &loops,
                                           Operation *root,
                                           int64_t logicalProgramCountHint) {
  int64_t trips = 1;
  if (!root)
    return trips;
  for (Operation *parent = root->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (!loops.shouldSplitLoopBodyIntoStages(parent))
      continue;
    const int64_t factor =
        getLoopTripCount(loops, parent, 1, nullptr, logicalProgramCountHint);
    trips = multiplyTripCounts(trips, factor);
  }
  return trips;
}

/// Entry multiplicity for one root when accumulating dynamic Stage work.
static double semanticRootEntryMultiplicity(PartitionLoops &loops,
                                            Operation *root,
                                            int64_t logicalProgramCountHint) {
  if (!root)
    return 1.0;
  // A split loop shell is entered once per enclosing invocation. Its own
  // backedges are already counted by accumulateDynamicOperationTree; adding
  // its trip count here would charge a t-trip shell t² times.
  return static_cast<double>(
      enclosingSplitLoopTripCount(loops, root, logicalProgramCountHint));
}

/// Classify one transitive semantic ownership unit.
static StageCostModelKind
classifySemanticRoot(PartitionLoops &loops, Operation *root,
                     const StageMemoryPatternAnalysis *memoryPatterns) {
  if (root->hasAttr("ta.auto_blockify_v1.loop"))
    return StageCostModelKind::AutoBlockifyLoop;
  if (root->hasAttr("ta.auto_blockify_v1.schedule"))
    return StageCostModelKind::AutoBlockifyDispatch;
  if (operationTreeHasTrueLoopCarriedDependency(loops, root))
    return StageCostModelKind::LoopCarriedRecurrence;
  if (operationTreeHasAnyName(root, {"tt.scan"}))
    return StageCostModelKind::PrefixScan;
  if (operationTreeHasAnyName(root, {"tt.reduce", "linalg.reduce"}))
    return StageCostModelKind::RowwiseReduction;
  if (operationTreeHasAnyName(root, {"tt.dot", "tt.dot_scaled"}))
    return StageCostModelKind::CubeRoofline;
  if (operationTreeHasAnyName(root, {"tt.atomic_rmw", "tt.atomic_cas"}))
    return StageCostModelKind::AtomicMemory;
  if (operationTreeHasAnyName(root, {"tt.histogram"}))
    return StageCostModelKind::VectorIssue;
  if (operationTreeHasOnlyPartialContinuousMemory(root, memoryPatterns))
    return StageCostModelKind::PartialContinuousTileMemory;
  if (operationTreeContainsAllDMemory(root, memoryPatterns))
    return StageCostModelKind::IndirectGatherMemory;
  if (operationTreeHasAnyName(root, {"scf.for", "scf.while"}))
    return StageCostModelKind::IndependentPipelinedLoop;
  if (operationTreeHasAnyName(
          root, {"tt.fp_to_fp", "arith.extf", "arith.truncf", "arith.fptosi",
                 "arith.fptoui", "arith.sitofp", "arith.uitofp"}))
    return StageCostModelKind::ConversionPack;
  const bool hasScalarLoad = operationTreeHasScalarMemory(root, false);
  const bool hasScalarStore = operationTreeHasScalarMemory(root, true);
  if (hasScalarStore && !hasScalarLoad)
    return StageCostModelKind::ScalarStore;
  if (hasScalarLoad || hasScalarStore)
    return StageCostModelKind::ScalarLoad;
  const bool hasLoad = operationTreeHasAnyName(root, {"tt.load"});
  const bool hasStore = operationTreeHasAnyName(root, {"tt.store"});
  if (hasStore && !hasLoad)
    return StageCostModelKind::ContinuousTileStore;
  if (hasLoad || hasStore)
    return StageCostModelKind::ContinuousTileMemory;
  if (operationTreeHasAnyName(root, {"arith.cmpi", "arith.cmpf"}))
    return StageCostModelKind::PredicateMask;
  if (operationTreeHasAnyName(root, {"tt.get_program_id", "tt.addptr",
                                     "tt.advance", "arith.index_cast"}))
    return StageCostModelKind::IndexGeneration;
  if (operationTreeHasAnyName(root, {"scf.if", "cf.cond_br"}))
    return StageCostModelKind::ScalarControl;
  if (operationTreeHasVectorCompute(root))
    return StageCostModelKind::VectorIssue;
  return StageCostModelKind::ScalarIssue;
}

static StageScheduleKind scheduleForSemanticRoot(Operation *root,
                                                 StageCostModelKind kind) {
  if (kind == StageCostModelKind::LoopCarriedRecurrence)
    return StageScheduleKind::LoopCarriedSerial;
  if (kind == StageCostModelKind::IndirectGatherMemory ||
      kind == StageCostModelKind::PartialContinuousTileMemory)
    return StageScheduleKind::PartiallyDependent;
  if (kind == StageCostModelKind::AtomicMemory)
    return StageScheduleKind::PartiallyDependent;
  if (kind == StageCostModelKind::AutoBlockifyLoop ||
      kind == StageCostModelKind::IndependentPipelinedLoop ||
      operationTreeHasAnyName(root, {"scf.for", "scf.while"}))
    return StageScheduleKind::IndependentPipelined;
  return StageScheduleKind::StraightLine;
}

static int64_t semanticRootIterationCount(PartitionLoops &loops,
                                          Operation *root,
                                          int64_t logicalProgramCountHint = 0) {
  if (!root || root->hasAttr("ta.auto_blockify_v1.loop"))
    return 1;
  const int64_t enclosingIterations =
      enclosingSplitLoopTripCount(loops, root, logicalProgramCountHint);
  if (loops.shouldSplitLoopBodyIntoStages(root))
    return multiplyTripCounts(
        enclosingIterations,
        getLoopTripCount(loops, root, 1, nullptr, logicalProgramCountHint));
  if (enclosingIterations == 0)
    return 0;
  int64_t iterations = 1;
  root->walk([&](Operation *operation) {
    if (!operation->hasAttr("ta.auto_blockify_v1.loop"))
      iterations =
          std::max(iterations, getLoopTripCount(loops, operation, 1, nullptr,
                                                logicalProgramCountHint));
  });
  // Exposed body roots inherit their enclosing split loops' trip counts.
  return std::max(iterations, enclosingIterations);
}

static bool hasOrderedStageBoundary(Operation *root) {
  bool ordered = false;
  if (!root)
    return ordered;
  root->walk([&](Operation *operation) {
    const llvm::StringRef name = operation->getName().getStringRef();
    ordered |= operation->getNumRegions() > 0 ||
               name.starts_with("tt.atomic") || name.contains("barrier") ||
               name.contains("sync") || name == "cf.cond_br";
  });
  return ordered;
}

static std::string makeStageId(size_t ordinal, StageCostModelKind kind) {
  return ("stage_" + llvm::Twine(ordinal) + "_" + stringifyStageCostModel(kind))
      .str();
}

static void collectOwnedOperationTree(PartitionLoops &loops, Operation *root,
                                      llvm::DenseSet<Operation *> &owned) {
  if (!root)
    return;
  owned.insert(root);
  // The AutoBlockify loop is intentionally split into a scheduling shell and
  // direct semantic body roots.
  if (root->hasAttr("ta.auto_blockify_v1.loop") ||
      loops.shouldSplitLoopBodyIntoStages(root))
    return;
  root->walk([&](Operation *nested) {
    if (nested != root)
      owned.insert(nested);
  });
}

static bool isValueDefinedInside(Value value,
                                 const llvm::DenseSet<Operation *> &owned) {
  if (Operation *definition = value.getDefiningOp())
    return owned.contains(definition);
  auto argument = dyn_cast<BlockArgument>(value);
  Operation *parent = argument ? argument.getOwner()->getParentOp() : nullptr;
  return parent && owned.contains(parent);
}

static int64_t staticTensorBytes(Value value) {
  auto shaped = dyn_cast<ShapedType>(value.getType());
  if (!shaped || !shaped.hasStaticShape())
    return 0;
  Type elementType = shaped.getElementType();
  if (!isa<IntegerType, FloatType>(elementType))
    return 0;
  const int64_t elements = shaped.getNumElements();
  const int64_t bits = elementType.getIntOrFloatBitWidth();
  if (elements <= 0 || bits <= 0)
    return 0;
  constexpr int64_t maximum = std::numeric_limits<int64_t>::max();
  if (elements > (maximum - 7) / bits)
    return maximum;
  return (elements * bits + 7) / 8;
}

static int64_t staticTensorBytes(llvm::ArrayRef<Value> values) {
  int64_t total = 0;
  for (Value value : values) {
    const int64_t bytes = staticTensorBytes(value);
    if (bytes > std::numeric_limits<int64_t>::max() - total)
      return std::numeric_limits<int64_t>::max();
    total += bytes;
  }
  return total;
}

/// Derive the exact SSA contract of every Stage from operation ownership.
static void deriveStageLiveValues(PartitionLoops &loops,
                                  StagePartition &partition) {
  for (LogicalStage &stage : partition.stages) {
    llvm::DenseSet<Operation *> owned;
    for (Operation *root : stage.operations)
      collectOwnedOperationTree(loops, root, owned);

    llvm::SetVector<Value> liveIns;
    llvm::SetVector<Value> liveOuts;
    for (Operation *operation : owned) {
      for (Value operand : operation->getOperands())
        if (!isValueDefinedInside(operand, owned))
          liveIns.insert(operand);
      for (Value result : operation->getResults())
        if (llvm::any_of(result.getUsers(), [&](Operation *user) {
              return !owned.contains(user);
            }))
          liveOuts.insert(result);
    }
    stage.liveIns.assign(liveIns.begin(), liveIns.end());
    stage.liveOuts.assign(liveOuts.begin(), liveOuts.end());
    stage.liveInBytes = staticTensorBytes(stage.liveIns);
    stage.liveOutBytes = staticTensorBytes(stage.liveOuts);
  }
}

/// Derive the physical tensor traffic of the exact local SIMT scopes that the
/// materializer will create.
static void deriveLocalSimtScopeTraffic(StagePartition &partition,
                                        const SimtAnchorPlan &anchorPlan) {
  for (LogicalStage &stage : partition.stages) {
    stage.scopeInputTensorBytes = 0;
    stage.scopeOutputTensorBytes = 0;
    if (stage.costModelKind == StageCostModelKind::AtomicMemory) {
      stage.localSimtMaterializable = false;
      stage.localSuperblockMaterializable = false;
      stage.localSimtFactors.clear();
      stage.simtAnchorIndices.clear();
      continue;
    }
    auto merged = mergeSimtStageAnchors(anchorPlan, stage.simtAnchorIndices);
    if (!merged) {
      // The selector materializes exactly the same merged descriptor.
      stage.localSimtMaterializable = false;
      stage.localSuperblockMaterializable = false;
      stage.localSimtFactors.clear();
      stage.simtAnchorIndices.clear();
      continue;
    }
    {
      const SimtAnchorDescriptor &anchor = *merged;
      llvm::SmallVector<Operation *> roots;
      const bool isRange = anchor.scopeOperations.size() > 1;
      if (isRange)
        llvm::append_range(roots, anchor.scopeOperations);
      else
        roots.push_back(anchor.operation);

      llvm::DenseSet<Operation *> inside;
      for (Operation *root : roots) {
        if (!root)
          continue;
        inside.insert(root);
        root->walk([&](Operation *nested) { inside.insert(nested); });
      }

      llvm::SetVector<Value> captured;
      for (Operation *operation : inside)
        for (Value operand : operation->getOperands())
          if (!isValueDefinedInside(operand, inside))
            captured.insert(operand);

      llvm::SetVector<Value> returned;
      for (Operation *root : roots) {
        if (!root)
          continue;
        for (Value result : root->getResults()) {
          // A single-op scope returns every result.  A range scope mirrors
          // wrapAnchorRange and returns only values with an outside user.
          if (!isRange || llvm::any_of(result.getUsers(), [&](Operation *user) {
                return !inside.contains(user);
              }))
            returned.insert(result);
        }
      }

      if (llvm::any_of(returned, [](Value value) {
            return isPointerLikeType(value.getType());
          })) {
        stage.localSimtMaterializable = false;
        stage.localSimtFactors.clear();
        stage.simtAnchorIndices.clear();
        continue;
      }

      stage.scopeInputTensorBytes = staticTensorBytes(captured.getArrayRef());
      stage.scopeOutputTensorBytes = staticTensorBytes(returned.getArrayRef());
    }
  }
}

} // namespace

static llvm::Expected<ProgramStructure>
analyzeProgramStructure(PartitionLoops &loops, ModuleOp module,
                        const SimtAnchorPlan &anchorPlan) {
  if (!module)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "ProgramStructureAnalysis requires ModuleOp");
  ProgramStructure structure;
  structure.rootOperations = collectPartitionSemanticRoots(loops, module);
  if (structure.rootOperations.empty())
    return llvm::createStringError(
        std::errc::invalid_argument,
        "ProgramStructureAnalysis found no top-level TTIR operation");

  // Compound scopes may legally move pure tensor setup across input loads.
  for (const SimtAnchorDescriptor &anchor : anchorPlan.anchors) {
    if (!anchor.materializable || anchor.scopeOperations.size() < 2 ||
        !anchor.scopeInsertionPoint)
      continue;

    llvm::SmallVector<Operation *, 8> scopeRoots;
    for (Operation *operation : anchor.scopeOperations) {
      Operation *root = getPartitionSemanticRoot(loops, operation);
      if (root && llvm::is_contained(structure.rootOperations, root) &&
          !llvm::is_contained(scopeRoots, root))
        scopeRoots.push_back(root);
    }
    Operation *insertionRoot =
        getPartitionSemanticRoot(loops, anchor.scopeInsertionPoint);
    auto insertionIt = llvm::find(structure.rootOperations, insertionRoot);
    if (scopeRoots.empty() || insertionIt == structure.rootOperations.end())
      return llvm::createStringError(
          std::errc::invalid_argument,
          "ProgramStructureAnalysis cannot normalize a compound SIMT scope");

    const size_t insertionPosition =
        static_cast<size_t>(insertionIt - structure.rootOperations.begin());
    std::vector<Operation *> reordered;
    reordered.reserve(structure.rootOperations.size());
    size_t normalizedInsertionPosition = 0;
    for (auto indexedRoot : llvm::enumerate(structure.rootOperations)) {
      if (indexedRoot.index() < insertionPosition &&
          !llvm::is_contained(scopeRoots, indexedRoot.value()))
        ++normalizedInsertionPosition;
      if (!llvm::is_contained(scopeRoots, indexedRoot.value()))
        reordered.push_back(indexedRoot.value());
    }
    reordered.insert(reordered.begin() + normalizedInsertionPosition,
                     scopeRoots.begin(), scopeRoots.end());
    structure.rootOperations = std::move(reordered);
  }

  return structure;
}

llvm::Expected<ProgramStructure>
ProgramStructureAnalysis::analyze(ModuleOp module,
                                  const SimtAnchorPlan &anchorPlan) const {
  PartitionLoops loops;
  return analyzeProgramStructure(loops, module, anchorPlan);
}

static int semanticKindPriority(StageCostModelKind kind) {
  switch (kind) {
  case StageCostModelKind::AutoBlockifyDispatch:
  case StageCostModelKind::AutoBlockifyLoop:
    return 100;
  case StageCostModelKind::LoopCarriedRecurrence:
    return 90;
  case StageCostModelKind::RowwiseReduction:
  case StageCostModelKind::PrefixScan:
    return 80;
  case StageCostModelKind::CubeRoofline:
  case StageCostModelKind::TinyCubeRoofline:
    return 70;
  case StageCostModelKind::AtomicMemory:
    return 65;
  case StageCostModelKind::IndirectScalarMemory:
  case StageCostModelKind::IndirectGatherMemory:
  case StageCostModelKind::PartialContinuousTileMemory:
    return 60;
  case StageCostModelKind::IndependentPipelinedLoop:
    return 50;
  case StageCostModelKind::ConversionPack:
    return 40;
  case StageCostModelKind::ScalarLoad:
  case StageCostModelKind::ScalarStore:
    return 35;
  case StageCostModelKind::ContinuousTileMemory:
  case StageCostModelKind::ContinuousTileStore:
  case StageCostModelKind::ContinuousShortLoad:
  case StageCostModelKind::CachePolicyStore:
    return 30;
  case StageCostModelKind::VectorIssue:
    return 25;
  case StageCostModelKind::PredicateMask:
  case StageCostModelKind::LoopPredicate:
    return 20;
  case StageCostModelKind::IndexGeneration:
    return 10;
  default:
    return 0;
  }
}

static bool isSupportingSemanticKind(StageCostModelKind kind) {
  switch (kind) {
  case StageCostModelKind::ScalarIssue:
  case StageCostModelKind::ScalarControl:
  case StageCostModelKind::ScalarMath:
  case StageCostModelKind::VectorIssue:
  case StageCostModelKind::IndexGeneration:
  case StageCostModelKind::PredicateMask:
  case StageCostModelKind::LoopPredicate:
    return true;
  default:
    return false;
  }
}

static bool hasDataDependencyOnStage(PartitionLoops &loops,
                                     ArrayRef<Operation *> stageOperations,
                                     Operation *candidate) {
  if (!candidate)
    return false;
  return llvm::any_of(candidate->getOperands(), [&](Value operand) {
    Operation *producer = operand.getDefiningOp();
    if (!producer)
      return false;
    return llvm::is_contained(stageOperations,
                              getPartitionSemanticRoot(loops, producer));
  });
}

static std::string getCarriedValueName(Location location) {
  std::string name;
  if (auto named = dyn_cast<NameLoc>(location))
    name = named.getName().str();
  else if (auto callsite = dyn_cast<CallSiteLoc>(location)) {
    name = getCarriedValueName(callsite.getCallee());
    if (name.empty())
      name = getCarriedValueName(callsite.getCaller());
  } else if (auto fused = dyn_cast<FusedLoc>(location)) {
    for (Location child : fused.getLocations()) {
      name = getCarriedValueName(child);
      if (!name.empty())
        break;
    }
  }
  if (llvm::StringRef(name).ends_with("_new"))
    name.resize(name.size() - 4);
  return name;
}

static std::string printDependencySourceLocation(Location location) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  location.print(stream);
  stream.flush();
  return result;
}

static llvm::Error deriveStageLoopMembership(PartitionLoops &loops,
                                             StagePartition &partition) {
  llvm::DenseMap<Operation *, std::string> loopStages;
  for (const LogicalStage &stage : partition.stages)
    for (Operation *root : stage.operations)
      if (loops.shouldSplitLoopBodyIntoStages(root))
        loopStages.try_emplace(root, stage.id);

  for (LogicalStage &stage : partition.stages) {
    std::optional<std::vector<std::string>> expected;
    for (Operation *root : stage.operations) {
      std::vector<std::string> enclosing;
      for (Operation *parent = root->getParentOp(); parent;
           parent = parent->getParentOp())
        if (auto loop = loopStages.find(parent); loop != loopStages.end())
          enclosing.push_back(loop->second);
      std::reverse(enclosing.begin(), enclosing.end());
      if (!expected)
        expected = enclosing;
      else if (*expected != enclosing)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Stage '%s' crosses split-loop membership", stage.id.c_str());
    }
    stage.enclosingLoopStages = expected.value_or(std::vector<std::string>{});
  }
  return llvm::Error::success();
}

static std::string innermostCommonLoop(const LogicalStage &source,
                                       const LogicalStage &target) {
  std::string common;
  const size_t count = std::min(source.enclosingLoopStages.size(),
                                target.enclosingLoopStages.size());
  for (size_t index = 0; index < count; ++index) {
    if (source.enclosingLoopStages[index] != target.enclosingLoopStages[index])
      break;
    common = source.enclosingLoopStages[index];
  }
  return common;
}

/// Convert inter-Stage SSA uses and scf.for iter-arg/yield semantics into
/// explicit same-iteration and distance-one edges. Pointer-only induction
/// remains a scheduling/address concern and is deliberately excluded.
static llvm::Error deriveStageDependencies(PartitionLoops &loops,
                                           StagePartition &partition) {
  partition.dependencies.clear();
  llvm::DenseMap<Operation *, size_t> operationOwners;
  for (auto indexedStage : llvm::enumerate(partition.stages)) {
    llvm::DenseSet<Operation *> owned;
    for (Operation *root : indexedStage.value().operations)
      collectOwnedOperationTree(loops, root, owned);
    for (Operation *operation : owned) {
      auto inserted =
          operationOwners.try_emplace(operation, indexedStage.index());
      if (!inserted.second)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Stage dependency analysis found overlapping operation ownership");
    }
  }

  llvm::StringSet<> intraStagePairs;
  for (auto indexedStage : llvm::enumerate(partition.stages)) {
    llvm::DenseSet<Operation *> owned;
    for (Operation *root : indexedStage.value().operations)
      collectOwnedOperationTree(loops, root, owned);
    for (Operation *consumer : owned) {
      for (OpOperand &operand : consumer->getOpOperands()) {
        Value value = operand.get();
        Operation *producer = value.getDefiningOp();
        if (!producer)
          continue;
        auto sourceOwner = operationOwners.find(producer);
        if (sourceOwner == operationOwners.end() ||
            sourceOwner->second == indexedStage.index())
          continue;
        const LogicalStage &source = partition.stages[sourceOwner->second];
        const LogicalStage &target = indexedStage.value();
        const std::string loopStage = innermostCommonLoop(source, target);
        const std::string key =
            (llvm::Twine(loopStage) + ":" + source.id + ":" + target.id).str();
        if (!intraStagePairs.insert(key).second)
          continue;
        StageDependency dependency;
        dependency.loopStage = loopStage;
        dependency.sourceStage = source.id;
        dependency.targetStage = target.id;
        dependency.kind = StageDependencyKind::IntraIterationData;
        dependency.iterationDistance = 0;
        dependency.carriedValueName = "inter_stage_ssa";
        dependency.carriedValueBytes = staticTensorBytes(value);
        dependency.sourceLocation =
            printDependencySourceLocation(producer->getLoc());
        partition.dependencies.push_back(std::move(dependency));
      }
    }
  }

  for (auto indexedStage : llvm::enumerate(partition.stages)) {
    const LogicalStage &loopShell = indexedStage.value();
    for (Operation *root : loopShell.operations) {
      if (!loops.shouldSplitLoopBodyIntoStages(root) ||
          root->getName().getStringRef() != "scf.for" ||
          !loopHasTrueCarriedDataDependency(loops, root) ||
          root->getNumRegions() == 0 || root->getRegion(0).empty())
        continue;

      Block &body = root->getRegion(0).front();
      Operation *terminator = body.getTerminator();
      if (!terminator || terminator->getName().getStringRef() != "scf.yield")
        return llvm::createStringError(
            std::errc::invalid_argument,
            "split scf.for does not terminate with scf.yield");
      const unsigned carriedCount =
          body.getNumArguments() > 0 ? body.getNumArguments() - 1 : 0;
      if (terminator->getNumOperands() != carriedCount)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "split scf.for iter-arg/yield arity mismatch");

      for (unsigned carriedIndex = 0; carriedIndex < carriedCount;
           ++carriedIndex) {
        BlockArgument argument = body.getArgument(carriedIndex + 1);
        if (argument.use_empty() || isPointerLikeType(argument.getType()) ||
            isAddressOnlyLoopValue(argument))
          continue;

        Value yielded = terminator->getOperand(carriedIndex);
        if (yielded == argument)
          continue;
        Operation *producer = yielded.getDefiningOp();
        if (!producer)
          continue;
        auto producerOwner = operationOwners.find(producer);
        if (producerOwner == operationOwners.end())
          return llvm::createStringError(
              std::errc::invalid_argument,
              "loop-carried value producer has no owning Stage");
        const size_t producerStageIndex = producerOwner->second;
        const Location producerLocation = producer->getLoc();

        llvm::DenseSet<size_t> consumerSet;
        for (OpOperand &use : argument.getUses()) {
          Operation *consumer = use.getOwner();
          if (consumer == terminator ||
              consumer->getName().getStringRef() == "scf.condition")
            continue;
          auto consumerOwner = operationOwners.find(consumer);
          if (consumerOwner == operationOwners.end())
            return llvm::createStringError(
                std::errc::invalid_argument,
                "loop-carried value consumer has no owning Stage");
          consumerSet.insert(consumerOwner->second);
        }

        llvm::SmallVector<size_t, 4> consumers(consumerSet.begin(),
                                               consumerSet.end());
        llvm::sort(consumers);
        std::string valueName = getCarriedValueName(producerLocation);
        if (valueName.empty())
          valueName = ("iter_arg_" + llvm::Twine(carriedIndex)).str();
        for (size_t consumerIndex : consumers) {
          StageDependency dependency;
          dependency.loopStage = loopShell.id;
          dependency.sourceStage = partition.stages[producerStageIndex].id;
          dependency.targetStage = partition.stages[consumerIndex].id;
          dependency.iterationDistance = 1;
          dependency.carriedValueIndex = carriedIndex;
          dependency.carriedValueName = valueName;
          dependency.carriedValueBytes = staticTensorBytes(argument);
          dependency.sourceLocation =
              printDependencySourceLocation(producerLocation);
          partition.dependencies.push_back(std::move(dependency));
        }
      }
    }
  }
  return llvm::Error::success();
}

static llvm::Expected<std::vector<int64_t>>
buildAnchorGroups(PartitionLoops &loops, const ProgramStructure &structure,
                  const SimtAnchorPlan &anchorPlan) {
  std::vector<int64_t> groups(structure.rootOperations.size(), -1);
  int64_t nextGroup = 0;
  for (const SimtAnchorDescriptor &anchor : anchorPlan.anchors) {
    if (!anchor.materializable)
      continue;
    llvm::SmallVector<size_t, 8> positions;
    auto addPosition = [&](Operation *operation) {
      Operation *root = getPartitionSemanticRoot(loops, operation);
      auto iterator = llvm::find(structure.rootOperations, root);
      if (iterator == structure.rootOperations.end())
        return;
      const size_t position =
          static_cast<size_t>(iterator - structure.rootOperations.begin());
      if (!llvm::is_contained(positions, position))
        positions.push_back(position);
    };
    if (anchor.scopeOperations.empty())
      addPosition(anchor.operation);
    else
      for (Operation *operation : anchor.scopeOperations)
        addPosition(operation);
    if (positions.empty())
      continue;
    llvm::sort(positions);
    for (size_t index = 1; index < positions.size(); ++index)
      if (positions[index] != positions[index - 1] + 1)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "compound SIMT anchor roots are not contiguous after "
            "ProgramStructureAnalysis");

    int64_t group = -1;
    for (size_t position : positions) {
      if (groups[position] < 0)
        continue;
      if (group < 0)
        group = groups[position];
      else if (group != groups[position])
        return llvm::createStringError(
            std::errc::invalid_argument,
            "overlapping SIMT anchors define incompatible Stage boundaries");
    }
    if (group < 0)
      group = nextGroup++;
    for (size_t position : positions)
      groups[position] = group;
  }
  return groups;
}

static llvm::Expected<StagePartition>
analyzeStageBoundaries(PartitionLoops &loops, const ProgramStructure &structure,
                       const SimtAnchorPlan &anchorPlan,
                       const StageMemoryPatternAnalysis *memoryPatterns) {
  if (structure.rootOperations.empty())
    return llvm::createStringError(
        std::errc::invalid_argument,
        "StageBoundaryAnalysis requires ordered semantic roots");
  auto anchorGroups = buildAnchorGroups(loops, structure, anchorPlan);
  if (!anchorGroups)
    return anchorGroups.takeError();

  StagePartition partition;
  llvm::DenseSet<Operation *> owned;
  for (size_t index = 0; index < structure.rootOperations.size();) {
    Operation *root = structure.rootOperations[index];
    if (!root || !owned.insert(root).second)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "StageBoundaryAnalysis received duplicate or null semantic root");

    const int64_t anchorGroup = (*anchorGroups)[index];
    StageCostModelKind kind = classifySemanticRoot(loops, root, memoryPatterns);
    // A split loop's shell owns only control and carried-state semantics;
    // classification must not reach into the body it no longer owns.  Keep a
    // real recurrence on the shell, while independent PR #2112 loops retain
    // their pipelined-loop kind.
    if (loops.shouldSplitLoopBodyIntoStages(root))
      kind = loopHasTrueCarriedDataDependency(loops, root)
                 ? StageCostModelKind::LoopCarriedRecurrence
                 : StageCostModelKind::IndependentPipelinedLoop;
    StageScheduleKind schedule = scheduleForSemanticRoot(root, kind);
    LogicalStage stage;
    stage.operations.push_back(root);
    stage.iterationCount = semanticRootIterationCount(loops, root);
    stage.localSimtMaterializable = anchorGroup >= 0;
    if (stage.localSimtMaterializable)
      stage.localSimtFactors = {1};

    size_t next = index + 1;
    while (next < structure.rootOperations.size()) {
      Operation *candidate = structure.rootOperations[next];
      const int64_t candidateAnchorGroup = (*anchorGroups)[next];
      const StageCostModelKind candidateKind =
          classifySemanticRoot(loops, candidate, memoryPatterns);
      const StageScheduleKind candidateSchedule =
          scheduleForSemanticRoot(candidate, candidateKind);
      const bool sameCompoundAnchor =
          anchorGroup >= 0 && candidateAnchorGroup == anchorGroup;
      // Debug/source locations are deliberately excluded from Stage ownership.
      // Fold heterogeneous supporting work into a dominant resource Stage only
      // when the IR itself proves a producer-consumer relationship.
      const bool mergeStructuralSupportingWork =
          (isSupportingSemanticKind(kind) ||
           isSupportingSemanticKind(candidateKind)) &&
          schedule == StageScheduleKind::StraightLine &&
          candidateSchedule == StageScheduleKind::StraightLine &&
          hasDataDependencyOnStage(loops, stage.operations, candidate);
      const bool sameSplitLoopRegion =
          getEnclosingSplitLoop(loops, stage.operations.back()) ==
          getEnclosingSplitLoop(loops, candidate);
      const bool mergePlainStage =
          anchorGroup < 0 && candidateAnchorGroup < 0 && sameSplitLoopRegion &&
          ((candidateKind == kind && candidateSchedule == schedule) ||
           mergeStructuralSupportingWork) &&
          !hasOrderedStageBoundary(stage.operations.back()) &&
          !hasOrderedStageBoundary(candidate);
      if (!sameCompoundAnchor && !mergePlainStage)
        break;
      if (!candidate || !owned.insert(candidate).second)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "StageBoundaryAnalysis overlaps semantic root ownership");
      stage.operations.push_back(candidate);
      stage.iterationCount = std::max(
          stage.iterationCount, semanticRootIterationCount(loops, candidate));
      if (semanticKindPriority(candidateKind) > semanticKindPriority(kind)) {
        kind = candidateKind;
        schedule = candidateSchedule;
      }
      ++next;
    }
    stage.costModelKind = kind;
    stage.scheduleKind = schedule;
    stage.id = makeStageId(partition.stages.size(), kind);
    partition.stages.push_back(std::move(stage));
    index = next;
  }
  partition.operationOwnershipComplete = true;
  partition.modeledOperationCount =
      static_cast<int64_t>(structure.rootOperations.size());
  if (!partition.stages.empty())
    partition.stages.front().workload.paysKernelSetup = true;

  attachExactAnchorOwnership(loops, partition, anchorPlan);
  deriveStageLiveValues(loops, partition);
  deriveLocalSimtScopeTraffic(partition, anchorPlan);
  return partition;
}

llvm::Expected<StagePartition> StageBoundaryAnalysis::analyze(
    const ProgramStructure &structure, const SimtAnchorPlan &anchorPlan,
    const StageMemoryPatternAnalysis *memoryPatterns) const {
  PartitionLoops loops;
  return analyzeStageBoundaries(loops, structure, anchorPlan, memoryPatterns);
}

static llvm::Error
analyzeStageFeatures(PartitionLoops &loops, StagePartition &partition,
                     const StageMemoryPatternAnalysis *memoryPatterns) {
  for (LogicalStage &stage : partition.stages) {
    StageModelFeatures &facts = stage.features;
    const double activeLaneRatio = facts.activeLaneRatio;
    const int64_t upperBoundLoopCount = facts.upperBoundLoopCount;
    const int64_t unknownTripCountLoopCount = facts.unknownTripCountLoopCount;
    facts = StageModelFeatures{};
    facts.activeLaneRatio = activeLaneRatio;
    facts.upperBoundLoopCount = upperBoundLoopCount;
    facts.unknownTripCountLoopCount = unknownTripCountLoopCount;
    llvm::DenseSet<Operation *> owned;
    for (Operation *root : stage.operations)
      collectOwnedOperationTree(loops, root, owned);
    bool hasMemory = false;
    bool hasContiguousMemory = false;
    bool hasPartialContinuousMemory = false;
    bool hasOtherIndirectMemory = false;
    for (Operation *root : stage.operations) {
      facts.insideAutoBlockifyV1Loop |= isInsideAutoBlockifyV1Loop(root);
      facts.isGridStrideLoopShell |= isGridStrideLoop(root);
      facts.insideGridStrideLoopBody |= isInsideGridStrideLoop(root);
    }
    for (Operation *operation : owned) {
      const llvm::StringRef name = operation->getName().getStringRef();
      if (name == "scf.for" || name == "scf.while") {
        facts.hasLoop = true;
        ++facts.loopBackedgeCount;
        if (!operation->hasAttr("ta.auto_blockify_v1.loop") &&
            operation->getNumRegions() > 0 &&
            !operation->getRegion(0).empty() &&
            !hasKnownAtMostOneIteration(operation, loops)) {
          Block &body = operation->getRegion(0).front();
          const unsigned firstCarriedArgument = name == "scf.for" ? 1 : 0;
          for (unsigned argumentIndex = firstCarriedArgument;
               argumentIndex < body.getNumArguments(); ++argumentIndex) {
            BlockArgument argument = body.getArgument(argumentIndex);
            if (argument.use_empty())
              continue;
            if (isPointerLikeType(argument.getType()) ||
                isAddressOnlyLoopValue(argument))
              facts.hasPointerInduction = true;
            else
              facts.hasLoopCarriedDataDependency = true;
          }
          if (name == "scf.for" && body.getNumArguments() > 0 &&
              isAddressOnlyLoopValue(body.getArgument(0)))
            facts.hasPointerInduction = true;
        }
      }
      if (name == "scf.if" || name == "cf.cond_br") {
        ++facts.conditionalBranchCount;
        ++facts.divergentBranchCount;
      }
      if (name.contains("barrier") || name.contains("sync"))
        ++facts.synchronizationCount;
      if (name == "tt.load" || name == "tt.store" || name == "tt.gather") {
        const bool scalarLoad = isScalarLoadOperation(operation);
        const bool scalarStore = isScalarStoreOperation(operation);
        if (!scalarLoad && !scalarStore) {
          hasMemory = true;
          const bool indirect =
              isIndirectMemoryOperation(operation, memoryPatterns) ||
              name == "tt.gather";
          facts.hasIndirectMemory |= indirect;
          hasContiguousMemory |= !indirect;
          if (indirect) {
            if (isMixedAxisMemory(operation, memoryPatterns))
              hasPartialContinuousMemory = true;
            else
              hasOtherIndirectMemory = true;
          }
        }
      }
      if (name.starts_with("tt.atomic")) {
        hasMemory = true;
        facts.hasAtomicMemory = true;
        facts.hasIndirectMemory |= isLoadedIndexDependentMemoryOp(operation);
        hasOtherIndirectMemory |= isLoadedIndexDependentMemoryOp(operation);
      }
      facts.hasReduction |=
          name == "tt.reduce" || name == "tt.scan" || name == "linalg.reduce";
      facts.hasPrefixScan |= name == "tt.scan";
      facts.hasDot |= isDotOperationName(name) || name.contains("matmul") ||
                      name.contains("mmad");
      facts.hasConversionPack |=
          name == "arith.extf" || name == "arith.truncf" ||
          name == "arith.fptosi" || name == "arith.fptoui" ||
          name == "arith.sitofp" || name == "arith.uitofp" ||
          name == "tt.fp_to_fp" || name.contains("convert") ||
          name.contains("pack") || name.contains("unpack");
    }
    facts.hasContiguousMemory = hasMemory && hasContiguousMemory;
    facts.hasPartialContinuousMemory =
        hasPartialContinuousMemory && !hasOtherIndirectMemory;
    if (!facts.isValid())
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Stage '%s' has invalid features",
                                     stage.id.c_str());
  }
  return llvm::Error::success();
}

llvm::Error StageFeatureAnalysis::analyze(
    StagePartition &partition,
    const StageMemoryPatternAnalysis *memoryPatterns) const {
  PartitionLoops loops;
  return analyzeStageFeatures(loops, partition, memoryPatterns);
}

llvm::Error StageKindClassifier::analyze(StagePartition &partition,
                                         int64_t tinyDotFlopsMax) const {
  if (!partition.operationOwnershipComplete)
    return llvm::Error::success();
  auto compatible = [](StageCostModelKind kind, const StageModelFeatures &facts,
                       const StageWorkload &workload) {
    switch (kind) {
    case StageCostModelKind::LoopCarriedRecurrence:
      return facts.hasLoopCarriedDataDependency;
    case StageCostModelKind::IndependentPipelinedLoop:
      return facts.hasLoop && !facts.hasLoopCarriedDataDependency;
    case StageCostModelKind::RowwiseReduction:
      return facts.hasReduction;
    case StageCostModelKind::PrefixScan:
      return facts.hasPrefixScan;
    case StageCostModelKind::CubeRoofline:
    case StageCostModelKind::TinyCubeRoofline:
      return facts.hasDot;
    case StageCostModelKind::IndirectScalarMemory:
      return facts.hasIndirectMemory;
    case StageCostModelKind::IndirectGatherMemory:
      return hasAllDAddressPattern(workload);
    case StageCostModelKind::PartialContinuousTileMemory:
      return facts.hasPartialContinuousMemory;
    case StageCostModelKind::AtomicMemory:
      return facts.hasAtomicMemory;
    case StageCostModelKind::ContinuousTileMemory:
    case StageCostModelKind::ContinuousTileStore:
    case StageCostModelKind::ContinuousShortLoad:
    case StageCostModelKind::CachePolicyStore:
      return facts.hasContiguousMemory;
    case StageCostModelKind::ConversionPack:
      return facts.hasConversionPack;
    case StageCostModelKind::ScalarLoad:
      return workload.scalarLoadCount > 0.0 && !facts.hasContiguousMemory;
    case StageCostModelKind::ScalarStore:
      return workload.scalarStoreCount > 0.0 && !facts.hasContiguousMemory;
    default:
      return true;
    }
  };
  for (LogicalStage &stage : partition.stages) {
    const StageModelFeatures &facts = stage.features;
    const bool autoBlockifyKind =
        stage.costModelKind == StageCostModelKind::AutoBlockifyDispatch ||
        stage.costModelKind == StageCostModelKind::AutoBlockifyLoop;
    const bool hasAlgorithmicPayload =
        stage.workload.loadBytes > 0.0 || stage.workload.storeBytes > 0.0 ||
        stage.workload.loadOperations > 0.0 ||
        stage.workload.storeOperations > 0.0 ||
        !stage.workload.atomicWorkloads.empty() ||
        stage.workload.reductionOperations > 0.0 ||
        stage.workload.dotOperations > 0.0 || stage.workload.dotFlops > 0.0 ||
        !stage.workload.operationCounts.empty() ||
        !stage.workload.prefixScanCounts.empty() ||
        stage.workload.scalarLoadCount > 0.0 ||
        stage.workload.scalarStoreCount > 0.0;
    // collectTopLevelSemanticRoots recursively exposes execute_region bodies.
    const bool autoBlockifyBody =
        (autoBlockifyKind || facts.insideAutoBlockifyV1Loop) &&
        hasAlgorithmicPayload;
    if (autoBlockifyKind && !autoBlockifyBody)
      continue;
    if (!autoBlockifyBody && facts.hasDot &&
        (facts.hasReduction || facts.hasIndirectMemory ||
         facts.hasAtomicMemory || facts.hasLoopCarriedDataDependency))
      return llvm::createStringError(
          std::errc::invalid_argument,
          "requires_split: Stage '%s' owns incompatible dominant structures",
          stage.id.c_str());

    auto derive = [&]() {
      if (facts.hasLoopCarriedDataDependency)
        return StageCostModelKind::LoopCarriedRecurrence;
      if (facts.hasPrefixScan)
        return StageCostModelKind::PrefixScan;
      if (facts.hasReduction)
        return StageCostModelKind::RowwiseReduction;
      if (facts.hasDot) {
        const int64_t tinyLimit = std::max<int64_t>(1, tinyDotFlopsMax);
        // `dotFlops` is the sum of all matrix instances in this Stage.
        const bool allMatricesTiny =
            !stage.workload.dotFlopCounts.empty()
                ? llvm::all_of(stage.workload.dotFlopCounts,
                               [&](const auto &entry) {
                                 return entry.first <= tinyLimit;
                               })
                : stage.workload.dotFlops * stage.iterationCount <=
                      static_cast<double>(tinyLimit);
        return allMatricesTiny ? StageCostModelKind::TinyCubeRoofline
                               : StageCostModelKind::CubeRoofline;
      }
      if (facts.hasLoop)
        return StageCostModelKind::IndependentPipelinedLoop;
      if (facts.hasAtomicMemory)
        return StageCostModelKind::AtomicMemory;
      if (facts.hasPartialContinuousMemory)
        return StageCostModelKind::PartialContinuousTileMemory;
      if (hasAllDAddressPattern(stage.workload))
        return StageCostModelKind::IndirectGatherMemory;
      if (facts.hasIndirectMemory)
        return StageCostModelKind::IndirectScalarMemory;
      if (facts.hasConversionPack)
        return StageCostModelKind::ConversionPack;
      if (stage.workload.scalarLoadCount > 0.0 && !facts.hasContiguousMemory)
        return StageCostModelKind::ScalarLoad;
      if (stage.workload.scalarStoreCount > 0.0 && !facts.hasContiguousMemory)
        return StageCostModelKind::ScalarStore;
      if (facts.hasContiguousMemory)
        return stage.workload.storeBytes > 0.0 &&
                       stage.workload.loadBytes == 0.0
                   ? StageCostModelKind::ContinuousTileStore
                   : StageCostModelKind::ContinuousTileMemory;
      if (llvm::any_of(stage.operations, operationTreeHasVectorCompute)) {
        // Predicate/cast/index models remain specialized. Ordinary tensor
        // arithmetic must not fall back to scalar_issue after partitioning.
        if (stage.costModelKind == StageCostModelKind::PredicateMask ||
            stage.costModelKind == StageCostModelKind::IndexGeneration)
          return stage.costModelKind;
        return StageCostModelKind::VectorIssue;
      }
      return StageCostModelKind::ScalarIssue;
    };
    const StageCostModelKind derived = derive();
    // Strong operation-graph semantics are authoritative.  Scalar
    // sub-kinds remain useful only when no dominant structure is present.
    if (semanticKindPriority(derived) > 0 ||
        !compatible(stage.costModelKind, facts, stage.workload))
      stage.costModelKind = derived;
    const bool tinyDotShapeValid = [&]() {
      if (stage.costModelKind != StageCostModelKind::TinyCubeRoofline)
        return true;
      const int64_t tinyLimit = std::max<int64_t>(1, tinyDotFlopsMax);
      if (!stage.workload.dotFlopCounts.empty())
        return llvm::all_of(
            stage.workload.dotFlopCounts,
            [&](const auto &entry) { return entry.first <= tinyLimit; });
      return stage.workload.dotFlops * stage.iterationCount <=
             static_cast<double>(tinyLimit);
    }();
    if (!compatible(stage.costModelKind, facts, stage.workload) ||
        !tinyDotShapeValid)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "Stage '%s' operation graph does not match StageCostModelKind '%s'",
          stage.id.c_str(),
          stringifyStageCostModel(stage.costModelKind).str().c_str());
    if (stage.costModelKind == StageCostModelKind::IndependentPipelinedLoop)
      stage.scheduleKind = StageScheduleKind::IndependentPipelined;
    else if (stage.costModelKind == StageCostModelKind::LoopCarriedRecurrence)
      stage.scheduleKind = StageScheduleKind::LoopCarriedSerial;
  }
  for (auto indexedStage : llvm::enumerate(partition.stages))
    indexedStage.value().id =
        makeStageId(indexedStage.index(), indexedStage.value().costModelKind);
  return llvm::Error::success();
}

static llvm::Error analyzeStageWorkload(
    PartitionLoops &loops, LogicalStage &stage, int64_t logicalProgramCountHint,
    const StageMemoryPatternAnalysis *memoryPatterns,
    const llvm::DenseSet<Operation *> *disallowedCubeTransposes = nullptr) {
  stage.reductionContributions.clear();
  ComplementaryLoadContext fullLoads, externalLoads;
  StageWorkload work;
  work.paysKernelSetup = stage.workload.paysKernelSetup;
  if (memoryPatterns)
    for (Operation *root : stage.operations)
      root->walk([&](Operation *operation) {
        const auto name = operation->getName().getStringRef();
        if (name != "tt.load" && name != "tt.store")
          return;
        if (const auto *summary = memoryPatterns->lookupSummary(operation)) {
          work.addressPatterns.push_back(*summary);
          work.addressPatterns.back().stageId = stage.id;
        }
      });
  // A split loop body inherits the source loop count even when the loop
  // itself belongs to another stage. The launch hint is available here.
  if (stage.iterationCount > 0 && logicalProgramCountHint > 0)
    for (Operation *root : stage.operations)
      stage.iterationCount = std::max(
          stage.iterationCount,
          semanticRootIterationCount(loops, root, logicalProgramCountHint));
  const int64_t loopCount = countAlgorithmLoops(stage);
  const int64_t fallbackLoopTripCount =
      loopCount > 0 ? std::max<int64_t>(1, stage.iterationCount / loopCount)
                    : 1;
  stage.features.upperBoundLoopCount = 0;
  stage.features.unknownTripCountLoopCount = 0;
  for (Operation *root : stage.operations)
    accumulateDynamicOperationTree(
        loops, root, work,
        semanticRootEntryMultiplicity(loops, root, logicalProgramCountHint),
        fallbackLoopTripCount, stage.features, logicalProgramCountHint, {},
        false, &stage.reductionContributions, memoryPatterns, &fullLoads,
        disallowedCubeTransposes);
  StageWorkload external;
  external.paysKernelSetup = work.paysKernelSetup;
  // Ordinary fitted reductions remove only pure combine work; their external
  // memory operations retain the same static address descriptions.
  external.addressPatterns = work.addressPatterns;
  auto ignoredFeatures = stage.features;
  for (Operation *root : stage.operations)
    accumulateDynamicOperationTree(
        loops, root, external,
        semanticRootEntryMultiplicity(loops, root, logicalProgramCountHint),
        fallbackLoopTripCount, ignoredFeatures, logicalProgramCountHint, {},
        true, nullptr, memoryPatterns, &externalLoads,
        disallowedCubeTransposes);
  external.scale(1.0 / std::max<int64_t>(1, stage.iterationCount));
  stage.reductionExternalWorkload = std::move(external);
  for (auto &contribution : stage.reductionContributions)
    contribution.scale(1.0 / std::max<int64_t>(1, stage.iterationCount));
  work.recomputeIssueElements();
  stage.workload = std::move(work);
  makePerIteration(stage);
  stage.features.activeLaneRatio = 1.0;
  for (const StageMemoryAccess &access : stage.workload.memoryAccesses)
    stage.features.activeLaneRatio =
        std::min(stage.features.activeLaneRatio, access.activeElementRatio);
  if (!stage.workload.isFiniteAndNonNegative())
    return llvm::createStringError(
        std::errc::invalid_argument,
        "Stage '%s' has invalid operation-derived workload", stage.id.c_str());
  return llvm::Error::success();
}

static llvm::Error
analyzeStageWorkloads(PartitionLoops &loops, StagePartition &partition,
                      int64_t logicalProgramCountHint,
                      const StageMemoryPatternAnalysis *memoryPatterns) {
  if (!partition.operationOwnershipComplete)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "StageWorkloadAnalysis requires complete operation ownership");
  for (LogicalStage &stage : partition.stages)
    if (llvm::Error error = analyzeStageWorkload(
            loops, stage, logicalProgramCountHint, memoryPatterns))
      return error;
  return llvm::Error::success();
}

llvm::Error StageWorkloadAnalysis::analyze(
    StagePartition &partition, int64_t logicalProgramCountHint,
    const StageMemoryPatternAnalysis *memoryPatterns) const {
  PartitionLoops loops;
  return analyzeStageWorkloads(loops, partition, logicalProgramCountHint,
                               memoryPatterns);
}

llvm::Error
StagePartitionVerifier::verify(const StagePartition &partition) const {
  if (partition.stages.empty())
    return llvm::createStringError(std::errc::invalid_argument,
                                   "StagePartition has no Stage");
  llvm::StringSet<> stageIds;
  llvm::DenseSet<Operation *> ownedOperations;
  llvm::DenseSet<unsigned> ownedAnchors;
  for (const LogicalStage &stage : partition.stages) {
    if (stage.id.empty() || !stageIds.insert(stage.id).second)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "StagePartition has duplicate Stage id");
    if (stage.iterationCount < 0)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Stage '%s' has invalid iteration count",
                                     stage.id.c_str());
    if (stage.localSimtMaterializable && partition.operationOwnershipComplete &&
        stage.operations.empty())
      return llvm::createStringError(
          std::errc::invalid_argument,
          "materializable Stage '%s' has no operation ownership",
          stage.id.c_str());
    if (stage.localSimtMaterializable && partition.operationOwnershipComplete &&
        stage.simtAnchorIndices.empty())
      return llvm::createStringError(
          std::errc::invalid_argument,
          "materializable Stage '%s' has no exact SIMT anchor ownership",
          stage.id.c_str());
    if (partition.operationOwnershipComplete)
      for (unsigned index : stage.simtAnchorIndices)
        if (!ownedAnchors.insert(index).second)
          return llvm::createStringError(
              std::errc::invalid_argument,
              "StagePartition SIMT anchor ownership overlaps");
    if (partition.operationOwnershipComplete)
      for (Operation *operation : stage.operations)
        if (!operation || !ownedOperations.insert(operation).second)
          return llvm::createStringError(
              std::errc::invalid_argument,
              "StagePartition operation ownership overlaps");
  }
  for (const LogicalStage &stage : partition.stages)
    for (const std::string &loopStage : stage.enclosingLoopStages)
      if (!stageIds.contains(loopStage))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Stage '%s' references an unknown enclosing loop Stage",
            stage.id.c_str());
  llvm::StringSet<> dependencyKeys;
  for (const StageDependency &dependency : partition.dependencies) {
    if (!dependency.isValid() ||
        (dependency.kind == StageDependencyKind::LoopCarriedData &&
         dependency.iterationDistance != 1) ||
        (!dependency.loopStage.empty() &&
         !stageIds.contains(dependency.loopStage)) ||
        !stageIds.contains(dependency.sourceStage) ||
        !stageIds.contains(dependency.targetStage))
      return llvm::createStringError(
          std::errc::invalid_argument,
          "StagePartition has an invalid loop-carried dependency");
    if (dependency.kind == StageDependencyKind::LoopCarriedData) {
      auto loop =
          llvm::find_if(partition.stages, [&](const LogicalStage &stage) {
            return stage.id == dependency.loopStage;
          });
      if (loop == partition.stages.end() ||
          !loop->features.hasLoopCarriedDataDependency)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Stage dependency loop shell has no recurrence feature");
      const auto belongsToLoop = [&](llvm::StringRef stageId) {
        auto owner =
            llvm::find_if(partition.stages, [&](const LogicalStage &stage) {
              return stage.id == stageId;
            });
        return owner != partition.stages.end() &&
               llvm::is_contained(owner->enclosingLoopStages,
                                  dependency.loopStage);
      };
      if (!belongsToLoop(dependency.sourceStage) ||
          !belongsToLoop(dependency.targetStage))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "loop-carried dependency endpoints are outside its loop Stage");
    }
    std::string key = (llvm::Twine(static_cast<unsigned>(dependency.kind)) +
                       ":" + dependency.loopStage + ":" +
                       dependency.sourceStage + ":" + dependency.targetStage +
                       ":" + llvm::Twine(dependency.carriedValueIndex) + ":" +
                       llvm::Twine(dependency.iterationDistance) + ":" +
                       dependency.carriedValueName)
                          .str();
    if (!dependencyKeys.insert(key).second)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "StagePartition has duplicate loop-carried dependencies");
  }
  if (partition.operationOwnershipComplete &&
      static_cast<int64_t>(ownedOperations.size()) !=
          partition.modeledOperationCount)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "StagePartition operation ownership is incomplete");
  if (!partition.operationOwnershipComplete)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "StagePartition requires complete TTIR operation ownership");
  return llvm::Error::success();
}

llvm::Error
StageModeLegalityAnalysis::analyze(StagePartition &partition,
                                   int64_t maximumSuperblockFactor,
                                   bool scopeSuperblockMaterializable,
                                   int64_t maximumScopeSuperblockFactor) const {
  const int64_t maximum = std::clamp<int64_t>(maximumSuperblockFactor, 1, 64);
  // Local and whole-kernel SuperBlock candidates consume the same SIMT warp
  // resources.
  const int64_t localMaximum =
      scopeSuperblockMaterializable
          ? std::min(maximum,
                     std::clamp<int64_t>(maximumScopeSuperblockFactor, 1, 64))
          : 1;
  for (LogicalStage &stage : partition.stages) {
    stage.simdLegal = true;
    stage.simtLegal = true;
    bool requiresFactorOneLocalSimt = false;
    for (Operation *root : stage.operations) {
      root->walk([&](Operation *operation) {
        // ascend.sort lowers through the SIMD-only native vsort template.
        if (operation->getName().getStringRef() == "ascend.sort")
          stage.simtLegal = false;
        if (operation->getName().getStringRef() == "tt.histogram")
          requiresFactorOneLocalSimt = true;
        if (operation->getName().getStringRef() != "tt.scan")
          return;
        // Judge the combine by the values returned from the region.
        if (classifyScanCombine(operation) == "other")
          stage.simdLegal = false;
      });
    }
    stage.legalSimtFactors = {1};
    // A pure-SIMT SuperBlock factor is a whole-kernel schedule, not a
    // recurrence-only annotation.
    for (int64_t factor = 2; factor <= maximum; factor *= 2)
      stage.legalSimtFactors.push_back(factor);
    if (stage.localSimtMaterializable) {
      // The ABI-v2 scope materializer batches complete logical programs around
      // this Stage.
      stage.localSimtFactors = {1};
      if (scopeSuperblockMaterializable && stage.localSuperblockMaterializable)
        for (int64_t factor = 2; factor <= localMaximum; factor *= 2)
          stage.localSimtFactors.push_back(factor);
    }
    if (requiresFactorOneLocalSimt && stage.localSimtMaterializable) {
      stage.localSuperblockMaterializable = false;
      stage.localSimtFactors = {1};
    }
    if (stage.localSimtMaterializable &&
        (stage.localSimtFactors.empty() ||
         llvm::any_of(stage.localSimtFactors, [&](int64_t factor) {
           return factor < 1 || factor > localMaximum ||
                  (factor & (factor - 1)) != 0;
         })))
      return llvm::createStringError(
          std::errc::invalid_argument,
          "local SIMT factors are invalid for Stage '%s'", stage.id.c_str());
  }
  return llvm::Error::success();
}

llvm::Error StageResourceLegalityAnalysis::applySimtUbCapacity(
    StagePartition &partition, int64_t usableUbBytes) const {
  if (usableUbBytes < 0)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "SIMT usable UB capacity must be nonnegative");
  if (usableUbBytes == 0)
    return llvm::Error::success();

  for (LogicalStage &stage : partition.stages) {
    stage.simtUsableUbBytes = usableUbBytes;
    stage.simtUbWorkingSetBytesPerProgram = 0;
    stage.simtFactorsRejectedByUb.clear();
    if (!stage.wholeSimtRegisterPressure)
      continue;
    const SimtRegisterPressure &facts = *stage.wholeSimtRegisterPressure;
    if (!facts.ttirMaximumWeakDotComponentGeometryKnown)
      continue;
    const int64_t m = facts.ttirMaximumWeakDotComponentM;
    const int64_t n = facts.ttirMaximumWeakDotComponentN;
    const int64_t k = facts.ttirMaximumWeakDotComponentK;
    const int64_t elementBits = facts.ttirMaximumWeakDotComponentElementBits;
    if (m <= 0 || n <= 0 || k <= 0 || elementBits <= 0)
      continue;

    // lhs[M,K], rhs[K,N] and accumulator[M,N] are simultaneously visible at a
    // dot in TTIR.
    const __int128 elements = static_cast<__int128>(m) * k +
                              static_cast<__int128>(k) * n +
                              static_cast<__int128>(m) * n;
    const __int128 elementBytes = (static_cast<__int128>(elementBits) + 7) / 8;
    const __int128 workingSet = elements * elementBytes;
    stage.simtUbWorkingSetBytesPerProgram =
        workingSet > std::numeric_limits<int64_t>::max()
            ? std::numeric_limits<int64_t>::max()
            : static_cast<int64_t>(workingSet);

    auto exceedsCapacity = [&](int64_t factor) {
      return factor <= 0 || workingSet * factor > usableUbBytes;
    };
    auto filter = [&](std::vector<int64_t> &factors) {
      llvm::erase_if(factors, [&](int64_t factor) {
        if (!exceedsCapacity(factor))
          return false;
        if (!llvm::is_contained(stage.simtFactorsRejectedByUb, factor))
          stage.simtFactorsRejectedByUb.push_back(factor);
        return true;
      });
    };
    filter(stage.legalSimtFactors);
    filter(stage.localSimtFactors);
    llvm::sort(stage.simtFactorsRejectedByUb);
    stage.simtLegal =
        !stage.legalSimtFactors.empty() ||
        (stage.localSimtMaterializable && !stage.localSimtFactors.empty());
  }
  return llvm::Error::success();
}

llvm::Expected<StagePartition>
StagePartitioner::partition(ModuleOp module, const SimtAnchorPlan &anchorPlan,
                            const StagePartitionerOptions &options) const {
  PartitionLoops loops;
  auto structure = analyzeProgramStructure(loops, module, anchorPlan);
  if (!structure)
    return structure.takeError();
  StageMemoryPatternAnalysis memoryPatterns(module);
  auto result =
      analyzeStageBoundaries(loops, *structure, anchorPlan, &memoryPatterns);
  if (!result)
    return result.takeError();
  if (llvm::Error error = analyzeStageWorkloads(
          loops, *result, options.logicalProgramCountHint, &memoryPatterns))
    return std::move(error);
  if (llvm::Error error = analyzeStageFeatures(loops, *result, &memoryPatterns))
    return std::move(error);
  if (llvm::Error error =
          StageKindClassifier().analyze(*result, options.tinyDotFlopsMax))
    return std::move(error);
  if (llvm::Error error = deriveStageLoopMembership(loops, *result))
    return std::move(error);
  if (llvm::Error error = deriveStageDependencies(loops, *result))
    return std::move(error);
  StageModeLegalityAnalysis legalityAnalysis;
  if (llvm::Error error =
          legalityAnalysis.analyze(*result, options.maximumSuperblockFactor,
                                   options.scopeSuperblockMaterializable,
                                   options.maximumScopeSuperblockFactor))
    return std::move(error);

  // Guard cross-stage Mixed routes per transpose: a SIMD transpose stays
  // Cube-absorbed only if every consuming `tt.dot` either lives in the same
  // Stage or lives in a SIMD-legal Stage that cannot be materialized locally
  // as SIMT. Re-evaluating only affected stages keeps `workload`,
  // `reductionExternalWorkload`, and `reductionContributions` synchronized.
  auto hasAbsorbedTranspose = [](const LogicalStage &stage) {
    auto anyIn = [](const StageWorkload &work) {
      return llvm::any_of(
          work.transposeWorkloads, [](const TransposeWorkload &tw) {
            return tw.directSimdCubeDotRhsOnly || tw.loopFixpipeGM;
          });
    };
    return anyIn(stage.workload) ||
           (stage.reductionExternalWorkload &&
            anyIn(*stage.reductionExternalWorkload)) ||
           llvm::any_of(stage.reductionContributions, anyIn);
  };
  if (llvm::any_of(result->stages, hasAbsorbedTranspose)) {
    llvm::DenseMap<Operation *, const LogicalStage *> directRootToStage;
    for (const LogicalStage &stage : result->stages)
      for (Operation *root : stage.operations)
        if (root)
          directRootToStage[root] = &stage;
    auto lookupStage = [&](Operation *op) -> const LogicalStage * {
      for (Operation *cur = op; cur; cur = cur->getParentOp())
        if (auto it = directRootToStage.find(cur);
            it != directRootToStage.end())
          return it->second;
      return nullptr;
    };
    for (LogicalStage &stage : result->stages) {
      if (!hasAbsorbedTranspose(stage))
        continue;
      llvm::DenseSet<Operation *> disallowedCubeTransposes;
      for (Operation *root : stage.operations) {
        if (!root)
          continue;
        root->walk([&](Operation *op) {
          if (lookupStage(op) != &stage)
            return;
          if (op->getName().getStringRef() != "tt.trans" ||
              op->getNumOperands() == 0 || op->getNumResults() != 1)
            return;
          auto input = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
          auto orderAttr = op->getAttrOfType<DenseI32ArrayAttr>("order");
          if (input && orderAttr && input.hasStaticShape() &&
              input.getRank() == 2 &&
              orderAttr.asArrayRef() == llvm::ArrayRef<int32_t>({1, 0}) &&
              isDirectFixpipeStore(op, input)) {
            for (auto *partner : {op->getOperand(0).getDefiningOp(),
                                  *op->getResult(0).getUsers().begin()}) {
              auto *other = lookupStage(partner);
              if (!other ||
                  (other != &stage &&
                   (!other->simdLegal || other->localSimtMaterializable)))
                disallowedCubeTransposes.insert(op);
            }
            return;
          }
          if (!input || !orderAttr ||
              !isDirectSimdCubeDotRhsTranspose(op, input,
                                               orderAttr.asArrayRef()))
            return;
          for (OpOperand &use : op->getResult(0).getUses()) {
            const LogicalStage *consumerStage = lookupStage(use.getOwner());
            if (!consumerStage || (consumerStage != &stage &&
                                   (!consumerStage->simdLegal ||
                                    consumerStage->localSimtMaterializable))) {
              disallowedCubeTransposes.insert(op);
              return;
            }
          }
        });
      }
      if (!disallowedCubeTransposes.empty()) {
        if (llvm::Error error = analyzeStageWorkload(
                loops, stage, options.logicalProgramCountHint, &memoryPatterns,
                &disallowedCubeTransposes))
          return std::move(error);
      }
    }
  }

  if (llvm::Error error = StagePartitionVerifier().verify(*result))
    return std::move(error);
  return std::move(*result);
}
