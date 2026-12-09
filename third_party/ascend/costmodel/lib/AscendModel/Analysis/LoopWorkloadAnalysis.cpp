//===- LoopWorkloadAnalysis.cpp - Describe runtime loop work
//----------------===//
#include "AscendModel/Analysis/LoopWorkloadAnalysis.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <limits>
#include <map>

using namespace mlir;
using namespace mlir::ascend;
namespace {
using Json = llvm::json::Value;
using Object = llvm::json::Object;
using Array = llvm::json::Array;

static std::string location(Operation *op) {
  std::string text;
  llvm::raw_string_ostream os(text);
  op->getLoc().print(os);
  return text;
}

static unsigned bits(Type type) {
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth();
  if (isa<IndexType, triton::PointerType>(type))
    return 64;
  return 0;
}

static std::optional<int64_t> foldScalar(const Json &expr);

static bool readOnlyPointer(Value value, llvm::DenseSet<Value> &seen) {
  if (!seen.insert(value).second) return true;
  if (seen.size() > 4096) return false;
  for (OpOperand &use : value.getUses()) {
    auto *user = use.getOwner();
    auto name = user->getName().getStringRef();
    if (name == "tt.load" && use.getOperandNumber() == 0) continue;
    if (use.getOperandNumber() != 0 || user->getNumResults() != 1 ||
        (name != "tt.addptr" && name != "tt.splat" && name != "tt.broadcast" &&
         name != "tt.expand_dims" && name != "tt.reshape")) return false;
    if (!readOnlyPointer(user->getResult(0), seen)) return false;
  }
  return true;
}

static Json constant(int64_t value, unsigned width = 1) {
  return Object{{"op", "const"}, {"bits", width}, {"value", value}};
}

static Json node(llvm::StringRef op, unsigned width, Array args) {
  return Object{{"op", op.str()}, {"bits", width}, {"args", std::move(args)}};
}

static std::optional<int64_t> constantValue(const Json &expr) {
  auto *object = expr.getAsObject();
  if (object && object->getString("op") == "const")
    return object->getInteger("value");
  return std::nullopt;
}

static std::optional<int64_t> launchBoundInteger(Value value) {
  auto argument = dyn_cast<BlockArgument>(value);
  if (!argument || !isa<IntegerType, IndexType>(value.getType()))
    return std::nullopt;
  auto function =
      dyn_cast_or_null<FunctionOpInterface>(argument.getOwner()->getParentOp());
  if (!function || argument.getOwner() != &function.getFunctionBody().front())
    return std::nullopt;
  auto attr = function.getArgAttrOfType<IntegerAttr>(
      argument.getArgNumber(), "ascend.costmodel.runtime_value");
  const unsigned width = bits(value.getType());
  if (!attr || width == 0 || width > 64 || !attr.getValue().isSignedIntN(width))
    return std::nullopt;
  return attr.getValue().sextOrTrunc(64).getSExtValue();
}

static std::optional<int64_t> integerConstant(Value value) {
  if (auto bound = launchBoundInteger(value))
    return bound;
  Operation *definition = value.getDefiningOp();
  if (!definition || definition->getName().getStringRef() != "arith.constant")
    return std::nullopt;
  auto attr = definition->getAttrOfType<IntegerAttr>("value");
  if (!attr || attr.getValue().getBitWidth() > 64)
    return std::nullopt;
  return attr.getValue().getSExtValue();
}

// A signed minimum supplies a proven upper bound even when its other operand
// is runtime-dependent.
static std::optional<int64_t> signedUpperBound(Value value,
                                               unsigned depth = 0) {
  if (auto constant = integerConstant(value))
    return constant;
  Operation *definition = value.getDefiningOp();
  if (!definition || depth >= 16)
    return std::nullopt;
  auto op = definition->getName().getStringRef();
  if (op == "tt.splat") return signedUpperBound(definition->getOperand(0), depth + 1);
  if (op == "arith.constant") {
    auto dense = definition->getAttrOfType<DenseIntElementsAttr>("value");
    if (dense && dense.isSplat() && dense.getElementType().getIntOrFloatBitWidth() <= 64)
      return dense.getSplatValue<APInt>().getSExtValue();
  }
  if (op == "tt.reduce" && definition->getNumOperands() == 1 &&
      definition->getNumRegions() == 1 && definition->getRegion(0).hasOneBlock()) {
    auto &block = definition->getRegion(0).front();
    if (std::distance(block.begin(), block.end()) == 2 && block.getNumArguments() == 2 &&
        block.front().getName().getStringRef() == "arith.maxsi" &&
        block.front().getOperand(0) == block.getArgument(0) &&
        block.front().getOperand(1) == block.getArgument(1) &&
        block.getTerminator()->getOperand(0) == block.front().getResult(0))
      return signedUpperBound(definition->getOperand(0), depth + 1);
  }
  if (definition->getNumOperands() != 2) return std::nullopt;
  if (op == "arith.addi" || op == "arith.divsi" || op == "arith.ceildivsi") {
    auto c = integerConstant(definition->getOperand(1));
    auto bound = signedUpperBound(definition->getOperand(0), depth + 1);
    if (!c || !bound || *c <= 0) return std::nullopt;
    if (op == "arith.addi") {
      unsigned width = bits(value.getType());
      if (!width || width > 64) return std::nullopt;
      int64_t limit = llvm::APInt::getSignedMaxValue(width).getSExtValue();
      if (*bound > limit - *c) return std::nullopt;
      return *bound + *c;
    }
    return *bound / *c + (op == "arith.ceildivsi" && *bound % *c > 0);
  }
  if (op != "arith.minsi") return std::nullopt;
  auto left = signedUpperBound(definition->getOperand(0), depth + 1);
  auto right = signedUpperBound(definition->getOperand(1), depth + 1);
  if (left && right)
    return std::min(*left, *right);
  return left ? left : right;
}

static Operation *stripIntegerCastDefinition(Value value) {
  Operation *definition = value.getDefiningOp();
  for (unsigned depth = 0; definition && depth < 8; ++depth) {
    const llvm::StringRef name = definition->getName().getStringRef();
    if ((name == "arith.index_cast" || name == "arith.extsi" ||
         name == "arith.extui" || name == "arith.trunci") &&
        definition->getNumOperands() == 1) {
      definition = definition->getOperand(0).getDefiningOp();
      continue;
    }
    break;
  }
  return definition;
}

static bool dependsOnProgramQuery(Value value, llvm::StringRef query,
                                  unsigned depth = 0) {
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    Operation *parent = argument.getOwner()->getParentOp();
    if (parent && parent->getName().getStringRef() == "scf.for" &&
        argument.getArgNumber() == 0 && parent->getNumOperands() >= 1 &&
        depth < 8)
      return dependsOnProgramQuery(parent->getOperand(0), query, depth + 1);
    return false;
  }
  Operation *definition = stripIntegerCastDefinition(value);
  if (!definition || depth >= 8)
    return false;
  if (definition->getName().getStringRef() == query)
    return true;
  const llvm::StringRef name = definition->getName().getStringRef();
  if (name != "arith.remsi" && name != "arith.remui" && name != "arith.addi" &&
      name != "arith.subi" && name != "arith.muli" && name != "arith.divsi" &&
      name != "arith.divui" && name != "arith.ceildivsi" &&
      name != "arith.ceildivui" && name != "arith.minsi" &&
      name != "arith.minui" && name != "arith.maxsi" && name != "arith.maxui")
    return false;
  return llvm::any_of(definition->getOperands(), [&](Value operand) {
    return dependsOnProgramQuery(operand, query, depth + 1);
  });
}

static std::optional<int64_t>
gridStrideTripCount(Operation *loop, int64_t logicalProgramCountHint) {
  if (!loop || loop->getName().getStringRef() != "scf.for" ||
      loop->getNumOperands() < 3 || logicalProgramCountHint <= 0)
    return std::nullopt;
  const auto upper = integerConstant(loop->getOperand(1));
  if (!upper)
    return std::nullopt;
  if (*upper <= 0)
    return int64_t{0};
  if (!dependsOnProgramQuery(loop->getOperand(0), "tt.get_program_id") ||
      !dependsOnProgramQuery(loop->getOperand(2), "tt.get_num_programs"))
    return std::nullopt;
  const uint64_t extent = static_cast<uint64_t>(*upper);
  const uint64_t programs = static_cast<uint64_t>(logicalProgramCountHint);
  return static_cast<int64_t>(extent / programs + (extent % programs != 0));
}

static std::optional<int64_t> tripCountFromBounds(int64_t lower, int64_t upper,
                                                  int64_t step) {
  if (step <= 0)
    return std::nullopt;
  const __int128 distance = static_cast<__int128>(upper) - lower;
  const __int128 count = distance <= 0 ? 0 : (distance + step - 1) / step;
  if (count > std::numeric_limits<int64_t>::max())
    return std::nullopt;
  return static_cast<int64_t>(count);
}

// Short circuiting is essential: conditions can themselves load metadata.
static Json conjunction(Json lhs, Json rhs) {
  if (auto value = constantValue(lhs))
    return *value ? std::move(rhs) : constant(0);
  return node("select", 1, Array{std::move(lhs), std::move(rhs), constant(0)});
}

class Extractor {
public:
  bool supported = true;
  bool readsDevice = false;
  bool usesLaunchBounds = false;
  Array limitations;
  Array memoryReads;
  llvm::DenseSet<unsigned> arguments;

  Json unknown(llvm::StringRef reason, unsigned width = 0) {
    supported = false;
    if (seenLimitations.insert(reason).second)
      limitations.push_back(reason.str());
    return Object{{"op", "unknown"}, {"bits", width}, {"reason", reason.str()}};
  }

  Json expression(Value value) {
    Type element = value.getType();
    if (lane)
      if (auto tensor = dyn_cast<RankedTensorType>(element))
        element = tensor.getElementType();
    unsigned width = bits(element);
    if (remainingValueVisits == 0 || valueDepth >= 64)
      return unknown("expression expansion exceeds visit/depth limit", width);
    --remainingValueVisits;
    ++valueDepth;
    auto restoreDepth = llvm::make_scope_exit([&] { --valueDepth; });
    if (!width || width > 64)
      return unknown("non-scalar or unsupported integer width", width);
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      Operation *owner = arg.getOwner()->getParentOp();
      auto name = owner->getName().getStringRef();
      if ((name != "tt.func" && name != "func.func") ||
          arg.getOwner() != &arg.getOwner()->getParent()->front())
        return unknown(
            "non-entry block argument or loop-carried/induction value", width);
      arguments.insert(arg.getArgNumber());
      if (auto bound = launchBoundInteger(value)) {
        usesLaunchBounds = true;
        return Object{{"op", "const"},
                      {"bits", width},
                      {"value", *bound},
                      {"source", "launch_scalar_binding"},
                      {"argument_index", arg.getArgNumber()}};
      }
      Object result{{"op", "arg"},
                    {"bits", width},
                    {"index", arg.getArgNumber()},
                    {"arg_type", "integer"}};
      if (auto ptr = dyn_cast<triton::PointerType>(value.getType())) {
        result["arg_type"] = "pointer";
        result["element_bits"] = bits(ptr.getPointeeType());
      }
      return result;
    }
    Operation *op = value.getDefiningOp();
    if (!op || !activeValues.insert(value).second)
      return unknown("cyclic value expression", width);
    Json result = operationExpression(op, width);
    activeValues.erase(value);
    return result;
  }

  Json entryGuard(Operation *target) {
    SmallVector<Operation *> ancestors;
    for (Operation *op = target; op; op = op->getParentOp()) {
      ancestors.push_back(op);
      auto name = op->getName().getStringRef();
      if (name == "tt.func" || name == "func.func")
        break;
    }
    Json guard = constant(1);
    for (Operation *op : llvm::reverse(ancestors)) {
      auto name = op->getName().getStringRef();
      if (name == "tt.func" || name == "func.func")
        continue;
      Operation *parent = op->getParentOp();
      if (parent && parent->getName().getStringRef() == "scf.if") {
        Json cond = expression(parent->getOperand(0));
        if (op->getParentRegion() == &parent->getRegion(1))
          cond = node("select", 1,
                      Array{std::move(cond), constant(0), constant(1)});
        guard = conjunction(std::move(guard), std::move(cond));
      } else if (parent) {
        auto parentName = parent->getName().getStringRef();
        if (parentName != "tt.func" && parentName != "func.func" &&
            parentName != "scf.for")
          guard = conjunction(std::move(guard),
                              unknown("unsupported enclosing region control"));
      }
      llvm::DenseSet<Block *> activeBlocks;
      unsigned budget = 256;
      guard = conjunction(std::move(guard),
                          blockGuard(op->getBlock(), activeBlocks, budget));
    }
    return guard;
  }

private:
  llvm::StringSet<> seenLimitations;
  llvm::DenseSet<Value> activeValues;
  llvm::DenseSet<Operation *> recordedLoads;
  std::optional<int64_t> lane;
  unsigned remainingValueVisits = 4096;
  unsigned valueDepth = 0;

  Json operationExpression(Operation *op, unsigned width) {
    auto name = op->getName().getStringRef();
    if (name == "tt.reduce" && !lane && op->getNumOperands() == 1 &&
        op->getNumRegions() == 1 && op->getRegion(0).hasOneBlock()) {
      auto tensor = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto &block = op->getRegion(0).front();
      if (!tensor || tensor.getRank() != 1 || tensor.getDimSize(0) < 1 ||
          tensor.getDimSize(0) > 32 || block.getNumArguments() != 2 ||
          std::distance(block.begin(), block.end()) != 2)
        return unknown("unsupported reduction shape", width);
      auto &combine = block.front();
      auto *term = block.getTerminator();
      if (combine.getName().getStringRef() != "arith.maxsi" ||
          combine.getOperand(0) != block.getArgument(0) ||
          combine.getOperand(1) != block.getArgument(1) ||
          term->getNumOperands() != 1 || term->getOperand(0) != combine.getResult(0))
        return unknown("unsupported reduction combiner", width);
      auto resetLane = llvm::make_scope_exit([&]{ lane.reset(); });
      lane = 0;
      Json result = expression(op->getOperand(0));
      for (int64_t i = 1; i < tensor.getDimSize(0); ++i) {
        lane = i;
        result = node("arith.maxsi", width, Array{std::move(result), expression(op->getOperand(0))});
      }
      return result;
    }
    if (lane && name == "tt.splat") return expression(op->getOperand(0));
    if (lane && name == "tt.make_range") {
      if (auto start = op->getAttrOfType<IntegerAttr>("start"))
        return constant(start.getInt() + *lane, width);
    }
    if (name == "arith.constant") {
      if (lane)
        if (auto dense = op->getAttrOfType<DenseIntElementsAttr>("value"))
          if (dense.isSplat())
            return constant(dense.getSplatValue<APInt>().getSExtValue(), width);
      auto attr = op->getAttrOfType<IntegerAttr>("value");
      if (attr && attr.getValue().getBitWidth() <= 64)
        return constant(attr.getValue().getSExtValue(), width);
      return unknown("unsupported constant", width);
    }
    if (name == "tt.get_program_id") {
      auto axis = op->getAttrOfType<IntegerAttr>("axis");
      if (axis && axis.getInt() >= 0 && axis.getInt() <= 2)
        return Object{{"op", "pid"}, {"bits", width}, {"axis", axis.getInt()}};
      return unknown("unsupported program-id axis", width);
    }
    if (auto flags = op->getAttr("overflowFlags")) {
      std::string text;
      llvm::raw_string_ostream os(text);
      os << flags;
      if (!llvm::StringRef(text).contains("none"))
        return unknown("overflow flags require poison proof", width);
    }
    if (name == "tt.load") {
      auto isVolatile = op->getAttrOfType<BoolAttr>("isVolatile");
      Type resultType = op->getResult(0).getType();
      bool maskedLane = lane && isa<RankedTensorType>(resultType) && op->getNumOperands() == 3;
      if (lane && isa<RankedTensorType>(resultType))
        resultType = cast<RankedTensorType>(resultType).getElementType();
      if ((isVolatile && isVolatile.getValue()) || op->hasAttr("volatile") ||
          (op->getNumOperands() != 1 && !maskedLane) ||
          !isa<IntegerType, IndexType>(resultType))
        return unknown("masked, volatile or non-integer load", width);
      readsDevice = true;
      Json address = expression(op->getOperand(0));
      if (recordedLoads.insert(op).second)
        memoryReads.push_back(Object{{"source_location", location(op)},
                                     {"address", address},
                                     {"element_bits", width},
                                     {"requires_readonly_snapshot", true}});
      Json read = node("load", width, Array{std::move(address)});
      if (maskedLane)
        return node("select", width, Array{expression(op->getOperand(1)), std::move(read),
                                           expression(op->getOperand(2))});
      return read;
    }
    if (name == "tt.addptr") {
      Array args;
      for (Value operand : op->getOperands())
        args.push_back(expression(operand));
      Type type = op->getResult(0).getType();
      if (lane && isa<RankedTensorType>(type)) type = cast<RankedTensorType>(type).getElementType();
      auto ptr = dyn_cast<triton::PointerType>(type);
      if (!ptr || args.size() != 2)
        return unknown("unsupported pointer arithmetic", width);
      return Object{{"op", "addptr"},
                    {"bits", width},
                    {"args", std::move(args)},
                    {"element_bits", bits(ptr.getPointeeType())}};
    }
    if (name == "arith.cmpi") {
      auto cmp = dyn_cast<arith::CmpIOp>(op);
      if (!cmp)
        return unknown("invalid integer comparison", width);
      return Object{
          {"op", "cmpi"},
          {"bits", width},
          {"predicate",
           arith::stringifyCmpIPredicate(cmp.getPredicate()).str()},
          {"args", Array{expression(cmp.getLhs()), expression(cmp.getRhs())}}};
    }
    static const llvm::StringSet<> supportedOps{
        "arith.addi",      "arith.subi",       "arith.muli",
        "arith.minsi",     "arith.maxsi",      "arith.minui",
        "arith.maxui",     "arith.divsi",      "arith.divui",
        "arith.ceildivsi", "arith.ceildivui",  "arith.remsi",
        "arith.remui",     "arith.extsi",      "arith.extui",
        "arith.trunci",    "arith.index_cast", "arith.index_castui",
        "arith.andi",      "arith.ori",        "arith.xori",
        "arith.select"};
    if (!supportedOps.contains(name))
      return unknown((llvm::Twine("unsupported operation: ") + name).str(),
                     width);
    Array args;
    for (Value operand : op->getOperands())
      args.push_back(expression(operand));
    return node(name == "arith.select" ? "select" : name, width,
                std::move(args));
  }

  Json blockGuard(Block *block, llvm::DenseSet<Block *> &active,
                  unsigned &budget) {
    if (block == &block->getParent()->front())
      return constant(1);
    if (budget == 0 || !active.insert(block).second)
      return unknown("cyclic or excessive control-flow paths");
    --budget;
    Json result = constant(0);
    for (Block *pred : block->getPredecessors()) {
      Operation *term = pred->getTerminator();
      Json path = blockGuard(pred, active, budget);
      auto name = term->getName().getStringRef();
      if (name == "cf.cond_br" && term->getNumSuccessors() == 2) {
        // Both successors may name the same block: the condition is irrelevant.
        if (term->getSuccessor(0) != term->getSuccessor(1)) {
          Json cond = expression(term->getOperand(0));
          if (term->getSuccessor(1) == block)
            cond = node("select", 1,
                        Array{std::move(cond), constant(0), constant(1)});
          path = conjunction(std::move(path), std::move(cond));
        }
      } else if (name != "cf.br") {
        path =
            conjunction(std::move(path), unknown("unsupported CFG terminator"));
      }
      result = node("select", 1,
                    Array{std::move(result), constant(1), std::move(path)});
    }
    active.erase(block);
    return result;
  }
};

} // namespace

LoopTripCountInfo mlir::ascend::analyzeLoopTripCount(
    Operation *loop, int64_t logicalProgramCountHint, llvm::StringRef loopId) {
  LoopTripCountInfo info;
  info.loopId = loopId.str();
  info.operation = loop;
  if (!loop) {
    info.workloadUsesFallback = true;
    info.description = Object{{"loop_id", info.loopId},
                              {"operation", "invalid"},
                              {"supported", false},
                              {"workload_count_kind", "fallback"}};
    return info;
  }

  const llvm::StringRef name = loop->getName().getStringRef();
  Extractor extractor;
  Json guard = extractor.entryGuard(loop);
  Json lower = nullptr, upper = nullptr, step = nullptr, trip = nullptr;
  if (name == "scf.for" && !loop->hasAttr("unsignedCmp") &&
      loop->getNumOperands() >= 3) {
    const auto lowerConstant = integerConstant(loop->getOperand(0));
    const auto upperConstant = integerConstant(loop->getOperand(1));
    const auto stepConstant = integerConstant(loop->getOperand(2));
    lower = extractor.expression(loop->getOperand(0));
    upper = extractor.expression(loop->getOperand(1));
    step = extractor.expression(loop->getOperand(2));
    // Only launch-derived scalar expressions are new exact workload facts.
    // A dynamic guard is still conditional and cannot establish a zero trip.
    if (extractor.usesLaunchBounds) {
      auto lo = foldScalar(lower), hi = foldScalar(upper);
      auto stride = foldScalar(step), enabled = foldScalar(guard);
      if (enabled && !*enabled)
        info.constantTripCount = 0;
      else if (enabled && lo && hi && stride)
        info.constantTripCount = tripCountFromBounds(*lo, *hi, *stride);
    }
    if (!info.constantTripCount && lowerConstant && upperConstant && stepConstant)
      info.constantTripCount =
          tripCountFromBounds(*lowerConstant, *upperConstant, *stepConstant);
    if (!info.constantTripCount) {
      const auto upperBound = signedUpperBound(loop->getOperand(1));
      if (lowerConstant && upperBound && stepConstant)
        info.upperBoundTripCount =
            tripCountFromBounds(*lowerConstant, *upperBound, *stepConstant);
    }
    info.gridStrideTripCount =
        gridStrideTripCount(loop, logicalProgramCountHint);
    trip = node("trip_count", 64, Array{lower, upper, step});
    if (stepConstant && *stepConstant <= 0)
      trip = extractor.unknown("non-positive loop step", 64);
  } else {
    if (name == "scf.for" && loop->hasAttr("unsignedCmp") &&
        loop->getNumOperands() >= 3) {
      lower = extractor.expression(loop->getOperand(0));
      upper = extractor.expression(loop->getOperand(1));
      step = extractor.expression(loop->getOperand(2));
      const auto lowerConstant = integerConstant(loop->getOperand(0));
      const auto upperConstant = integerConstant(loop->getOperand(1));
      const auto stepConstant = integerConstant(loop->getOperand(2));
      if (lowerConstant && upperConstant && stepConstant &&
          *lowerConstant >= 0 && *upperConstant >= 0)
        info.constantTripCount =
            tripCountFromBounds(*lowerConstant, *upperConstant, *stepConstant);
    }
    trip =
        extractor.unknown("while or unsigned loop trip count unsupported", 64);
  }

  // Keep exact launch facts distinct from compile-time constants. The AST
  // retains their provenance and the original argument dependency.
  if (extractor.usesLaunchBounds) {
    info.launchBoundTripCount = info.constantTripCount;
    info.constantTripCount.reset();
  }
  llvm::StringRef workloadKind = "fallback";
  if (info.constantTripCount) {
    info.workloadTripCount = *info.constantTripCount;
    workloadKind = "exact_constant";
  } else if (info.launchBoundTripCount) {
    info.workloadTripCount = *info.launchBoundTripCount;
    workloadKind = "exact_launch_bound";
  } else if (info.upperBoundTripCount) {
    info.workloadTripCount = *info.upperBoundTripCount;
    info.workloadUsesUpperBound = info.workloadTripCount != 0;
    workloadKind = "proven_upper_bound";
  } else if (info.gridStrideTripCount) {
    info.workloadTripCount = *info.gridStrideTripCount;
    workloadKind = "grid_stride_hint";
  } else {
    info.workloadUsesFallback = true;
  }

  Array enclosing;
  for (Operation *parent = loop->getParentOp(); parent;
       parent = parent->getParentOp()) {
    auto parentName = parent->getName().getStringRef();
    if (parentName == "scf.for" || parentName == "scf.while")
      enclosing.push_back(Object{{"operation", parentName.str()},
                                 {"source_location", location(parent)}});
  }
  Array readonlyArgs;
  if (auto fn = loop->getParentOfType<FunctionOpInterface>()) {
    for (unsigned index : extractor.arguments) {
      auto v = fn.getFunctionBody().front().getArgument(index);
      llvm::DenseSet<Value> seen;
      if (isa<triton::PointerType>(v.getType()) && readOnlyPointer(v, seen))
        readonlyArgs.push_back(index);
    }
  }
  Array arguments;
  SmallVector<unsigned> ordered(extractor.arguments.begin(),
                                extractor.arguments.end());
  llvm::sort(ordered);
  for (unsigned arg : ordered)
    arguments.push_back(arg);
  info.supported = extractor.supported;
  Json effectiveTrip = node("select", 64, Array{guard, trip, constant(0, 64)});
  info.description = Object{
      {"loop_id", info.loopId},
      {"operation", name.str()},
      {"source_location", location(loop)},
      {"lower", std::move(lower)},
      {"upper", std::move(upper)},
      {"step", std::move(step)},
      {"entry_guard", std::move(guard)},
      {"trip_count", std::move(trip)},
      {"effective_trip_count", std::move(effectiveTrip)},
      {"supported", info.supported},
      {"requires_device_values", extractor.readsDevice},
      {"requires_readonly_snapshot", extractor.readsDevice},
      {"argument_dependencies", std::move(arguments)},
      {"readonly_arguments", std::move(readonlyArgs)},
      {"memory_reads", std::move(extractor.memoryReads)},
      {"enclosing_loops", std::move(enclosing)},
      {"count_scope", "per_loop_invocation_per_program"},
      {"constant_trip_count",
       info.constantTripCount ? Json(*info.constantTripCount) : Json(nullptr)},
      {"launch_bound_trip_count", info.launchBoundTripCount
                                      ? Json(*info.launchBoundTripCount)
                                      : Json(nullptr)},
      {"upper_bound_trip_count", info.upperBoundTripCount
                                     ? Json(*info.upperBoundTripCount)
                                     : Json(nullptr)},
      {"grid_stride_trip_count", info.gridStrideTripCount
                                     ? Json(*info.gridStrideTripCount)
                                     : Json(nullptr)},
      {"workload_trip_count", info.workloadTripCount},
      {"workload_count_kind", workloadKind.str()},
      {"limitations", std::move(extractor.limitations)}};
  return info;
}

std::vector<LoopTripCountInfo>
mlir::ascend::analyzeLoopTripCountInfos(ModuleOp module,
                                        int64_t logicalProgramCountHint) {
  std::vector<LoopTripCountInfo> result;
  module.walk<WalkOrder::PreOrder>([&](Operation *function) {
    auto functionName = function->getName().getStringRef();
    if (functionName != "tt.func" && functionName != "func.func")
      return;
    auto symbol = function->getAttrOfType<StringAttr>("sym_name");
    if (!symbol)
      return;
    unsigned index = 0;
    function->walk<WalkOrder::PreOrder>([&](Operation *loop) {
      auto name = loop->getName().getStringRef();
      if ((name != "scf.for" && name != "scf.while") ||
          loop->hasAttr("ta.auto_blockify_v1.loop"))
        return;
      const std::string loopId =
          (llvm::Twine(symbol.getValue()) + "/loop" + llvm::Twine(index++))
              .str();
      result.push_back(
          analyzeLoopTripCount(loop, logicalProgramCountHint, loopId));
    });
  });
  return result;
}

namespace {
using llvm::APInt;
using Snapshot = llvm::DenseMap<unsigned, SmallVector<int64_t>>;
using Program = std::array<int64_t, 3>;

class ReadonlyWorkloadEvaluator {
public:
  ReadonlyWorkloadEvaluator(const Snapshot &snapshot, const Program &pid,
                            unsigned &remaining)
      : snapshot(snapshot), pid(pid), remaining(remaining) {}

  std::optional<APInt> integer(const Json &node, unsigned depth = 0) {
    if (remaining == 0 || depth >= 64)
      return std::nullopt;
    --remaining;
    const auto *expression = node.getAsObject();
    if (!expression)
      return std::nullopt;
    auto op = expression->getString("op");
    auto width = expression->getInteger("bits");
    if (!op || !width || *width < 1 || *width > 64)
      return std::nullopt;
    unsigned bits = *width;
    if (*op == "const")
      if (auto value = expression->getInteger("value"))
        return APInt(64, *value, true).sextOrTrunc(bits);
    if (*op == "pid") {
      auto axis = expression->getInteger("axis");
      if (axis && *axis >= 0 && *axis < 3)
        return APInt(bits, pid[*axis]);
      return std::nullopt;
    }
    const auto *operands = expression->getArray("args");
    if (!operands || operands->empty())
      return std::nullopt;
    if (*op == "load" && operands->size() == 1) {
      auto address = pointer((*operands)[0], depth + 1);
      if (!address || address->width != bits || address->offset < 0)
        return std::nullopt;
      auto values = snapshot.find(address->argument);
      if (values == snapshot.end() ||
          static_cast<uint64_t>(address->offset) >= values->second.size())
        return std::nullopt;
      const auto value = values->second[address->offset];
      APInt full(64, value, true);
      if (!full.isSignedIntN(bits))
        return std::nullopt;
      return full.sextOrTrunc(bits);
    }
    auto a = integer((*operands)[0], depth + 1);
    if (!a)
      return std::nullopt;
    if (*op == "select" && operands->size() == 3) {
      auto selected = integer((*operands)[a->isZero() ? 2 : 1], depth + 1);
      return selected && selected->getBitWidth() == bits ? selected
                                                        : std::nullopt;
    }
    if (operands->size() == 1) {
      if (*op == "arith.extsi" || *op == "arith.index_cast" ||
          *op == "arith.trunci")
        return a->sextOrTrunc(bits);
      if (*op == "arith.extui" || *op == "arith.index_castui")
        return a->zextOrTrunc(bits);
      return std::nullopt;
    }
    if (operands->size() != 2)
      return std::nullopt;
    auto b = integer((*operands)[1], depth + 1);
    if (!b || a->getBitWidth() != b->getBitWidth())
      return std::nullopt;
    if (*op == "cmpi") {
      auto predicate = expression->getString("predicate");
      if (!predicate || bits != 1)
        return std::nullopt;
      auto result = llvm::StringSwitch<std::optional<bool>>(*predicate)
          .Case("eq", *a == *b).Case("ne", *a != *b)
          .Case("slt", a->slt(*b)).Case("sle", a->sle(*b))
          .Case("sgt", a->sgt(*b)).Case("sge", a->sge(*b))
          .Case("ult", a->ult(*b)).Case("ule", a->ule(*b))
          .Case("ugt", a->ugt(*b)).Case("uge", a->uge(*b))
          .Default(std::nullopt);
      return result ? std::optional(APInt(1, *result)) : std::nullopt;
    }
    if (a->getBitWidth() != bits)
      return std::nullopt;
    if (*op == "arith.divsi" || *op == "arith.remsi" ||
        *op == "arith.ceildivsi") {
      if (b->isZero() || (a->isMinSignedValue() && b->isAllOnes()))
        return std::nullopt;
      if (*op == "arith.remsi")
        return a->srem(*b);
      APInt quotient = a->sdiv(*b);
      if (*op == "arith.ceildivsi" && a->isNegative() == b->isNegative() &&
          !a->srem(*b).isZero())
        ++quotient;
      return quotient;
    }
    if (*op == "arith.divui" || *op == "arith.remui" ||
        *op == "arith.ceildivui") {
      if (b->isZero())
        return std::nullopt;
      if (*op == "arith.remui")
        return a->urem(*b);
      APInt quotient = a->udiv(*b);
      if (*op == "arith.ceildivui" && !a->urem(*b).isZero())
        ++quotient;
      return quotient;
    }
    return llvm::StringSwitch<std::optional<APInt>>(*op)
        .Case("arith.addi", *a + *b).Case("arith.subi", *a - *b)
        .Case("arith.muli", *a * *b).Case("arith.andi", *a & *b)
        .Case("arith.ori", *a | *b).Case("arith.xori", *a ^ *b)
        .Case("arith.minsi", a->slt(*b) ? *a : *b)
        .Case("arith.maxsi", a->sgt(*b) ? *a : *b)
        .Case("arith.minui", a->ult(*b) ? *a : *b)
        .Case("arith.maxui", a->ugt(*b) ? *a : *b)
        .Default(std::nullopt);
  }

private:
  struct Address {
    unsigned argument;
    int64_t offset;
    unsigned width;
  };
  const Snapshot &snapshot;
  const Program &pid;
  unsigned &remaining;

  std::optional<Address> pointer(const Json &node, unsigned depth) {
    if (remaining == 0 || depth >= 64)
      return std::nullopt;
    --remaining;
    const auto *expression = node.getAsObject();
    if (!expression)
      return std::nullopt;
    auto op = expression->getString("op");
    auto width = expression->getInteger("element_bits");
    if (!op || !width || *width < 1 || *width > 64)
      return std::nullopt;
    if (*op == "arg" && expression->getString("arg_type") == "pointer") {
      auto index = expression->getInteger("index");
      if (index && *index >= 0 && *index <= 65535)
        return Address{static_cast<unsigned>(*index), 0,
                       static_cast<unsigned>(*width)};
    }
    const auto *operands = expression->getArray("args");
    if (*op != "addptr" || !operands || operands->size() != 2)
      return std::nullopt;
    auto base = pointer((*operands)[0], depth + 1);
    auto offset = integer((*operands)[1], depth + 1);
    if (!base || !offset || base->width != *width ||
        llvm::AddOverflow(base->offset, offset->getSExtValue(), base->offset))
      return std::nullopt;
    return base;
  }
};

static bool hasRuntimeOperand(const Json &expr) {
  auto *node = expr.getAsObject();
  if (!node) return true;
  auto op = node->getString("op");
  if (!op || *op == "load" || *op == "pid" || *op == "arg" || *op == "unknown")
    return true;
  if (const auto *args = node->getArray("args"))
    return llvm::any_of(*args, hasRuntimeOperand);
  return false;
}
static std::optional<int64_t> foldScalar(const Json &expr) {
  if (hasRuntimeOperand(expr)) return std::nullopt;
  unsigned budget = 4096;
  const Snapshot snapshot;
  const Program pid{};
  ReadonlyWorkloadEvaluator evaluator(snapshot, pid, budget);
  auto value = evaluator.integer(expr);
  return value ? std::optional<int64_t>(value->getSExtValue()) : std::nullopt;
}

static bool parseReadonlyWorkload(const Object &workload, int64_t programs,
                                  Program &grid, Snapshot &snapshot) {
  const Array *dimensions = workload.getArray("grid");
  const Array *arguments = workload.getArray("arguments");
  if (!dimensions || dimensions->size() != 3 || !arguments ||
      arguments->empty() || programs < 1 || programs > 4096)
    return false;
  int64_t gridProduct = 1;
  for (size_t i = 0; i < grid.size(); ++i) {
    auto dim = (*dimensions)[i].getAsInteger();
    if (!dim || *dim < 1 || *dim > 4096)
      return false;
    grid[i] = *dim;
    gridProduct *= *dim;
  }
  if (gridProduct != programs)
    return false;
  size_t elements = 0;
  for (const Json &argument : *arguments) {
    auto *object = argument.getAsObject();
    if (!object)
      return false;
    auto index = object->getInteger("argument_index");
    auto *values = object->getArray("values");
    if (!index || *index < 0 || *index > 65535 || !values || values->empty() ||
        elements + values->size() > 4096 || snapshot.count(*index))
      return false;
    auto &data = snapshot[static_cast<unsigned>(*index)];
    for (const Json &value : *values) {
      auto integer = value.getAsInteger();
      if (!integer)
        return false;
      data.push_back(*integer);
    }
    elements += data.size();
  }
  return true;
}

static std::optional<APInt>
evaluateField(ReadonlyWorkloadEvaluator &evaluator, const Object &description,
              llvm::StringRef field) {
  auto *value = description.get(field);
  return value ? evaluator.integer(*value) : std::nullopt;
}

static Array histogramJSON(const std::map<int64_t, int64_t> &histogram) {
  Array values;
  for (const auto &[value, count] : histogram)
    values.push_back(Object{{"value", value}, {"count", count}});
  return values;
}

static Object evaluateReadonlyLoop(const LoopTripCountInfo &loop,
                                  const Program &grid,
                                  const Snapshot &snapshot,
                                  unsigned &remaining) {
  const Object &description = loop.description;
  if (!description.getBoolean("requires_readonly_snapshot").value_or(false))
    return Object{{"status", "no_readonly_load"}};
  const Array *parents = description.getArray("enclosing_loops");
  if (!loop.supported || !parents || !parents->empty())
    return Object{{"status", "unsupported_algorithm_expression_or_nesting"}};
  std::map<int64_t, int64_t> trips, spans;
  Array perProgram;
  for (int64_t z = 0; z < grid[2]; ++z)
    for (int64_t y = 0; y < grid[1]; ++y)
      for (int64_t x = 0; x < grid[0]; ++x) {
        Program pid{x, y, z};
        ReadonlyWorkloadEvaluator evaluator(snapshot, pid, remaining);
        auto guard = evaluateField(evaluator, description, "entry_guard");
        if (!guard)
          return Object{{"status", "unresolved_entry_guard"}};
        if (guard->isZero()) {
          perProgram.push_back(0);
          ++trips[0];
          continue;
        }
        auto lower = evaluateField(evaluator, description, "lower");
        auto upper = evaluateField(evaluator, description, "upper");
        auto step = evaluateField(evaluator, description, "step");
        if (!lower || !upper || !step)
          return Object{{"status", "unresolved_loop_bounds"}};
        const int64_t lo = lower->getSExtValue(), hi = upper->getSExtValue();
        const int64_t stride = step->getSExtValue();
        auto count = tripCountFromBounds(lo, hi, stride);
        if (!count || *count > (1 << 20))
          return Object{{"status", "unsupported_trip_count"}};
        perProgram.push_back(*count);
        ++trips[*count];
        if (*count > 0) {
          const __int128 span = static_cast<__int128>(hi) - lo;
          const int64_t tail = span - static_cast<__int128>(*count - 1) * stride;
          if (*count > 1)
            spans[stride] += *count - 1;
          ++spans[tail];
        }
      }
  int64_t sum = 0, total = 0, p90 = 0;
  for (auto [v, n] : trips) { sum += v*n; total += n; }
  int64_t cumulative = 0;
  for (auto [v, n] : trips) {
    cumulative += n;
    if (cumulative * 10 >= total * 9) { p90 = v; break; }
  }
  Object facts{{"min", trips.begin()->first}, {"max", trips.rbegin()->first},
               {"mean", double(sum)/total}, {"sum", sum}, {"p90", p90},
               {"active_programs", total - (trips.count(0) ? trips.at(0) : 0)},
               {"status", "nonuniform_trip_count"},
               {"program_order", "x_fastest_then_y_then_z"},
               {"trip_counts", std::move(perProgram)},
               {"trip_histogram", histogramJSON(trips)},
               {"iteration_span_histogram", histogramJSON(spans)}};
  if (trips.size() == 1) {
    facts["status"] = "uniform_trip_count";
    facts["applied_uniform_trip_count"] = trips.begin()->first;
  }
  return facts;
}
} // namespace

void mlir::ascend::bindReadonlyHostLoopWorkload(
    std::vector<LoopTripCountInfo> &source,
    const std::vector<LoopTripCountInfo> &prepared,
    const Object &workload, int64_t logicalPrograms) {
  assert(source.size() == prepared.size() && "requires proven loop identity");
  Program grid{};
  Snapshot snapshot;
  const bool valid = parseReadonlyWorkload(workload, logicalPrograms, grid, snapshot);
  unsigned remaining = 8 * 1024 * 1024;
  for (auto [before, after] : llvm::zip_equal(source, prepared)) {
    Snapshot proven;
    if (auto indices = before.description.getArray("readonly_arguments"))
      for (const auto &index : *indices) {
        auto it = snapshot.find(*index.getAsInteger());
        if (it != snapshot.end()) proven.insert(*it);
      }
    Object facts = valid
                       ? evaluateReadonlyLoop(before, grid, proven, remaining)
                       : Object{{"status", "invalid_readonly_workload"}};
    if (auto count = facts.getInteger("applied_uniform_trip_count"))
      after.operation->setAttr(
          kReadonlyHostTripCount,
          IntegerAttr::get(IntegerType::get(after.operation->getContext(), 64),
                           *count));
    if (auto counts = facts.getArray("trip_counts")) {
      if (facts.getString("status") == "nonuniform_trip_count") {
        SmallVector<int64_t> trips;
        for (const auto &v : *counts) trips.push_back(*v.getAsInteger());
        after.operation->setAttr("ascend.costmodel.program_trips",
            DenseI64ArrayAttr::get(after.operation->getContext(), trips));
        after.operation->setAttr(kReadonlyHostTripCount, IntegerAttr::get(
            IntegerType::get(after.operation->getContext(), 64), *facts.getInteger("max")));
        before.description["workload_trip_count"] = nullptr;
        before.description["workload_count_kind"] = "host_nonuniform_makespan";
      } else {
        before.description["workload_trip_count"] = *facts.getInteger("applied_uniform_trip_count");
        before.description["workload_count_kind"] = "host_uniform";
      }
    }
    before.description["readonly_host_workload"] = std::move(facts);
  }
}
