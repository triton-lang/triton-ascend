//===- IndirectAtomicCostModel.cpp - Indirect atomic pricing --------------===//

#include "AscendModel/RouteModel/Models/IndirectAtomicCostModel.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace mlir::ascend {

namespace {

bool isFiniteNonNegative(double value) {
  return std::isfinite(value) && value >= 0.0;
}

bool parseNonNegativeNumber(const llvm::json::Object &object,
                            llvm::StringRef field, double &out) {
  const llvm::json::Value *raw = object.get(field);
  if (!raw)
    return true;
  auto num = raw->getAsNumber();
  if (!num || !isFiniteNonNegative(*num))
    return false;
  out = *num;
  return true;
}

bool parseSlot(const llvm::json::Object *object, IndirectAtomicSlot &slot) {
  if (!object)
    return false;
  if (!parseNonNegativeNumber(*object, "operation_startup_system_cycles",
                              slot.operationStartupCycles) ||
      !parseNonNegativeNumber(*object, "per_program_system_cycles",
                              slot.perProgramCycles) ||
      !parseNonNegativeNumber(*object, "logical_elements_per_system_cycle",
                              slot.logicalElementsPerCycle) ||
      !parseNonNegativeNumber(
          *object, "single_physical_program_logical_elements_per_system_cycle",
          slot.singlePhysicalProgramLogicalElementsPerCycle) ||
      !parseNonNegativeNumber(*object, "unknown_contention_multiplier",
                              slot.unknownContentionMultiplier)) {
    return false;
  }
  if (const llvm::json::Value *rawBody =
          object->get("body_system_cycles_by_logical_elements")) {
    const llvm::json::Object *body = rawBody->getAsObject();
    if (!body)
      return false;
    for (const auto &kv : *body) {
      int64_t key = 0;
      if (!llvm::to_integer(std::string(kv.first.str()), key) || key <= 0)
        return false;
      auto number = kv.second.getAsNumber();
      if (!number || !isFiniteNonNegative(*number))
        return false;
      slot.bodySystemCyclesByLogicalElements[key] = *number;
    }
  }
  return true;
}

double interpolateBody(const std::map<int64_t, double> &curve, double elements,
                       double linearRate, double fallback) {
  if (curve.empty() || elements <= 0.0)
    return fallback;
  const int64_t point = static_cast<int64_t>(elements);
  auto upper = curve.lower_bound(point);
  if (upper == curve.begin()) {
    // When a linear rate is calibrated alongside the measured body, avoid
    // clamping small blocks flat; otherwise clamp at the lowest measured point.
    if (linearRate > 0.0 && elements < static_cast<double>(upper->first))
      return fallback;
    return upper->second;
  }
  if (upper == curve.end()) {
    const auto last = std::prev(upper);
    if (linearRate > 0.0 && elements > static_cast<double>(last->first))
      return last->second +
             (elements - static_cast<double>(last->first)) / linearRate;
    return last->second;
  }
  if (upper->first == point)
    return upper->second;
  const auto lower = std::prev(upper);
  const double fraction = (elements - static_cast<double>(lower->first)) /
                          static_cast<double>(upper->first - lower->first);
  return lower->second + fraction * (upper->second - lower->second);
}

double evaluateSlotCycles(const IndirectAtomicSlot &slot, double instances,
                          double elements, double rateOverride = 0.0) {
  const double effectiveRate =
      rateOverride > 0.0 ? rateOverride : slot.logicalElementsPerCycle;
  const double linear = instances * slot.operationStartupCycles +
                        (instances > 0.0 ? slot.perProgramCycles : 0.0) +
                        (effectiveRate > 0.0 ? elements / effectiveRate : 0.0);
  if (rateOverride > 0.0)
    return linear;
  if (slot.bodySystemCyclesByLogicalElements.empty())
    return linear;
  const double perInstanceElements =
      instances > 0.0 ? elements / instances : elements;
  const double perInstanceLinear =
      slot.operationStartupCycles +
      (effectiveRate > 0.0 ? perInstanceElements / effectiveRate : 0.0);
  const double body =
      interpolateBody(slot.bodySystemCyclesByLogicalElements,
                      perInstanceElements, effectiveRate, perInstanceLinear);
  return (instances > 0.0 ? slot.perProgramCycles : 0.0) +
         std::max(1.0, instances) * body;
}

int64_t elementByteWidth(llvm::StringRef dtype) {
  if (dtype == "i8")
    return 1;
  if (dtype == "i16" || dtype == "f16" || dtype == "bf16")
    return 2;
  if (dtype == "i32" || dtype == "f32")
    return 4;
  if (dtype == "i64" || dtype == "f64")
    return 8;
  return 0;
}

int64_t contiguousTailBytes(const AtomicWorkload &atomic, int64_t elemBytes) {
  const int64_t run = std::max<int64_t>(
      1, static_cast<int64_t>(std::llround(atomic.provenContiguousRunWidth)));
  if (run >= 64)
    return 64;
  return elemBytes * run;
}

} // namespace

llvm::StringRef stringifyIndirectAtomicOpFamily(IndirectAtomicOpFamily family) {
  switch (family) {
  case IndirectAtomicOpFamily::HardwareRmw:
    return "hw_rmw";
  case IndirectAtomicOpFamily::SoftwareCasXchg:
    return "sw_cas_xchg";
  case IndirectAtomicOpFamily::SoftwareBitwise:
    return "sw_bitwise";
  }
  return "hw_rmw";
}

std::optional<IndirectAtomicOpFamily>
classifyIndirectAtomicOpFamily(llvm::StringRef op) {
  if (op == "add" || op == "fadd" || op == "max" || op == "min" ||
      op == "umax" || op == "umin")
    return IndirectAtomicOpFamily::HardwareRmw;
  if (op == "cas" || op == "exch" || op == "xchg")
    return IndirectAtomicOpFamily::SoftwareCasXchg;
  if (op == "and" || op == "or" || op == "xor")
    return IndirectAtomicOpFamily::SoftwareBitwise;
  return std::nullopt;
}

bool isSimtIndirectAtomicEligible(const AtomicWorkload &atomic,
                                  StageMode mode) {
  if (!atomic.addressDependsOnLoadedIndex || mode != StageMode::SIMT)
    return false;

  const std::string key = atomic.profileKey();
  const size_t dot = key.rfind('.');
  if (dot == std::string::npos)
    return false;
  const llvm::StringRef op(key.data(), dot);
  const llvm::StringRef dtype(key.data() + dot + 1, key.size() - dot - 1);

  const std::optional<IndirectAtomicOpFamily> family =
      classifyIndirectAtomicOpFamily(op);
  if (!family)
    return false;

  switch (*family) {
  case IndirectAtomicOpFamily::SoftwareBitwise:
    if (dtype != "i32" && dtype != "i64")
      return false;
    break;
  case IndirectAtomicOpFamily::SoftwareCasXchg:
    if (dtype != "i32" && dtype != "i64" && dtype != "f32")
      return false;
    break;
  case IndirectAtomicOpFamily::HardwareRmw:
    if (dtype != "i32" && dtype != "i64" && dtype != "f16" && dtype != "bf16" &&
        dtype != "f32")
      return false;
    break;
  }

  const int64_t elemBytes = elementByteWidth(dtype);
  if (elemBytes <= 0 ||
      (!atomic.hasDiscreteMask && contiguousTailBytes(atomic, elemBytes) >= 64))
    return false;

  return true;
}

llvm::Expected<std::shared_ptr<const IndirectAtomicParameters>>
IndirectAtomicParameters::load(llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return llvm::createStringError(
        buffer.getError(), "cannot read indirect atomic parameters '%s'",
        path.str().c_str());
  auto parsed = llvm::json::parse(buffer.get()->getBuffer());
  if (!parsed)
    return parsed.takeError();
  auto *root = parsed->getAsObject();
  auto *parameters = root ? root->getObject("parameters") : nullptr;
  if (!parameters || root->getInteger("schema_version") != 1 ||
      root->getString("unit") != "system_cycle")
    return llvm::createStringError(
        std::errc::invalid_argument,
        "invalid indirect atomic parameter schema: %s", path.str().c_str());

  auto result = std::make_shared<IndirectAtomicParameters>();

  const llvm::json::Object *perElem = parameters->getObject("per_elem_ind");
  if (!perElem)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "indirect atomic parameters missing 'per_elem_ind': %s",
        path.str().c_str());

  for (const auto &op : *perElem) {
    const llvm::json::Object *dtypes = op.second.getAsObject();
    if (!dtypes)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "invalid op entry '%s' in indirect atomic parameters '%s'",
          op.first.str().c_str(), path.str().c_str());
    auto &byDtype = result->perElem[std::string(op.first.str())];
    for (const auto &dt : *dtypes) {
      IndirectAtomicSlot slot;
      if (!parseSlot(dt.second.getAsObject(), slot))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "invalid slot '%s.%s' in indirect atomic parameters '%s'",
            op.first.str().c_str(), dt.first.str().c_str(), path.str().c_str());
      byDtype[std::string(dt.first.str())] = std::move(slot);
    }
  }

  if (const llvm::json::Object *resultUsed =
          parameters->getObject("result_used")) {
    for (const auto &kv : *resultUsed) {
      IndirectAtomicSlot slot;
      if (!parseSlot(kv.second.getAsObject(), slot))
        return llvm::createStringError(
            std::errc::invalid_argument,
            "invalid result_used slot '%s' in indirect atomic parameters '%s'",
            kv.first.str().c_str(), path.str().c_str());
      result->resultUsed[std::string(kv.first.str())] = std::move(slot);
    }
  }

  result->contentSha256 =
      llvm::toHex(llvm::SHA256::hash(
                      llvm::arrayRefFromStringRef(buffer.get()->getBuffer())),
                  true);
  return std::shared_ptr<const IndirectAtomicParameters>(std::move(result));
}

const IndirectAtomicSlot *
IndirectAtomicParameters::findSlot(llvm::StringRef op,
                                   llvm::StringRef dtype) const {
  auto lookupByKey = [&](llvm::StringRef key) -> const IndirectAtomicSlot * {
    auto opIt = perElem.find(key.str());
    if (opIt == perElem.end())
      return nullptr;
    auto dtIt = opIt->second.find(dtype.str());
    if (dtIt == opIt->second.end())
      return nullptr;
    return &dtIt->second;
  };

  if (const IndirectAtomicSlot *exact = lookupByKey(op))
    return exact;
  if (op == "xchg") {
    if (const IndirectAtomicSlot *alias = lookupByKey("exch"))
      return alias;
  } else if (op == "exch") {
    if (const IndirectAtomicSlot *alias = lookupByKey("xchg"))
      return alias;
  }
  if (const std::optional<IndirectAtomicOpFamily> family =
          classifyIndirectAtomicOpFamily(op))
    return lookupByKey(stringifyIndirectAtomicOpFamily(*family));
  return nullptr;
}

const IndirectAtomicSlot *
IndirectAtomicParameters::findResultUsedSlot(llvm::StringRef op,
                                             IndirectAtomicOpFamily family,
                                             llvm::StringRef dtype) const {
  if (family != IndirectAtomicOpFamily::HardwareRmw)
    return nullptr;
  const std::string keys[] = {
      (op + "." + dtype + ".loaded_index").str(),
      (op + "." + dtype).str(),
      ("hw_rmw." + dtype + ".loaded_index").str(),
      ("hw_rmw." + dtype).str(),
  };
  for (const std::string &key : keys) {
    if (auto it = resultUsed.find(key); it != resultUsed.end())
      return &it->second;
  }
  return nullptr;
}

std::optional<IndirectAtomicEstimate>
IndirectAtomicCostModel::cost(const AtomicWorkload &atomic, StageMode mode,
                              const IndirectAtomicParameters &parameters) {
  // StageCostModels::applySuperBlock and StageRouteCostModel already handle
  // superblockFactor and wave/boundary scaling; return single-program cycles.
  if (!isSimtIndirectAtomicEligible(atomic, mode))
    return std::nullopt;

  const std::string key = atomic.profileKey();
  const size_t dot = key.rfind('.');
  if (dot == std::string::npos)
    return std::nullopt;
  const llvm::StringRef op(key.data(), dot);
  const llvm::StringRef dtype(key.data() + dot + 1, key.size() - dot - 1);

  const std::optional<IndirectAtomicOpFamily> family =
      classifyIndirectAtomicOpFamily(op);
  if (!family)
    return std::nullopt;

  const IndirectAtomicSlot *slot = parameters.findSlot(op, dtype);
  if (!slot)
    return std::nullopt;

  const double instances = atomic.logicalOperationInstances > 0.0
                               ? atomic.logicalOperationInstances
                               : 1.0;
  const double elements = atomic.logicalElements * atomic.activeElementRatio;
  const double contention =
      atomic.contentionUnknown ? slot->unknownContentionMultiplier : 1.0;

  double baseCycles = evaluateSlotCycles(*slot, instances, elements);
  const bool hasSingleRate =
      slot->singlePhysicalProgramLogicalElementsPerCycle > 0.0;
  double singleProgramCycles =
      hasSingleRate ? evaluateSlotCycles(
                          *slot, instances, elements,
                          slot->singlePhysicalProgramLogicalElementsPerCycle)
                    : baseCycles;
  // Semi-structured rows with trailing contiguous width >= 128B still coalesce
  // along the row on SIMT even when a discrete mask routes them here.
  if (atomic.hasDiscreteMask && *family == IndirectAtomicOpFamily::HardwareRmw &&
      atomic.provenContiguousRunWidth > 1.0) {
    const double elemBytes =
        (dtype == "i64" || dtype == "f64")
            ? 8.0
            : ((dtype == "f16" || dtype == "bf16" || dtype == "i16") ? 2.0
                                                                     : 4.0);
    const double runBytes = atomic.provenContiguousRunWidth * elemBytes;
    if (runBytes >= 128.0) {
      const double coalesceScale = 0.28;
      baseCycles *= coalesceScale;
      singleProgramCycles *= coalesceScale;
    }
  }

  double usedDelta = 0.0;
  if (atomic.resultUsed) {
    if (const IndirectAtomicSlot *usedSlot =
            parameters.findResultUsedSlot(op, *family, dtype))
      usedDelta = evaluateSlotCycles(*usedSlot, instances, elements);
  }

  double effectiveBaseCycles = baseCycles;
  if (hasSingleRate && atomic.physicalProgramCount > 0 &&
      atomic.physicalProgramCount < 56) {
    const double alpha = std::pow(
        static_cast<double>(atomic.physicalProgramCount - 1) / 55.0, 1.5);
    effectiveBaseCycles =
        singleProgramCycles + alpha * (baseCycles - singleProgramCycles);
  } else if (hasSingleRate && atomic.physicalProgramCount > 56) {
    const int64_t rem = atomic.physicalProgramCount % 56;
    if (rem > 0) {
      const double waves =
          static_cast<double>((atomic.physicalProgramCount + 55) / 56);
      const double tailAlpha =
          std::pow(static_cast<double>(rem - 1) / 55.0, 1.5);
      const double tailCycles =
          singleProgramCycles + tailAlpha * (baseCycles - singleProgramCycles);
      effectiveBaseCycles = ((waves - 1.0) * baseCycles + tailCycles) / waves;
    }
  }

  IndirectAtomicEstimate estimate;
  estimate.atomicCycles = (effectiveBaseCycles + usedDelta) * contention;
  estimate.singlePhysicalProgramAtomicCycles =
      (singleProgramCycles + usedDelta) * contention;
  estimate.hasSinglePhysicalProgramRate = hasSingleRate;
  return estimate;
}

} // namespace mlir::ascend
