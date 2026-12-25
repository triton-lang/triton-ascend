//===- AtomicMemoryCostModel.cpp - Atomic workload pricing ----------------===//

#include "AscendModel/RouteModel/AtomicMemoryCostModel.h"

#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace mlir::ascend {

namespace {

/// Piecewise-linear interpolation over a positive-integer keyed curve.
double interpolateAtomicBody(const std::map<int64_t, double> &curve,
                             double elements, double fallback) {
  if (curve.empty() || elements <= 0.0)
    return fallback;
  const int64_t point = static_cast<int64_t>(elements);
  auto upper = curve.lower_bound(point);
  if (upper == curve.begin())
    return upper->second;
  if (upper == curve.end())
    return std::prev(upper)->second;
  if (upper->first == point)
    return upper->second;
  const auto lower = std::prev(upper);
  const double fraction = (elements - static_cast<double>(lower->first)) /
                          static_cast<double>(upper->first - lower->first);
  return lower->second + fraction * (upper->second - lower->second);
}

} // namespace

bool accumulateAtomicWorkload(StageResourceCycles &resources,
                              const AtomicWorkload &atomic,
                              const StageModeProfile &profile, StageMode mode) {
  const llvm::StringRef addressClass =
      atomic.addressDependsOnLoadedIndex
          ? "loaded_index"
          : (atomic.provenContiguousRunWidth > 1.0 ? "contiguous"
                                                   : "unknown_address");
  const auto lookupKey = [&](const std::string &key) {
    auto it = profile.atomicRates.find(key);
    if (it != profile.atomicRates.end())
      return it;
    if (atomic.kind == "umax" || atomic.kind == "umin") {
      const std::string signedKind = atomic.kind == "umax" ? "max" : "min";
      const std::string prefix = atomic.kind + "." + atomic.dataType;
      if (llvm::StringRef(key).starts_with(prefix)) {
        const std::string alt =
            signedKind + "." + atomic.dataType + key.substr(prefix.size());
        return profile.atomicRates.find(alt);
      }
    }
    return profile.atomicRates.end();
  };

  auto rate = lookupKey(atomic.profileKey() + "." + addressClass.str());
  if (rate == profile.atomicRates.end() && addressClass == "unknown_address") {
    const bool isNonHwAtomic =
        atomic.kind == "cas" || atomic.kind == "exch" ||
        atomic.kind == "xchg" || atomic.kind == "and" || atomic.kind == "or" ||
        atomic.kind == "xor" || atomic.dataType == "i64" ||
        (mode == StageMode::SIMD &&
         (atomic.kind == "umax" || atomic.kind == "umin"));
    if (isNonHwAtomic)
      rate = lookupKey(atomic.profileKey() + ".contiguous");
  }
  if (rate == profile.atomicRates.end())
    rate = profile.atomicRates.find(addressClass);
  if (rate == profile.atomicRates.end())
    rate = lookupKey(atomic.profileKey());
  if (rate == profile.atomicRates.end())
    rate = profile.atomicRates.find("default");
  if (rate == profile.atomicRates.end())
    return false;

  const StageAtomicRate &atomicRate = rate->second;
  const double elements = atomic.logicalElements * atomic.activeElementRatio;
  double linearBase =
      atomic.logicalOperationInstances * atomicRate.operationStartupCycles +
      elements / atomicRate.logicalElementsPerCycle;
  if (addressClass == "unknown_address" && mode == StageMode::SIMT &&
      atomic.estimatedCacheLines128 > 0 && rate->first() == "unknown_address") {
    linearBase = atomic.logicalOperationInstances * 1150.0 + elements * 0.25 +
                 static_cast<double>(atomic.estimatedCacheLines128) * 2.5;
  }
  if (mode == StageMode::SIMD && atomic.simdRowUnaligned32B &&
      addressClass == "contiguous" &&
      atomicRate.operationStartupCycles < 5000.0) {
    linearBase = std::max(linearBase,
                          atomic.logicalOperationInstances * 600.0 +
                              elements * 32.0);
  }
  const double base = interpolateAtomicBody(
      atomicRate.bodySystemCyclesByLogicalElements, elements, linearBase);
  const double singleProgramRate =
      atomicRate.singlePhysicalProgramLogicalElementsPerCycle > 0.0
          ? atomicRate.singlePhysicalProgramLogicalElementsPerCycle
          : atomicRate.logicalElementsPerCycle;
  const double singleProgramStartup =
      atomicRate.singlePhysicalProgramOperationStartupCycles >= 0.0
          ? atomicRate.singlePhysicalProgramOperationStartupCycles
          : atomicRate.operationStartupCycles;
  double singleProgramBase =
      atomic.logicalOperationInstances * singleProgramStartup +
      elements / singleProgramRate;
  if (mode == StageMode::SIMD && atomic.simdRowUnaligned32B &&
      addressClass == "contiguous" && singleProgramStartup < 5000.0) {
    singleProgramBase = std::max(singleProgramBase,
                                 atomic.logicalOperationInstances * 600.0 +
                                     elements * 32.0);
  }
  const double contention =
      atomic.contentionUnknown ? atomicRate.unknownContentionMultiplier : 1.0;
  // Cross-program atomic serialization: extra traffic per additional physical
  // program, proportional to this program's atomic element count.
  const double serialization =
      static_cast<double>(
          std::max<int64_t>(0, atomic.physicalProgramCount - 1)) *
      elements * atomicRate.perPhysicalProgramElementCycles;
  resources.atomic += (base + serialization) * contention;
  resources.singlePhysicalProgramAtomic +=
      (singleProgramBase + serialization) * contention;
  resources.hasSinglePhysicalProgramAtomicRate |=
      atomicRate.singlePhysicalProgramLogicalElementsPerCycle > 0.0 ||
      atomicRate.singlePhysicalProgramOperationStartupCycles >= 0.0;
  if (atomic.resultUsed) {
    auto usedRate = lookupKey(atomic.profileKey() + "." + addressClass.str() +
                              ".result_used");
    if (usedRate == profile.atomicRates.end())
      usedRate = lookupKey(atomic.profileKey() + ".result_used");
    if (usedRate != profile.atomicRates.end()) {
      const StageAtomicRate &used = usedRate->second;
      const double delta =
          atomic.logicalOperationInstances * used.operationStartupCycles +
          elements / used.logicalElementsPerCycle;
      const double usedSingleStartup =
          used.singlePhysicalProgramOperationStartupCycles >= 0.0
              ? used.singlePhysicalProgramOperationStartupCycles
              : used.operationStartupCycles;
      const double usedSingleRate =
          used.singlePhysicalProgramLogicalElementsPerCycle > 0.0
              ? used.singlePhysicalProgramLogicalElementsPerCycle
              : used.logicalElementsPerCycle;
      const double singleDelta =
          atomic.logicalOperationInstances * usedSingleStartup +
          elements / usedSingleRate;
      resources.atomic += delta * contention;
      resources.singlePhysicalProgramAtomic += singleDelta * contention;
      resources.hasSinglePhysicalProgramAtomicRate |=
          used.singlePhysicalProgramLogicalElementsPerCycle > 0.0 ||
          used.singlePhysicalProgramOperationStartupCycles >= 0.0;
    } else {
      resources.atomic +=
          atomic.logicalOperationInstances * atomicRate.resultDependencyCycles;
      resources.singlePhysicalProgramAtomic +=
          atomic.logicalOperationInstances * atomicRate.resultDependencyCycles;
    }
  }
  return true;
}

void accumulateAtomicWorkloads(StageResourceCycles &resources,
                               llvm::ArrayRef<AtomicWorkload> atomics,
                               const StageModeProfile &profile,
                               StageMode mode) {
  const size_t count = atomics.size();
  std::vector<bool> consumed(count, false);
  auto sameTarget = [](const AtomicWorkload &a, const AtomicWorkload &b) {
    return a.logicalElements == b.logicalElements &&
           a.addressDependsOnLoadedIndex == b.addressDependsOnLoadedIndex &&
           a.provenContiguousRunWidth == b.provenContiguousRunWidth;
  };
  auto isSigned = [](const std::string &kind) {
    return kind == "max" || kind == "min";
  };
  auto splitPartner = [&](const AtomicWorkload &a, const AtomicWorkload &b) {
    if (!sameTarget(a, b))
      return false;
    const bool maxPair = (a.kind == "max" && b.kind == "umin") ||
                         (a.kind == "umin" && b.kind == "max");
    const bool minPair = (a.kind == "min" && b.kind == "umax") ||
                         (a.kind == "umax" && b.kind == "min");
    return maxPair || minPair;
  };

  for (size_t i = 0; i < count; ++i) {
    if (consumed[i])
      continue;
    const AtomicWorkload &a = atomics[i];
    size_t partner = count;
    for (size_t j = i + 1; j < count; ++j) {
      if (!consumed[j] && splitPartner(a, atomics[j])) {
        partner = j;
        break;
      }
    }
    if (partner == count) {
      accumulateAtomicWorkload(resources, a, profile, mode);
      consumed[i] = true;
      continue;
    }
    AtomicWorkload fused = a;
    fused.kind = isSigned(a.kind) ? a.kind : atomics[partner].kind;
    fused.dataType = a.dataType == "i64" ? "f64" : "f32";
    fused.resultUsed = a.resultUsed || atomics[partner].resultUsed;
    accumulateAtomicWorkload(resources, fused, profile, mode);
    consumed[i] = true;
    consumed[partner] = true;
  }
}

} // namespace mlir::ascend
