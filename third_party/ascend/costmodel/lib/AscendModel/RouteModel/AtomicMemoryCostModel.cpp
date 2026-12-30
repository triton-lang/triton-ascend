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
  if (atomic.addressDependsOnLoadedIndex &&
      atomic.provenContiguousRunWidth > 1.0) {
    const double elements = atomic.logicalElements * atomic.activeElementRatio;
    const double runWidth = std::max(1.0, atomic.provenContiguousRunWidth);
    const double rows = std::max(1.0, elements / runWidth);
    const double elemBytes =
        (atomic.dataType == "i64" || atomic.dataType == "f64")
            ? 8.0
            : ((atomic.dataType == "f16" || atomic.dataType == "bf16" ||
                atomic.dataType == "i16")
                   ? 2.0
                   : 4.0);
    const double rowBytes = runWidth * elemBytes;
    const bool isF16Family =
        atomic.dataType == "f16" || atomic.dataType == "bf16";
    const bool isSwBitwise = atomic.kind == "and" || atomic.kind == "or" ||
                             atomic.kind == "xor";
    const bool isSwCasXchg = atomic.kind == "cas" || atomic.kind == "exch" ||
                             atomic.kind == "xchg" || atomic.dataType == "i64";
    const bool isSimdSwLock =
        isSwBitwise || isSwCasXchg ||
        (mode == StageMode::SIMD &&
         (atomic.kind == "umax" || atomic.kind == "umin"));
    const double instances = atomic.logicalOperationInstances > 0.0
                                 ? atomic.logicalOperationInstances
                                 : 1.0;
    const double alpha =
        atomic.physicalProgramCount > 0
            ? std::clamp(
                  static_cast<double>(atomic.physicalProgramCount - 1) / 55.0,
                  0.0, 1.0)
            : 1.0;

    double body56 = 0.0;
    double body1 = 0.0;
    if (mode == StageMode::SIMD) {
      if (isSimdSwLock) {
        body56 = 750000.0 * rows;
        body1 = 460.0 * instances + 163.0 * rows;
      } else if (rowBytes < 32.0) {
        body56 = 135.0 * elements;
        body1 = 75.0 * elements;
      } else {
        body56 = 260.0 * instances + 128.0 * rows + 0.16 * elements;
        body1 = 420.0 * instances + 70.0 * rows + 0.10 * elements;
      }
    } else {
      if (isF16Family) {
        const double rate = rowBytes < 128.0 ? 51.0 : 100.0;
        body56 = rate * elements;
        body1 = 0.5 * body56;
      } else if (isSwBitwise) {
        const double rate =
            rowBytes <= 32.0 ? 32.0 : (rowBytes < 128.0 ? 41.0 : 74.0);
        body56 = 1200.0 * instances + rate * elements;
        body1 = 200.0 * instances + 0.5 * rate * elements;
      } else if (isSwCasXchg) {
        const double wideRate = atomic.dataType == "i64" ? 42.0 : 45.5;
        const double rate = rowBytes < 128.0 ? 26.0 : wideRate;
        const double startup = rowBytes < 128.0 ? 2300.0 : 1200.0;
        body56 = startup * instances + rate * elements;
        body1 = 200.0 * instances + 0.5 * rate * elements;
      } else {
        const double spillKnee =
            elements > 4096.0 ? 1.30 * (elements - 4096.0) : 0.0;
        body56 =
            900.0 * instances + 5.0 * rows + 0.32 * elements + spillKnee;
        body1 = 0.0;
      }
    }

    const double effectiveBody = body1 + alpha * (body56 - body1);
    const double resultDelta = atomic.resultUsed ? 470.0 * instances : 0.0;
    resources.atomic += effectiveBody + resultDelta;
    resources.singlePhysicalProgramAtomic += body1 + resultDelta;
    resources.hasSinglePhysicalProgramAtomicRate = true;
    return true;
  }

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
  const double linearBase =
      atomic.logicalOperationInstances * atomicRate.operationStartupCycles +
      elements / atomicRate.logicalElementsPerCycle;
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
  const double singleProgramBase =
      atomic.logicalOperationInstances * singleProgramStartup +
      elements / singleProgramRate;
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
