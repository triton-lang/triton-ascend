//===- AtomicMemoryCostModel.cpp - Atomic workload pricing ----------------===//

#include "AscendModel/RouteModel/AtomicMemoryCostModel.h"

#include "AscendModel/RouteModel/Models/IndirectAtomicCostModel.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace mlir::ascend {

namespace {

/// Piecewise-linear interpolation over a positive-integer keyed curve. The
/// endpoints clamp, matching the measured-curve tables used elsewhere in the
/// profile.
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

bool accumulateAtomicWorkload(
    StageResourceCycles &resources, const AtomicWorkload &atomic,
    const StageModeProfile &profile, StageMode mode,
    const IndirectAtomicParameters *indirectAtomicParameters) {
  // Indirect (loaded_index / unstructured) atomics have their own SIMT
  // per-element model. When the central profile does not attach an asset or the
  // workload is ineligible, fall through to the legacy pricing below.
  if (atomic.addressDependsOnLoadedIndex && indirectAtomicParameters) {
    if (auto indirect = IndirectAtomicCostModel::cost(
            atomic, mode, *indirectAtomicParameters)) {
      resources.atomic += indirect->atomicCycles;
      resources.singlePhysicalProgramAtomic +=
          indirect->singlePhysicalProgramAtomicCycles;
      resources.hasSinglePhysicalProgramAtomicRate |=
          indirect->hasSinglePhysicalProgramRate;
      return true;
    }
  }
  // The address class selects the slot. GM bitwise atomics have no native
  // hardware instruction: the HIVM normalization expands and/or/xor into a
  // locked read-modify-write, so the measured rate already carries that cost
  // and the generic lookup below applies without a special case.
  const llvm::StringRef addressClass =
      atomic.addressDependsOnLoadedIndex
          ? "loaded_index"
          : (atomic.provenContiguousRunWidth > 1.0 ? "contiguous"
                                                   : "unknown_address");
  auto rate =
      profile.atomicRates.find(atomic.profileKey() + "." + addressClass.str());
  if (rate == profile.atomicRates.end())
    rate = profile.atomicRates.find(addressClass);
  if (rate == profile.atomicRates.end())
    rate = profile.atomicRates.find(atomic.profileKey());
  if (rate == profile.atomicRates.end())
    rate = profile.atomicRates.find("default");
  if (rate == profile.atomicRates.end())
    return false;

  const StageAtomicRate &atomicRate = rate->second;
  // Only the lanes that actually execute issue the atomic; static mask density
  // (unmasked = 1.0) scales the element count used for pricing.
  const double elements =
      atomic.logicalElements * atomic.activeElementRatio;
  const double linearBase =
      atomic.logicalOperationInstances * atomicRate.operationStartupCycles +
      elements / atomicRate.logicalElementsPerCycle;
  const double base =
      interpolateAtomicBody(atomicRate.bodySystemCyclesByLogicalElements,
                            elements, linearBase);
  const double singleProgramRate =
      atomicRate.singlePhysicalProgramLogicalElementsPerCycle > 0.0
          ? atomicRate.singlePhysicalProgramLogicalElementsPerCycle
          : atomicRate.logicalElementsPerCycle;
  const double singleProgramBase =
      atomic.logicalOperationInstances * atomicRate.operationStartupCycles +
      elements / singleProgramRate;
  const double contention =
      atomic.contentionUnknown ? atomicRate.unknownContentionMultiplier : 1.0;
  // Cross-program atomic serialization: extra traffic per additional physical
  // program, proportional to this program's atomic element count.
  const double serialization =
      static_cast<double>(std::max<int64_t>(0, atomic.physicalProgramCount - 1)) *
      elements * atomicRate.perPhysicalProgramElementCycles;
  resources.atomic += (base + serialization) * contention;
  resources.singlePhysicalProgramAtomic +=
      (singleProgramBase + serialization) * contention;
  resources.hasSinglePhysicalProgramAtomicRate |=
      atomicRate.singlePhysicalProgramLogicalElementsPerCycle > 0.0;
  if (atomic.resultUsed) {
    // A measured used-result delta (read-back and critical section) overrides
    // the small dependency latency. It is additive on top of the unused cost,
    // so a dedicated `<slot>.result_used` entry carries only the delta.
    auto usedRate = profile.atomicRates.find(
        atomic.profileKey() + "." + addressClass.str() + ".result_used");
    if (usedRate == profile.atomicRates.end())
      usedRate = profile.atomicRates.find(atomic.profileKey() + ".result_used");
    if (usedRate != profile.atomicRates.end()) {
      const StageAtomicRate &used = usedRate->second;
      const double delta =
          atomic.logicalOperationInstances * used.operationStartupCycles +
          elements / used.logicalElementsPerCycle;
      resources.atomic += delta * contention;
      resources.singlePhysicalProgramAtomic += delta * contention;
    } else {
      resources.atomic +=
          atomic.logicalOperationInstances * atomicRate.resultDependencyCycles;
      resources.singlePhysicalProgramAtomic +=
          atomic.logicalOperationInstances * atomicRate.resultDependencyCycles;
    }
  }
  return true;
}

void accumulateAtomicWorkloads(
    StageResourceCycles &resources, llvm::ArrayRef<AtomicWorkload> atomics,
    const StageModeProfile &profile, StageMode mode,
    const IndirectAtomicParameters *indirectAtomicParameters) {
  // A float min/max atomic is lowered by Triton into a complementary
  // signed/unsigned integer pair (max+umin for float max, min+umax for float
  // min) that touches the same addresses with complementary sign-bit masks.
  // Each lane executes only one of the two atomics, so price the pair as a
  // single float atomic here instead of twice. This is a costing-time fold
  // only; the IR is left untouched.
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
      accumulateAtomicWorkload(resources, a, profile, mode,
                               indirectAtomicParameters);
      consumed[i] = true;
      continue;
    }
    AtomicWorkload fused = a;
    fused.kind = isSigned(a.kind) ? a.kind : atomics[partner].kind;
    fused.dataType = a.dataType == "i64" ? "f64" : "f32";
    fused.resultUsed = a.resultUsed || atomics[partner].resultUsed;
    accumulateAtomicWorkload(resources, fused, profile, mode,
                             indirectAtomicParameters);
    consumed[i] = true;
    consumed[partner] = true;
  }
}

} // namespace mlir::ascend
