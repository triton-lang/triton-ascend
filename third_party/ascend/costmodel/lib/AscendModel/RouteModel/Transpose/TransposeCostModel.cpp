//===- TransposeCostModel.cpp - Transpose workload pricing -----*- C++ -*-===//
//
// Implements `TransposeWorkload` helpers and legacy fallback transpose pricing.
//
//===----------------------------------------------------------------------===//

#include "AscendModel/RouteModel/Transpose/TransposeCostModel.h"

#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mlir::ascend {
std::shared_ptr<const TransposeProfile>
readTransposeHosts(const llvm::json::Object *host, double systemMHz) {
  if (!host || !std::isfinite(systemMHz) || systemMHz <= 0)
    return {};
  auto p = std::make_shared<TransposeProfile>();
  p->systemMHz = systemMHz;
  {
    auto value = [&](llvm::StringRef key) {
      double v = host->getNumber(key).value_or(0);
      return v > 0 && std::isfinite(v) ? v : 0.;
    };
    auto version = host->getInteger("version").value_or(0);
    p->hosts = (version >= 1 && version <= 3) &&
               host->getString("npuir").value_or("") == "9756b309751b";
    p->readBaseNs = value("base_ns");
    p->readPerElementNs = value("per_element_ns");
    p->readFirstNs = value("first_extra_ns");
    p->groupBaseNs = value("group_base_ns");
    p->groupElementNs = value("group_per_element_ns");
    p->groupSplitNs = value("group_split_ns");
    p->descriptorNs = value("descriptor_ns");
    p->ubSetupNs = value("ub_setup_ns");
    p->ubWideNs = value("ub_wide_ns");
    p->ubElementNs = value("ub_element_ns");
    p->alignmentBytes = host->getInteger("alignment_bytes").value_or(0);
    p->minSlice = host->getInteger("min_slice").value_or(0);
    p->maxSlice = host->getInteger("max_slice").value_or(0);
    p->maxReads = host->getInteger("max_reads").value_or(0);
    if (version == 2 || version == 3) {
      auto &v = p->single;
      v.maxSlice = host->getInteger("max_single_slice").value_or(0);
      v.base = value("single_base_ns");
      v.element = value("single_element_ns");
      v.crossSetup = value("cross_setup_ns");
      v.crossRow = value("cross_row_ns");
      v.firstFloor = value("first_floor_ns");
      v.firstElement = value("first_element_ns");
      v.largeRow = value("large_row_ns");
      v.largeWord = value("large_word_ns");
      v.largeHalf = value("large_half_ns");
      v.largePhase = value("large_phase_ns");
      if (const auto *domains = host->getArray("single_domains"))
        for (const auto &item : *domains)
          if (auto key = item.getAsString())
            v.domains.push_back(key->str());
    }
    if (version == 3) {
      if (const auto *service = host->getObject("wide_read")) {
        auto &v = p->wideRead;
        auto get = [&](llvm::StringRef key) {
          double x = service->getNumber(key).value_or(0);
          return x > 0 && std::isfinite(x) ? x : 0.;
        };
        v.maxSlice = service->getInteger("max_slice").value_or(0);
        v.pageBytes = service->getInteger("page_bytes").value_or(0);
        v.base = get("base_ns");
        v.row = get("row_ns");
        v.element = get("element_ns");
        v.wide = get("wide_ns");
        v.descriptor = get("descriptor_ns");
        v.stream = get("stream_ns");
        v.pageScale = get("page_scale");
        v.oddScale = get("odd_scale");
        v.splitScale = get("group_split_scale");
        if (const auto *domains = service->getArray("domains"))
          for (const auto &item : *domains)
            if (auto key = item.getAsString())
              v.domains.push_back(key->str());
      }
    }
  }
  return p;
}

bool TransposeWorkload::isValid() const {
  if (elementBits < 0 || logicalElements <= 0 || !std::isfinite(count) ||
      count < 0.0 || legacyInnermostExtent <= 0 ||
      legacyFallbackElementsOverride < 0)
    return false;
  if (hasStaticGeometry) {
    if (inputShape.size() < 2 || order.size() != inputShape.size())
      return false;
    for (int64_t dim : inputShape)
      if (dim <= 0)
        return false;
  }
  return true;
}

bool TransposeWorkload::canMergeWith(const TransposeWorkload &other) const {
  return inputShape == other.inputShape && order == other.order &&
         elementBits == other.elementBits &&
         logicalElements == other.logicalElements &&
         preservesInnermostAxis == other.preservesInnermostAxis &&
         hasStaticGeometry == other.hasStaticGeometry &&
         legacyInnermostExtent == other.legacyInnermostExtent &&
         legacyFallbackElementsOverride ==
             other.legacyFallbackElementsOverride &&
         directSimdCubeDotRhsOnly == other.directSimdCubeDotRhsOnly &&
         loopFixpipeGM == other.loopFixpipeGM &&
         loadOrdinal == other.loadOrdinal &&
         simdCandidate == other.simdCandidate &&
         simtCandidate == other.simtCandidate &&
         mixedVectorUse == other.mixedVectorUse &&
         lastInnerExtent == other.lastInnerExtent &&
         groupOrdinal == other.groupOrdinal && groupSize == other.groupSize &&
         implicitRead == other.implicitRead && soleDotRhs == other.soleDotRhs;
}

int64_t TransposeWorkload::legacyFallbackWorkElements() const {
  if (legacyFallbackElementsOverride > 0)
    return legacyFallbackElementsOverride;
  if (hasStaticGeometry && legacyInnermostExtent > 1 &&
      logicalElements <=
          std::numeric_limits<int64_t>::max() / legacyInnermostExtent)
    return logicalElements * legacyInnermostExtent;
  return logicalElements;
}

llvm::json::Object TransposeWorkload::toJSON() const {
  llvm::json::Array shapeJSON;
  for (int64_t dim : inputShape)
    shapeJSON.push_back(dim);
  llvm::json::Array orderJSON;
  for (int32_t axis : order)
    orderJSON.push_back(static_cast<int64_t>(axis));
  llvm::json::Object result{
      {"input_shape", std::move(shapeJSON)},
      {"order", std::move(orderJSON)},
      {"element_bits", elementBits},
      {"logical_elements", logicalElements},
      {"count_per_iteration", count},
      {"preserves_innermost_axis", preservesInnermostAxis},
      {"has_static_geometry", hasStaticGeometry},
      {"legacy_innermost_extent", legacyInnermostExtent},
      {"legacy_fallback_work_elements", legacyFallbackWorkElements()},
      {"direct_simd_cube_dot_rhs_only", directSimdCubeDotRhsOnly},
  };
  if (loopFixpipeGM)
    result["loop_fixpipe_gm"] = true;
  if (loadOrdinal >= 0 || simdCandidate != SimdHostCandidate::None) {
    result["simd_host_candidate"] =
        simdCandidate == SimdHostCandidate::FixpipeUB ? "fixpipe_ub"
        : simdCandidate == SimdHostCandidate::TransposeRead && mixedVectorUse
            ? "mixed_transpose_read"
            : "unproven";
    result["simt_host_candidate"] =
        simtCandidate == SimtHostCandidate::PointwiseDot ? "pointwise_dot"
                                                         : "unproven";
    result["single_use_dot_rhs"] = soleDotRhs;
    if (loadOrdinal >= 0) {
      result["ttir_load_ordinal"] = loadOrdinal;
      result["inner_bound_aligned"] = fullInnerTiles();
      result["read_group"] = groupOrdinal;
      result["group_size"] = groupSize;
      result["implicit_read"] = implicitRead;
      result["inner_tile_status"] = lastInnerExtent == 0 ? "unproven"
                                    : fullInnerTiles()   ? "full"
                                                         : "partial";
      if (lastInnerExtent > 0)
        result["last_inner_extent"] = lastInnerExtent;
    }
  }
  return result;
}

llvm::StringRef stringifyTransposePricingMode(TransposePricingMode mode) {
  switch (mode) {
  case TransposePricingMode::LegacyMaterializedFallback:
    return "legacy_materialized_fallback";
  case TransposePricingMode::CubeDotRhsAbsorbed:
    return "cube_dot_rhs_absorbed";
  }
  llvm_unreachable("unknown TransposePricingMode");
}

bool isVerifiedSimdCubeDotRhsTarget(llvm::StringRef actualTarget) {
  // Only Ascend950PR_9579 has verified SIMD Cube `LOAD_L1_TO_L0B_2DV2`
  // dot-RHS absorption. Empty targets, profile names, generic A5/dav-c310
  // aliases, and unverified SKUs conservatively fall back.
  return actualTarget == "Ascend950PR_9579";
}

TransposeCostResult
evaluateTransposeWorkload(const TransposeWorkload &workload,
                          const StageModeProfile &modeProfile, StageMode mode,
                          bool verifiedSimdCubeDotRhsAbsorption) {
  TransposeCostResult result;
  if (mode == StageMode::SIMD && verifiedSimdCubeDotRhsAbsorption &&
      workload.directSimdCubeDotRhsOnly) {
    // Verified SIMD Cube absorption folds static 2D [1, 0] FP16/BF16 plain
    // `tt.dot` RHS transposes into `LOAD_L1_TO_L0B_2DV2` + `MMAD` with no
    // standalone exchange. Remove compute, issue, completion, and
    // transpose-only startup while keeping real load/dot/store costs.
    result.pricingMode = TransposePricingMode::CubeDotRhsAbsorbed;
    result.hasPricingRate = true;
    result.triggersGridStrideStartup = false;
    return result;
  }

  result.pricingMode = TransposePricingMode::LegacyMaterializedFallback;
  const int64_t fallbackElements = workload.legacyFallbackWorkElements();
  result.issueWorkElements = static_cast<double>(fallbackElements);
  result.triggersGridStrideStartup = (workload.count > 0.0);

  auto found = modeProfile.operationRates.find("layout.transpose");
  if (found == modeProfile.operationRates.end() ||
      found->second.throughput <= 0.0)
    return result;

  result.hasPricingRate = true;
  const StageOperationRate &rate = found->second;
  const bool simd = (mode == StageMode::SIMD);
  const double workUnits =
      simd ? std::ceil(static_cast<double>(fallbackElements) /
                       static_cast<double>(modeProfile.vectorWidth))
           : static_cast<double>(fallbackElements);
  if (fallbackElements >= rate.minimumStartupElements)
    result.operationCompletionCycles = workload.count * rate.startupCycles;
  result.tTransposeSystemCycles =
      workload.count * std::max(0.0, workUnits - rate.freeWorkUnits) /
      rate.throughput * rate.factor;
  return result;
}

} // namespace mlir::ascend
