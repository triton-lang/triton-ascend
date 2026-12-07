#include "AscendModel/RouteModel/Transpose/TransposeAggregation.h"
#include "AscendModel/RouteModel/Transpose/TransposeEngineModels.h"
#include "llvm/ADT/Twine.h"
#include <cmath>

namespace mlir::ascend::transpose {

static const StageOperationRate *lookup(const StageModeProfile &profile, llvm::StringRef key) {
  auto it = profile.operationRates.find(key);
  return it == profile.operationRates.end() ? nullptr : &it->second;
}
bool isTransposeWorkload(llvm::StringRef key) {
  return key.starts_with(llvm::StringRef(transpose::workloadPrefix)) ||
         key.starts_with(llvm::StringRef(transpose::v5Prefix)) ||
         key.starts_with(llvm::StringRef(transpose::legacyWorkloadPrefix));
}

template <size_t N>
static std::optional<std::array<double, N>>
transposeRates(const StageModeProfile &profile, llvm::StringRef family,
               const std::array<std::string_view, N> &names) {
  std::array<double, N> rates{};
  for (size_t i = 0; i < N; ++i) {
    auto key = (llvm::Twine(family) + llvm::StringRef(names[i])).str();
    const auto *rate = lookup(profile, key);
    if (!rate || rate->startupCycles != transpose::startupCycles ||
        rate->throughput <= 0.0 || rate->factor <= 0.0)
      return std::nullopt;
    rates[i] = rate->factor / rate->throughput;
    if (!std::isfinite(rates[i]))
      return std::nullopt;
  }
  return rates;
}

// Phase 2 service rates are scoped to the widths and launch configurations
// measured on independent training probes. Missing families use the legacy path.
static std::optional<double>
priceCompactV2(const Workload &work, const SharedFeatures &f,
               const StageModeProfile &profile, int64_t warps, int64_t factor,
               int64_t activePrograms) {
  if (activePrograms != factor || work.shape.empty())
    return std::nullopt;
  const auto &load = f.requests[0];
  const auto &store = f.requests[1];
  const auto only = [](const auto &r, unsigned width) {
    for (unsigned i = 0; i < r.size(); ++i)
      if (i != width && r[i] != 0)
        return false;
    return r[width] > 0;
  };
  // W8, F16, packed subwords, and underfilled CTAs retain their prior rates.
  int64_t lanes = 1;
  for (auto extent : work.shape) {
    if (lanes >= 32 * warps)
      break;
    lanes *= std::min<int64_t>(extent, 32 * warps);
  }
  if (lanes < 32 * warps)
    return std::nullopt;
  if (warps > 1 && (work.elementBits == 32 || work.elementBits == 16) &&
      only(load, 2) && only(store, 2)) {
    static constexpr std::array<std::string_view, 5> names = {
        "p3_b32_sync", "p3_b32_chain32", "p3_b32_chain16", "p3_b32_request_bw",
        "p3_b32_conflict"};
    if (auto rates = transposeRates(profile, "transpose.simt.", names)) {
      const auto requests = load[2] + store[2];
      const auto excess = std::max<int64_t>(0, f.bankWords[Shared32] - requests);
      return 2 * (*rates)[0] + requests * (*rates)[work.elementBits == 32 ? 1 : 2] +
             warps * factor * (requests * (*rates)[3] + excess * (*rates)[4]);
    }
  }
  if (warps != 1 && warps != 4)
    return std::nullopt;
  if (work.elementBits == 32 && only(load, 2) && only(store, 2) &&
      (factor == 1 || factor == 4 || factor == 8)) {
    static constexpr std::array<std::string_view, 3> names = {
        "v2_compact_b32_bar", "v2_compact_b32_chain", "v2_compact_b32_bw"};
    if (auto r = transposeRates(profile, "transpose.simt.", names))
      return (warps > 1 ? 2.0 * (*r)[0] : 0.0) +
             std::max((*r)[1] * (load[2] + store[2]),
                      (*r)[2] * warps * factor * f.bankWords[Shared32]);
  }
  if (warps == 4 && factor == 1 && work.elementBits == 16) {
    const bool store16 = only(store, 1) && only(load, 2);
    const bool load16 = only(load, 1) && only(store, 2);
    if (store16 || load16) {
      const std::array<std::string_view, 2> names = {
          "v2_mixed_bar", store16 ? "v2_mixed_st16_joint" : "v2_mixed_st32_joint"};
      if (auto r = transposeRates(profile, "transpose.simt.", names))
        return 2.0 * (*r)[0] + (*r)[1] * (store16 ? load[2] : store[2]);
    }
  }
  if (warps == 4 && (factor == 1 || factor == 4) &&
      work.elementBits == 32 && only(load, 4) && only(store, 4)) {
    static constexpr std::array<std::string_view, 3> names = {
        "v2_wide_bar", "v2_wide_floor", "v2_wide_bw"};
    if (auto r = transposeRates(profile, "transpose.simt.", names))
      return std::max((*r)[1], 2.0 * (*r)[0] +
                               (*r)[2] * warps * factor * f.bankWords[Shared128]);
  }
  return std::nullopt;
}

struct TransposePrice {
  std::optional<double> cycles;
  llvm::StringRef evidence = "transpose:uncalibrated_fallback";
};

static TransposePrice priceTranspose(const std::optional<transpose::Workload> &work,
                                     const StageModeProfile &profile, bool simd,
                                     int64_t compiledFactor, int64_t activePrograms) {
  if (!work)
    return {};
  if (simd) {
    auto rates = transposeRates(profile, "transpose.simd.",
                                transpose::simdRateNames);
    if (!rates)
      return {};
    if (work->consumers == transpose::Consumers::CubeOnly &&
        lookup(profile, "transpose.simd.t1.absorbed"))
      return {0.0, "transpose:cube_dot_owned"};
    if (work->simd) {
      const auto &f = *work->simd;
      const bool standalone = work->vfMode == VfMode::F16VsstbStandalone;
      if (f[VsstbWave] && work->elementBits == 16 &&
          (standalone || work->vfMode == VfMode::F16VsstbFusedNegate)) {
        static constexpr std::array<std::string_view, 2> names = {
            "c_vsstb_b16_issue", "c_vsstb_marginal_vf"};
        if (auto local = transposeRates(profile, "transpose.simd.", names))
          return {f[VsstbWave] * (*local)[0] + (standalone ? (*local)[1] : 0.0),
                  "transpose:simd_ub"};
      }
      const bool standaloneGather = work->vfMode == VfMode::F16GatherStandalone;
      const bool fusedGather = work->vfMode == VfMode::Fused && work->isFullWidthAlignedGather();
      if ((standaloneGather || fusedGather) && f[GatherIssue] &&
          !f[ShortOut] && compiledFactor == 1) {
        const std::array<std::pair<std::string_view, double>, 4> terms = {{
            {"v2_gather_fixed", standaloneGather ? 1.0 : 0.0},
            {"v2_gather_joint", static_cast<double>(f[GatherIssue])},
            {"v2_gather_bank", static_cast<double>(f[GatherBank])},
            {"v2_gather_short_in", static_cast<double>(f[ShortIn])}}};
        double cycles = 0.0;
        bool calibrated = false;
        for (const auto &[name, count] : terms) {
          if (auto rate = transposeRates(profile, "transpose.simd.", std::array{name})) {
            calibrated = true;
            cycles += count * (*rate)[0];
          }
        }
        if (calibrated)
          return {cycles, "transpose:simd_ub"};
      }
      if (transpose::isSimdT4Short(f) || transpose::isSimdT3ShortOut(f)) {
        if (auto extRates = transposeRates(profile, "transpose.simd.",
                                           transpose::simdExtRateNames))
          {
            if (work->vfMode == transpose::VfMode::Fused)
              (*extRates)[transpose::VfStartup] = 0.0;
            return {transpose::simdCycles(f, *rates, *extRates),
                    "transpose:simd_ub"};
          }
      }
      double cycles = transpose::simdCycles(f, *rates);
      // For wide rows the projection uses gather features even when the
      // permutation preserves the last axis. Both row paths launch a separate
      // VF only when the loop ownership analysis proves it.
      const bool keepLast = !work->order.empty() &&
                            work->order.back() == work->order.size() - 1;
      if (work->vfMode == VfMode::Standalone && keepLast &&
          (f[ContigRow] || f[GatherIssue])) {
        if (auto ext = transposeRates(profile, "transpose.simd.",
                                      transpose::simdExtRateNames))
          cycles += (*ext)[transpose::VfStartup];
      }
      return {cycles, "transpose:simd_ub"};
    }
    return {};
  }
  auto rates = transposeRates(profile, "transpose.simt.",
                              transpose::simtRateNames);
  if (!rates)
    return {};
  if (work->consumers != transpose::Consumers::NonDot)
    return {0.0, "transpose:fma_dot_owned"};
  if (activePrograms <= 0 || activePrograms > compiledFactor ||
      profile.activeWarpCount % compiledFactor != 0)
    return {};
  const auto warps = profile.activeWarpCount / compiledFactor;
  auto warp = llvm::find(transpose::baseWarpCounts, warps);
  if (warp == transpose::baseWarpCounts.end())
    return {};
  const auto &features = work->shared[warp - transpose::baseWarpCounts.begin()];
  const auto sharedPrice = [&]() {
    if (auto v2 = priceCompactV2(*work, features, profile, warps, compiledFactor, activePrograms))
      return *v2;
    if (features.maxWidth == 8 && features.requests[0][0] > 0 &&
        features.requests[1][0] > 0) {
      if (auto family = transposeRates(profile, "transpose.simt.", simtB8RateNames))
        return sharedByteExchangeCycles(features, *rates, *family, warps, activePrograms);
    }
    if (isPureSubword16W1(features, warps)) {
      if (auto family = transposeRates(profile, "transpose.simt.", simtHwRateNames))
        return sharedSubword16W1Cycles(features, *family, activePrograms);
    }
    if (isPureSubword16W2W4(features, warps)) {
      if (auto family = transposeRates(profile, "transpose.simt.", simtHwW2W4RateNames))
        return sharedSubword16W2W4Cycles(features, *family, warps, activePrograms);
    }
    if (warps == 8 && compiledFactor == 1 && isPureSubword16(features)) {
      if (auto family = transposeRates(profile, "transpose.simt.", simtHwW8RateNames))
        return sharedSubword16W2W4Cycles(features, *family, warps, activePrograms);
    }
    return sharedCycles(features, *rates, warps, activePrograms);
  };
  switch (features.provenance) {
  case transpose::Provenance::RegisterOnly:
    return {0.0, "transpose:register_only"};
  case transpose::Provenance::Ttgir:
    return {sharedPrice(), "transpose:ttgir_exact"};
  case transpose::Provenance::TtirCoalesce:
    return {sharedPrice(), "transpose:ttir_coalesce_inferred"};
  case transpose::Provenance::Fallback:
    return {};
  }
  return {};
}

TransposeMapping
mapTransposeWorkload(StageWorkload &work, const StageModeProfile &profile,
                     const StageImplementation &implementation) {
  TransposeMapping mapping;
  llvm::SmallVector<std::string, 4> handled;
  std::map<int64_t, double> fallback;
  const bool simd = implementation.mode == StageMode::SIMD;
  const auto factor = implementation.superblockFactor;
  const bool useModel =
      !implementation.localScope && implementation.aivSubblocks == 1;
  for (const auto &entry : work.operationCounts) {
    if (!isTransposeWorkload(entry.first()))
      continue;
    const auto decoded = transpose::Workload::decode(entry.first().str());
    const auto price = useModel
                           ? priceTranspose(decoded, profile, simd, factor, factor)
                           : TransposePrice{};
    mapping.addEvidence(price.evidence);
    for (auto [elements, instances] : entry.second) {
      if (price.cycles) {
        mapping.cyclesPerProgram += *price.cycles * instances;
        if (!simd && factor > 1 && *price.cycles > 0) {
          mapping.partialGroupCycles.resize(factor - 1);
          for (int64_t active = 1; active < factor; ++active) {
            const double partial = decoded && !decoded->shape.empty()
                ? *priceTranspose(decoded, profile, false, factor, active).cycles
                : *price.cycles * active / factor;
            mapping.partialGroupCycles[active - 1] += instances * partial;
          }
        }
      } else {
        const auto scale = decoded ? decoded->fallbackInnerExtent : 1;
        const auto limit = std::numeric_limits<int64_t>::max();
        fallback[elements > limit / scale ? limit : elements * scale] += instances;
      }
    }
    handled.push_back(entry.first().str());
  }
  if (handled.empty())
    return mapping;
  for (const auto &key : handled)
    work.operationCounts.erase(key);
  for (auto [elements, instances] : fallback)
    work.operationCounts["layout.transpose"][elements] += instances;
  work.recomputeIssueElements();
  // Shared service already covers the whole physical SuperBlock. The
  // execution resources are per logical program until applySuperBlock.
  if (!simd)
    mapping.cyclesPerProgram /= factor;
  return mapping;
}

} // namespace mlir::ascend::transpose
