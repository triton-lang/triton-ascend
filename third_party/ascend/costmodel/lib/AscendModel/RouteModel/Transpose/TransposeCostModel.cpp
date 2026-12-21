//===- TransposeCostModel.cpp - Transpose workload and pricing ------------===//

#include "AscendModel/RouteModel/Transpose/TransposeCostModel.h"

#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace mlir::ascend {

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
  return layout == other.layout && sourceType == other.sourceType &&
         transposeType == other.transposeType &&
         outputType == other.outputType &&
         inputDivisibility == other.inputDivisibility &&
         outputDivisibility == other.outputDivisibility &&
         truncSegment == other.truncSegment &&
         truncElementBits == other.truncElementBits &&
         inputShape == other.inputShape && order == other.order &&
         elementBits == other.elementBits &&
         logicalElements == other.logicalElements &&
         preservesInnermostAxis == other.preservesInnermostAxis &&
         hasStaticGeometry == other.hasStaticGeometry &&
         legacyInnermostExtent == other.legacyInnermostExtent &&
         legacyFallbackElementsOverride ==
             other.legacyFallbackElementsOverride &&
         directSimdCubeDotRhsOnly == other.directSimdCubeDotRhsOnly;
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
  return llvm::json::Object{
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
      {"source_type", sourceType},
      {"transpose_type", transposeType},
      {"output_type", outputType},
      {"input_divisibility", inputDivisibility},
      {"output_divisibility", outputDivisibility},
      {"layout_kind", layout == TransposeLayout::Dense       ? "dense"
                      : layout == TransposeLayout::DenseRows ? "dense_rows"
                      : layout == TransposeLayout::DynamicMaskedTrunc
                          ? "masked_dynamic_trunc"
                      : layout == TransposeLayout::StridedHalf ? "half_strided"
                                                               : "unknown"},
      {"post_trunc", truncSegment > 0},
      {"physical_features_status", layout == TransposeLayout::Unknown
                                       ? "unknown_layout"
                                       : "candidate_dependent"},
  };
}

llvm::StringRef stringifyTransposePricingMode(TransposePricingMode mode) {
  switch (mode) {
  case TransposePricingMode::LegacyMaterializedFallback:
    return "legacy_materialized_fallback";
  case TransposePricingMode::Physical:
    return "physical";
  case TransposePricingMode::CubeDotRhsAbsorbed:
    return "cube_dot_rhs_absorbed";
  }
  llvm_unreachable("unknown TransposePricingMode");
}

bool isVerifiedSimdCubeDotRhsTarget(llvm::StringRef actualTarget) {
  // Only Ascend950PR_9579 has machine-code disassembly and board equivalence
  // verification for SIMD Cube `LOAD_L1_TO_L0B_2DV2` dot-RHS absorption.
  // Empty targets, profile names (`Ascend950PR/dav-c310`), shared compiler
  // arch aliases (`dav-c310`, shared by 950DT), generic A5 prefixes
  // (`Ascend910_95*`), and unverified `Ascend950PR_*` SKUs must fall back.
  return actualTarget == "Ascend950PR_9579";
}

std::shared_ptr<const TransposeProfile>
readTransposeProfile(const llvm::json::Object *o, double systemMHz) {
  if (!o || o->getInteger("version") != 4 ||
      o->getString("target").value_or("") != "Ascend950PR_9579" ||
      !std::isfinite(systemMHz) || systemMHz <= 0)
    return {};
  auto single = o->getBoolean("apply_single");
  // Fused conversion and scatter exchange share one switch.
  auto pair = o->getBoolean("apply_fused_and_w1");
  if (!single || !pair || o->get("apply_w1"))
    return {};
  auto p = std::make_shared<TransposeProfile>();
  p->applySingle = *single;
  p->applyFusedAndW1 = *pair;
  p->systemMHz = systemMHz;
  auto positive = [&](llvm::StringRef key, double &field) {
    field = o->getNumber(key).value_or(0);
    return std::isfinite(field) && field > 0;
  };
  if (!positive("simt_mhz", p->simtMHz) ||
      !positive("gather_fixed_ns", p->gatherFixed) ||
      !positive("gather_stride_ns", p->gatherStride) ||
      !positive("gather_unaligned_ns", p->gatherUnaligned) ||
      !positive("copy_fixed_ns", p->copyFixed) ||
      !positive("copy_row_ns", p->copyRow) ||
      !positive("copy_loop_ns", p->copyLoop) ||
      !positive("bar_fixed_ticks", p->barFixed) ||
      !positive("bar_slope_ticks", p->barSlope) ||
      !positive("bar_warp_ticks", p->barWarp) ||
      !positive("parallel_slope_ticks", p->parallelSlope) ||
      !positive("fused_fixed_ns", p->fusedFixed) ||
      !positive("fused_slope_ns", p->fusedSlope) ||
      !positive("w4_fixed_ticks", p->w4Fixed) ||
      !positive("w4_pair_ticks", p->w4Pair) ||
      !positive("w1_fixed_ticks", p->w1Fixed) ||
      !positive("w1_pair_ticks", p->w1Pair) ||
      !positive("w1_inactive_ticks", p->w1Inactive) ||
      !positive("w1_bandwidth_ticks", p->w1Bandwidth) ||
      !positive("w1_tail_ticks", p->w1Tail) ||
      !positive("group_knee", p->groupKnee))
    return {};
  return p;
}

llvm::json::Object TransposeQuote::toJSON() const {
  llvm::json::Object result{{"family", family},
                            {"applied", applied},
                            {"t_transpose_system_cycles", systemCycles},
                            {"num_warps", warps},
                            {"factor", factor},
                            {"active_programs", activePrograms},
                            {"owns_truncf", ownsTrunc}};
  result["effective_row_bytes"] = outputRowBytes;
  TransposeSequenceInput input;
  if (programsPerSlot > 0 && factor > 0) {
    input.fullGroupCount = programsPerSlot / factor;
    input.fullGroupFactor = factor;
    input.tailActivePrograms = programsPerSlot % factor;
    input.fullGroupTTransposeSystemCycles = systemCycles;
    input.verifiedSingleGroup = applied;
    result["full_group_count"] = input.fullGroupCount;
    result["tail_active_programs"] = input.tailActivePrograms;
  }
  if (fullCycles > 0) {
    result["full_group_system_cycles"] = fullCycles;
    result["tail_group_system_cycles"] = tailCycles;
    result["last_slot_programs"] = lastSlotPrograms;
    result["last_slot_group_mean_system_cycles"] = lastSlotMeanCycles;
  }
  result["sequence"] = evaluateTransposeSequence(input).toJSON();
  if (exchangeBits) {
    const int64_t requests = 32 * warps * activePrograms * pairsPerThread;
    result["requests_per_direction"] = requests;
    result["payload_bytes_per_direction"] = requests * (exchangeBits / 8);
    result["pairs_per_thread"] = pairsPerThread;
    result["exchange_width_bits"] = exchangeBits;
    result["internal_barrier_count"] = internalBarriers;
  }
  return result;
}

static std::optional<TransposeQuote> physicalQuote(const TransposeWorkload &t,
                                                   StageMode mode, int64_t f,
                                                   const HardwareProfile &hw) {
  if (!hw.transposeProfile || !t.hasStaticGeometry || !t.isValid() ||
      t.legacyFallbackElementsOverride || t.directSimdCubeDotRhsOnly ||
      t.layout == TransposeLayout::Unknown || t.count <= 0 || f <= 0)
    return std::nullopt;
  const auto &p = *hw.transposeProfile;
  const auto &s = t.inputShape;
  const auto w = hw.baseSimtWarpCount;
  const bool dense =
      (t.layout == TransposeLayout::Dense ||
       (mode == StageMode::SIMD && t.layout == TransposeLayout::DenseRows &&
        s.size() == 2)) &&
      t.elementBits == 32 && t.sourceType == "f32" &&
      t.transposeType == "f32" && t.outputType == "f32" &&
      t.inputDivisibility >= 16 && t.outputDivisibility >= 16;
  const bool fused = t.layout == TransposeLayout::DynamicMaskedTrunc &&
                     t.elementBits == 32 && t.sourceType == "f16" &&
                     t.transposeType == "f32" && t.outputType == "f16" &&
                     t.truncSegment > 0 && t.truncElementBits == 16 &&
                     t.inputDivisibility >= 16 && t.outputDivisibility >= 16;
  TransposeQuote q;
  q.warps = w;
  if (hw.logicalProgramCountHint > 0 && hw.physicalCoreCountHint > 0)
    q.programsPerSlot =
        llvm::divideCeil(hw.logicalProgramCountHint, hw.physicalCoreCountHint);
  q.factor = q.activePrograms = f;
  q.applied = p.applySingle;
  auto ns = [&](const char *family, double value) {
    q.family = family;
    q.outputRowBytes = s[t.order.back()] * (fused ? 2 : t.elementBits / 8);
    q.systemCycles = value * p.systemMHz / 1000.0;
    return q;
  };
  const bool simd = mode == StageMode::SIMD;
  auto exchange = [&](const char *family, int64_t bits, int64_t pairs,
                      double ticks) {
    q.family = family;
    q.outputRowBytes = s[t.order.back()] * (bits / 8);
    q.exchangeBits = bits;
    q.internalBarriers = 1;
    q.pairsPerThread = pairs;
    q.systemCycles = ticks * p.systemMHz / p.simtMHz;
    return q;
  };
  if (dense && w == 4 && f == 1 && s.size() >= 3) {
    if (mode == StageMode::SIMT && t.order == std::vector<int32_t>{0, 2, 1} &&
        (s[0] == 2 || s[0] == 4) && s[1] == 8 && (s[2] == 16 || s[2] == 32) &&
        t.logicalElements == s[0] * s[1] * s[2]) {
      int64_t pairs = t.logicalElements / (32 * w);
      if (pairs == 2 || pairs == 4)
        return exchange("w4_b32_3d", 32, pairs, p.w4Fixed + p.w4Pair * pairs);
    }
    if (!simd || !(t.order == std::vector<int32_t>{1, 0, 2} ||
                   t.order == std::vector<int32_t>{0, 2, 1, 3}))
      return std::nullopt;
    int64_t n = s.size() == 4 ? s.front() : 1;
    int64_t rows = s[s.size() - 3], cols = s[s.size() - 2], suffix = s.back();
    if (n > 2 || rows > 6 || cols > 24 || (suffix != 16 && suffix != 32) ||
        t.logicalElements != n * rows * cols * suffix)
      return std::nullopt;
    double copy = p.copyFixed + p.copyRow * n * rows * cols;
    if (n == 1 && rows == 2 && cols >= 6)
      return ns("contiguous", copy);
    if (rows >= 3 && cols >= 4 && cols <= 10 && n * rows * cols >= 24 &&
        n * rows * cols <= 80 && (n == 1 || suffix == 16))
      return ns("contiguous_loop", copy + p.copyLoop * n * cols);
  }
  if (s.size() != 2 || t.order != std::vector<int32_t>{1, 0})
    return std::nullopt;
  const int64_t x = s[0], y = s[1];
  if (x > 128 || y > 320 || x * y != t.logicalElements)
    return std::nullopt;
  if (simd && f == 1) {
    const auto strideClass = std::gcd(y, int64_t(32));
    bool flat = t.layout == TransposeLayout::Dense;
    bool segment = dense && flat && w == 4 && x > 64 && x % 8 == 0 && y >= 16 &&
                   y <= 32 && y % 8 == 0;
    bool half = flat && w == 4 && t.elementBits == 16 &&
                t.inputDivisibility >= 16 && t.outputDivisibility >= 16 &&
                t.transposeType == t.sourceType &&
                t.outputType == t.sourceType &&
                (t.sourceType == "f16" || t.sourceType == "bf16") && x >= 48 &&
                x % 16 == 0 && (y == 16 || y == 32 || y == 64);
    // Plain two-dimensional Gather has identical code across warp counts.
    bool plain =
        dense && (w == 1 || w == 2 || w == 4) &&
        ((x == 64 && y >= 12 && y <= 96 && y % 4 == 0) ||
         (x >= 3 && x < 64 && (y == 8 || y == 16 || y == 32 || y == 64)));
    if (plain || segment || half) {
      // A vector holds 256 bytes. Round each partial segment separately.
      const int64_t bytes = t.elementBits / 8, width = 256 / bytes;
      const int64_t period = std::gcd(bytes * y, int64_t(128));
      int64_t gather = 0;
      for (int64_t col = 0; col < x; col += width)
        gather += y * llvm::divideCeil(std::min(width, x - col) * period, 128);
      const double unaligned = (x * bytes) % 32 ? y : 0;
      return ns(half      ? "half_gather"
                : segment ? "segmented_gather"
                : x == 64 ? "full_gather"
                          : "masked_gather",
                p.gatherFixed + p.gatherStride * gather +
                    p.gatherUnaligned * unaligned);
    }
    if (fused && w == 1 && x == 4 && y >= 48 && y % 16 == 0) {
      q.applied = p.applyFusedAndW1;
      q.ownsTrunc = q.applied;
      return ns("fused_short",
                p.fusedFixed + p.fusedSlope * y * (1 + strideClass / 16));
    }
  }
  if (mode != StageMode::SIMT || (x & (x - 1)) || (y & (y - 1)) ||
      (w != 1 && w != 2 && w != 4) || t.logicalElements % (32 * w))
    return std::nullopt;
  const int64_t r = t.logicalElements / (32 * w);
  // A full-group quote cannot stand in for a partially active tail.
  if ((f == 2 || f == 4) && q.programsPerSlot >= f &&
      q.programsPerSlot % f == 0 &&
      hw.logicalProgramCountHint % hw.physicalCoreCountHint == 0) {
    if (dense && w == 4 && x >= 16 && y >= 16 && y <= 128 &&
        (r == 8 || r == 16 || r == 32)) {
      double single = p.w4Fixed + p.w4Pair * r;
      double grouped = p.w4Fixed * (1 + f) + 2 * p.parallelSlope * r * f;
      return exchange("w4_b32_group", 32, r, std::max(single, grouped));
    }
    if ((w == 2 || w == 4) && (r == 2 || r == 4 || r == 8) &&
        t.layout == TransposeLayout::StridedHalf && t.elementBits == 16 &&
        t.sourceType == "f16" && t.transposeType == "f16" &&
        t.outputType == "f16" && t.outputDivisibility == 2 &&
        ((x == 8 && y >= 16 && y <= 64 && t.inputDivisibility == 8) ||
         (x == 2 && y == 128 && w == 2 && t.inputDivisibility == 16))) {
      const int64_t warps = w * f;
      double low = p.barFixed + p.barSlope * r * (p.groupKnee + warps);
      return exchange("b16_bar_group", 16, r,
                      std::max(low, p.parallelSlope * r * warps) +
                          p.barWarp * warps);
    }
  }
  q.pairsPerThread = r;
  q.outputRowBytes = x * (dense ? 4 : 2);
  double ticks;
  if (dense && w == 4 && f == 1 && x >= 16 && y >= 16 && y <= 128 &&
      (r == 16 || r == 32 || r == 64)) {
    q.family = "w4_b32";
    q.exchangeBits = 32;
    q.internalBarriers = 1;
    ticks = p.w4Fixed + p.w4Pair * r;
  } else {
    const bool strided =
        t.layout == TransposeLayout::StridedHalf && t.elementBits == 16 &&
        t.sourceType == t.transposeType && t.outputType == t.sourceType &&
        (t.sourceType == "f16" || t.sourceType == "bf16") &&
        t.inputDivisibility == 16 && t.outputDivisibility == 2;
    // In these layouts the halfword exchange scatters over 32 LDS segments.
    // Shorter rows coalesce, 2x512 widens, and larger stacked footprints
    // introduce private-stack traffic. Do not extrapolate across those edges.
    if (w != 1 || !(strided || (fused && x == 4)) || (x != 2 && x != 4) ||
        (r != 16 && r != 32) || f > 32 || (f & (f - 1)) || f * r > 256 ||
        q.programsPerSlot < f)
      return std::nullopt;
    q.family = "w1_b16";
    q.exchangeBits = 16;
    q.applied = p.applyFusedAndW1;
    auto group = [&](int64_t active) {
      double low = p.w1Fixed + p.w1Pair * r * p.groupKnee;
      if (f == 1)
        return low * p.systemMHz / p.simtMHz;
      low += p.w1Pair * r * active + p.w1Inactive * (f - active);
      double high =
          p.w1Bandwidth * r * active + p.w1Tail * active * (f - active) / f;
      return std::max(low, high) * p.systemMHz / p.simtMHz;
    };
    q.fullCycles = group(f);
    auto mean = [&](int64_t programs) {
      int64_t full = programs / f, a = programs % f;
      return (full * q.fullCycles + (a ? group(a) : 0.0)) / (full + (a != 0));
    };
    const int64_t a = q.programsPerSlot % f;
    q.tailCycles = a ? group(a) : 0;
    q.systemCycles = mean(q.programsPerSlot);
    // Contiguous V1 chunks: 1024 programs on 56 slots give 53x19 + 17.
    q.lastSlotPrograms =
        1 + (hw.logicalProgramCountHint - 1) % q.programsPerSlot;
    q.lastSlotMeanCycles = mean(q.lastSlotPrograms);
    return q;
  }
  q.systemCycles = ticks * p.systemMHz / p.simtMHz;
  return q;
}

llvm::json::Object TransposeCostResult::toJSON() const {
  llvm::json::Object json{
      {"t_transpose_system_cycles", tTransposeSystemCycles},
      {"operation_completion_system_cycles", operationCompletionCycles},
      {"issue_work_elements", issueWorkElements},
      {"triggers_grid_stride_startup", triggersGridStrideStartup},
      {"pricing_mode", stringifyTransposePricingMode(pricingMode)},
      {"has_pricing_rate", hasPricingRate},
  };
  if (quote)
    json["physical_quote"] = quote->toJSON();
  return json;
}

llvm::json::Object TransposeSequenceResult::toJSON() const {
  llvm::json::Value cyclesValue(nullptr);
  if (tSequenceSystemCycles)
    cyclesValue = *tSequenceSystemCycles;
  return llvm::json::Object{
      {"t_sequence_system_cycles", std::move(cyclesValue)},
      {"applicable", applicable},
      {"aggregation_rule", aggregationRule},
  };
}

TransposeCostResult evaluateTransposeWorkload(
    const TransposeWorkload &workload, const StageModeProfile &modeProfile,
    StageMode mode, bool verifiedSimdCubeDotRhsAbsorption,
    int64_t superblockFactor, const HardwareProfile *hardware) {
  TransposeCostResult result;
  if (mode == StageMode::SIMD && verifiedSimdCubeDotRhsAbsorption &&
      workload.directSimdCubeDotRhsOnly) {
    // Verified on Ascend950PR_9579 (NPUIR 9756b309751b): SIMD Cube absorbs
    // static 2D [1, 0] FP16/BF16 plain `tt.dot` RHS transposes via
    // `LOAD_L1_TO_L0B_2DV2` + `MMAD` with zero UB/SMEM exchange. Remove
    // compute, issue, completion, and transpose-only grid-stride startup while
    // retaining real load/dot/store costs.
    result.pricingMode = TransposePricingMode::CubeDotRhsAbsorbed;
    result.hasPricingRate = true;
    result.triggersGridStrideStartup = false;
    return result;
  }

  if (hardware) {
    result.quote = physicalQuote(workload, mode, superblockFactor, *hardware);
    if (result.quote && (!std::isfinite(result.quote->systemCycles) ||
                         result.quote->systemCycles <= 0))
      result.quote.reset();
    if (result.quote && result.quote->applied) {
      result.pricingMode = TransposePricingMode::Physical;
      result.hasPricingRate = true;
      // SuperBlock replicates per-program compute F times downstream.
      result.tTransposeSystemCycles =
          workload.count * result.quote->systemCycles / superblockFactor;
      return result;
    }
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

TransposeSequenceResult
evaluateTransposeSequence(const TransposeSequenceInput &input) {
  if (input.verifiedSingleGroup && input.fullGroupCount == 1 &&
      input.fullGroupFactor > 0 && input.tailActivePrograms == 0 &&
      std::isfinite(input.fullGroupTTransposeSystemCycles) &&
      input.fullGroupTTransposeSystemCycles > 0)
    return {input.fullGroupTTransposeSystemCycles, true, "single_group"};
  return {};
}

} // namespace mlir::ascend
