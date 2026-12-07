#include "AscendModel/RouteModel/Transpose/TransposeEngineModels.h"
#include <limits>

namespace mlir::ascend::transpose {

bool isSimdT4Short(const SimdFeatures &features) {
  return features[GatherIssue] == 0 && features[VectorWave] > 0 &&
         features[ShortIn] > 0 && features[ShortOut] > 0;
}

bool isSimdT3ShortOut(const SimdFeatures &features) {
  return features[GatherIssue] > 0 && features[ShortOut] > 0;
}

double simdCycles(const SimdFeatures &features, const SimdRates &rates) {
  double cycles = startupCycles;
  for (size_t i = 0; i < features.size(); ++i)
    cycles += features[i] * rates[i];
  return cycles;
}

double simdCycles(const SimdFeatures &features, const SimdRates &rates,
                         const SimdExtRates &extRates) {
  // T4 short-row (VLDAS+VLDUI+VSTUI+VSTAI, <32B): pays universal VF launch
  // startup plus wave-independent per-row service (decoupled from T3 short-out
  // which serializes every row with SMEM_BAR.VST_VLD). Calibrated on CDX-018;
  // blind holdout verified at 6.10% max 3-round error (CDX-025).
  if (isSimdT4Short(features))
    return startupCycles + extRates[VfStartup] +
           features[ShortIn] * extRates[T4ShortRow];
  // T3 short-out (VGATHER2+VSTUI+VSTAI+SMEM_BAR.VST_VLD, output row <32B):
  // universal VF launch startup plus gather issue/bank and short-out row cost.
  // Blind holdouts verified at 0.30% and 0.19% max 3-round error (CDX-025).
  if (isSimdT3ShortOut(features))
    return extRates[VfStartup] + simdCycles(features, rates);
  return simdCycles(features, rates);
}

double sharedByteExchangeCycles(const SharedFeatures &features,
                                       const SimtRates &rates,
                                       const SimtB8Rates &b8Rates,
                                       int64_t baseWarps, int64_t factor) {
  // SIMT shared-memory exchanges involving 8-bit accesses (STS.b8 or LDS.u8:
  // PURE_B8, MIX_B16_U8, MIX_B32_B8 W1, MIX_B32_U8 W4). W==1 pays 1x sync
  // round-trip fill; W>1 pays 2x barrier sync, plus max(per-warp request chain,
  // active-warp bank-word throughput). Calibrated on n=27 clean 3-round probes
  // including CDX-020 (26/27 in-sample, 24/27 3-round LGOO; AGY-005).
  const double sync = (baseWarps > 1 ? 2.0 : 1.0) * b8Rates[B8Sync];
  const int64_t reqSt8 = features.requests[1][0];
  int64_t reqOther = 0;
  for (size_t w = 0; w < 5; ++w) {
    reqOther += features.requests[0][w];
    if (w != 0)
      reqOther += features.requests[1][w];
  }
  const double chain = b8Rates[B8Chain] * static_cast<double>(reqOther) +
                       b8Rates[B8St8Chain] * static_cast<double>(reqSt8);
  const double subBw = static_cast<double>(
      features.bankWords[Store8] + features.bankWords[Store16] +
      features.bankWords[LoadSubword]);
  const double wideSvc = features.bankWords[Shared32] * rates[Shared32] +
                         features.bankWords[Shared64] * rates[Shared64] +
                         features.bankWords[Shared128] * rates[Shared128];
  const double service = static_cast<double>(baseWarps * factor) *
                         (b8Rates[B8Bw] * subBw + wideSvc);
  return startupCycles + sync + std::max(chain, service);
}

bool isPureSubword16(const SharedFeatures &features) {
  return features.maxWidth == 16 &&
         features.bankWords[Store8] == 0 && features.requests[0][0] == 0 &&
         features.requests[1][0] == 0 && features.requests[0][1] > 0 &&
         features.requests[1][1] > 0;
}

bool isPureSubword16W1(const SharedFeatures &features, int64_t baseWarps) {
  return baseWarps == 1 && isPureSubword16(features);
}

double sharedSubword16W1Cycles(const SharedFeatures &features,
                                      const SimtHwRates &hwRates,
                                      int64_t activeSubprograms) {
  // Pure 16-bit halfword exchanges (STS.b16 + LDS.u16) at baseWarps == 1:
  // 4-subcore, 4-scoreboard (ws:0..3) issue + bank-word contention model
  // calibrated on 19 approved independent halfword training probes and
  // zero-shot validated on 6 partial-tail probes (AGY-004 / CDX-015 / CDX-016).
  const double nPairs =
      0.5 * static_cast<double>(features.requests[0][1] +
                                features.requests[1][1]);
  const double totBw = static_cast<double>(features.bankWords[Store16] +
                                           features.bankWords[LoadSubword]);
  const double activeWarps = static_cast<double>(activeSubprograms);
  const double excessPairs = std::max(0.0, nPairs - 4.0);
  const double wrapBubble = nPairs > 4.0 ? 4.0 * hwRates[HwWrap] : 0.0;
  const double lat =
      hwRates[HwIssue] * nPairs + hwRates[HwBw] * totBw + wrapBubble +
      (activeWarps - 1.0) *
          (hwRates[HwInc] * totBw + hwRates[HwWrap] * excessPairs);
  const double sbMult =
      (nPairs > 4.0 && activeWarps > 4.0) ? (1.0 + hwRates[HwSb]) : 1.0;
  const double tput = activeWarps * hwRates[HwBw] * totBw * sbMult;
  return startupCycles + std::max(lat, tput);
}

bool isPureSubword16W2W4(const SharedFeatures &features,
                                int64_t baseWarps) {
  return (baseWarps == 2 || baseWarps == 4) && isPureSubword16(features);
}

double sharedSubword16W2W4Cycles(const SharedFeatures &features,
                                        const SimtHwW2W4Rates &hwRates,
                                        int64_t baseWarps, int64_t factor) {
  // Pure 16-bit halfword exchanges (STS.b16 + LDS.u16) at baseWarps in {2, 4}:
  // two-barrier sync plus per-warp request chain and active-warp bank-word
  // service, bounded below by the minimum round-trip floor. Calibrated on
  // n=33 clean 3-round W2/W4 probes incl. CDX-026 mSyNZX W2 F2; real-TTIR
  // blind replay passed 4/4 (2/2 unseen + 2/2 F extrap, CDX-036). W==8 stays
  // on sharedCycles() pending independent W==8 training calibration.
  const double reqs = static_cast<double>(features.requests[0][1] +
                                          features.requests[1][1]);
  const double totBw = static_cast<double>(features.bankWords[Store16] +
                                           features.bankWords[LoadSubword]);
  const double service = 2.0 * hwRates[HwW2W4Bar] +
                         hwRates[HwW2W4Req] * reqs +
                         static_cast<double>(baseWarps * factor) *
                             hwRates[HwW2W4Bw] * totBw;
  return startupCycles + std::max(hwRates[HwW2W4Floor], service);
}

double sharedCycles(const SharedFeatures &features, const SimtRates &rates,
                           int64_t baseWarps, int64_t factor) {
  // 32-bit exchanges serialize as a dependent shared-memory request chain
  // that lower-bounds the flat throughput service; the sync overhead applies
  // once per exchange. Calibrated on 50 b32 training geometries with
  // leave-geometry-group-out at 29/50 within 10% (see doc 38, 2026-12-01).
  if (features.maxWidth == 32 && features.bankWords[Store8] == 0 &&
      features.bankWords[Store16] == 0 && features.bankWords[LoadSubword] == 0) {
    const int64_t requests =
        features.requests[0][2] + features.requests[1][2];
    double service = 0.0;
    for (size_t i = 0; i < features.bankWords.size(); ++i)
      service += baseWarps * factor * features.bankWords[i] * rates[i];
    return startupCycles +
           (baseWarps > 1 ? 2.0 * rates[B32Sync] : 0.0) +
           std::max(rates[B32Chain] * requests, service);
  }
  // Memory rates are cycles_per_bank_word_transaction. The address-derived
  // bankWords already counts the extra words in b64 and b128 accesses.
  double service = baseWarps == 1 ? 0.0 : 2.0 * rates[Barrier];
  for (size_t i = 0; i < features.bankWords.size(); ++i)
    service += baseWarps * factor * features.bankWords[i] * rates[i];
  const auto floor = features.maxWidth > 64 ? WideLatency : NarrowLatency;
  return startupCycles + std::max(rates[floor], service);
}

} // namespace mlir::ascend::transpose
