#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include "llvm/Support/JSON.h"

namespace mlir::ascend::transpose {

enum SimdRateIndex {
  VsstbWave, ContigRow, VectorWave, ShortIn, ShortOut, GatherIssue, GatherBank,
  GatherWrite, VsstbStartup
};
enum SimtRateIndex {
  Store8, Store16, LoadSubword, Shared32, Shared64, Shared128, Barrier,
  NarrowLatency, WideLatency, B32Chain, B32Sync
};

inline constexpr std::array<std::string_view, 9> simdRateNames = {
    "c_vsstb_wave", "c_contig_row", "c_vec_wave", "c_short_in", "c_short_out",
    "c_gather_issue", "c_gather_bank", "c_gather_write", "c_vsstb_startup"};
enum SimdExtRateIndex { VfStartup, T4ShortRow };
inline constexpr std::array<std::string_view, 2> simdExtRateNames = {
    "c_vf_startup", "c_t4_short_row"};
inline constexpr std::array<std::string_view, 11> simtRateNames = {
    "c_sts_b8", "c_sts_b16", "c_lds_sub", "c_b32", "c_b64", "c_b128",
    "c_bar", "L_narrow", "L_wide", "c_b32_chain", "c_b32_sync"};
inline constexpr int64_t vectorBytes = 256;
inline constexpr int64_t stripeBytes = 32;
inline constexpr int64_t ubBanks = 4;
inline constexpr int64_t warpLanes = 32;
inline constexpr int64_t sharedBankBytes = 4;
inline constexpr int64_t sharedBanks = 32;
inline constexpr double startupCycles = 0.0;

using SimdFeatures = std::array<int64_t, simdRateNames.size()>;
using SimdRates = std::array<double, simdRateNames.size()>;
using SimdExtRates = std::array<double, simdExtRateNames.size()>;
using SimtRates = std::array<double, simtRateNames.size()>;


enum SimtB8RateIndex { B8Sync, B8Chain, B8St8Chain, B8Bw };
inline constexpr std::array<std::string_view, 4> simtB8RateNames = {
    "c_b8_sync", "c_b8_chain", "c_b8_st8_chain", "c_b8_bw"};
using SimtB8Rates = std::array<double, simtB8RateNames.size()>;

enum SimtHwRateIndex { HwIssue, HwInc, HwWrap, HwBw, HwSb };
inline constexpr std::array<std::string_view, 5> simtHwRateNames = {
    "c_hw_issue", "c_hw_inc", "c_hw_wrap", "c_hw_bw", "c_hw_sb"};
using SimtHwRates = std::array<double, simtHwRateNames.size()>;

enum SimtHwW2W4RateIndex { HwW2W4Bar, HwW2W4Req, HwW2W4Bw, HwW2W4Floor };
inline constexpr std::array<std::string_view, 4> simtHwW2W4RateNames = {
    "c_hw_wgt1_bar", "c_hw_wgt1_req", "c_hw_wgt1_bw", "L_hw_wgt1"};
using SimtHwW2W4Rates = std::array<double, simtHwW2W4RateNames.size()>;
inline constexpr std::array<std::string_view, 4> simtHwW8RateNames = {
    "c_hw_w8_bar", "c_hw_wgt1_req", "c_hw_wgt1_bw", "L_hw_wgt1"};

llvm::Error loadRates(llvm::StringRef path, llvm::json::Object &root);

} // namespace mlir::ascend::transpose
