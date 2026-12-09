#pragma once

#include "AscendModel/RouteModel/Transpose/TransposeProfile.h"
#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace mlir::ascend::transpose {

enum class Provenance { Fallback, TtirCoalesce, Ttgir, RegisterOnly };
enum class VfMode { Unknown, Standalone, Fused, F16VsstbStandalone, F16VsstbFusedNegate, F16GatherStandalone };
enum class Consumers { NonDot, CubeOnly, DotOnly };
inline constexpr std::string_view workloadPrefix = "layout.transpose.v6/";
inline constexpr std::string_view v5Prefix = "layout.transpose.v5/";
inline constexpr std::string_view legacyWorkloadPrefix = "layout.transpose.v4/";
inline constexpr std::array<int64_t, 4> baseWarpCounts = {1, 2, 4, 8};

struct SharedFeatures {
  // Unscaled distinct bank words per warp, summed over machine transfers.
  std::array<int64_t, Barrier> bankWords{};
  int64_t maxWidth = 0;
  Provenance provenance = Provenance::Fallback;
  // One request per issued load/store, independent of the number of banks
  // serving it. Columns are b8, b16, b32, b64 and b128.
  std::array<std::array<int64_t, 5>, 2> requests{};

  void add(bool store, int64_t bits, int64_t repetitions, int64_t transactions) {
    const auto index = bits == 8 ? (store ? Store8 : LoadSubword)
                       : bits == 16 ? (store ? Store16 : LoadSubword)
                       : bits == 32 ? Shared32
                       : bits == 64 ? Shared64
                                    : Shared128;
    bankWords[index] += repetitions * transactions;
    const unsigned width = bits == 8 ? 0 : bits == 16 ? 1 : bits == 32 ? 2 : bits == 64 ? 3 : 4;
    requests[store][width] += repetitions;
    maxWidth = std::max(maxWidth, bits);
  }
};

// StageWorkload's per-operation keys carry route-independent evidence, while
// the existing multiplicity map owns dynamic instances and generic work size.
struct Workload {
  // v4 already included the inner extent in its reported element count.
  int64_t fallbackInnerExtent = 1;
  Consumers consumers = Consumers::NonDot;
  std::optional<SimdFeatures> simd;
  std::array<SharedFeatures, baseWarpCounts.size()> shared{};

  VfMode vfMode = VfMode::Unknown;
  bool isPackedF16 = false;
  int64_t elementBits = 0;
  std::vector<int64_t> shape;
  std::vector<unsigned> order;

  bool isFullWidthAlignedGather() const {
    if (!simd || !(*simd)[GatherIssue] || (*simd)[ShortIn] || (*simd)[ShortOut] ||
        order.empty() || order.back() >= shape.size() || order.back() == shape.size() - 1)
      return false;
    return (elementBits == 16 || elementBits == 32) &&
           shape[order.back()] >= 256 * 8 / elementBits;
  }

  std::string encode() const;
  static std::optional<Workload> decode(std::string_view key);
};

} // namespace mlir::ascend::transpose
