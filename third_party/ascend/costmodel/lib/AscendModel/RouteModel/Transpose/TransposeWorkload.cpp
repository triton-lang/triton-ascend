#include "AscendModel/RouteModel/Transpose/TransposeWorkload.h"
#include <charconv>

namespace mlir::ascend::transpose {

std::string Workload::encode() const {
    std::string key(workloadPrefix);
    auto append = [&](int64_t value) {
      key += std::to_string(value);
      key += '/';
    };
    append(static_cast<int64_t>(consumers));
    append(fallbackInnerExtent);
    append(simd.has_value());
    if (simd)
      for (auto value : *simd)
        append(value);
    for (const auto &candidate : shared) {
      append(static_cast<int64_t>(candidate.provenance));
      append(candidate.maxWidth);
      for (auto value : candidate.bankWords)
        append(value);
    }
    for (const auto &candidate : shared)
      for (const auto &direction : candidate.requests)
        for (auto count : direction)
          append(count);
    append(elementBits);
    append(shape.size());
    for (auto extent : shape)
      append(extent);
    for (auto axis : order)
      append(axis);
    append(static_cast<int64_t>(vfMode));
    if (isPackedF16)
      append(1);
    return key;
  }

  std::optional<Workload> Workload::decode(std::string_view key) {
    const bool legacy = key.substr(0, legacyWorkloadPrefix.size()) == legacyWorkloadPrefix;
    const bool v5 = key.substr(0, v5Prefix.size()) == v5Prefix;
    if (!legacy && !v5 && key.substr(0, workloadPrefix.size()) != workloadPrefix)
      return std::nullopt;
    key.remove_prefix(legacy ? legacyWorkloadPrefix.size() : workloadPrefix.size());
    constexpr std::string_view alternatingHalf = "ctx.half.alt2/";
    if (!legacy && !v5 && key.size() >= alternatingHalf.size() &&
        key.substr(key.size() - alternatingHalf.size()) == alternatingHalf)
      key.remove_suffix(alternatingHalf.size());
    constexpr std::string_view alternatingF32 = "ctx.f32.alt2/";
    if (!legacy && !v5 && key.size() >= alternatingF32.size() &&
        key.substr(key.size() - alternatingF32.size()) == alternatingF32)
      key.remove_suffix(alternatingF32.size());
    auto take = [&](int64_t &value) {
      const size_t slash = key.find('/');
      if (slash == std::string_view::npos)
        return false;
      const auto *end = key.data() + slash;
      const auto result = std::from_chars(key.data(), end, value);
      if (result.ec != std::errc{} || result.ptr != end || value < 0)
        return false;
      key.remove_prefix(slash + 1);
      return true;
    };
    Workload result;
    int64_t owner, hasSimd;
    if (!take(owner) || owner > static_cast<int64_t>(Consumers::DotOnly) ||
        (!legacy && (!take(result.fallbackInnerExtent) || result.fallbackInnerExtent == 0)) ||
        !take(hasSimd) || hasSimd > 1)
      return std::nullopt;
    result.consumers = static_cast<Consumers>(owner);
    if (hasSimd) {
      // Legacy v4 SIMD keys carry a different feature-vector layout; they are
      // rejected here so such workloads fall back to the generic pricing
      // instead of silently misparsing the shared-feature blocks.
      if (legacy)
        return std::nullopt;
      result.simd.emplace();
      for (auto &value : *result.simd)
        if (!take(value))
          return std::nullopt;
    }
    for (auto &candidate : result.shared) {
      int64_t provenance;
      if (!take(provenance) ||
          provenance > static_cast<int64_t>(Provenance::RegisterOnly) ||
          !take(candidate.maxWidth))
        return std::nullopt;
      candidate.provenance = static_cast<Provenance>(provenance);
      for (auto &value : candidate.bankWords)
        if (!take(value))
          return std::nullopt;
    }
    if (!legacy && !key.empty())
      for (auto &candidate : result.shared)
        for (auto &direction : candidate.requests)
          for (auto &count : direction)
            if (!take(count))
              return std::nullopt;
    if (!legacy && !v5) {
      int64_t rank;
      if (!take(result.elementBits) || !take(rank) || rank < 1 ||
          static_cast<size_t>(rank) > key.size() / 4)
        return std::nullopt;
      result.shape.resize(rank);
      for (auto &extent : result.shape)
        if (!take(extent) || extent <= 0)
          return std::nullopt;
      std::vector<bool> seen(rank);
      for (int64_t i = 0; i < rank; ++i) {
        int64_t axis;
        if (!take(axis) || axis >= rank || seen[axis])
          return std::nullopt;
        seen[axis] = true;
        result.order.push_back(axis);
      }
      if (!key.empty()) {
        int64_t vf;
        if (!take(vf) || vf > static_cast<int64_t>(VfMode::F16GatherStandalone))
          return std::nullopt;
        result.vfMode = static_cast<VfMode>(vf);
        if (!key.empty()) {
          int64_t type;
          if (!take(type) || type != 1 || result.elementBits != 16)
            return std::nullopt;
          result.isPackedF16 = true;
        }
      }
    }
    return key.empty() ? std::optional<Workload>(result) : std::nullopt;
  }

} // namespace mlir::ascend::transpose
