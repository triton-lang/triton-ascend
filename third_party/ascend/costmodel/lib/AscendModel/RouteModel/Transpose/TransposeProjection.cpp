#include "AscendModel/RouteModel/Transpose/TransposeProjection.h"
#include <limits>

namespace mlir::ascend::transpose {

int64_t ceilDiv(int64_t n, int64_t d) {
  return n / d + (n % d != 0);
}

std::optional<SimdFeatures>
simdFeatures(const std::vector<int64_t> &shape,
             const std::vector<unsigned> &order, int64_t elementBytes,
             bool vsstbType, bool fullI8Gather) {
  if (shape.size() < 2 || order.size() != shape.size() || elementBytes <= 0 ||
      elementBytes > 4)
    return std::nullopt;
  std::vector<int64_t> bytesStride(shape.size());
  int64_t tileBytes = elementBytes;
  for (size_t axis = shape.size(); axis-- > 0;) {
    if (shape[axis] <= 0 ||
        shape[axis] > std::numeric_limits<int64_t>::max() / tileBytes)
      return std::nullopt;
    bytesStride[axis] = tileBytes;
    tileBytes *= shape[axis];
  }
  std::vector<bool> seen(shape.size());
  for (auto axis : order) {
    if (axis >= shape.size() || seen[axis])
      return std::nullopt;
    seen[axis] = true;
  }

  SimdFeatures features{};
  const auto inputRow = shape.back() * elementBytes;
  const auto outputRow = shape[order.back()] * elementBytes;
  if (order.back() == shape.size() - 1 && inputRow < vectorBytes) {
    const auto waves = ceilDiv(tileBytes, vectorBytes);
    if (shape.size() == 3 && vsstbType && inputRow == stripeBytes) {
      // The exchange pays one fixed bank-settling latency plus a per-wave
      // transfer service; measured on three clean training geometries.
      features[VsstbStartup] = 1;
      features[VsstbWave] = waves;
      return features;
    }
    if (inputRow < stripeBytes) {
      features[ShortIn] = tileBytes / inputRow;
      features[ShortOut] = tileBytes / outputRow;
    } else {
      features[ContigRow] = tileBytes / inputRow;
    }
    features[VectorWave] = waves;
    return features;
  }

  if (elementBytes == 1 && !fullI8Gather)
    return std::nullopt;
  const auto outputRows = tileBytes / outputRow;
  const auto inner = order.back();
  const auto gatherLanes = vectorBytes / elementBytes;
  const auto i8Factor = elementBytes == 1 ? 2 : 1;
  features[GatherIssue] =
      i8Factor * outputRows * ceilDiv(outputRow, vectorBytes);
  for (int64_t row = 0; row < outputRows; ++row) {
    int64_t origin = 0;
    auto coordinates = row;
    for (size_t d = order.size() - 1; d-- > 0;) {
      const auto axis = order[d];
      origin += (coordinates % shape[axis]) * bytesStride[axis];
      coordinates /= shape[axis];
    }
    for (int64_t start = 0; start < shape[inner]; start += gatherLanes) {
      std::array<int64_t, ubBanks> stripeCounts{};
      int64_t previousStripe = -1;
      const auto length = std::min(gatherLanes, shape[inner] - start);
      for (int64_t lane = 0; lane < length; ++lane) {
        const auto address = origin + (start + lane) * bytesStride[inner];
        const auto stripe = address / stripeBytes;
        if (stripe != previousStripe) {
          ++stripeCounts[stripe % ubBanks];
          previousStripe = stripe;
        }
      }
      features[GatherBank] +=
          i8Factor * (*std::max_element(stripeCounts.begin(),
                                       stripeCounts.end()) - 1);
    }
  }
  if (inputRow < stripeBytes)
    features[ShortIn] = tileBytes / inputRow;
  if (outputRow < stripeBytes)
    features[ShortOut] = outputRows;
  else if (order.back() != shape.size() - 1)
    // VSTI completes gather destination stores in 32-byte blocks. The rate
    // is calibrated on moved-inner-axis (VGATHER-lowered) geometries only;
    // last-axis-preserving shapes keep the transfer-service pricing.
    features[GatherWrite] = outputRows * ceilDiv(outputRow, stripeBytes);
  return features;
}

} // namespace mlir::ascend::transpose
