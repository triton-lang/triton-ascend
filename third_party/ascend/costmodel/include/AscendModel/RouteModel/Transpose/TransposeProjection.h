#pragma once

#include "AscendModel/RouteModel/Transpose/TransposeWorkload.h"

namespace mlir::ascend::transpose {

int64_t ceilDiv(int64_t n, int64_t d);

std::optional<SimdFeatures>
simdFeatures(const std::vector<int64_t> &shape,
             const std::vector<unsigned> &order, int64_t elementBytes,
             bool vsstbType, bool fullI8Gather);

} // namespace mlir::ascend::transpose
