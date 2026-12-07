#pragma once

#include "AscendModel/RouteModel/Transpose/TransposeWorkload.h"

namespace mlir::ascend::transpose {

bool isSimdT4Short(const SimdFeatures &features);

bool isSimdT3ShortOut(const SimdFeatures &features);

double simdCycles(const SimdFeatures &features, const SimdRates &rates);

double simdCycles(const SimdFeatures &features, const SimdRates &rates,
                         const SimdExtRates &extRates);

double sharedByteExchangeCycles(const SharedFeatures &features,
                                       const SimtRates &rates,
                                       const SimtB8Rates &b8Rates,
                                       int64_t baseWarps, int64_t factor);

bool isPureSubword16(const SharedFeatures &features);
bool isPureSubword16W1(const SharedFeatures &features,
                              int64_t baseWarps);

double sharedSubword16W1Cycles(const SharedFeatures &features,
                                      const SimtHwRates &hwRates,
                                      int64_t activeSubprograms);

bool isPureSubword16W2W4(const SharedFeatures &features,
                                int64_t baseWarps);

double sharedSubword16W2W4Cycles(const SharedFeatures &features,
                                        const SimtHwW2W4Rates &hwRates,
                                        int64_t baseWarps, int64_t factor);

double sharedCycles(const SharedFeatures &features, const SimtRates &rates,
                           int64_t baseWarps, int64_t factor);

} // namespace mlir::ascend::transpose
