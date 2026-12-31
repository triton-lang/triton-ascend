/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright (c) Microsoft Corporation.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#ifndef TRITON_MEMORY_ACCESS_OPTIMIZATION_H
#define TRITON_MEMORY_ACCESS_OPTIMIZATION_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::triton::memory_access {

struct AccessTarget;
void populateSplitCatPatterns(RewritePatternSet &patterns);
void populateMemoryShapePatterns(RewritePatternSet &patterns);

/// Combine complementary reads, then pack disjoint writes on a single AIV.
void combineInterleavedAccesses(ModuleOp module, AccessTarget target);

/// Apply the selected axis order to addresses, masks, data and results.
/// Visit these patterns once after shape and expression normalization.
void populateImplicitPermutePatterns(RewritePatternSet &patterns,
                                     AccessTarget target, bool hasDot,
                                     bool forceExplicitLoadTranspose);

} // namespace mlir::triton::memory_access
#endif
