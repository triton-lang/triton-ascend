/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#ifndef TRITON_MEMORY_ACCESS_PREPARATION_H
#define TRITON_MEMORY_ACCESS_PREPARATION_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::triton::memory_access {

/// Normalize source pointer operands and scalar stores/atomics before analysis.
void populateMemoryOpPreparationPatterns(RewritePatternSet &patterns);

/// Restore floating-point atomic min/max before pointer normalization.
void populateAtomicMaxMinPatterns(RewritePatternSet &patterns);

/// Expand descriptor accesses into ordinary Triton memory operations.
LogicalResult expandMemoryDescriptors(ModuleOp module);

/// Fold repeated-address broadcasts and split cat accesses before analysis.
void populateMemoryShapePatterns(RewritePatternSet &patterns);

/// Normalize pointer expressions and unclaimed control-flow signatures.
void populateMemoryCanonicalizationPatterns(RewritePatternSet &patterns);

/// Peel invariant shape operations from loop-carried tensor values.
void populateSimplifyTensorIterArgsPatterns(RewritePatternSet &patterns);

/// Apply the selected axis order to addresses, masks, data and results.
/// Visit these patterns once after shape and expression normalization.
void populateImplicitPermutePatterns(RewritePatternSet &patterns,
                                     bool compileOn91095, bool hasDot,
                                     bool forceExplicitLoadTranspose);

} // namespace mlir::triton::memory_access
#endif
