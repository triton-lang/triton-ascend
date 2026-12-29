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

#ifndef TRITON_MEMORY_ACCESS_ACCESS_LAYOUT_H
#define TRITON_MEMORY_ACCESS_ACCESS_LAYOUT_H

#include "TritonMemoryAccess/Analysis/PtrAnalysisInfo.h"

namespace mlir::triton::memory_access {
/// Prove that lanes covering laneWidth consecutive elements do not alias.
bool hasDisjointLanes(ArrayRef<int64_t> shape, ArrayRef<OpFoldResult> strides,
                      int64_t laneWidth);
bool hasDisjointLanes(const ptr::OffsetInfo &offsets, int64_t laneWidth = 1);

/// Count the contiguous suffix starting from the proven innermost run.
uint64_t getContiguousBytes(const ptr::OffsetInfo &offsets, Type element,
                            int64_t innerRun);

/// Choose a profitable, rank-preserving axis permutation from shared facts.
/// The result maps new axes to original axes; empty means keep the layout.
/// This is layout policy only: it neither analyzes SSA nor materializes IR.
SmallVector<int32_t> getMemoryAccessPermutation(const ptr::PtrInfo &pointer);

/// Count adjacent elements in the given logical axis order. Unknown axes stop
/// the contiguous region; their placeholder stride is never a broadcast proof.
int64_t getContiguousElements(const ptr::OffsetInfo &offsets,
                              ArrayRef<int32_t> order);
} // namespace mlir::triton::memory_access
#endif
