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

#ifndef TRITON_MEMORY_ACCESS_LOWERING_H
#define TRITON_MEMORY_ACCESS_LOWERING_H

#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "TritonMemoryAccess/Conversion/MemoryPointer.h"
#include "Utils/Utils.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton::memory_access {

/// Facts from one stable source module. Source Values remain alive until
/// conversion finishes; no analysis is resumed while operations are rewritten.
struct AccessFacts {
  MemoryPointerInfos pointers;
  // Shared masks are decomposed once, then reused by every access to them.
  llvm::DenseMap<Value, MaskDecomposition> masks;
  // Ordinary loads and stores inherit PtrAnalysis's no-overflow contract.
  // Only atomic block lowering requires a separate source-width proof.
  llvm::DenseSet<Operation *> blockAtomicCandidates;
  llvm::DenseMap<Value, Value> laneBaseAddresses;
  llvm::DenseSet<Operation *> volatileLoads;
  llvm::DenseSet<Operation *> pairedLoads;
  // First load -> adjacent companion sharing one contiguous read per row.
  llvm::DenseMap<Operation *, LoadOp> adjacentLoads;
};

/// Collect addresses, mask components and access properties after source IR
/// preparation. Conversion only consumes this snapshot.
LogicalResult analyzeMemoryAccesses(ModuleOp module, AccessFacts &facts);

/// Register one entry per TT memory op. Each entry selects a structured
/// implementation before the general exact-address fallback. Once selected,
/// an emission error fails conversion. Both paths use the same pointer facts.
void populateAccessPatterns(RewritePatternSet &patterns,
                            const TypeConverter &typeConverter,
                            const AccessFacts &facts, bool compileOn91095,
                            triton::ascend::CompileMode compileMode,
                            bool singleAiv);

/// Lower Ascend indirect, strided, gather/scatter and indexed memory helpers.
void populateAscendMemoryOpPatterns(RewritePatternSet &patterns,
                                    const MemoryPointerInfos &infos);

} // namespace mlir::triton::memory_access

#endif // TRITON_MEMORY_ACCESS_LOWERING_H
