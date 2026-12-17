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

#ifndef TRITON_MEMORY_ACCESS_ACCESS_FACTS_H
#define TRITON_MEMORY_ACCESS_ACCESS_FACTS_H

#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton::memory_access {

// Facts belong to the complete source IR of one memory-conversion stage.
// Conversion consumes remapped SSA fields; it never resumes the analysis.
using MemoryPointerInfos = llvm::DenseMap<Value, ptr::PtrInfo>;

/// Facts from one stable source module. Source Values remain alive until
/// conversion finishes; no analysis is resumed while operations are rewritten.
struct AccessFacts {
  llvm::DenseMap<OpOperand *, Value> returnedAddresses;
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

Value getMask(Operation *op);

/// Collect addresses, mask components and access properties after source IR
/// preparation. Conversion only consumes this snapshot.
LogicalResult analyzeMemoryAccesses(ModuleOp module, AccessFacts &facts);

inline bool isMemoryPointerType(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    type = tensor.getElementType();
  return isa<triton::PointerType>(type);
}

} // namespace mlir::triton::memory_access
#endif
