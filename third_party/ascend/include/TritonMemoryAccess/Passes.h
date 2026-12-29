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

#ifndef TRITON_MEMORY_ACCESS_PASSES_H
#define TRITON_MEMORY_ACCESS_PASSES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::triton {

#define GEN_PASS_DECL
#include "ascend/include/TritonMemoryAccess/Passes.h.inc"

std::unique_ptr<OperationPass<ModuleOp>> createTritonDecomposePointersPass();
/// Optimize accesses with expanded descriptors and decomposed pointer slots.
std::unique_ptr<OperationPass<ModuleOp>> createTritonOptimizeMemoryAccessPass(
    const TritonMemoryAccessOptions &options = {});
std::unique_ptr<OperationPass<ModuleOp>>
createTritonCanonicalizeMemoryAccessPass();
/// Consumes the source IR produced by triton-canonicalize-memory-access.
std::unique_ptr<OperationPass<ModuleOp>> createTritonConvertMemoryAccessPass(
    const TritonMemoryAccessOptions &options = {});

/// Append Decompose, Optimize, Canonicalize and Convert in replay order.
void addTritonMemoryAccessPasses(OpPassManager &pipeline,
                                 const TritonMemoryAccessOptions &options);

/// Lower Triton memory operations and pointer transports. Numerical tensors
/// stay in SSA for subsequent target and computation passes.
std::unique_ptr<OperationPass<ModuleOp>>
createTritonMemoryAccessPass(const TritonMemoryAccessOptions &options = {});

#define GEN_PASS_REGISTRATION
#include "ascend/include/TritonMemoryAccess/Passes.h.inc"

} // namespace mlir::triton

#endif // TRITON_MEMORY_ACCESS_PASSES_H
