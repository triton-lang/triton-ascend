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

#ifndef TRITON_ASCEND_TRITON_CONTROL_FLOW_OPT_BLOCK_PTR_DECOMPOSE_H
#define TRITON_ASCEND_TRITON_CONTROL_FLOW_OPT_BLOCK_PTR_DECOMPOSE_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::triton::controlflow {

// Compatibility only: the pinned Triton-distributed-ascend still includes
// this path in TritonDistributedToHIVM to lower distributed.consume_token.
// TritonMemoryAccess owns the implementation.
// TODO: Remove this header and its includes once the plugin migrates off
// this path.
/// Apply a type-preserving operation on a block pointer's scalar base.
/// Operand zero and the single result are the pointer; trailing operands
/// (e.g. a dependency token) are forwarded at the original operation site.
LogicalResult rewriteBlockPtrBaseOps(ModuleOp module, StringRef opName);

} // namespace mlir::triton::controlflow

#endif // TRITON_ASCEND_TRITON_CONTROL_FLOW_OPT_BLOCK_PTR_DECOMPOSE_H
