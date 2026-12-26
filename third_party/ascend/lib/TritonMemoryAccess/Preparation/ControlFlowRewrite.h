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

#ifndef TRITON_ASCEND_MEMORY_ACCESS_PREPARATION_CONTROL_FLOW_REWRITE_H
#define TRITON_ASCEND_MEMORY_ACCESS_PREPARATION_CONTROL_FLOW_REWRITE_H

#include "ControlFlowAnalysis.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::triton {
class PointerType;
}

namespace mlir::triton::controlflow {

FailureOr<Value> materializeBaseAddress(Value base, Location loc,
                                        OpBuilder &builder);
Value recoverNativeBase(Value address, triton::PointerType expectedType);

/// Policy-owned description of one value crossing a control-flow boundary.
///
/// `components` contain every runtime value needed to rebuild the original
/// value. A policy may place a selected subset in an expanded SCF signature.
/// `attributes` retain non-SSA metadata. Both layouts are private to the
/// policy; the shared rewrite never interprets pointer-specific fields.
struct DecomposedValue {
  Type originalType;
  SmallVector<Value> components;
  SmallVector<Attribute> attributes;
};

/// Read-only view of the SSA mapping and decompositions visible at the current
/// rewrite point. Policies use it while recursively analyzing pointer
/// producers; the state exists only for one control-flow rewrite attempt.
class ControlFlowRewriteContext {
public:
  ControlFlowRewriteContext(
      const IRMapping &valueMapping,
      const llvm::DenseMap<Value, DecomposedValue> &decomposedValues)
      : valueMapping(valueMapping), decomposedValues(decomposedValues) {}

  Value remap(Value value) const;
  const DecomposedValue *lookup(Value value) const;

private:
  const IRMapping &valueMapping;
  const llvm::DenseMap<Value, DecomposedValue> &decomposedValues;
};

/// Pointer-semantics interface implemented by each decomposition policy.
///
/// The policy decides how its value is decomposed and rebuilt, which components
/// cross loop/if boundaries, and whether two decompositions share a compatible
/// non-carried schema. It carries no mutable state between policy invocations.
class ControlFlowRewritePolicy : public ControlFlowAnalysisPolicy {
public:
  virtual ~ControlFlowRewritePolicy() = default;

  /// Whether results of this ordinary operation need immediate decomposition
  /// after cloning so later operations can reuse their exact component state.
  virtual bool shouldDecomposeOperation(Operation *op) const = 0;

  virtual FailureOr<DecomposedValue>
  decompose(Value value, const ControlFlowRewriteContext &context,
            OpBuilder &builder, Location loc) const = 0;

  virtual Value recompose(const DecomposedValue &value, OpBuilder &builder,
                          Location loc) const = 0;
};

/// Rewrites supported SCF operations from outermost to innermost.
///
/// Applies a previously frozen plan without running value analysis again.
/// Signature expansion, region cloning, terminator rewriting, nested recursion
/// and result replacement are driven solely by operation-level decisions in
/// `plan`.
/// Set `emitDiagnostics` to false for a speculative rewrite on a detached
/// clone whose failure is intentionally treated as an unsupported case.
LogicalResult applyControlFlowRewritePlan(
    ModuleOp module, const ControlFlowRewritePolicy &policy,
    const ControlFlowRewritePlan &plan, bool emitDiagnostics = true);

/// Analyzes the complete decomposition stage before mutating the IR, then
/// applies the frozen plan from outermost to innermost. Pointer semantics
/// remain selected by `policy` so different decompositions share the same SCF
/// plumbing.
/// When `allowUnsupportedFallback` is true, a failed complete rewrite is
/// treated as an unsupported optimization and leaves the input module intact.
LogicalResult rewriteControlFlow(ModuleOp module,
                                 const ControlFlowRewritePolicy &policy,
                                 bool allowUnsupportedFallback = false);

} // namespace mlir::triton::controlflow

#endif // TRITON_ASCEND_MEMORY_ACCESS_PREPARATION_CONTROL_FLOW_REWRITE_H
