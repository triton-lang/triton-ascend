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

#ifndef TRITON_ADAPTER_CONVERSION_TRITONTOLINALG_H
#define TRITON_ADAPTER_CONVERSION_TRITONTOLINALG_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "ascend/include/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <string>

#define GEN_PASS_CLASSES
#include "ascend/include/TritonToLinalg/Passes.h.inc"

namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createTritonToLinalgPass();

std::unique_ptr<OperationPass<ModuleOp>>
createTritonToLinalgPass(bool globalKernel, bool namedOps,
                         bool enableNd2nzOnVector, bool compileOn91095);

} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace triton;
const std::string globalKernelAttr = "global_kernel";
const std::string kernelMixModeName = "mix_mode";
const std::string kernelParallelModeName = "parallel_mode";

class TritonTypeConverter : public mlir::TypeConverter {
public:
  explicit TritonTypeConverter();
};

class TritonToLinalgPass : public TritonToLinalgBase<TritonToLinalgPass> {

private:
  LogicalResult convertRemainingComputations(ModuleOp moduleOp);
  LogicalResult finalizeLoweredModule(ModuleOp moduleOp, bool hasCubeOps,
                                      bool hasSimtOps);

  LogicalResult addRuntimeWorkspaceArguments(ModuleOp module);
  void repairUnknownLocations(ModuleOp moduleOp);

  void convertTTFunc(triton::FuncOp func, const bool existDot,
                     const bool existSIMTOp);

  LogicalResult convertMultipleBlockControlFlow(Operation *funcOp,
                                                OpBuilder &builder);
  // 处理嵌套的if/else
  scf::IfOp transformNestedIfElse(Operation &nestedBranch, OpBuilder &builder);

  void addDynamicLegal(ConversionTarget &target,
                       TritonTypeConverter &tritonTypeConverter);

  void populateTritonToLinalgConversionPatterns(TypeConverter &typeConverter,
                                                RewritePatternSet &patterns);

public:
  TritonToLinalgPass() = default;

  TritonToLinalgPass(bool globalKernel, bool namedOps, bool enableNd2nzOnVector,
                     bool compileOn91095) {
    this->globalKernel = globalKernel;
    this->namedOps = namedOps;
    this->enableNd2nzOnVector = enableNd2nzOnVector;
    this->compileOn91095 = compileOn91095;
  }

  void getDependentDialects(DialectRegistry &registry) const override;

  void runOnOperation() override;
};

#endif // TRITON_ADAPTER_CONVERSION_TRITONTOLINALG_H
