#include "TritonBufferOpt/TritonBufferOptPass.h"
#include "TritonBufferOpt/BufferOptimizations.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::triton {

#define GEN_PASS_DEF_TRITONBUFFEROPT
#include "ascend/include/TritonBufferOpt/Passes.h.inc"

namespace {

struct TritonBufferOptPass
    : public impl::TritonBufferOptBase<TritonBufferOptPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect,
                    linalg::LinalgDialect, memref::MemRefDialect,
                    scf::SCFDialect, tensor::TensorDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    bufferopt::foldIndexBroadcast(module);
    bufferopt::coalesceGroupedRowCopies(module);
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createTritonBufferOptPass() {
  return std::make_unique<TritonBufferOptPass>();
}

} // namespace mlir::triton
