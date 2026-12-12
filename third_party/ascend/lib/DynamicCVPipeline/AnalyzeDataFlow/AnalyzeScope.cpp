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

#include "ascend/include/DynamicCVPipeline/AnalyzeDataFlow.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Debug.h"

static constexpr const char *DEBUG_TYPE = "analyze-scope";
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define LDBG(...)                                                              \
  LLVM_DEBUG({                                                                 \
    DBGS();                                                                    \
    llvm::dbgs() << __VA_ARGS__;                                               \
    llvm::dbgs() << "\n";                                                      \
  })

using namespace llvm;
using namespace mlir;
using namespace triton;
using namespace CVPipeline;

namespace {
static bool isVectorScope(scope::ScopeOp scopeOp) {
  auto coreTypeAttr =
      scopeOp->getAttrOfType<hivm::TCoreTypeAttr>(hivm::TCoreTypeAttr::name);
  if (!coreTypeAttr) {
    return false;
  }
  return coreTypeAttr.getTcoretype() == hivm::TCoreType::VECTOR;
}

static bool checkTransferInteraction(mlir::Operation *op) {
  bool hasCVInteraction = false;
  // check v->c data interaction
  if (isa<hivm::CopyOp>(op)) {
    hasCVInteraction = true;
  }
  // check c->v data interaction
  // user with "ssbuffer.add_from_matmul" is not a real c->v data interaction
  if (isa<bufferization::ToTensorOp>(op)) {
    for (Operation *user : op->getUsers()) {
      if (!user->hasAttr(CVPipeline::kAddFromMatmul)) {
        hasCVInteraction = true;
        break;
      }
      for (Operation *userUser : user->getUsers()) {
        if (!isa<scf::YieldOp>(userUser)) {
          hasCVInteraction = true;
          break;
        }
      }
    }
  }

  return hasCVInteraction;
}

static bool checkVecScopeMainLoop(ModuleOp module) {
  bool hasMainLoop = false;
  bool allMainLoopsSatisfy = true;

  module.walk([&](scope::ScopeOp scopeOp) -> WalkResult {
    if (!isVectorScope(scopeOp)) {
      return WalkResult::advance();
    }

    scopeOp.walk([&](Operation *op) -> WalkResult {
      if (!isMainLoopOp(op)) {
        return WalkResult::advance();
      }

      hasMainLoop = true;
      bool hasCVInteraction = false;

      op->walk([&](mlir::Operation *innerOp) -> WalkResult {
        if (innerOp == op) {
          return WalkResult::advance();
        }

        // ops with "ssbuffer.transfer_id" are injected in SplitDataflowPass for
        // data transfer
        if (innerOp->hasAttr(CVPipeline::kTransferId)) {
          hasCVInteraction = checkTransferInteraction(innerOp);
          if (hasCVInteraction) {
            return WalkResult::interrupt();
          }
        }

        return WalkResult::advance();
      });

      // As long as there is a for/while with "ssbuffer.main_loop" that is not a
      // real mainloop, the processing conditions are not met, need to skip.
      if (!hasCVInteraction) {
        allMainLoopsSatisfy = false;
        return WalkResult::interrupt();
      }

      return WalkResult::advance();
    });

    if (!allMainLoopsSatisfy) {
      return WalkResult::interrupt();
    }

    return WalkResult::advance();
  });

  return hasMainLoop && allMainLoopsSatisfy;
}

// A row copy or scalarized GM store stages a matmul result in UB solely
// for addressing. Only recognize the direct, single-use writeback chain.
static bool isStoreOnly(memref::MemorySpaceCastOp view) {
  if (!view->hasOneUse())
    return false;
  Operation *user = *view->user_begin();
  if (auto row = dyn_cast<memref::SubViewOp>(user)) {
    if (!row->hasOneUse())
      return false;
    auto copy = dyn_cast<memref::CopyOp>(*row->user_begin());
    return copy && copy.getSource() == row &&
           isa<BlockArgument>(traceMemDef(copy.getTarget()));
  }
  auto tensor = dyn_cast<bufferization::ToTensorOp>(user);
  if (!tensor || !tensor->hasOneUse())
    return false;
  auto lane = dyn_cast<tensor::ExtractOp>(*tensor->user_begin());
  if (!lane || !lane->hasOneUse())
    return false;
  Value value = lane.getResult();
  if (auto cast = dyn_cast<arith::TruncFOp>(*value.user_begin())) {
    if (!cast->hasOneUse())
      return false;
    value = cast.getResult();
  }
  auto store = dyn_cast<memref::StoreOp>(*value.user_begin());
  if (!store || store.getValue() != value)
    return false;
  Value dst = store.getMemRef();
  if (isa<BlockArgument>(traceMemDef(dst)))
    return true;
  // Lane stores can stage a single element in UB before the GM copy.
  // A second consumer of that buffer would be a real vector dependency.
  auto staging = dst.getDefiningOp<memref::AllocOp>();
  if (!staging || !staging.getType().hasStaticShape() ||
      staging.getType().getNumElements() != 1 || !dst.hasNUses(2))
    return false;
  for (auto *user : dst.getUsers()) {
    auto copy = dyn_cast<memref::CopyOp>(user);
    if (copy && copy.getSource() == dst &&
        copy->getBlock() == store->getBlock() && store->isBeforeInBlock(copy) &&
        isa<BlockArgument>(traceMemDef(copy.getTarget())))
      return true;
  }
  return false;
}

// Keep the existing pipeline for matmuls reusing a cube result from an
// enclosing loop. Their cross-loop dependency survives store lowering.
static bool reusesOuterMatmul(hivm::FixpipeOp fixpipe, Operation *loop) {
  auto matmul = fixpipe.getSrc().getDefiningOp<linalg::MatmulOp>();
  if (!matmul)
    return false;
  return llvm::any_of(matmul.getDpsInputs(), [&](Value input) {
    Operation *producer = getSourceThroughCIntermediateOps(input);
    return isa_and_nonnull<linalg::MatmulOp>(producer) &&
           !loop->isAncestor(producer);
  });
}

static bool isFixpipeToUB(hivm::FixpipeOp fixpipe) {
  auto dst = dyn_cast<MemRefType>(fixpipe.getDst().getType());
  if (!dst)
    return false;
  auto space =
      dyn_cast_if_present<hivm::AddressSpaceAttr>(dst.getMemorySpace());
  return space && space.getAddressSpace() == hivm::AddressSpace::UB;
}

// The VECTOR and CUBE scopes have separate loops with matching IDs. A
// pipeline needs at least one such pair with traffic in both directions.
static bool isMainLoopOnlyCopyOrFixpipe(ModuleOp module) {
  llvm::DenseMap<Attribute, bool> storeOnly;
  module.walk([&](memref::MemorySpaceCastOp view) {
    if (auto id = view->getAttr(CVPipeline::kTransferId))
      storeOnly.try_emplace(id, true).first->second &= isStoreOnly(view);
  });

  struct Traffic {
    bool toCube = false;
    bool toVector = false;
  };
  llvm::DenseMap<IntegerAttr, Traffic> loops;
  module.walk([&](Operation *loop) {
    if (!isa<scf::ForOp, scf::WhileOp>(loop))
      return;
    auto id = loop->getAttrOfType<IntegerAttr>(CVPipeline::kMainLoop);
    if (!id)
      return;
    auto &traffic = loops[id];
    loop->walk([&](Operation *op) {
      if (isa<hivm::CopyOp>(op)) {
        traffic.toCube = true;
        return;
      }
      auto fixpipe = dyn_cast<hivm::FixpipeOp>(op);
      if (!fixpipe || !isFixpipeToUB(fixpipe))
        return;
      if (!storeOnly.lookup(op->getAttr(CVPipeline::kTransferId)) ||
          reusesOuterMatmul(fixpipe, loop))
        traffic.toVector = true;
    });
  });
  return !loops.empty() && llvm::none_of(loops, [](const auto &entry) {
    return entry.second.toCube && entry.second.toVector;
  });
}

static LogicalResult verifyMainLoop(ModuleOp module) {
  bool hasMainLoopOp = false;
  module.walk([&](Operation *op) {
    if (isMainLoopOp(op)) {
      hasMainLoopOp = true;
    }
  });

  if (!hasMainLoopOp) {
    LDBG("[INFO]: No cycle of multiple iterations, the DynamicCVPipeline pass "
         "will be interrupted, and resumed to the original workflow.");
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_IGNORED);
    return failure();
  }

  if (!checkVecScopeMainLoop(module)) {
    LDBG("[INFO]: No op beside matmul add in vector main loop.");
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_IGNORED);
    return failure();
  };

  if (isMainLoopOnlyCopyOrFixpipe(module)) {
    LDBG("[INFO]: One-way CV interaction for fallback.");
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_IGNORED);
    return failure();
  }

  return success();
}

} // namespace

void AnalyzeScopePass::runOnOperation() {
  ModuleOp module = getOperation();

  if (CVPipeline::hasFallbackAttr(module)) {
    return;
  }

  LDBG("Before AnalyzeScope:\n" << module << "\n");

  if (failed(verifyMainLoop(module))) {
    return;
  }

  LDBG("After AnalyzeScope:\n" << module << "\n");
}

namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createAnalyzeScopePass() {
  return std::make_unique<AnalyzeScopePass>();
}

} // namespace triton
} // namespace mlir
