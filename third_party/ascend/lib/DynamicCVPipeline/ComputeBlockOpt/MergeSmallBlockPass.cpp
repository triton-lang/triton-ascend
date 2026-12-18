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

#include "ascend/include/DynamicCVPipeline/Common/BlockDependencyGraph.h"
#include "ascend/include/DynamicCVPipeline/Common/MemoryEffectsTracker.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "ascend/include/DynamicCVPipeline/ComputeBlockOpt/Common.h"
#include "ascend/include/DynamicCVPipeline/ComputeBlockOpt/Passes.h"
#include "ascend/include/DynamicCVPipeline/PlanComputeBlock/Common.h"
#include "ascend/include/DynamicCVPipeline/PlanComputeBlock/ComputeBlockIdManager.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Support/WalkResult.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <utility>

static constexpr const char *DEBUG_TYPE = "merge-small-block";
#define LOG_DEBUG(...)                                                         \
  LLVM_DEBUG(llvm::dbgs() << " [" << DEBUG_TYPE << "] " << __VA_ARGS__ << "\n")

using namespace mlir;
using namespace triton;

namespace mlir {
namespace triton {

class MergeSmallBlockPass
    : public PassWrapper<MergeSmallBlockPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MergeSmallBlockPass)

  MergeSmallBlockPass() = default;

  StringRef getArgument() const override { return "merge-small-block"; }

  StringRef getDescription() const override {
    return "Merge small compute blocks (<= 3 ops) into their operand or user "
           "block";
  }
  void runOnOperation() override;

private:
  const int MIN_VF_SIZE = 3;
};

// A copy block is only worth rejecting when its tile dwarfs the tensors the
// block takes from its own MLIR block.
// A smaller margin means the block also reduces a second tensor of comparable
// size, where a merge can still pay off.
static constexpr int64_t kTileToDepRatio = 64;

static int cntComputeOps(const llvm::ArrayRef<Operation *> ops) {
  int count = 0;
  for (Operation *op : ops) {
    if (CVPipeline::isTensorComputeOp(op)) {
      count++;
    }
  }
  return count;
}

class MergeStrategy {
public:
  struct Context {
    Block *block;
    CVPipeline::ComputeBlockIdManager &bm;
    CVPipeline::MemoryDependenceGraph &memGraph;
    const DenseMap<int, int> &id2order;
    const SmallVector<Operation *> &smallBlockOps;
    int smallBlockId;
  };

  struct UpDownClassification {
    SmallVector<int> upBlockIds;
    SmallVector<int> downBlockIds;
  };

  virtual ~MergeStrategy() = default;
  virtual void filter(SmallVector<int> &candidates, const Context &ctx) = 0;

  static UpDownClassification
  classifierUpDown(const SmallVector<int> &candidates, const Context &ctx) {
    UpDownClassification result;

    for (int blockId : candidates) {
      if (ctx.id2order.contains(blockId) &&
          ctx.id2order.lookup(blockId) <
              ctx.id2order.lookup(ctx.smallBlockId)) {
        result.upBlockIds.push_back(blockId);
      } else {
        result.downBlockIds.push_back(blockId);
      }
    }

    return result;
  }
};

class IROrderStrategy : public MergeStrategy {
public:
  void filter(SmallVector<int> &candidates, const Context &ctx) override {
    auto classification = classifierUpDown(candidates, ctx);

    if (classification.downBlockIds.empty()) {
      return;
    }

    int selectedDownBlock = -1;
    for (int id : classification.downBlockIds) {
      if (selectedDownBlock == -1 ||
          (ctx.id2order.contains(id) &&
           ctx.id2order.lookup(id) < ctx.id2order.lookup(selectedDownBlock))) {
        selectedDownBlock = id;
      }
    }

    candidates.clear();
    candidates.append(classification.upBlockIds.begin(),
                      classification.upBlockIds.end());
    if (selectedDownBlock != -1) {
      candidates.push_back(selectedDownBlock);
    }
  }
};

/// A byte count no tile can reach, returned when a size is not static.
static constexpr int64_t kUnboundedBytes = (1 << 30);

/// Returns the bytes \p value occupies, or \c kUnboundedBytes when its type has
/// no static shape.
static int64_t getValueBytes(Value value) {
  if (CVPipeline::isScalarLike(value)) {
    return 0;
  }
  Type type = value.getType();
  auto getElemBytes = [](Type elemType) -> int64_t {
    if (elemType.isIntOrFloat()) {
      unsigned bits = elemType.getIntOrFloatBitWidth();
      return std::max<int64_t>(1, bits / 8);
    }
    return 1;
  };
  if (auto rankedTensorType = dyn_cast<RankedTensorType>(type)) {
    if (!rankedTensorType.hasStaticShape()) {
      return kUnboundedBytes;
    }
    int64_t numElements = 1;
    for (int64_t dim : rankedTensorType.getShape()) {
      if (dim < 0) {
        return 1;
      }
      numElements *= dim;
    }
    return std::max<int64_t>(
        1, numElements * getElemBytes(rankedTensorType.getElementType()));
  }
  return kUnboundedBytes;
}

class UBOccupationStrategy : public MergeStrategy {
  static int64_t getOperandUB(const llvm::ArrayRef<Operation *> smallBlockOps,
                              int blockId,
                              CVPipeline::ComputeBlockIdManager &bm) {
    // Merge into blockId, how many UB will be saved.
    int64_t total = 0;
    for (Operation *op : smallBlockOps) {
      for (Value operand : op->getOperands()) {
        Operation *defOp = operand.getDefiningOp();
        if (!defOp) {
          continue;
        }

        if (bm.getBlockIdByOp(defOp) == blockId) {
          if (!isa<tensor::EmptyOp>(defOp)) {
            int64_t valueSize = getValueBytes(operand);
            if (valueSize == kUnboundedBytes) {
              return kUnboundedBytes;
            }
            total += valueSize;
          }
        }
      }
    }
    return total;
  }

  static int64_t getUserUB(const llvm::ArrayRef<Operation *> smallBlockOps,
                           int blockId, CVPipeline::ComputeBlockIdManager &bm) {

    // Merge into blockId, how many UB will be saved.
    int64_t total = 0;
    for (Operation *op : smallBlockOps) {
      for (Value result : op->getResults()) {
        // If result have multi users and users' block ids is not the same,
        // merging cannot save UB.
        if (llvm::all_of(result.getUsers(), [&](Operation *user) {
              return bm.getBlockIdByOp(user) == blockId;
            })) {
          int64_t valueSize = getValueBytes(result);
          if (valueSize == kUnboundedBytes) {
            return kUnboundedBytes;
          }
          total += valueSize;
        }
      }
    }
    return total;
  }

public:
  void filter(SmallVector<int> &candidates, const Context &ctx) override {
    auto classification = classifierUpDown(candidates, ctx);

    DenseMap<int, int64_t> blockIdToUB;

    for (int upBlockId : classification.upBlockIds) {
      int64_t ub = getOperandUB(ctx.smallBlockOps, upBlockId, ctx.bm);
      blockIdToUB[upBlockId] = ub;
      LOG_DEBUG("Merge into up block " << upBlockId << " will save UB: " << ub
                                       << "B.");
    }

    for (int downBlockId : classification.downBlockIds) {
      int64_t ub = getUserUB(ctx.smallBlockOps, downBlockId, ctx.bm);
      blockIdToUB[downBlockId] = ub;
      LOG_DEBUG("Merge into down block " << downBlockId
                                         << " will save UB: " << ub << "B.");
    }

    if (blockIdToUB.empty()) {
      return;
    }

    int64_t maxUB = -1;
    for (auto &entry : blockIdToUB) {
      if (entry.second > maxUB && entry.second != kUnboundedBytes) {
        maxUB = entry.second;
      }
    }

    SmallVector<int> filtered;
    for (int blockId : candidates) {
      if (blockIdToUB.contains(blockId) && blockIdToUB[blockId] == maxUB) {
        filtered.push_back(blockId);
      }
    }

    candidates = std::move(filtered);
  }
};

class DefaultUpStrategy : public MergeStrategy {
public:
  void filter(SmallVector<int> &candidates, const Context &ctx) override {
    auto classification = classifierUpDown(candidates, ctx);

    if (!classification.upBlockIds.empty()) {
      candidates.clear();
      candidates.push_back(classification.upBlockIds[0]);
      return;
    }

    if (!classification.downBlockIds.empty()) {
      candidates.clear();
      candidates.push_back(classification.downBlockIds[0]);
      return;
    }
  }
};

/// Returns true when \p ops carry an extracted load or store loop.
static bool
containsExtractedLoadOrStore(const llvm::ArrayRef<Operation *> ops) {
  for (Operation *op : ops) {
    bool found = false;
    op->walk([&found](Operation *innerOp) {
      if (!innerOp->hasAttr(hivm::ExtractLoadStoreAttr)) {
        return WalkResult::advance();
      }
      found = true;
      return WalkResult::interrupt();
    });
    if (found) {
      return true;
    }
  }
  return false;
}

/// Returns true when \p op is one of the ops a tile copy block may hold: the
/// extracted load or store loop, the tile buffer and its slices, or an op that
/// produces no tensor.
static bool isTilePatternOp(Operation *op) {
  if (op->hasAttr(hivm::ExtractLoadStoreAttr)) {
    return true;
  }
  if (op->getNumRegions() != 0) {
    return false;
  }
  if (isa<memref::AllocOp, bufferization::ToTensorOp, tensor::ExtractSliceOp,
          tensor::InsertSliceOp>(op)) {
    return true;
  }
  auto hasTensor = [](Type type) { return isa<TensorType>(type); };
  return llvm::none_of(op->getResultTypes(), hasTensor);
}

// A block that only copies a tile into a cube block saves no UB by merging, and
// the copy then shares a compute block, where its buffer can overflow UB.
// Such a block is neither merged itself nor used as a merge target.
class RejectELSToCubeStrategy : public MergeStrategy {
  /// Returns the tensor \p ops hand forward: the only to_tensor result of the
  /// block, or a null value when it holds none or more than one.
  static Value getTile(const llvm::ArrayRef<Operation *> ops) {
    Value tile;
    for (Operation *op : ops) {
      auto toTensor = dyn_cast<bufferization::ToTensorOp>(op);
      if (!toTensor) {
        continue;
      }
      if (tile) {
        return Value();
      }
      tile = toTensor.getResult();
    }
    return tile;
  }

  /// Returns true when every consumer of \p tile sits on another core, and at
  /// least one does.
  static bool tileLeavesToCubeOnly(Value tile, int blockId, Block *block,
                                   CVPipeline::ComputeBlockIdManager &bm) {
    llvm::SmallPtrSet<Operation *, 8> visited;
    SmallVector<Value> worklist{tile};
    bool sawCube = false;
    while (!worklist.empty()) {
      Value current = worklist.pop_back_val();
      for (Operation *user : current.getUsers()) {
        if (isa<tensor::ExtractSliceOp, tensor::InsertSliceOp>(user)) {
          if (visited.insert(user).second) {
            llvm::append_range(worklist, user->getResults());
          }
          continue;
        }
        Operation *userInBlock = CVPipeline::getAncestorInBlock(user, block);
        if (!userInBlock || (block->mightHaveTerminator() &&
                             userInBlock == block->getTerminator())) {
          continue;
        }
        int userBlockId = bm.getBlockIdByOp(userInBlock);
        if (userBlockId == blockId) {
          return false;
        }
        if (CVPipeline::getCoreTypeOfSimpleOpOrCf(userInBlock) ==
            CVPipeline::CoreType::CUBE_ONLY) {
          sawCube = true;
          continue;
        }
        return false;
      }
    }
    return sawCube;
  }

  /// Returns true when the tensors \p ops take from other blocks of the same
  /// MLIR block are at least \c kTileToDepRatio times smaller than \p tile.
  /// The tile then still dominates the block, so a merge buys nothing.
  static bool sameBlockDepsAreSmall(int blockId,
                                    const llvm::ArrayRef<Operation *> ops,
                                    Block *block, Value tile,
                                    CVPipeline::ComputeBlockIdManager &bm) {
    int64_t tileBytes = getValueBytes(tile);
    if (tileBytes == kUnboundedBytes) {
      return false;
    }
    llvm::SmallPtrSet<Value, 8> counted;
    int64_t depBytes = 0;
    for (Operation *op : ops) {
      op->walk([&](Operation *innerOp) {
        for (Value operand : innerOp->getOperands()) {
          if (!isa<TensorType>(operand.getType())) {
            continue;
          }
          Operation *defOp = operand.getDefiningOp();
          if (!defOp || defOp->getBlock() != block ||
              !counted.insert(operand).second) {
            continue;
          }
          int defBlockId = bm.getBlockIdByOp(defOp);
          if (defBlockId == -1 || defBlockId == blockId) {
            continue;
          }
          int64_t bytesOfOperand = getValueBytes(operand);
          if (bytesOfOperand == kUnboundedBytes) {
            depBytes = kUnboundedBytes;
            return;
          }
          depBytes += bytesOfOperand;
        }
      });
    }
    return depBytes * kTileToDepRatio <= tileBytes;
  }

  /// Returns true when \p blockId only copies a tile into a cube block and the
  /// tile dwarfs the tensors the block takes from its own MLIR block.
  static bool isRejected(int blockId, const Context &ctx) {
    auto ops = ctx.bm.getOpsByBlockId(blockId);
    if (!containsExtractedLoadOrStore(ops) || cntComputeOps(ops) != 0) {
      return false;
    }
    SmallVector<Operation *> tileOps;
    for (Operation *op : ops) {
      Operation *parentOp = op->getParentOp();
      if (parentOp && parentOp->hasAttr(hivm::ExtractLoadStoreAttr)) {
        continue;
      }
      if (!isTilePatternOp(op)) {
        return false;
      }
      tileOps.push_back(op);
    }
    Value tile = getTile(tileOps);
    if (!tile) {
      return false;
    }
    return tileLeavesToCubeOnly(tile, blockId, ctx.block, ctx.bm) &&
           sameBlockDepsAreSmall(blockId, ops, ctx.block, tile, ctx.bm);
  }

public:
  void filter(SmallVector<int> &candidates, const Context &ctx) override {
    if (isRejected(ctx.smallBlockId, ctx)) {
      LOG_DEBUG("Block " << ctx.smallBlockId
                         << " only copies a value to another core, no "
                            "candidates");
      candidates.clear();
      return;
    }
    llvm::erase_if(candidates, [&ctx](int blockId) {
      if (!isRejected(blockId, ctx)) {
        return false;
      }
      LOG_DEBUG("Block " << blockId
                         << " only copies a value to another core, not a "
                            "merge target");
      return true;
    });
  }
};

// This strategy matches a specific Flash Attention Forward (FaFWD) pattern in
// small compute blocks. The pattern consists of 3 operations: exp, mulf, and
// addf, forming a softmax-like computation.
//
// Pattern structure:
//   - exp: computes exp(subf), where subf is from an upstream block
//   (upBlockIds[0])
//   - mulf: computes exp_result * arg, where arg is a loop iteration argument
//   - addf: computes mulf_result + reduce, where reduce is from the same
//   upstream block
//
// Data flow:
//   1. exp takes subf as input, its result is used by:
//      - mulf (in the current small block)
//      - broadcast (in downstream block, downBlockIds[0])
//
//   2. mulf takes exp_result and arg (BlockArgument) as inputs, its result is
//   used by:
//      - addf (in the current small block, no other users)
//
//   3. addf takes mulf_result and reduce as inputs, its result is used by:
//      - yield (updates the same arg that mulf uses)
//
// This pattern typically appears in Flash Attention forward pass where:
//   - exp computes the exponential of (QK^T - max)
//   - mulf scales by a running sum
//   - addf accumulates the result
//
// When matched, the strategy recommends merging into the downstream block
// (downBlockIds[0]).
class FaFWDPatternStrategy : public MergeStrategy {
private:
  bool findTargetOps(math::ExpOp &expOp, arith::MulFOp &mulfOp,
                     arith::AddFOp &addfOp, const Context &ctx) {
    for (Operation *op : ctx.smallBlockOps) {
      if (auto exp = dyn_cast<math::ExpOp>(op)) {
        expOp = exp;
      } else if (auto mulf = dyn_cast<arith::MulFOp>(op)) {
        mulfOp = mulf;
      } else if (auto addf = dyn_cast<arith::AddFOp>(op)) {
        addfOp = addf;
      } else {
        return false;
      }
    }
    if (!expOp || !mulfOp || !addfOp) {
      return false;
    }
    return true;
  }

  bool isValidExpOp(math::ExpOp &expOp, arith::MulFOp &mulfOp, int upBlockId,
                    int downBlockId, const Context &ctx) {
    Operation *subfDef = expOp.getOperand().getDefiningOp();
    if (!subfDef || !isa<arith::SubFOp>(subfDef)) {
      return false;
    }
    int subfBlockId = ctx.bm.getBlockIdByOp(subfDef);
    if (subfBlockId != upBlockId) {
      return false;
    }

    auto expResult = expOp.getResult();
    SmallVector<Operation *, 2> expUsers;
    for (Operation *user : expResult.getUsers()) {
      Operation *userInBlock = CVPipeline::getAncestorInBlock(user, ctx.block);
      if (userInBlock && userInBlock != ctx.block->getTerminator()) {
        expUsers.push_back(user);
      }
    }
    if (expUsers.size() != 2) {
      return false;
    }
    bool hasMulfUser = false;
    bool hasBroadcastUser = false;
    for (Operation *user : expUsers) {
      if (user == mulfOp) {
        hasMulfUser = true;
      } else if (isa<linalg::BroadcastOp>(user) ||
                 isa<triton::BroadcastOp>(user)) {
        int broadcastBlockId = ctx.bm.getBlockIdByOp(user);
        if (broadcastBlockId == downBlockId) {
          hasBroadcastUser = true;
        }
      }
    }
    if (!hasMulfUser || !hasBroadcastUser) {
      return false;
    }
    return true;
  }

  bool isValidMulfOp(math::ExpOp &expOp, arith::MulFOp &mulfOp,
                     arith::AddFOp &addfOp, const Context &ctx) {
    Value expResult = expOp->getResults()[0];
    auto mulfLhs = mulfOp.getLhs();
    auto mulfRhs = mulfOp.getRhs();

    bool expIsOperand = (mulfLhs == expResult || mulfRhs == expResult);
    if (!expIsOperand) {
      return false;
    }

    Value mulfArgOperand = (mulfLhs == expResult) ? mulfRhs : mulfLhs;
    BlockArgument mulfArg = dyn_cast<BlockArgument>(mulfArgOperand);
    if (!mulfArg) {
      return false;
    }

    for (Operation *user : mulfOp.getResult().getUsers()) {
      if (user != addfOp) {
        return false;
      }
    }
    return true;
  }

  bool isValidAddfOp(arith::MulFOp &mulfOp, arith::AddFOp &addfOp,
                     int upBlockId, const Context &ctx) {
    auto addfLhs = addfOp.getLhs();
    auto addfRhs = addfOp.getRhs();

    bool mulfIsOperand =
        (addfLhs == mulfOp.getResult() || addfRhs == mulfOp.getResult());
    if (!mulfIsOperand) {
      return false;
    }

    Value reduceOperand = (addfLhs == mulfOp.getResult()) ? addfRhs : addfLhs;
    Operation *reduceDef = reduceOperand.getDefiningOp();

    if (!reduceDef || !isa<linalg::ReduceOp, triton::ReduceOp>(reduceDef)) {
      return false;
    }

    int reduceBlockId = ctx.bm.getBlockIdByOp(reduceDef);
    if (reduceBlockId != upBlockId) {
      return false;
    }

    auto addfResult = addfOp.getResult();
    SmallVector<Operation *, 1> addfUsers;
    for (Operation *user : addfResult.getUsers()) {
      addfUsers.push_back(user);
    }

    // Use for updating mulfArg
    if (addfUsers.size() != 1) {
      return false;
    }
    BlockArgument mulfArg;
    for (auto v : mulfOp.getOperands()) {
      if (!v.getDefiningOp()) {
        mulfArg = dyn_cast<BlockArgument>(v);
      }
    }
    scf::YieldOp yieldOp = dyn_cast<scf::YieldOp>(addfUsers[0]);
    if (!yieldOp) {
      return false;
    }
    Block *yieldBlock = yieldOp->getBlock();
    scf::ForOp forOp = dyn_cast<scf::ForOp>(yieldBlock->getParentOp());
    if (!forOp) {
      return false;
    }
    int yieldOpIndex = -1;
    auto yieldOperands = yieldOp.getOperands();
    for (int i = 0; i < yieldOperands.size(); ++i) {
      if (yieldOperands[i] == addfResult) {
        yieldOpIndex = i;
        break;
      }
    }
    if (yieldOpIndex == -1) {
      return false;
    }
    BlockArgument correspondingIterArg = forOp.getRegionIterArg(yieldOpIndex);
    if (correspondingIterArg != mulfArg) {
      return false;
    }
    return true;
  }

public:
  void filter(SmallVector<int> &candidates, const Context &ctx) override {
    if (ctx.smallBlockOps.size() != 3) {
      return;
    }
    auto classification = classifierUpDown(candidates, ctx);
    if (classification.upBlockIds.size() != 1 ||
        classification.downBlockIds.size() != 1) {
      return;
    }

    math::ExpOp expOp = nullptr;
    arith::MulFOp mulfOp = nullptr;
    arith::AddFOp addfOp = nullptr;
    if (!findTargetOps(expOp, mulfOp, addfOp, ctx)) {
      return;
    }

    if (!isValidExpOp(expOp, mulfOp, classification.upBlockIds[0],
                      classification.downBlockIds[0], ctx)) {
      return;
    }

    if (!isValidMulfOp(expOp, mulfOp, addfOp, ctx)) {
      return;
    }

    if (!isValidAddfOp(mulfOp, addfOp, classification.upBlockIds[0], ctx)) {
      return;
    }
    candidates.clear();
    candidates.push_back(classification.downBlockIds[0]);
  }
};

// For a v1 (upBlock) -> v2 (smallBlock) merge where v2 also has a Cube
// predecessor, allow the merge only in the constrained pattern:
//   c1 -> v1 -> v2, c1 -> c2 -> v2
// where:
//   - v2 has exactly one Cube predecessor c2, and c2's only predecessor is c1
//   - v2 has no other VECTOR predecessors besides v1 (upBlockIds.size() == 1).
static bool allowMergeWithSingleCubePredecessor(
    int smallBlockId, const llvm::SmallDenseSet<int> &upBlockIds, Block *block,
    CVPipeline::ComputeBlockIdManager &bm,
    const CVPipeline::MemoryDependenceGraph &memGraph) {
  if (upBlockIds.size() != 1) {
    return false;
  }
  int upBlockId = *upBlockIds.begin();

  CVPipeline::BlockDependencyGraph graph(block, memGraph, bm);
  if (failed(graph.buildGraph())) {
    return false;
  }

  CVPipeline::BlockNode *smallNode = graph.getBlockNode(smallBlockId);
  CVPipeline::BlockNode *upNode = graph.getBlockNode(upBlockId);
  if (!smallNode || !upNode) {
    return false;
  }

  // Returns the node's single Cube predecessor, or nullptr if it has none or
  // more than one.
  auto getSingleCubePred =
      [](CVPipeline::BlockNode *node) -> CVPipeline::BlockNode * {
    CVPipeline::BlockNode *cubePred = nullptr;
    for (CVPipeline::BlockNode *pred : node->predecessors) {
      if (pred->isCube) {
        if (cubePred) {
          return nullptr;
        }
        cubePred = pred;
      }
    }
    return cubePred;
  };

  // v1 must have exactly one Cube predecessor c1, and c1 must have no
  // predecessors.
  CVPipeline::BlockNode *c1 = getSingleCubePred(upNode);
  if (!c1 || !c1->predecessors.empty()) {
    return false;
  }

  // v2 must have exactly one Cube predecessor c2. c2 either has no
  // predecessor, or its only predecessor is c1.
  CVPipeline::BlockNode *c2 = getSingleCubePred(smallNode);
  if (!c2 || c2->predecessors.size() > 1) {
    return false;
  }
  return c2->predecessors.empty() || *c2->predecessors.begin() == c1;
}

static void collectUpstream(int smallBlockId, Block *block,
                            CVPipeline::ComputeBlockIdManager &bm,
                            SmallVector<int> &candidates,
                            llvm::ArrayRef<Operation *> ops,
                            const CVPipeline::MemoryDependenceGraph &memGraph) {
  bool haveCubeLink = false;
  llvm::SmallVector<Value> allDepValues;
  llvm::SmallDenseSet<int> upBlockIds;
  for (Operation *op : ops) {
    for (Value operand : op->getOperands()) {
      Operation *defOp = operand.getDefiningOp();
      if (!defOp) {
        continue;
      }
      Operation *defInBlock = CVPipeline::getAncestorInBlock(defOp, block);
      if (!defInBlock) {
        continue;
      }
      if (bm.getBlockIdByOp(defInBlock) == -1 ||
          CVPipeline::getCoreTypeOfSimpleOpOrCf(defInBlock) !=
              CVPipeline::CoreType::VECTOR_ONLY) {
        haveCubeLink = true;
        continue;
      }
      int bid = bm.getBlockIdByOp(defInBlock);
      if (bid != -1 && bid != smallBlockId) {
        upBlockIds.insert(bid);
        allDepValues.push_back(operand);
      }
    }
  }
  if (haveCubeLink && !allowMergeWithSingleCubePredecessor(
                          smallBlockId, upBlockIds, block, bm, memGraph)) {
    LOG_DEBUG("Block " << smallBlockId
                       << " has operand defined by CUBE, no up candidates.");
    upBlockIds.clear();
  }

  if (llvm::all_of(allDepValues,
                   [&](Value v) { return CVPipeline::isScalarLike(v); })) {
    LOG_DEBUG("Block " << smallBlockId << " only has scalar dependency.");
    upBlockIds.clear();
  }

  if (upBlockIds.size() == 1) {
    int upBlockId = *upBlockIds.begin();
    if (!CVPipeline::willCreateCycle(ops, memGraph, upBlockId, bm)) {
      candidates.push_back(upBlockId);
    }
  }
}

static void
collectDownstream(int smallBlockId, Block *block,
                  CVPipeline::ComputeBlockIdManager &bm,
                  SmallVector<int> &candidates, llvm::ArrayRef<Operation *> ops,
                  const CVPipeline::MemoryDependenceGraph &memGraph) {
  bool haveCubeLink = false;
  llvm::SmallDenseSet<int> downBlockIds;
  for (Operation *op : ops) {
    for (Value result : op->getResults()) {
      for (Operation *user : result.getUsers()) {
        Operation *userInBlock = CVPipeline::getAncestorInBlock(user, block);
        if (!userInBlock || (block->mightHaveTerminator() &&
                             userInBlock == block->getTerminator())) {
          continue;
        }
        int bid = bm.getBlockIdByOp(userInBlock);
        if (bid == smallBlockId) {
          continue;
        }

        if (bid == -1 || CVPipeline::getCoreTypeOfSimpleOpOrCf(userInBlock) !=
                             CVPipeline::CoreType::VECTOR_ONLY) {
          haveCubeLink = true;
          break;
        }
        if (bid != -1 && bid != smallBlockId) {
          downBlockIds.insert(bid);
        }
      }
      if (haveCubeLink) {
        break;
      }
    }
    if (haveCubeLink) {
      break;
    }
  }
  if (haveCubeLink) {
    LOG_DEBUG("Block " << smallBlockId
                       << " has result used by CUBE, no down candidates.");
    downBlockIds.clear();
  }
  for (int downBlockId : downBlockIds) {
    if (!CVPipeline::willCreateCycle(ops, memGraph, downBlockId, bm)) {
      candidates.push_back(downBlockId);
    } else {
      LOG_DEBUG("Block " << smallBlockId << " merge to " << downBlockId
                         << " will create cycle!\n");
    }
  }
}

static SmallVector<int>
collectMergeCandidates(int smallBlockId, Block *block,
                       CVPipeline::ComputeBlockIdManager &bm,
                       const CVPipeline::MemoryDependenceGraph &memGraph) {

  SmallVector<int> candidates;
  auto ops = bm.getOpsByBlockId(smallBlockId);

  collectUpstream(smallBlockId, block, bm, candidates, ops, memGraph);
  collectDownstream(smallBlockId, block, bm, candidates, ops, memGraph);

  return candidates;
}

static std::optional<int>
selectMergeTarget(SmallVector<int> &candidates,
                  const SmallVector<Operation *> &ops, Block *block,
                  CVPipeline::ComputeBlockIdManager &bm,
                  CVPipeline::MemoryDependenceGraph &memGraph,
                  const DenseMap<int, int> &id2order, int smallBlockId) {
  MergeStrategy::Context ctx{block, bm, memGraph, id2order, ops, smallBlockId};

  SmallVector<std::unique_ptr<MergeStrategy>> rejectStrategies;
  rejectStrategies.push_back(std::make_unique<RejectELSToCubeStrategy>());

  for (auto &strategy : rejectStrategies) {
    strategy->filter(candidates, ctx);
    if (candidates.size() == 0) {
      return std::nullopt;
    }
  }

  if (candidates.size() == 1) {
    return candidates[0];
  }

  SmallVector<std::unique_ptr<MergeStrategy>> strategies;
  strategies.push_back(std::make_unique<FaFWDPatternStrategy>());
  strategies.push_back(std::make_unique<UBOccupationStrategy>());
  strategies.push_back(std::make_unique<IROrderStrategy>());
  strategies.push_back(std::make_unique<DefaultUpStrategy>());

  for (auto &strategy : strategies) {
    strategy->filter(candidates, ctx);
    if (candidates.size() == 1) {
      return candidates[0];
    }
    if (candidates.size() == 0) {
      break;
    }
  }

  return std::nullopt;
}

/// Returns failure if a cycle is detected in the dependency graph.
static LogicalResult getBlockIdsInTopoOrder(
    Block *block, const CVPipeline::MemoryDependenceGraph &memGraph,
    CVPipeline::ComputeBlockIdManager &bm, SmallVector<int> &ordered,
    DenseMap<int, int> &id2order) {
  ordered.clear();
  id2order.clear();

  CVPipeline::BlockDependencyGraph graph(block, memGraph, bm);
  if (failed(graph.buildGraph())) {
    return failure();
  }

  // In-degree of every block, keyed by block id.
  llvm::DenseMap<int, int> indegree;
  for (auto &entry : graph.blockNodes) {
    indegree[entry.first] = entry.second->predecessors.size();
  }

  std::set<int> ready;
  for (auto &entry : indegree) {
    if (entry.second == 0) {
      ready.insert(entry.first);
    }
  }

  while (!ready.empty()) {
    int nowBlockId = *ready.begin();
    ready.erase(ready.begin());

    id2order[nowBlockId] = ordered.size();
    ordered.push_back(nowBlockId);

    CVPipeline::BlockNode *node = graph.getBlockNode(nowBlockId);
    if (!node) {
      continue;
    }

    for (CVPipeline::BlockNode *succ : node->successors) {
      if (--indegree[succ->blockId] == 0) {
        ready.insert(succ->blockId);
      }
    }
  }

  // Blocks still carrying a non-zero in-degree belong to a cycle, which should
  // not occur for a valid dependency graph, create cycle.
  for (auto &entry : indegree) {
    if (entry.second > 0) {
      LOG_DEBUG("Block " << entry.first
                         << " has non-zero in-degree, create cycle!");
      return failure();
    }
  }
  return success();
}

/// Match the pattern inside a small VECTOR block:
///   %m = arith.sitofp %mask
///   %b = arith.subf %_, %m
///   %r = arith.mulf %b, %_
static bool matchSIToFPSubMulPattern(llvm::ArrayRef<Operation *> ops) {
  arith::SIToFPOp sitofpOp;
  arith::SubFOp subfOp;
  arith::MulFOp mulfOp;
  for (Operation *op : ops) {
    if (auto sitofp = dyn_cast<arith::SIToFPOp>(op)) {
      sitofpOp = sitofp;
    } else if (auto subf = dyn_cast<arith::SubFOp>(op)) {
      subfOp = subf;
    } else if (auto mulf = dyn_cast<arith::MulFOp>(op)) {
      mulfOp = mulf;
    }
  }
  if (!sitofpOp || !subfOp || !mulfOp) {
    return false;
  }
  Value sitofpResult = sitofpOp.getResult();
  if (subfOp.getLhs() != sitofpResult && subfOp.getRhs() != sitofpResult) {
    return false;
  }
  Value subfResult = subfOp.getResult();
  if (mulfOp.getLhs() != subfResult && mulfOp.getRhs() != subfResult) {
    return false;
  }
  return true;
}

/// Tag every op in the source block and the target block with its original
/// block id via kSubBlock, before updateBlockId rewrites the block_id
/// attribute.
static void markSubBlockOps(int nowBlockId, int targetBlockId,
                            CVPipeline::ComputeBlockIdManager &bm) {
  auto mark = [&](int blockId) {
    for (Operation *op : bm.getOpsByBlockId(blockId)) {
      CVPipeline::setSubBlockId(op, blockId);
    }
  };
  mark(nowBlockId);
  mark(targetBlockId);
}

void MergeSmallBlockPass::runOnOperation() {
  ModuleOp module = getOperation();

  if (CVPipeline::hasFallbackAttr(module)) {
    return;
  }

  // The pass is scheduled twice in the pipeline. The sitofp-subf-mulf pattern
  // merge should only be applied on the second run.
  bool firstRun = !module->getAttrOfType<BoolAttr>(
      CVPipeline::kMergeSmallBlockFirstRunDone);
  module->setAttr(CVPipeline::kMergeSmallBlockFirstRunDone,
                  BoolAttr::get(module.getContext(), true));

  LOG_DEBUG("Before: " << *module);
  auto &aa = getAnalysis<AliasAnalysis>();
  CVPipeline::MemoryDependenceGraph memGraph(module, aa);
  auto bm = CVPipeline::ComputeBlockIdManager(module);

  llvm::SmallVector<Block *> blocks;
  SmallVector<int> orderedBlockIds;
  DenseMap<int, int> id2order;
  module.walk([&](Block *block) {
    if (failed(getBlockIdsInTopoOrder(block, memGraph, bm, orderedBlockIds,
                                      id2order))) {
      CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
      return WalkResult::interrupt();
    }
    if (orderedBlockIds.size() < 2) {
      return WalkResult::advance();
    }

    for (int nowBlockId : orderedBlockIds) {
      LOG_DEBUG("Processing block " << nowBlockId);
      auto ops = bm.getOpsByBlockId(nowBlockId);
      if (ops.empty() || cntComputeOps(ops) > MIN_VF_SIZE) {
        continue;
      }
      if (CVPipeline::getCoreTypeOfSimpleOpOrCf(*ops.begin()) !=
          CVPipeline::CoreType::VECTOR_ONLY) {
        continue;
      }

      LOG_DEBUG("Processing small block " << nowBlockId);
      for (auto op : ops) {
        LOG_DEBUG("op:" << *op);
      }

      SmallVector<int> candidates =
          collectMergeCandidates(nowBlockId, block, bm, memGraph);

      if (candidates.empty()) {
        LOG_DEBUG("No candidates for block " << nowBlockId);
        continue;
      }

      LLVM_DEBUG({
        LOG_DEBUG("ready to merge block " << nowBlockId
                                          << " with candidates: ");
        for (int candidateId : candidates) {
          LOG_DEBUG("candidate block " << candidateId);
        }
      });

      auto targetBlockId = selectMergeTarget(candidates, ops, block, bm,
                                             memGraph, id2order, nowBlockId);

      if (targetBlockId.has_value()) {
        if (matchSIToFPSubMulPattern(ops)) {
          if (firstRun) {
            LOG_DEBUG("Defer sitofp-subf-mulf pattern merge for block "
                      << nowBlockId << " to second run");
            continue;
          }
          markSubBlockOps(nowBlockId, targetBlockId.value(), bm);
        }
        LOG_DEBUG("Merging block " << nowBlockId << " into block "
                                   << targetBlockId.value());
        for (Operation *op : ops) {
          bm.updateBlockId(op, targetBlockId.value());
        }
      }
    }
    return WalkResult::advance();
  });
}

std::unique_ptr<OperationPass<ModuleOp>> createMergeSmallBlockPass() {
  return std::make_unique<MergeSmallBlockPass>();
}

void registerMergeSmallBlockPass() {
  PassRegistration<MergeSmallBlockPass> reg;
}

} // namespace triton
} // namespace mlir
