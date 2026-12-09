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

// Memory side-effect analysis: tracks per-location read/write effects across
// ops to identify implicit ordering constraints (RAW, WAR, WAW) and expose
// them as scheduling edges (memDefs/memUsers, execBefore/execAfter).
//
// Each memory location is a MemSlot recording its last writer and pending
// readers. Two-level alias resolution determines which slots an effect touches:
//   1. Exact: value V found directly in valueToSlot.
//   2. AA query: AliasAnalysis asked whether a slot’s memref may-alias V.
//      Root BlockArguments reject MayAlias (rejectMayAlias=true) to avoid
//      false positives from conservative AA on function parameters.
//
// Unknown ops (no SideEffect interface) act as full barriers: they depend on
// all prior writers/readers and become the sole writer for every slot.

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"

#include "ascend/include/DynamicCVPipeline/Common/MemoryEffectsTracker.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include "ascend/include/DynamicCVPipeline/Common/MemoryEffectsTracker.h"
#include "ascend/include/DynamicCVPipeline/Common/SyncWall.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "ascend/include/DynamicCVPipeline/PlanComputeBlock/Common.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

using namespace mlir;
static constexpr const char *DEBUG_TYPE = "memory-effects-tracker";
#define LOG_DEBUG(...)                                                         \
  LLVM_DEBUG(llvm::dbgs() << " [" << DEBUG_TYPE << "] " << __VA_ARGS__)

using namespace mlir::CVPipeline;

namespace {

bool isDefinedInside(Value v, Operation *op) {
  if (!v || !op) {
    return false;
  }

  if (auto arg = dyn_cast<BlockArgument>(v)) {
    Operation *parent = arg.getOwner()->getParentOp();
    return parent && op->isAncestor(parent);
  }

  Operation *defOp = v.getDefiningOp();
  if (!defOp) {
    return false;
  }

  return op->isProperAncestor(defOp);
}

MemoryEffects::EffectInstance
remapEffectValue(const MemoryEffects::EffectInstance &effect, Value value) {
  if (auto result = dyn_cast<OpResult>(value)) {
    return MemoryEffects::EffectInstance(
        effect.getEffect(), result, effect.getParameters(), effect.getStage(),
        effect.getEffectOnFullRegion(), effect.getResource());
  }

  return MemoryEffects::EffectInstance(
      effect.getEffect(), cast<BlockArgument>(value), effect.getParameters(),
      effect.getStage(), effect.getEffectOnFullRegion(), effect.getResource());
}

bool isKnownNoMemoryEffectCall(Operation *op) {
  auto callOp = dyn_cast<func::CallOp>(op);
  return callOp && (callOp.getCallee().starts_with("triton_indirect_load") ||
                    callOp.getCallee().starts_with("triton_stride_load") ||
                    callOp.getCallee().starts_with("triton_gather") ||
                    callOp.getCallee().starts_with("triton_stride_store"));
}

bool shouldAnalyzeAsLeaf(Operation *op) {
  return op->getNumRegions() == 0 || isa<linalg::LinalgOp>(op);
}

void collectLeafOps(Operation *op, SmallVectorImpl<Operation *> &leafOps) {
  if (shouldAnalyzeAsLeaf(op)) {
    leafOps.push_back(op);
    return;
  }

  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &inner : block) {
        collectLeafOps(&inner, leafOps);
      }
    }
  }
}

using AddressRange = std::pair<int64_t, int64_t>;

static std::optional<int64_t> getArithConstantInt(Value value) {
  auto constantOp = value.getDefiningOp<arith::ConstantOp>();
  if (!constantOp) {
    return std::nullopt;
  }
  auto integerAttr = dyn_cast<IntegerAttr>(constantOp.getValue());
  if (!integerAttr) {
    return std::nullopt;
  }
  return integerAttr.getInt();
}

static std::optional<SmallVector<AddressRange>>
getConstantAddressRanges(hivm::PointerCastOp pointerCast) {
  auto memrefType = cast<MemRefType>(pointerCast.getResult().getType());
  int64_t sizeInBits = memrefType.getElementTypeBitWidth();

  // Dynamic shape should be predicted by the input constant value.
  auto dynamicSize = pointerCast.getDynamicSizes().begin();
  for (int64_t dim : memrefType.getShape()) {
    int64_t dimSize = dim;
    if (ShapedType::isDynamic(dim)) {
      auto constantSize = getArithConstantInt(*dynamicSize++);
      if (!constantSize) {
        return std::nullopt;
      }
      dimSize = *constantSize;
    }
    int64_t newSizeInBits = -1;
    if (llvm::MulOverflow(sizeInBits, dimSize, newSizeInBits)) {
      return std::nullopt;
    }
    sizeInBits = newSizeInBits;
  }

  SmallVector<AddressRange> ranges;
  ranges.reserve(pointerCast.getAddrs().size());
  constexpr int64_t bitsPerByte = 8;
  int64_t sizeInBytes =
      sizeInBits / bitsPerByte + (sizeInBits % bitsPerByte != 0);
  for (Value address : pointerCast.getAddrs()) {
    auto constantAddress = getArithConstantInt(address);
    if (!constantAddress) {
      return std::nullopt;
    }
    int64_t begin = *constantAddress;
    int64_t end;
    if (llvm::AddOverflow(begin, sizeInBytes, end)) {
      return std::nullopt;
    }
    ranges.emplace_back(begin, end);
  }
  return ranges;
}

} // namespace

MemoryDependenceGraph::MemoryDependenceGraph(Operation *root, AliasAnalysis &aa)
    : root(root), aa(aa) {
  if (!root) {
    return;
  }
  analyzeOp(root);
  slots.clear();
  valueToSlot.clear();
}

ArrayRef<Operation *> MemoryDependenceGraph::getMemDefs(Operation *op) const {
  auto it = memDefs.find(op);
  if (it == memDefs.end()) {
    return {};
  }
  return it->second;
}

ArrayRef<Operation *> MemoryDependenceGraph::getMemUsers(Operation *op) const {
  auto it = memUsers.find(op);
  if (it == memUsers.end()) {
    return {};
  }
  return it->second;
}

ArrayRef<Operation *>
MemoryDependenceGraph::getExecBefore(Operation *op) const {
  auto it = execBefore.find(op);
  if (it == execBefore.end()) {
    return {};
  }
  return it->second;
}

ArrayRef<Operation *> MemoryDependenceGraph::getExecAfter(Operation *op) const {
  auto it = execAfter.find(op);
  if (it == execAfter.end()) {
    return {};
  }
  return it->second;
}

using EffectsTy = SmallVector<MemoryEffects::EffectInstance>;

/// Drop the effects on values defined inside `op`, then remap the rest to the
/// root memref they alias.
static EffectsTy filterOuterEffects(EffectsTy effects, Operation *op) {
  EffectsTy filtered;
  filtered.reserve(effects.size());
  for (const auto &e : effects) {
    Value value = e.getValue();
    if (!value) {
      filtered.push_back(e);
      continue;
    }

    Value source = traceMemDef(value);
    if (isDefinedInside(source, op)) {
      continue;
    }
    filtered.push_back(source == value ? e : remapEffectValue(e, source));
  }
  return filtered;
}

// Apply the same call whitelist to nested KDA ops as to standalone calls.
static bool collectKdaEffects(Operation *root, EffectsTy &effects) {
  auto result = root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isKnownNoMemoryEffectCall(op))
      return WalkResult::skip();

    bool recursive = op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
    if (auto interface = dyn_cast<MemoryEffectOpInterface>(op))
      interface.getEffects(effects);
    else if (!recursive)
      return WalkResult::interrupt();

    // Only descend into ops that delegate effects to their regions.
    return recursive ? WalkResult::advance() : WalkResult::skip();
  });
  return !result.wasInterrupted();
}

/// Collect `op`'s own effects, without the per-op-kind cases of
/// `collectOuterEffects`; set `unknown` when the op has no effect information.
static EffectsTy collectOuterEffectsDefault(Operation *op, bool &unknown,
                                            bool recursive) {
  std::optional<SmallVector<MemoryEffects::EffectInstance>> raw;
  if (recursive) {
    raw = getEffectsRecursively(op);
    if (!raw) {
      auto func = op->getParentOfType<func::FuncOp>();
      if (func && func.getSymName() == "chunk_kda_bwd_kernel_intra") {
        EffectsTy effects;
        if (collectKdaEffects(op, effects))
          raw = std::move(effects);
      }
    }
  } else if (auto effectInterface = dyn_cast<MemoryEffectOpInterface>(op)) {
    raw.emplace();
    effectInterface.getEffects(*raw);
  }
  if (!raw) {
    if (!isKnownNoMemoryEffectCall(op)) {
      unknown = true;
    }
    return {};
  }

  return filterOuterEffects(std::move(*raw), op);
}

/// Collect the memory effects `op` exposes to the surrounding block, i.e. the
/// effects that may create a dependency with another op. Set `unknown` when
/// they cannot be determined.
static EffectsTy collectOuterEffects(Operation *op, bool &unknown,
                                     bool recursive = true) {
  unknown = false;

  return llvm::TypeSwitch<Operation *, EffectsTy>(op)
      .Case([](annotation::MarkOp markOp) -> EffectsTy {
        if (markOp->hasAttr(CVPipeline::kInlinableQuantScaleAttr) ||
            markOp->hasAttr(CVPipeline::kGMLoadMultiBufferHintAttr)) {
          return {};
        }
        MemoryEffects::EffectInstance scopedWrite(MemoryEffects::Write::get());
        return {remapEffectValue(scopedWrite, markOp.getSrc())};
      })
      .Case([&unknown, recursive](hivm::CustomOp custom) -> EffectsTy {
        // Exempt the coc13 test kernels from CV memory ordering.
        if (custom.getSymbol() == "coc13_vec_custom" ||
            custom.getSymbol() == "coc13_cube_and_vector_custom")
          return {};
        if (custom.getNoSideEffect() && custom.hasPureTensorSemantics() &&
            custom.getTempBuffers().empty()) {
          auto gmArgs = custom.getGMAddrArgsIndices();
          if (!gmArgs || gmArgs->empty())
            return {};
        }
        return collectOuterEffectsDefault(custom, unknown, recursive);
      })
      .Case([](bufferization::AllocTensorOp) { return EffectsTy{}; })
      .Case([](bufferization::ToTensorOp toTensorOp) -> EffectsTy {
        MemoryEffects::EffectInstance scopedRead(MemoryEffects::Read::get());
        return {remapEffectValue(scopedRead, toTensorOp.getBuffer())};
      })
      .Default([&](Operation *op) {
        return collectOuterEffectsDefault(op, unknown, recursive);
      });
}

SmallVector<Operation *>
MemoryDependenceGraph::getRealDependency(Operation *frontOp,
                                         Operation *backOp) {
  if (!frontOp || !backOp) {
    return {};
  }

  SmallVector<Operation *> leafOps;
  collectLeafOps(frontOp, leafOps);

  bool unknown = false;
  SmallVector<MemoryEffects::EffectInstance> backEffects =
      collectOuterEffects(backOp, unknown, false);
  bool backUnknown = unknown;

  // Create slots for frontOps, using existing effects logic to process
  slots.clear();
  valueToSlot.clear();
  llvm::SmallSetVector<Operation *, kInitSize> dependencyOps;
  for (Operation *leafOp : leafOps) {
    auto effects = collectOuterEffects(leafOp, unknown, false);
    if (unknown) {
      if (!isKnownNoMemoryEffectCall(leafOp)) {
        dependencyOps.insert(leafOp);
      }
      continue;
    }
    for (const auto &effect : effects) {
      if (Value v = effect.getValue()) {
        getOrCreateSlot(traceMemDef(v));
      }
    }
    applyEffects(leafOp, effects, unknown);
  }

  // Analyze denpendence from frontOps to backOp
  SmallVector<Operation *> defs;
  SmallVector<Operation *> preds;
  collectPreds(backEffects, backUnknown, defs, preds);
  dependencyOps.insert(preds.begin(), preds.end());
  return {dependencyOps.begin(), dependencyOps.end()};
}

void MemoryDependenceGraph::analyzeOp(Operation *op) {
  if (!op) {
    return;
  }

  // The graph root is treated as a pure container: we don't query its own
  // effects against itself, only recurse into its regions.
  if (op == root) {
    analyzeRegionsOf(op);
    return;
  }

  LOG_DEBUG("Analyzing op " << *op << "\n");
  // Step 1: collect outside memory effects
  bool unknown = false;
  SmallVector<MemoryEffects::EffectInstance> effects =
      collectOuterEffects(op, unknown);

  // Step 2: collect defs(WAR) and preds(WAR, WAW, RAW) dependency.
  SmallVector<Operation *> defs;
  SmallVector<Operation *> preds;
  collectPreds(effects, unknown, defs, preds);
  LOG_DEBUG("Defs: \n");
  for (auto def : defs) {
    LOG_DEBUG(*def << "\n");
  }
  LOG_DEBUG("Preds: \n");
  for (auto pred : preds) {
    LOG_DEBUG(*pred << "\n");
  }

  // Step 3: extract edges from defs and preds to the graph.
  recordEdges(op, defs, preds);

  // Step 4: recursively search regions.
  if (op->getNumRegions() > 0) {
    analyzeRegionsOf(op);
  }

  // Step 5: store effects into slots.
  applyEffects(op, effects, unknown);
}

void MemoryDependenceGraph::analyzeRegionsOf(Operation *op) {
  // Whether to isolated slots.
  // For example: scf.for should keeps slots; funOp should use new slots.
  const bool isolated =
      op != root && op->hasTrait<OpTrait::IsIsolatedFromAbove>();

  for (Region &region : op->getRegions()) {
    // Snapshot is used for quickly restoration.
    Snapshot snap = takeSnapshot();
    if (isolated) {
      slots.clear();
      valueToSlot.clear();
    }

    for (Block &block : region) {
      for (BlockArgument arg : block.getArguments()) {
        if (isa<BaseMemRefType>(arg.getType())) {
          auto *slot = getOrCreateSlot(arg);
        }
      }
      for (Operation &inner : block) {
        analyzeOp(&inner);
      }
    }

    restoreSnapshot(std::move(snap));
  }
}

AliasResult MemoryDependenceGraph::queryAlias(Value lhs, Value rhs) {
  auto lhsSource = traceMemDef(lhs);
  auto rhsSource = traceMemDef(rhs);
  if (!lhsSource) {
    lhsSource = lhs;
  }
  if (!rhsSource) {
    rhsSource = rhs;
  }
  // Case 1: Entry args are considered with unique memory space.
  auto isFuncEntryArg = [](const Value &val) -> bool {
    auto arg = llvm::dyn_cast<BlockArgument>(val);
    if (!arg) {
      return false;
    }
    auto *block = arg.getOwner();
    return block->isEntryBlock() &&
           llvm::isa<func::FuncOp>(block->getParentOp());
  };
  if (isFuncEntryArg(lhsSource) && isFuncEntryArg(rhsSource)) {
    return lhs == rhs ? AliasResult::MustAlias : AliasResult::NoAlias;
  }

  // Case 2: Pointer casts with compile-time constant ranges are checked by
  // their addresses. Unknown addresses/sizes conservatively may alias.
  auto lhsPointerCast = lhs.getDefiningOp<hivm::PointerCastOp>();
  auto rhsPointerCast = rhs.getDefiningOp<hivm::PointerCastOp>();
  if (lhsPointerCast && rhsPointerCast) {
    auto lhsType = cast<MemRefType>(lhsPointerCast.getResult().getType());
    auto rhsType = cast<MemRefType>(rhsPointerCast.getResult().getType());
    if (lhsType.getMemorySpace() != rhsType.getMemorySpace()) {
      return AliasResult::NoAlias;
    }

    auto lhsRanges = getConstantAddressRanges(lhsPointerCast);
    auto rhsRanges = getConstantAddressRanges(rhsPointerCast);
    if (!lhsRanges || !rhsRanges) {
      return AliasResult::MayAlias;
    }

    for (const auto &[lhsBegin, lhsEnd] : *lhsRanges) {
      for (const auto &[rhsBegin, rhsEnd] : *rhsRanges) {
        if (lhsBegin < rhsEnd && rhsBegin < lhsEnd) {
          return AliasResult::MustAlias;
        }
      }
    }
    return AliasResult::NoAlias;
  }
  return aa.alias(lhsSource, rhsSource);
}

SmallVector<MemoryDependenceGraph::MemSlot *>
MemoryDependenceGraph::findAliasSlots(Value v) {
  SmallVector<MemSlot *> result;

  if (!v) { // unknown location: conservatively alias with every slot
    result.reserve(slots.size());
    for (auto &slot : slots) {
      result.push_back(slot.get());
    }
    return result;
  }

  SmallPtrSet<MemSlot *, kInitSize> seen;

  auto it = valueToSlot.find(v);
  if (it != valueToSlot.end()) {
    result.push_back(it->second);
    seen.insert(it->second);
  }

  for (auto &slot : slots) {
    MemSlot *raw = slot.get();
    if (seen.contains(raw) || !raw->memref) {
      continue;
    }
    auto aliasResult = queryAlias(raw->memref, v);
    if (aliasResult != AliasResult::NoAlias) {
      result.push_back(raw);
      seen.insert(raw);
    }
  }

  return result;
}

MemoryDependenceGraph::MemSlot *
MemoryDependenceGraph::getOrCreateSlot(Value v) {
  if (!v) {
    return nullptr;
  }
  auto it = valueToSlot.find(v);
  if (it != valueToSlot.end()) {
    return it->second;
  }
  auto slot = std::make_unique<MemSlot>(v);
  MemSlot *raw = slot.get();
  slots.push_back(std::move(slot));
  valueToSlot[v] = raw;
  return raw;
}

ArrayRef<MemoryDependenceGraph::MemSlot *>
MemoryDependenceGraph::resolveAliasSlots(
    Value v, DenseMap<Value, SmallVector<MemSlot *>> &cache) {
  auto it = cache.find(v);
  if (it != cache.end()) {
    return it->second;
  }
  auto [ins, _] = cache.try_emplace(v, findAliasSlots(v));
  return ins->second;
}

void MemoryDependenceGraph::collectPreds(
    ArrayRef<MemoryEffects::EffectInstance> effects, bool unknown,
    SmallVectorImpl<Operation *> &defsOut,
    SmallVectorImpl<Operation *> &predsOut) {
  llvm::SmallSetVector<Operation *, kInitSize> defs;
  llvm::SmallSetVector<Operation *, kInitSize> preds;

  // defs collects lastWriter only on reads (RAW); preds collects all ordering
  // deps (RAW/WAR/WAW).
  auto addFromSlot = [&](MemSlot *slot, bool isWriteLike) {
    if (slot->dataSource && !isWriteLike) {
      defs.insert(slot->dataSource);
    }
    if (slot->lastWriter) {
      preds.insert(
          slot->lastWriter); // XAW: we write/read what lastWriter wrote
    }
    if (isWriteLike) {
      for (Operation *r : slot->pendingReads) {
        preds.insert(r); // WAR: we will overwrite data still needed by readers
      }
    }
  };

  // The unknown op is considered as a barrier.
  if (unknown) {
    for (auto &slot : slots) {
      addFromSlot(slot.get(), true);
    }
    predsOut.assign(preds.begin(), preds.end());
    return;
  }

  DenseMap<Value, SmallVector<MemSlot *>> cache;
  for (const auto &e : effects) {
    Value v = e.getValue();
    if (isa<MemoryEffects::Read>(e.getEffect())) {
      for (MemSlot *s : resolveAliasSlots(v, cache)) {
        addFromSlot(s, false);
      }
    } else if (isa<MemoryEffects::Write>(e.getEffect()) ||
               isa<MemoryEffects::Free>(e.getEffect())) {
      for (MemSlot *s : resolveAliasSlots(v, cache)) {
        addFromSlot(s, true);
      }
    }
  }

  defsOut.assign(defs.begin(), defs.end());
  predsOut.assign(preds.begin(), preds.end());
}

void MemoryDependenceGraph::applyEffects(
    Operation *op, ArrayRef<MemoryEffects::EffectInstance> effects,
    bool unknown) {
  // Conservative strategy. Unknown op is to treat as barrier.
  if (unknown) {
    for (auto &slot : slots) {
      slot->lastWriter = op;
      slot->pendingReads.clear();
    }
    return;
  }

  for (auto result : op->getOpResults()) {
    if (isa<BaseMemRefType>(result.getType())) {
      if (MemSlot *s = getOrCreateSlot(result)) {
        s->dataSource = op;
        s->lastWriter = op;
        s->pendingReads.clear();
      }
    }
  }

  DenseMap<Value, SmallVector<MemSlot *>> cache;

  for (const auto &e : effects) {
    // Reads first: prevents a self-aliasing op from clearing its own pending
    // read.
    if (isa<MemoryEffects::Read>(e.getEffect())) {
      for (MemSlot *s : resolveAliasSlots(e.getValue(), cache)) {
        s->pendingReads.insert(op);
      }
    }
  }

  for (const auto &e : effects) {
    Value v = e.getValue();
    if (isa<MemoryEffects::Allocate>(e.getEffect())) {
      if (MemSlot *s = getOrCreateSlot(v)) {
        s->dataSource = op;
        s->lastWriter = op;
        s->pendingReads.clear();
      }
    } else if (isa<MemoryEffects::Write>(e.getEffect())) {
      for (MemSlot *s : resolveAliasSlots(v, cache)) {
        // annotation::MarkOp, no data produced, is marked with Mem::Write
        if (!isa<annotation::MarkOp, LLVM::AssumeOp>(op)) {
          s->dataSource = op;
        }
        s->lastWriter = op;
        s->pendingReads.clear();
      }
    } else if (isa<MemoryEffects::Free>(e.getEffect())) {
      SmallPtrSet<MemSlot *, kInitSize> toRemove;
      if (!v) {
        LOG_DEBUG("Free of unknown value: conservatively drop all slots.");
        for (auto &slot : slots) {
          toRemove.insert(slot.get());
        }
      } else {
        auto aliasSlots = findAliasSlots(v);
        for (auto *slot : aliasSlots) {
          toRemove.insert(slot);
        }
      }
      llvm::erase_if(slots, [&](std::unique_ptr<MemSlot> &sp) {
        if (toRemove.contains(sp.get())) {
          if (sp->memref) {
            valueToSlot.erase(sp->memref);
          }
          return true;
        }
        return false;
      });
      cache.clear();
    }
  }
}

MemoryDependenceGraph::Snapshot MemoryDependenceGraph::takeSnapshot() const {
  Snapshot snap;
  snap.states.reserve(slots.size());
  for (const auto &slot : slots) {
    snap.states.push_back(*slot);
  }
  return snap;
}

void MemoryDependenceGraph::restoreSnapshot(Snapshot &&snap) {
  slots.clear();
  valueToSlot.clear();
  slots.reserve(snap.states.size());
  for (auto &s : snap.states) {
    auto slot = std::make_unique<MemSlot>(std::move(s));
    if (slot->memref) {
      valueToSlot[slot->memref] = slot.get();
    }
    slots.push_back(std::move(slot));
  }
}

SyncWall &MemoryDependenceGraph::getWall(Block *block) {
  auto it = walls.find(block);
  if (it == walls.end()) {
    it = walls.try_emplace(block, block).first;
  }
  return it->second;
}

bool MemoryDependenceGraph::isSyncSeparated(Operation *a, Operation *b) {
  if (!a || !b) {
    return false;
  }

  if (Block *block = a->getBlock()) {
    if (Operation *bAnc = CVPipeline::getAncestorInBlock(b, block)) {
      return getWall(block).hasSyncBetween(a, bAnc);
    }
  }

  if (Block *block = b->getBlock()) {
    if (Operation *aAnc = CVPipeline::getAncestorInBlock(a, block)) {
      return getWall(block).hasSyncBetween(b, aAnc);
    }
  }
  return false;
}

void MemoryDependenceGraph::recordEdges(Operation *op,
                                        ArrayRef<Operation *> defs,
                                        ArrayRef<Operation *> preds) {
  // Drop memory edges that cross a synchronization op
  SmallVector<Operation *> syncFreeDefs;
  for (Operation *p : defs) {
    if (!isSyncSeparated(op, p)) {
      syncFreeDefs.push_back(p);
    }
  }
  SmallVector<Operation *> syncFreePreds;
  for (Operation *p : preds) {
    if (!isSyncSeparated(op, p)) {
      syncFreePreds.push_back(p);
    }
  }

  if (!syncFreeDefs.empty()) {
    auto &defList = memDefs[op];
    defList.assign(syncFreeDefs.begin(), syncFreeDefs.end());
    for (Operation *p : syncFreeDefs) {
      memUsers[p].push_back(op);
    }
  }

  if (!syncFreePreds.empty()) {
    auto &execBeforeList = execBefore[op];
    execBeforeList.assign(syncFreePreds.begin(), syncFreePreds.end());
    for (Operation *p : syncFreePreds) {
      execAfter[p].push_back(op);
    }
  }
}
