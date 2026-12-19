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

#include <queue>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"

#include "ascend/include/DynamicCVPipeline/Common/Analysis.h"
#include "ascend/include/DynamicCVPipeline/Common/ScopeOpUtils.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "ascend/include/DynamicCVPipeline/PlanComputeBlock/ComputeBlockIdManager.h"
#include "ascend/include/DynamicCVPipeline/PlanComputeBlock/OpClassifier.h"
#include "ascend/include/DynamicCVPipeline/SplitDataflow/Utils.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;
using namespace mlir::CVPipeline;
static constexpr const char *DEBUG_TYPE = "op-classifier";
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define LOG_DEBUG(...)                                                         \
  LLVM_DEBUG(llvm::dbgs() << " [" << DEBUG_TYPE << "] " << __VA_ARGS__)
using namespace mlir::triton;

static bool isInsideNestedLinalgRegion(Operation *op) {
  for (Operation *parent = op ? op->getParentOp() : nullptr; parent;
       parent = parent->getParentOp()) {
    if (isa<linalg::LinalgDialect>(parent->getDialect())) {
      return true;
    }
  }
  return false;
}

// Helper: describe operation for logging
std::string OpClassifierPass::describeOp(Operation *op) const {
  if (!op) {
    return "<null-op>";
  }
  std::string result;
  llvm::raw_string_ostream os(result);
  os << op->getName().getStringRef();
  return result;
}

// Helper: convert OpCoreType to string for IR attribute
static std::string coreTypeToString(OpCoreType ct) {
  switch (ct) {
  case OP_CUBE_ONLY:
    return "CUBE";
  case OP_VECTOR_ONLY:
    return "VECTOR";
  case OP_CUBE_AND_VECTOR:
    return "CUBE_AND_VECTOR";
  default:
    return "UNDETERMINED";
  }
}

// Maximum number of core types in a comma-separated core type string (e.g.,
// "CUBE,VECTOR")
static constexpr size_t kMaxCoreTypeParts = 4;

// Minimum number of inputs for linalg.matmul (A and B matrices)
static constexpr size_t kMinMatmulInputs = 2;

// Helper: parse OpCoreType from string (handles both "CUBE" and "CUBE,VECTOR"
// formats) For comma-separated multi-value strings, returns the i-th component
// if index is provided, otherwise returns the first component.
static OpCoreType parseCoreTypeFromString(const std::string &coreTypeStr,
                                          size_t index = 0) {
  llvm::StringRef ref(coreTypeStr);
  llvm::SmallVector<llvm::StringRef, kMaxCoreTypeParts> parts;
  ref.split(parts, ',');
  if (parts.size() > 1 && index < parts.size()) {
    // Multi-value: pick i-th component
    return parseCoreTypeFromString(parts[index].str());
  }
  StringRef singleValue = parts[0].trim();
  if (singleValue == "CUBE") {
    return OP_CUBE_ONLY;
  } else if (singleValue == "VECTOR") {
    return OP_VECTOR_ONLY;
  } else if (singleValue == "CUBE_AND_VECTOR") {
    return OP_CUBE_AND_VECTOR;
  }
  return OP_UNDETERMINED;
}

// Initialize the pass
void OpClassifierPass::initializePass(ModuleOp module) {
  // Reset data structures
  opCoreTypes.clear();
  allOps.clear();
  cubeSeeds.clear();
  fixpipeOutputCastOps.clear();
  vectorOnlyProducerCache.clear();
  inBroadcastChain.clear();
  CloneOpMap.clear();
  preClassifiedOps.clear();

  // Treat a `scope::ScopeOp` from an earlier pass as an atomic unit: record the
  // scope but skip its body -> `WalkResult::skip()` needs PreOrder to prune.
  module.walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (isa<ModuleOp, func::FuncOp, func::ReturnOp>(op)) {
      return WalkResult::advance(); // Skip module, function, and return ops
    }
    if (isa<scope::ScopeOp>(op)) {
      allOps.push_back(op);
      return WalkResult::skip();
    }
    allOps.push_back(op);
    return WalkResult::advance();
  });

  LLVM_DEBUG(DBGS() << "Collected: " << allOps.size() << " ops\n");

  // Initialize all ops to UNDETERMINED, honoring any core type stamped on the
  // IR by an earlier pass. Such ops are never re-classified.
  for (Operation *op : allOps) {
    opCoreTypes[op] = OP_UNDETERMINED;
    if (auto ctAttr = op->getAttrOfType<StringAttr>(kCoreType)) {
      opCoreTypes[op] = parseCoreTypeFromString(ctAttr.getValue().str());
      preClassifiedOps.insert(op);
    }
  }
}

// Mark an operation as CUBE
void OpClassifierPass::markCube(Operation *op) {
  // `opCoreTypes` is pre-filled for every op in `allOps` (initializePass), so
  // `contains` is always true for them; it only rejects ops outside `allOps`,
  // i.e. ops nested in a skipped `scope.scope` body.
  if (op && !preClassifiedOps.contains(op) && opCoreTypes.contains(op)) {
    opCoreTypes[op] = static_cast<OpCoreType>(opCoreTypes[op] | OP_CUBE_ONLY);
    LLVM_DEBUG(DBGS() << "CUBE: " << *op << "\n");
  }
}

static bool isExtractedLoadStoreRelated(Operation *op) {
  if (!op) {
    return false;
  }
  return llvm::TypeSwitch<Operation *, bool>(op)
      .Case([](bufferization::ToTensorOp toTensorOp) {
        return isExtractedLoadStoreRelated(
            toTensorOp.getBuffer().getDefiningOp());
      })
      .Case([](memref::AllocOp allocOp) {
        Value memref = allocOp.getMemref();
        for (auto user : memref.getUsers()) {
          auto forOp = user->getParentOfType<scf::ForOp>();
          if (forOp && forOp->hasAttr(hivm::ExtractLoadStoreAttr)) {
            return true;
          }
        }
        return false;
      })
      .Case([](ViewLikeOpInterface viewOp) {
        return isExtractedLoadStoreRelated(
            viewOp.getViewSource().getDefiningOp());
      })
      .Default([](auto) { return false; });
}

// Ops whose CUBE/VECTOR copies are buffer placements consumed by the
// memory-side passes (AllocMultiCache & friends), not by IR users:
//   - bufferization.to_tensor — tensor handle over a memref buffer
//   - memref-typed results     — allocs, subviews, casts
//   - scope.scope              — atomic load unit
// The IR-user census in splitOperationForCubeAndVector Phase 0 cannot judge
// these dead, so they are exempt from the no-CUBE-user reclassification.
static bool isMemoryBufferOp(Operation *op) {
  if (!op) {
    return false;
  }
  return isa<bufferization::ToTensorOp>(op) || isa<scope::ScopeOp>(op) ||
         llvm::any_of(op->getResultTypes(),
                      [](Type t) { return isa<MemRefType>(t); });
}

// True when a scalar (transitively) produced by this op feeds the dynamic
// *offset* of a view op (extract_slice / reinterpret_cast / subview): keeping
// such chains split leaves the dead CUBE original that declines the CV
// pipeline to legacy SSBUFFER, the UB safety net block-pointer kernels need.
static bool feedsMemrefComputation(Operation *op) {
  DenseSet<Value> visited;
  SmallVector<Value, 16> worklist;
  for (Value result : op->getResults()) {
    // Seed with scalar results only: tensor results are normal data flow
    // (loads/stores), not this chain's address arithmetic.
    if (!isa<ShapedType>(result.getType())) {
      worklist.push_back(result);
    }
  }
  // Hard cap so pathological user graphs cannot blow up compile time.
  unsigned budget = 512;
  while (!worklist.empty() && budget-- > 0) {
    Value v = worklist.pop_back_val();
    if (!visited.insert(v).second) {
      continue;
    }
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      // Follow loop-carried scalars through scf.for init -> iterArg, matching
      // the value itself: lb/ub/step operand numbers overlap the iterArg
      // index space, so bounds must not be misread as carried values.
      if (auto forOp = dyn_cast<scf::ForOp>(user)) {
        OperandRange inits = forOp.getInits();
        ArrayRef<BlockArgument> iterArgs = forOp.getRegionIterArgs();
        for (unsigned i = 0; i < inits.size(); ++i) {
          if (inits[i] == v && !isa<ShapedType>(iterArgs[i].getType())) {
            worklist.push_back(iterArgs[i]);
            break;
          }
        }
        continue;
      }
      // The chain counts when the value lands in the dynamic *offset*
      // (address arithmetic) of a view op, tensor or memref. Values in
      // sizes/strides do not count: their results are shaped, so the relay
      // below ends those branches.
      if (auto viewOp = dyn_cast<OffsetSizeAndStrideOpInterface>(user)) {
        if (llvm::is_contained(viewOp.getOffsets(), v)) {
          return true;
        }
      }
      // Other memref consumers - views using this value as a size/stride
      // (the PD-934/PD-1204 clamp rings), loads/stores/copies, memref
      // calls - produce data, not address arithmetic: branch ends here.
      if (llvm::any_of(user->getOperands(), [](Value operand) {
            return isa<MemRefType, UnrankedMemRefType>(operand.getType());
          })) {
        continue;
      }
      // Follow the scalar results of scalar-only users.
      for (Value result : user->getResults()) {
        if (!isa<ShapedType>(result.getType())) {
          worklist.push_back(result);
        }
      }
    }
  }
  return false;
}

// ============================================================================
// Pattern: load unit -> matmul (Upstream)
// ============================================================================
// Matmul's input comes from a load unit, which must run on CUBE.
// After PackMemrefPass that unit is one `scope::ScopeOp` tagged
// `ssbuffer.load`; a raw to_tensor only appears for unusual upstream input.
// Matching logic:
//   isLoadScope(`def`) => mark it CUBE and seed the BFS
//   raw to_tensor      => mark it and its memref source CUBE (fallback)
// ============================================================================
void OpClassifierPass::matchLoadPattern(Operation *def) {
  if (isa<scope::ScopeOp>(def)) {
    // A scope stamped by PackMemref keeps its authoritative core type.
    // Step 2 seeds a pre-classified CUBE scope from `allOps`, not here, so its
    // upstream still propagates.
    if (CVPipeline::isLoadScope(def) && !preClassifiedOps.contains(def)) {
      opCoreTypes[def] = OP_CUBE_ONLY;
      cubeSeeds.push_back(def);
    }
    return;
  }

  // PackMemref packs only units that read from GM, so a compute-pattern unit
  // keeps its raw to_tensor and reaches this fallback by design.
  auto toTensorOp = dyn_cast<bufferization::ToTensorOp>(def);
  if (!toTensorOp) {
    return;
  }

  if (CVPipeline::usesLegacyLoadPipeline(getOperation()) &&
      isExtractedLoadStoreRelated(toTensorOp)) {
    return;
  }

  // Packmemref pins an annotated load scope to VECTOR.
  // An unpacked unit still needs this check on the raw to_tensor result.
  if (utils::getAnnotateOpWithAttr(toTensorOp.getResult(),
                                   hivm::kMayImplicitTransposeWithLastAxis)) {
    return;
  }

  markCube(toTensorOp);
  cubeSeeds.push_back(toTensorOp);

  Value memref = toTensorOp.getBuffer();
  // Also mark the memref allocation as CUBE
  if (Operation *memrefDef = memref.getDefiningOp()) {
    markCube(memrefDef);
    cubeSeeds.push_back(memrefDef);
  }
}

// ============================================================================
// Pattern: transpose → matmul (Upstream)
// ============================================================================
// Matches cases where matmul's input comes from linalg.transpose.
// transpose performs matrix transposition, commonly used as preprocessing for
// matrix multiplication inputs.
// IR Example
//   %input = tensor.empty() : tensor<1024x1024xf32>
//   %transposed = linalg.transpose ins(%input: tensor<1024x1024xf32>)
//   outs(%out: tensor<1024x1024xf32>)
//                   permutation = [1, 0]
//   %result = linalg.matmul ins(%transposed, %tensor_b) outs(%init)
// Matching Logic
//   1. Check if matmul's operand defining op is linalg.transpose
//   2. Mark transpose itself as CUBE (transpose operation is suitable for CUBE
//   execution)
//   3. Only mark transpose's input as CUBE seed when its operands come from
//      - bufferization dialect ops (e.g., to_tensor, clone), excluding
//      AllocTensorOp
//      - tensor.empty op
//   4. Check both transpose's operands and DpsInits (output initial values),
//   either one
//      satisfying the condition is sufficient
// Special Handling
//   When transpose's input comes from compute ops (e.g., arith.truncf),
//   transpose itself remains CUBE, but its upstream chain stays VECTOR to avoid
//   unnecessary CUBE expansion.
//   A packed load scope (`scope::ScopeOp` tagged `ssbuffer.load`) feeding
//   transpose is coloured by markCube alone: its alloc/copy/to_tensor body sits
//   inside the region with no external SSA operands, so no BFS seeding is
//   needed. A raw to_tensor still needs matchLoadPattern to seed its separate
//   memref alloc. PackMemref pre-classifies implicit-transpose units, which
//   markCube's pre-classified guard then leaves as VECTOR.
// Purpose: transpose is a preprocessing op for matmul, and CUBE transfers
// matrices faster.
// ============================================================================
void OpClassifierPass::matchTransposePattern(Operation *def) {
  auto transposeOp = dyn_cast<linalg::TransposeOp>(def);
  if (!transposeOp) {
    return;
  }

  markCube(transposeOp);

  const bool legacy = CVPipeline::usesLegacyLoadPipeline(getOperation());
  // CUBE-seed gate on the defining op of an operand.
  auto shouldMarkCubeSeed = [legacy](Operation *opDef) -> bool {
    if (!opDef || (legacy && isExtractedLoadStoreRelated(opDef))) {
      return false;
    }
    return (isa<bufferization::BufferizationDialect>(opDef->getDialect()) &&
            !isa<bufferization::AllocTensorOp>(opDef)) ||
           isa<tensor::EmptyOp>(opDef);
  };

  // Check input tensor
  auto operands = transposeOp->getOperands();
  for (const auto &op : operands) {
    auto defOp = op.getDefiningOp();
    // An implicit-transpose value stays VECTOR whoever produces it,
    // so this check precedes every CUBE marking, load scopes included.
    if (utils::getAnnotateOpWithAttr(op,
                                     hivm::kMayImplicitTransposeWithLastAxis)) {
      continue;
    }
    // A packed load scope is atomic and needs no seeding, so markCube
    // suffices. A raw to_tensor is left to the gate below.
    if (CVPipeline::isLoadScope(defOp)) {
      matchLoadPattern(defOp);
      continue;
    }
    if (!shouldMarkCubeSeed(defOp)) {
      continue;
    }
    if (llvm::isa<bufferization::ToTensorOp>(defOp)) {
      matchLoadPattern(defOp);
      continue;
    }
    markCube(defOp);
    cubeSeeds.push_back(defOp);
  }
}

// ============================================================================
// Pattern: linalg.fill → matmul (Upstream)
// ============================================================================
// Matches cases where matmul's output initial value comes from linalg.fill.
// fill initializes the output matrix (typically to 0).
// IR Example
//   %value = arith.constant 0.0 : f32
//   %out = tensor.empty() : tensor<1024x1024xf32>
//   %init = linalg.fill ins(%value: f32) outs(%out: tensor<1024x1024xf32>)
//   %result = linalg.matmul ins(%a, %b) outs(%init)
// Matching Logic
//   1. Check if matmul's operand defining op is linalg.fill
//   2. If matched, mark fill as CUBE and add to cubeSeeds
// Purpose: fill operation initializes matmul's output buffer; executing on CUBE
// leverages efficient data filling capabilities.
// ============================================================================
void OpClassifierPass::matchFillPattern(Operation *def) {
  auto fillOp = dyn_cast<linalg::FillOp>(def);
  if (!fillOp) {
    return;
  }
  // FillOp must be used in INIT
  if (llvm::any_of(fillOp->getUses(), [&](OpOperand &use) {
        if (auto matmulOp = dyn_cast<linalg::MatmulOp>(use.getOwner())) {
          return use.getOperandNumber() < matmulOp.getNumDpsInputs();
        }
        return false;
      })) {
    return;
  }

  markCube(fillOp);
  cubeSeeds.push_back(fillOp);
}

// ============================================================================
// Pattern: tensor.empty → matmul (Upstream)
// ============================================================================
// Matches cases where matmul's output initial value comes from tensor.empty.
// empty initializes the output matrix (typically to 0).
// IR Example
//   %value = arith.constant 0.0 : f32
//   %out = tensor.empty() : tensor<1024x1024xf32>
//   %result = linalg.matmul ins(%a, %b) outs(%out)
// Matching Logic
//   1. Check if matmul's operand defining op is tensor.empty
//   2. If matched, mark empty as CUBE and add to cubeSeeds
// Purpose: empty operation initializes matmul's output buffer;
// ============================================================================
void OpClassifierPass::matchEmptyPattern(Operation *def) {
  auto emptyOp = dyn_cast<tensor::EmptyOp>(def);
  if (!emptyOp) {
    return;
  }

  markCube(emptyOp);
  cubeSeeds.push_back(emptyOp);
}

// ============================================================================
// Pattern: tensor.broadcast → matmul (Upstream)
// ============================================================================
// Uses bias table buffer to  optimize A*B+C.
//   %value = arith.constant 0.0 : f32
//   %out = linalg.broadcast ins(%value: f32) outs(%out: tensor<1024x1024xf32>)
//   %result = linalg.matmul ins(%a, %b) outs(%out)
// Matching Logic
//   1. Check if matmul's operand defining op is tensor.broadcast
//   2. If matched, mark broadcast as CUBE and add to cubeSeeds
// Purpose: broadcast operation initializes matmul's output buffer;
// ============================================================================
Value OpClassifierPass::extractMmadBiasFromPotentialUnitDimExpand(Value bias) {
  // It assumes that there only exists expand op in mmad bias defining chain,
  // while other reshape op like collapse op seems unlikely
  if (auto expandShapeOp = bias.getDefiningOp<tensor::ExpandShapeOp>()) {
    auto reassociation = expandShapeOp.getReassociationIndices();
    auto expandedShape = expandShapeOp.getResultType().getShape();
    if (llvm::all_of(reassociation, [&expandedShape](ReassociationIndices cur) {
          uint32_t nonUnitCount =
              llvm::count_if(cur, [&expandedShape](int64_t idx) {
                return expandedShape[idx] != 1;
              });

          return nonUnitCount <= 1;
        })) {
      bias = expandShapeOp.getSrc();
      markCube(expandShapeOp);
      cubeSeeds.push_back(expandShapeOp);
      inBroadcastChain.insert(expandShapeOp);
    }
  }
  return bias;
}

void OpClassifierPass::matchBroadcastPattern(Operation *def) {
  auto broadcastOp = dyn_cast<linalg::BroadcastOp>(def);

  if (!broadcastOp) {
    return;
  }
  if (!CVPipeline::allResultHasOneUser(def)) {
    return;
  }
  // Only match small broadcast with correct dimensions (1D->2D, dimensions=[1])
  if (auto btUsage = CVPipeline::getBTSizeFromValidBroadcastOp(broadcastOp)) {
    if (btUsage == -1 || btUsage > CVPipeline::CACHE_TABLE_BUFFER_SIZE) {
      return;
    }
  }

  // check if the broadcast used by matmul's outs
  for (Operation *user : broadcastOp->getUsers()) {
    auto matmulOp = dyn_cast<linalg::MatmulOp>(user);
    if (!matmulOp) {
      continue;
    }

    auto outs = matmulOp.getDpsInits();
    for (Value out : outs) {
      if (out.getDefiningOp() != broadcastOp) {
        return;
      }
    }
  }

  markCube(broadcastOp);
  cubeSeeds.push_back(broadcastOp);
  inBroadcastChain.insert(broadcastOp);

  // Maybe need add some extractShape && cast
  Value src = broadcastOp.getDpsInputs()[0];
  if (auto expandShapeOp = src.getDefiningOp<tensor::ExpandShapeOp>()) {
    src = extractMmadBiasFromPotentialUnitDimExpand(src);
  }

  if (auto castOp = src.getDefiningOp<arith::ExtFOp>()) {
    if (getElementTypeOrSelf(castOp.getIn().getType()).isF16() &&
        getElementTypeOrSelf(castOp.getResult().getType()).isF32()) {
      src = castOp.getIn();
      markCube(castOp);
      cubeSeeds.push_back(castOp);
      inBroadcastChain.insert(castOp);
    }
  }
  if (auto expandShapeOp = src.getDefiningOp<tensor::ExpandShapeOp>()) {
    src = extractMmadBiasFromPotentialUnitDimExpand(src);
  }
}

// ============================================================================
// Pattern: matmul → hivm.hir.store (Downstream)
// ============================================================================
// Matches cases where matmul's output is directly stored to memory.
// hivm.store is the HIVM dialect's store operation, writing tensor to memory.
// IR Example
//   %result = linalg.matmul ins(%a, %b) outs(%init)
//   hivm.store %result, %memref[%offset] : tensor<1024x1024xf32> to memref
// Matching Logic
//   1. Check if matmul result's user is hivm.store
//   2. If matched, mark store as CUBE and add to cubeSeeds
// Purpose: Ensure matmul result's store operation executes on CUBE for
// efficient matrix data write-back.
// ============================================================================
void OpClassifierPass::matchStorePattern(Operation *user) {
  if (!isa<hivm::StoreOp>(user)) {
    return;
  }

  markCube(user);
  cubeSeeds.push_back(user);
}

// ============================================================================
// Pattern: matmul -> tensor.extract_slice chain -> store (Downstream)
// ============================================================================
// Matches cases where matmul's output is sliced before being stored.
// extract_slice extracts a sub-region (slice) of a tensor, commonly used after
// tiled matrix computation for result extraction.
// IR Example
//   %result = linalg.matmul ins(%a, %b) outs(%init) : tensor<1024x1024xf32>
//   %slice = tensor.extract_slice %result[0, 0][256, 256][1, 1] :
//   tensor<1024x1024xf32> to tensor<256x256xf32> hivm.store %slice,
//   %memref[%offset] : tensor<256x256xf32> to memref
// Matching Logic
//   1. Check if matmul result's user is tensor.extract_slice
//   2. In the matmul's block, mark the slice and its direct stores as CUBE
//   3. Across blocks, follow consecutive slices and seed CUBE colouring only
//      for paths reaching a store; stop at other operations
// Purpose: After tiled matrix computation, slice and store operations on CUBE
// improve local data transfer efficiency.
// ============================================================================
void OpClassifierPass::matchExtractSlicePattern(Operation *user,
                                                bool sameBlock) {
  auto extractSliceOp = dyn_cast<tensor::ExtractSliceOp>(user);
  if (!extractSliceOp) {
    return;
  }

  auto legacy = CVPipeline::usesLegacyLoadPipeline(getOperation());
  if (sameBlock || legacy) {
    markCube(extractSliceOp);
    cubeSeeds.push_back(extractSliceOp);
    for (Operation *sliceUser : extractSliceOp->getUsers()) {
      if (isa<hivm::StoreOp, bufferization::MaterializeInDestinationOp>(
              sliceUser)) {
        markCube(sliceUser);
        cubeSeeds.push_back(sliceUser);
      }
    }
    return;
  }

  // Across blocks, a slice consumed by VECTOR arithmetic is not a CUBE store
  // pattern.
  // Seeding it would also colour its index chain CUBE and unnecessarily
  // duplicate both the slice and the indices during CUBE_AND_VECTOR splitting.
  llvm::SmallVector<Operation *> stores;
  llvm::SmallVector<Operation *> worklist{extractSliceOp.getOperation()};
  llvm::DenseSet<Operation *> visited;
  while (!worklist.empty()) {
    Operation *slice = worklist.pop_back_val();
    if (!visited.insert(slice).second) {
      continue;
    }
    for (Operation *sliceUser : slice->getUsers()) {
      if (isa<tensor::ExtractSliceOp>(sliceUser)) {
        worklist.push_back(sliceUser);
      } else if (isa<hivm::StoreOp, bufferization::MaterializeInDestinationOp>(
                     sliceUser)) {
        stores.push_back(sliceUser);
      }
    }
  }
  if (stores.empty()) {
    return;
  }

  markCube(extractSliceOp);
  cubeSeeds.push_back(extractSliceOp);
  for (Operation *store : stores) {
    markCube(store);
    cubeSeeds.push_back(store);
  }
}

// ============================================================================
// Pattern: matmul → materialize_in_destination (Downstream)
// ============================================================================
// Matches cases where matmul's output is written to a destination buffer via
// materialize_in_destination. This operation materializes tensor results into a
// pre-allocated destination location.
// IR Example
//   %result = linalg.matmul ins(%a, %b) outs(%init) : tensor<1024x1024xf32>
//   %memref = memref.alloc() : memref<1024x1024xf32>
//   bufferization.materialize_in_destination %result in %memref
//     : tensor<1024x1024xf32> to memref<1024x1024xf32>
// Matching Logic
//   1. Check if matmul result's user is
//   bufferization.materialize_in_destination
//   2. If matched, mark it as CUBE and add to cubeSeeds
// Purpose: matmul result materialization on CUBE leverages efficient matrix
// data transfer capabilities.
// ============================================================================
void OpClassifierPass::matchMaterializePattern(Operation *user) {
  if (!isa<bufferization::MaterializeInDestinationOp>(user)) {
    return;
  }

  markCube(user);
  cubeSeeds.push_back(user);
}

// Keep the matched FIXPIPE cast/scale/layout chain on CUBE.
void OpClassifierPass::matchFixpipeOutputCastPatterns() {
  for (Operation *op : allOps) {
    auto info = CVPipeline::matchFixpipeOutputCast(op);
    if (!info)
      continue;

    for (Operation *folded : info->foldedOps)
      markCube(folded);
    fixpipeOutputCastOps.insert(op);
  }
}

// Pattern matching for CUBE operations
int OpClassifierPass::patternMatchCUBE() {
  LOG_DEBUG("--- Step 1: pattern match --->\n");

  // Mark operations with kMNEStore0 tag (MNE counter store 0) as CUBE
  for (Operation *op : allOps) {
    if (op->getAttrOfType<UnitAttr>(mlir::CVPipeline::kMNEStore0)) {
      markCube(op);
    }
  }

  // Mark operations with kCoupledMatmulAndStore tag (MNE counter store 1) as
  // CUBE
  for (Operation *op : allOps) {
    if (op->getAttrOfType<IntegerAttr>(
            mlir::CVPipeline::kCoupledMatmulAndStore)) {
      markCube(op);
      cubeSeeds.push_back(op);
    }
  }

  for (Operation *op : allOps) {
    if (!isa<linalg::MatmulOp>(op)) {
      continue;
    }

    // matmul always CUBE
    opCoreTypes[op] = OP_CUBE_ONLY;
    LLVM_DEBUG(DBGS() << "CUBE (matmul): " << *op << "\n");

    // ---- Upstream pattern matching ----
    for (Value operand : op->getOperands()) {
      Operation *def = operand.getDefiningOp();
      // A null defining op means `operand` is a loop iter_arg block argument.
      // Walk back to its init operand (repeating to also cross nested loops).
      for (Value cur = operand; !def;) {
        auto blockArg = dyn_cast<BlockArgument>(cur);
        auto loopLike = blockArg ? dyn_cast_or_null<LoopLikeOpInterface>(
                                       blockArg.getOwner()->getParentOp())
                                 : nullptr;
        OpOperand *init =
            loopLike ? loopLike.getTiedLoopInit(blockArg) : nullptr;
        if (!init) {
          break;
        }
        cur = init->get();
        def = cur.getDefiningOp();
      }
      if (!def || preClassifiedOps.contains(def)) {
        continue;
      }

      matchLoadPattern(def);
      matchTransposePattern(def);
      matchFillPattern(def);
      matchEmptyPattern(def);
      matchBroadcastPattern(def);
    }

    // ---- Downstream pattern matching ----
    if (op->getAttrOfType<IntegerAttr>(
            mlir::CVPipeline::kCoupledMatmulAndStore)) {
      continue;
    }
    for (Value result : op->getResults()) {
      if (!result.hasOneUse()) {
        continue;
      }
      for (Operation *user : result.getUsers()) {
        // If user is scf.yield, follow the chain to find real users
        Operation *curUser = user;
        Value prevResult = result;
        while (curUser) {
          if (!CVPipeline::allResultHasOneUser(curUser)) {
            break;
          }
          if (auto yieldOp = dyn_cast<scf::YieldOp>(curUser)) {
            if (Operation *scfOp = yieldOp->getParentOp()) {
              // Find which operand index the previous result corresponds to in
              // the yield
              unsigned yieldOperandIdx = 0;
              for (unsigned i = 0; i < yieldOp->getNumOperands(); ++i) {
                if (yieldOp->getOperand(i) == prevResult) {
                  yieldOperandIdx = i;
                  break;
                }
              }
              // Get the corresponding scf result
              if (yieldOperandIdx < scfOp->getNumResults()) {
                Value scfResult = scfOp->getResult(yieldOperandIdx);
                prevResult = scfResult;
                // Find the next user (skipping yield)
                curUser = nullptr;
                for (Operation *nextUser : scfResult.getUsers()) {
                  if (!isa<scf::YieldOp>(nextUser)) {
                    curUser = nextUser;
                    break;
                  }
                }
                // If no non-yield user found, continue searching from yield
                if (!curUser) {
                  for (Operation *nextUser : scfResult.getUsers()) {
                    if (isa<scf::YieldOp>(nextUser)) {
                      curUser = nextUser;
                      break;
                    }
                  }
                }
                continue;
              }
            }
            break;
          }
          matchStorePattern(curUser);
          matchExtractSlicePattern(curUser,
                                   curUser->getBlock() == op->getBlock());
          matchMaterializePattern(curUser);
          break;
        }
      }
    }
  }

  matchFixpipeOutputCastPatterns();

  LLVM_DEBUG(DBGS() << "seeds: " << cubeSeeds.size() << " to_tensor(s)\n");
  for (Operation *seed : cubeSeeds) {
    LLVM_DEBUG(DBGS() << "CUBE: " << *seed << "\n");
  }

  return 0;
}

// Helper: Find iter_arg initialization op and yield-assigning op for scf.for
// or scf.while loop-carried scalar. When a def comes from an scf.for/scf.while
// iter_arg and is a scalar compute op, we need to:
// 1. Find the iter_arg's initialization op (the op that provides the initial
// value)
// 2. Find the yieldOp, then trace to the op that provides the yielded value
// All found ops are added to upstreamOps
static void
findIterArgUpstreamOps(Value def,
                       llvm::SmallVectorImpl<Operation *> &upstreamOps) {
  // Check if def is a block argument (iter_arg)
  auto blockArg = dyn_cast<BlockArgument>(def);
  if (!blockArg) {
    return;
  }

  Operation *parentOp = blockArg.getOwner()->getParentOp();
  if (!isa<scf::ForOp, scf::WhileOp>(parentOp)) {
    return;
  }

  // Get the iter_arg index from block argument
  unsigned argIdx = blockArg.getArgNumber();
  auto inits = getLoopInitValues(parentOp);
  // For scf.for: argIdx 0 is lb (loop lower bound), not an iter_arg, skip it.
  // For scf.while: argIdx 0 can be a valid iter_arg, don't skip.
  if (argIdx >= inits.size() || (isa<scf::ForOp>(parentOp) && argIdx == 0)) {
    return;
  }

  Value initValue = inits[argIdx - (isa<scf::ForOp>(parentOp) ? 1 : 0)];
  if (!isScalarType(initValue)) {
    return;
  }

  Operation *initDef = initValue.getDefiningOp();
  if (initDef && initDef != parentOp) {
    LLVM_DEBUG(DBGS() << "[findIterArgUpstreamOps] init def: " << *initDef
                      << "\n");
    upstreamOps.push_back(initDef);
  }

  // For scf.while, iter args in after region are 0-indexed in both inits and
  // yield For scf.for, iter args are 1-indexed in initArgs (arg 0 is lb) and
  // 1-indexed in yield (arg 0 is lb)
  unsigned yieldOperandIdx = (isa<scf::ForOp>(parentOp)) ? argIdx - 1 : argIdx;

  Operation *yieldOp = getLoopYieldOp(parentOp);
  if (!yieldOp || !isa<scf::YieldOp>(yieldOp) ||
      yieldOperandIdx >= yieldOp->getNumOperands()) {
    return;
  }

  Value yieldedValue = yieldOp->getOperand(yieldOperandIdx);
  Operation *yieldedDef = yieldedValue.getDefiningOp();
  if (yieldedDef && yieldedDef != parentOp) {
    LLVM_DEBUG(DBGS() << "[findIterArgUpstreamOps] yielded def: " << *yieldedDef
                      << "\n");
    upstreamOps.push_back(yieldedDef);
  }
}

// Helper function to get upstream operations based on both SSA and memory
// dependencies
void OpClassifierPass::getUpstreamOpsWithMemoryDeps(
    Operation *cur, llvm::SmallVectorImpl<Operation *> &upstreamOps) {
  auto collectDependencies = [&](Operation *op) {
    // A scope captures values through its body rather than explicit operands.
    // Inspect every nested op, including scalar loop-carried dependencies.
    for (Value operand : op->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (def && def != cur) {
        // Check if this def is an scf.for iter_arg that is a scalar
        LLVM_DEBUG(DBGS() << "push op: " << *def << "\n");
        upstreamOps.push_back(def);
      }
      if (isScalarIterArgOp(operand)) {
        findIterArgUpstreamOps(operand, upstreamOps);
      }
    }
    if (isa<bufferization::ToTensorOp>(op) && memDepGraph) {
      for (Operation *memDef : memDepGraph->getMemDefs(op)) {
        LLVM_DEBUG(DBGS() << "memDef: cur " << *cur << " -> memDef " << *memDef
                          << "\n");
        if (isa<memref::CopyOp>(memDef)) {
          LLVM_DEBUG(DBGS() << "push op: " << *memDef << "\n");
          upstreamOps.push_back(memDef);
        }
      }
    }
  };

  if (isLoadScope(cur)) {
    const size_t firstDependency = upstreamOps.size();
    cur->walk(collectDependencies);
    // Keep the scope atomic: only dependencies outside its body participate in
    // the classifier's upstream propagation.
    auto externalEnd = std::remove_if(
        upstreamOps.begin() + firstDependency, upstreamOps.end(),
        [&](Operation *dep) { return dep == cur || cur->isAncestor(dep); });
    upstreamOps.erase(externalEnd, upstreamOps.end());
  } else {
    collectDependencies(cur);
  }
}

// arith/math op with a tensor result is VECTOR-only (not CUBE).
static bool isTensorArithOrMathOp(Operation *op) {
  if (!isa<arith::ArithDialect, math::MathDialect>(op->getDialect())) {
    return false;
  }
  for (Value result : op->getResults()) {
    if (isa<RankedTensorType>(result.getType())) {
      return true;
    }
  }
  return false;
}

// True if ANY op in the defining chain is VECTOR-only.  Conservative by
// design: once a chain contains a VECTOR-only op the value (and any extract of
// it) cannot be recomputed on CUBE, so mixed VECTOR-only + CUBE producers still
// classify as VECTOR.  Memoized in `cache` so a tensor extracted from multiple
// times is not re-walked.
static bool hasVectorOnlyProducer(Value value,
                                  llvm::DenseMap<Value, bool> &cache) {
  auto it = cache.find(value);
  if (it != cache.end()) {
    return it->second;
  }

  llvm::SmallVector<Value> worklist{value};
  llvm::DenseSet<Operation *> visited;
  bool result = false;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    Operation *defOp = cur.getDefiningOp();
    if (!defOp || !visited.insert(defOp).second) {
      continue;
    }
    if (CVPipeline::isVectorOnlyOp(defOp)) {
      result = true;
      break;
    }
    for (Value operand : defOp->getOperands()) {
      worklist.push_back(operand);
    }
  }
  cache[value] = result;
  return result;
}

// Shared skip predicates for both CUBE upstream BFS paths.
bool OpClassifierPass::shouldSkipCubeUpstream(Operation *op) {
  if (isTensorArithOrMathOp(op)) {
    LLVM_DEBUG(DBGS() << "skip " << op->getName().getStringRef()
                      << ": arith/math tensor op\n");
    return true;
  }
  if (auto extOp = dyn_cast<tensor::ExtractOp>(op)) {
    if (hasVectorOnlyProducer(extOp.getTensor(), vectorOnlyProducerCache)) {
      LLVM_DEBUG(DBGS() << "skip " << op->getName().getStringRef()
                        << ": extract of vector-only producer\n");
      return true;
    }
  }
  if (isInsideNestedLinalgRegion(op)) {
    LLVM_DEBUG(DBGS() << "skip " << op->getName().getStringRef()
                      << ": inside linalg block\n");
    return true;
  }
  if (CVPipeline::usesLegacyLoadPipeline(getOperation()) &&
      isExtractedLoadStoreRelated(op)) {
    return true;
  }
  if (isa<scf::ForOp, scf::WhileOp, scf::IfOp>(op)) {
    LLVM_DEBUG(DBGS() << "skip " << op->getName().getStringRef()
                      << ": scf dialect op\n");
    return true;
  }
  return false;
}

// Propagate CUBE core type upstream. Seeded from the curated `cubeSeeds`
// only: `scf.for` / `scf.while` are never seeds and a tensor iter_arg has
// no defining op, so this BFS cannot reach an iter_args init def — no
// `skipIterArgInits` shield is needed here (unlike propagateVectorUpstream).
int OpClassifierPass::propagateCubeUpstream() {
  LLVM_DEBUG(DBGS() << "--- Step 2: CUBE upstream BFS --->\n");
  llvm::DenseSet<Operation *> cubeVisited;
  std::queue<Operation *> cubeQueue;

  for (Operation *seed : cubeSeeds) {
    cubeVisited.insert(seed);
    cubeQueue.push(seed);
  }
  // Ops already stamped CUBE are seeds too, so propagation reaches their
  // upstream even though they are never re-marked themselves.
  for (Operation *op : allOps) {
    if (preClassifiedOps.contains(op) && opCoreTypes[op] == OP_CUBE_ONLY) {
      cubeVisited.insert(op);
      cubeQueue.push(op);
    }
  }

  while (!cubeQueue.empty()) {
    Operation *cur = cubeQueue.front();
    cubeQueue.pop();
    LLVM_DEBUG(DBGS() << "cur: " << *cur << "\n");
    if (inBroadcastChain.contains(cur)) {
      continue;
    }
    // Get upstream operations considering both SSA and memory dependencies
    llvm::SmallVector<Operation *> upstreamOps;
    getUpstreamOpsWithMemoryDeps(cur, upstreamOps);

    for (Operation *def : upstreamOps) {
      if (!def || cubeVisited.count(def) || isa<linalg::MatmulOp>(def)) {
        continue;
      }
      if (preClassifiedOps.contains(def)) {
        continue;
      }

      // Shared skip rules (see shouldSkipCubeUpstream).
      if (shouldSkipCubeUpstream(def)) {
        continue;
      }

      cubeVisited.insert(def);

      LLVM_DEBUG(DBGS() << "\tcolor-cube: " << def->getName().getStringRef()
                        << "\n");
      opCoreTypes[def] = OP_CUBE_ONLY;
      cubeQueue.push(def);
    }
  }

  // Handle fill ops: mark as CUBE only if linalg.fill output buffer is CUBE
  markFillOpsAsCube();

  return 0;
}

// ============================================================================
// Step 3: Mark remaining operations as VECTOR
// ============================================================================
// After Step 2 (CUBE propagation), any operation still marked as UNDETERMINED
// is classified as VECTOR. This establishes the default that non-CUBE
// operations should execute on the VECTOR core.
// ============================================================================
int OpClassifierPass::markRemainingAsVector() {
  LLVM_DEBUG(DBGS() << "--- Step 3: default VECTOR --->\n");
  for (Operation *op : allOps) {
    if (preClassifiedOps.contains(op)) {
      continue;
    }
    if (isa<annotation::MarkOp>(op)) {
      auto markOp = cast<annotation::MarkOp>(op);
      Value src = markOp.getSrc();
      if (Operation *srcDef = src.getDefiningOp()) {
        opCoreTypes[op] = getCoreType(srcDef);
      } else {
        opCoreTypes[op] = OP_VECTOR_ONLY;
      }
      continue;
    }

    if (opCoreTypes[op] == OP_UNDETERMINED && !isa<scf::YieldOp>(op)) {
      opCoreTypes[op] = OP_VECTOR_ONLY;
    }
  }

  return 0;
}

// ============================================================================
// Helper: Mark fill operations as CUBE when their output buffer is CUBE
// ============================================================================
// This function handles a special case where linalg.fill's result feeds into
// a CUBE operation. In such cases, the fill itself should be marked CUBE.
// Case 1: fill's outs operand is defined by a CUBE_ONLY operation (not
// tensor.empty)
//   IR example
//     %empty = tensor.empty() : tensor<1024x1024xf32>  // CUBE
//     %filled = linalg.fill ins(%value) outs(%empty)   // should be CUBE
//   Here %filled's outs comes from a CUBE op, so fill is CUBE
// Case 2: fill's outs is a BlockArgument (scf.for/scf.if iter_arg) that is CUBE
//   IR example
//     scf.for ... iter_args(%arg = %filled) {  // %arg is CUBE
//       ...
//     }
//   Here the iter_arg is CUBE, so fill is CUBE
// ============================================================================
void OpClassifierPass::markFillOpsAsCube() {
  LLVM_DEBUG(DBGS() << "--- Marking fill ops as CUBE when outs is CUBE --->\n");

  for (Operation *op : allOps) {
    // Only process fill ops that are still UNDETERMINED and not pre-classified
    if (!isa<linalg::FillOp>(op) || opCoreTypes[op] != OP_UNDETERMINED ||
        preClassifiedOps.contains(op)) {
      continue;
    }

    auto fillOp = cast<linalg::FillOp>(op);
    Value outs = fillOp.getDpsInits()[0];
    Operation *outsDef = outs.getDefiningOp();

    bool outsIsCube = false;

    // Case 1: outs is defined by a CUBE_ONLY operation (not tensor.empty)
    // tensor.empty is a special case - it doesn't determine CUBE/VECTOR
    if (outsDef && opCoreTypes[outsDef] == OP_CUBE_ONLY &&
        !isa<tensor::EmptyOp>(outsDef)) {
      outsIsCube = true;
      LLVM_DEBUG(DBGS() << "\tfill outs defined by CUBE op: "
                        << outsDef->getName().getStringRef() << "\n");
    } else if (!outsDef) { // Case 2: outs is a BlockArgument
                           // (scf.for/scf.if/scf.while iter_arg)
      auto blockArg = dyn_cast<BlockArgument>(outs);
      if (blockArg) {
        Operation *parentOp = blockArg.getOwner()->getParentOp();
        // Check if it's an scf.for, scf.if, or scf.while iter_arg that is CUBE
        if ((isa<scf::ForOp>(parentOp) || isa<scf::IfOp>(parentOp) ||
             isa<scf::WhileOp>(parentOp)) &&
            opCoreTypes[parentOp] == OP_CUBE_ONLY) {
          outsIsCube = true;
          LLVM_DEBUG(DBGS() << "\tfill outs is CUBE iter_arg of: "
                            << parentOp->getName().getStringRef() << "\n");
        }
      }
    }

    if (outsIsCube) {
      LLVM_DEBUG(DBGS() << "\tfill-cube (outs is CUBE): " << *op << "\n");
      opCoreTypes[op] = OP_CUBE_ONLY;
    }

    // Case 3: handle fill op in scf.if with all CUBE ops, Vector ops are
    // automatically marked as vector.
    handleFillInScfIf(op);
  }
}

// Helper: Handle fill op in scf.if - if all ops in scf.if are CUBE, mark scf.if
// and propagate upstream
void OpClassifierPass::handleFillInScfIf(Operation *fillOp) {
  Operation *parentOp = fillOp->getParentOp();
  auto ifOp = dyn_cast<scf::IfOp>(parentOp);
  if (!ifOp) {
    return;
  }

  // Only handle scf.if used for conditional branching (no iter_args)
  // If scf.if has results (iter_args), it's used as a loop structure, skip it
  if (!ifOp.getResults().empty()) {
    return;
  }

  // Check if all ops in scf.if's blocks are CUBE (except yield terminator)
  bool allOpsAreCube = true;
  for (Region &region : ifOp->getRegions()) {
    for (Block &block : region) {
      for (Operation &innerOp : block.getOperations()) {
        if (isa<scf::YieldOp>(innerOp)) {
          continue;
        }
        // Check if this op is marked as CUBE
        if (opCoreTypes[&innerOp] != OP_CUBE_ONLY) {
          allOpsAreCube = false;
          break;
        }
      }
      if (!allOpsAreCube) {
        break;
      }
    }
    if (!allOpsAreCube) {
      break;
    }
  }

  if (allOpsAreCube && !preClassifiedOps.contains(ifOp)) {
    LLVM_DEBUG(
        DBGS() << "\tfill in scf.if with all CUBE ops, mark scf.if as CUBE: "
               << *ifOp << "\n");
    opCoreTypes[ifOp] = OP_CUBE_ONLY;
    // Propagate CUBE upstream for the scf.if
    propagateCubeUpstreamForOp(ifOp);
  }
}

// Helper: Propagate CUBE core type upstream for a given operation
void OpClassifierPass::propagateCubeUpstreamForOp(Operation *startOp) {
  std::queue<Operation *> cubeQueue;
  llvm::DenseSet<Operation *> cubeVisited;
  cubeVisited.insert(startOp);
  cubeQueue.push(startOp);

  while (!cubeQueue.empty()) {
    Operation *cur = cubeQueue.front();
    cubeQueue.pop();

    // Get upstream operations
    llvm::SmallVector<Operation *> upstreamOps;
    getUpstreamOpsWithMemoryDeps(cur, upstreamOps);

    for (Operation *upstreamOp : upstreamOps) {
      if (!upstreamOp || cubeVisited.count(upstreamOp)) {
        continue;
      }
      if (isa<linalg::MatmulOp>(upstreamOp)) {
        continue;
      }
      if (preClassifiedOps.contains(upstreamOp)) {
        continue;
      }
      // Same skip rules as the main CUBE BFS.
      if (shouldSkipCubeUpstream(upstreamOp)) {
        continue;
      }

      cubeVisited.insert(upstreamOp);
      LLVM_DEBUG(DBGS() << "\t\tcube upstream: "
                        << upstreamOp->getName().getStringRef() << "\n");
      opCoreTypes[upstreamOp] = OP_CUBE_ONLY;
      cubeQueue.push(upstreamOp);
    }
  }
}

// ============================================================================
// Step 4: Propagate VECTOR core type upstream
// ============================================================================
// After Step 3, propagate VECTOR classification to upstream operations.
// BFS traversal from all VECTOR operations, marking their upstream dependencies
// as VECTOR unless they are CUBE-only operations (e.g., matmul).
// Skips builtin.module and func.func operations.
// ============================================================================
int OpClassifierPass::propagateVectorUpstream() {
  LLVM_DEBUG(DBGS() << "--- Step 4: VECTOR upstream BFS --->\n");
  llvm::DenseSet<Operation *> vecVisited;
  std::queue<Operation *> vecQueue;

  for (Operation *op : allOps) {
    if (opCoreTypes[op] == OP_VECTOR_ONLY) {
      vecVisited.insert(op);
      vecQueue.push(op);
    }
  }

  while (!vecQueue.empty()) {
    Operation *cur = vecQueue.front();
    vecQueue.pop();
    // Skip builtin.module, func.func, and func.return operations
    if (isa<ModuleOp, func::FuncOp, func::ReturnOp>(cur) ||
        (isa<memref::CopyOp, memref::AllocaOp>(cur) &&
         opCoreTypes[cur] == OP_CUBE_ONLY)) {
      continue;
    }
    LLVM_DEBUG(DBGS() << "vec-def: " << *cur << "\n");

    // Get upstream operations considering both SSA and memory dependencies
    llvm::SmallVector<Operation *> upstreamOps;
    getUpstreamOpsWithMemoryDeps(cur, upstreamOps);

    // An iter_args init's classification is driven by its body-side
    // consumers; VECTOR from the loop's external consumers must not leak
    // onto it. Exception: a VECTOR-produced recurrence — the yielded value
    // comes from a genuine VECTOR compute op while CUBE users merely read
    // it (e.g. matmul ins) — whose init must stay VECTOR-colorable so
    // Step 7 splits it and binds the VECTOR clone to the loop.
    llvm::SmallPtrSet<Operation *, 4> skipIterArgInits;
    if (auto loop = dyn_cast<LoopLikeOpInterface>(cur)) {
      for (OpOperand &init : loop.getInitsMutable()) {
        BlockArgument iterArg = loop.getTiedLoopRegionIterArg(&init);
        if (iterArg && isVectorProducerOp(CVPipeline::getLoopCarriedDefOp(
                           iterArg, iterArg.getOwner()))) {
          continue;
        }
        if (Operation *defOp = init.get().getDefiningOp()) {
          skipIterArgInits.insert(defOp);
        }
      }
    }

    for (Operation *def : upstreamOps) {
      if (!def || vecVisited.count(def)) {
        continue;
      }

      // The matched cast is emitted by FIXPIPE; its consumer defines the
      // boundary.
      if (fixpipeOutputCastOps.contains(def)) {
        continue;
      }

      // Skip operations that should not be marked VECTOR:
      // - matmul: never mark matmul as vector (CUBE-only operation)
      if (preClassifiedOps.contains(def) || isa<linalg::MatmulOp>(def) ||
          isa<scf::SCFDialect>(def->getDialect())) {
        LLVM_DEBUG(DBGS() << "skip " << def->getName().getStringRef()
                          << ": should not be marked VECTOR\n");
        continue;
      }

      // Skip iter_args init defs — see comment above the SmallPtrSet.
      if (skipIterArgInits.count(def)) {
        LLVM_DEBUG(DBGS() << "skip " << *def
                          << ": iter_args init (classification driven by body "
                             "consumers)\n");
        continue;
      }

      vecVisited.insert(def);

      LLVM_DEBUG(DBGS() << "\tcolor-vec: " << *def << "\n");
      opCoreTypes[def] =
          static_cast<OpCoreType>(opCoreTypes[def] | OP_VECTOR_ONLY);
      vecQueue.push(def);
    }
  }

  return 0;
}

namespace {

// TODO(cv-pipeline): duplicate of CVPipeline::getAliasSource in Common/Utils.h.
// Kept separate because the two are not equivalent: the common version returns
// null plus a debug warning for non-`func.func` block arguments, while this one
// silently returns null for every block argument. Unify once the
// block-argument handling is agreed.
Value getAliasSource(Value val) {
  auto *op = val.getDefiningOp();
  if (!op) {
    return nullptr;
  }
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case([](ViewLikeOpInterface viewOp) { return viewOp.getViewSource(); })
      .Case([](bufferization::ToTensorOp totensorOp) {
        return totensorOp.getBuffer();
      })
      .Default([](auto) { return nullptr; });
}

Value getViewSource(Value val) {
  while (auto source = getAliasSource(val)) {
    val = source;
  }
  return val;
}

// A loader loop may only contain data-movement and (scalar) index computation.
// Any tensor-producing compute op means the loop does real vector work and must
// not be swallowed into the cube pipe.
bool isDisqualifyingLoaderOp(Operation *op) {
  // Whole-loop CUBE colouring must respect a packed load's fixed core type.
  // A loop consumer can still colour a load that has no core type yet.
  if (CVPipeline::isLoadScope(op) && op->hasAttr(CVPipeline::kCoreType) &&
      CVPipeline::getOpCoreType(op) != CVPipeline::CoreType::CUBE_ONLY) {
    return true;
  }

  if (isa<linalg::MatmulOp, linalg::ReduceOp, linalg::BroadcastOp,
          linalg::GenericOp, linalg::MapOp>(op)) {
    return true;
  }
  if (isa<math::MathDialect>(op->getDialect())) {
    return true;
  }
  // Elementwise arith on tensors is vector compute; scalar index math is fine.
  if (isa<arith::ArithDialect>(op->getDialect())) {
    for (Value result : op->getResults()) {
      if (isa<RankedTensorType>(result.getType())) {
        return true;
      }
    }
  }
  if (auto memInt = llvm::dyn_cast<MemoryEffectOpInterface>(op)) {
    // No matmul - must not be store to gm
    llvm::SmallVector<MemoryEffects::EffectInstance> effects;
    memInt.getEffects(effects);
    for (auto effect : effects) {
      Value val = effect.getValue();
      if (!val || !isa<MemoryEffects::Write>(effect.getEffect())) {
        continue;
      }
      val = getViewSource(val);
      if (auto barg = llvm::dyn_cast<BlockArgument>(val)) {
        if (llvm::isa<func::FuncOp>(barg.getOwner()->getParentOp())) {
          return true;
        }
      }
    }
  }
  return false;
}

} // namespace

bool OpClassifierPass::isCubeLoaderForOp(scf::ForOp forOp) {
  if (forOp->hasAttr(hivm::ExtractLoadStoreAttr)) {
    return false;
  }

  // Every result must be live and used only by CUBE consumers
  if (forOp.getNumResults() == 0) {
    return false;
  }
  for (Value result : forOp.getResults()) {
    for (Operation *user : result.getUsers()) {
      if (isa<linalg::MatmulOp>(user) || getCoreType(user) == OP_CUBE_ONLY) {
        continue;
      }
      return false;
    }
  }
  // Body must be pure data movement
  bool disqualified = false;
  forOp.getBody()->walk([&](Operation *op) {
    if (op == forOp.getOperation()) {
      return WalkResult::advance();
    }
    if (isDisqualifyingLoaderOp(op)) {
      disqualified = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !disqualified;
}

bool OpClassifierPass::isCubeLoaderForWhileOp(scf::WhileOp whileOp) {
  // Every result must be live and used only by CUBE consumers
  for (Value result : whileOp.getResults()) {
    for (Operation *user : result.getUsers()) {
      if (isa<linalg::MatmulOp>(user) || getCoreType(user) == OP_CUBE_ONLY) {
        continue;
      }
      return false;
    }
  }
  // After body must be pure data movement
  bool disqualified = false;
  whileOp.getAfterBody()->walk([&](Operation *op) {
    if (op == whileOp.getOperation()) {
      return WalkResult::advance();
    }
    if (isDisqualifyingLoaderOp(op)) {
      disqualified = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !disqualified;
}

// Helper: mark all ops in a loop body as CUBE_ONLY
static void
markLoopBodyAsCube(Operation *loop, Block *body,
                   llvm::DenseMap<Operation *, OpCoreType> &opCoreTypes,
                   const llvm::DenseSet<Operation *> &preClassifiedOps) {
  body->walk([&](Operation *op) {
    if (op == loop || isa<scf::SCFDialect>(op->getDialect())) {
      return;
    }
    if (preClassifiedOps.contains(op)) {
      return;
    }
    auto it = opCoreTypes.find(op);
    if (it != opCoreTypes.end()) {
      it->second = OP_CUBE_ONLY;
    }
  });
  if (!preClassifiedOps.contains(loop)) {
    opCoreTypes[loop] = OP_CUBE_ONLY;
  }
}

llvm::LogicalResult OpClassifierPass::penetrateCubeIntoForLoops() {
  // Collect first so recoloring earlier loops cannot perturb the scan.
  // Use a combined walk to collect both ForOps and WhileOps
  llvm::SmallVector<Operation *> loaderLoops;
  getOperation().walk([&](scf::ForOp forOp) {
    if (forOp->getParentOfType<scope::ScopeOp>()) {
      return;
    }
    if (isCubeLoaderForOp(forOp)) {
      loaderLoops.push_back(forOp);
    }
  });
  getOperation().walk([&](scf::WhileOp whileOp) {
    if (whileOp->getParentOfType<scope::ScopeOp>()) {
      return;
    }
    if (isCubeLoaderForWhileOp(whileOp)) {
      loaderLoops.push_back(whileOp);
    }
  });

  for (Operation *loop : loaderLoops) {
    Block *body = getLoopBodyBlock(loop);
    if (body) {
      markLoopBodyAsCube(loop, body, opCoreTypes, preClassifiedOps);
    }
  }

  return llvm::success();
}

// ============================================================================
// Helper Functions
// ============================================================================

OpCoreType OpClassifierPass::getCoreType(Operation *op) const {
  auto it = opCoreTypes.find(op);
  if (it != opCoreTypes.end()) {
    return it->second;
  }
  return OP_VECTOR_ONLY;
}

void OpClassifierPass::setCoreType(Operation *op, OpCoreType coreType) {
  if (preClassifiedOps.contains(op)) {
    return;
  }
  opCoreTypes[op] = coreType;
}

std::string
OpClassifierPass::joinCoreTypes(const std::vector<OpCoreType> &coreTypes) {
  std::string coreTypeStr;
  for (size_t i = 0; i < coreTypes.size(); ++i) {
    if (i > 0) {
      coreTypeStr += ", ";
    }
    coreTypeStr += coreTypeToString(coreTypes[i]);
  }
  return coreTypeStr;
}

// ============================================================================
// Step 5: SCF Yield Results Handling
// ============================================================================

bool OpClassifierPass::shouldStopPropagationForYield(
    Operation *op, OpCoreType targetCoreType) {
  // Stop at linalg.matmul
  if (isa<linalg::MatmulOp>(op)) {
    return true;
  }

  // Stop at hivm.hir.store
  if (isa<hivm::StoreOp>(op)) {
    return true;
  }

  // Stop at tensor-type operations that are already VECTOR_ONLY when targeting
  // CUBE
  if (targetCoreType == OP_CUBE_ONLY) {
    if (op->getNumResults() > 0) {
      for (Value result : op->getResults()) {
        if (isa<TensorType>(result.getType())) {
          OpCoreType currentType = getCoreType(op);
          if (currentType == OP_VECTOR_ONLY) {
            return true;
          }
        }
      }
    }
  }

  // Stop at scf dialect operations
  if (isa<scf::SCFDialect>(op->getDialect())) {
    return true;
  }

  // Stop at func.func or builtin.module
  if (isa<func::FuncOp, ModuleOp>(op)) {
    return true;
  }

  // Stop at hivm.hir.custom so the BFS does not cross from the SSA tensor
  // world back into the memref world via memory dependencies and overwrite
  // classifications already decided in earlier passes (e.g., a CUBE-classified
  // memref.alloc that backs a matmul input via bufferization.to_tensor).
  if (isa<hivm::CustomOp>(op)) {
    return true;
  }

  return false;
}

void OpClassifierPass::propagateCoreTypeUpwardForYield(
    Operation *startOp, OpCoreType targetCoreType) {
  if (!startOp) {
    return;
  }

  llvm::DenseSet<Operation *> visited;
  std::queue<Operation *> queue;
  queue.push(startOp);
  visited.insert(startOp);

  while (!queue.empty()) {
    Operation *cur = queue.front();
    queue.pop();

    if (!cur || !cur->getBlock()) {
      continue;
    }

    if (shouldStopPropagationForYield(cur, targetCoreType)) {
      continue;
    }
    if (preClassifiedOps.contains(cur)) {
      continue;
    }

    opCoreTypes[cur] = targetCoreType;

    // Propagate to operands (upstream)
    for (Value operand : cur->getOperands()) {
      if (Operation *defOp = operand.getDefiningOp()) {
        if (!visited.count(defOp) && defOp != cur) {
          visited.insert(defOp);
          queue.push(defOp);
        }
      }
    }

    // Also propagate to memory dependencies
    if (memDepGraph) {
      for (Operation *memDef : memDepGraph->getMemDefs(cur)) {
        if (!visited.count(memDef) && memDef != cur) {
          visited.insert(memDef);
          queue.push(memDef);
        }
      }
    }
  }
}

// handleYieldFromElseRegion: Extracts core_type from then region yield for else
// region processing. For scf.if with else region, when processing the else
// region's yield terminator, we need to use the then region's yield's core_type
// attribute as the authoritative source. If the then yield has a
// comma-separated multi-value type string (e.g., "CUBE,VECTOR"), this function
// extracts the i-th component for the operand at index i.
// Parameters
//   - coreTypes: Vector to append the extracted core type to
//   - operandIndex: Index of the operand in the yield (for extracting
//   multi-value types)
//   - thenYieldForElse: The then region's yield operation (from scf.if)
//   - operand: The current operand value from the else region's yield
// Returns: true if core_type was successfully extracted and propagated, false
// otherwise.
bool OpClassifierPass::handleYieldFromElseRegion(
    std::vector<OpCoreType> &coreTypes, unsigned operandIndex,
    Operation *thenYieldForElse, Value &operand, Operation *elseYieldOp) {
  // Only handle if thenYieldForElse is provided and is a scf.yield
  if (!thenYieldForElse || !isa<scf::YieldOp>(thenYieldForElse)) {
    return false;
  }

  // Get the core_type attribute from then region yield
  auto thenCoreTypeAttr = thenYieldForElse->getAttr(kCoreType);
  if (!thenCoreTypeAttr) {
    return false;
  }

  StringAttr thenCoreTypeStrAttr = dyn_cast<StringAttr>(thenCoreTypeAttr);
  if (!thenCoreTypeStrAttr) {
    return false;
  }

  // Extract the i-th component from comma-separated core type string
  std::string thenCoreTypeStr = thenCoreTypeStrAttr.getValue().str();
  OpCoreType coreTypeToUse =
      parseCoreTypeFromString(thenCoreTypeStr, operandIndex);
  coreTypes.push_back(coreTypeToUse);

  // Propagate the determined core_type upstream to the defining operation
  if (Operation *defOp = operand.getDefiningOp()) {
    if (CloneOpMap.count(defOp) && opCoreTypes.count(defOp) &&
        opCoreTypes[defOp] != coreTypeToUse) {
      Operation *cloneOp = CloneOpMap[defOp];
      // Replace the operand in else yield with the cloneOp's result
      for (unsigned i = 0; i < defOp->getNumResults(); ++i) {
        if (defOp->getResult(i) == operand) {
          elseYieldOp->setOperand(operandIndex, cloneOp->getResult(i));
          defOp = cloneOp;
          break;
        }
      }
    }
    propagateCoreTypeUpwardForYield(defOp, coreTypeToUse);
  }

  return true;
}

// ============================================================================
// processYieldOperation: Set core_type on scf.yield and its parent scf op
// ============================================================================
// For each operand of scf.yield:
//   - If thenYieldForElse is provided (else region of scf.if): use then yield's
//     per-operand core_type as reference to determine this operand's type, and
//     propagate that type upstream.
//   - Otherwise (then region of scf.if, or scf.for): look at the operand's
//     defining op's core_type. If it is OP_CUBE_ONLY -> "CUBE", else ->
//     "VECTOR". BlockArguments without a defining op (e.g., iter_arg block
//     argument) default to VECTOR.
// After collecting all operand types, set ssbuffer.core_type on both the yield
// op and its parent scf operation (scf.if or scf.for).
void OpClassifierPass::processYieldOperation(Operation *op,
                                             Operation *thenYieldForElse) {
  std::vector<OpCoreType> coreTypes;

  // Get the parent SCF operation (scf.if or scf.for)
  Operation *parentOp = op->getParentOp();

  // Process each yield operand in order
  if (op->getNumOperands() > 0) {
    for (unsigned i = 0; i < op->getNumOperands(); ++i) {
      Value operand = op->getOperand(i);
      // ---------------------------------------------------------------
      // Case 1: else region yield of scf.if
      // ---------------------------------------------------------------
      // Use then region yield's core_type attribute to determine type.
      // If then yield has a comma-separated multi-value type string (e.g.
      // "CUBE,VECTOR"), extract the i-th component for this operand.
      if (handleYieldFromElseRegion(coreTypes, i, thenYieldForElse, operand,
                                    op)) {
        continue;
      }

      if (Operation *defOp = operand.getDefiningOp()) {
        if (CloneOpMap.count(defOp) && opCoreTypes.count(defOp) &&
            opCoreTypes[defOp] == OP_CUBE_ONLY) {
          Operation *cloneOp = CloneOpMap[defOp];
          // Replace the operand in else yield with the cloneOp's result
          for (unsigned j = 0; j < defOp->getNumResults(); ++j) {
            if (defOp->getResult(j) == operand &&
                j < cloneOp->getNumResults()) {
              op->setOperand(i, cloneOp->getResult(j));
              defOp = cloneOp;
              operand = op->getOperand(i);
              break;
            }
          }
        }
      }

      // ---------------------------------------------------------------
      // Case 2: then region yield of scf.if, or scf.for yield
      // ---------------------------------------------------------------
      // Determine type from the operand's defining operation:
      //   - OP_CUBE_ONLY -> yield type is "CUBE"
      //   - anything else (OP_UNDETERMINED, OP_VECTOR_ONLY) -> "VECTOR"
      // If the operand is a BlockArgument without a defining op (e.g., an
      // iter_arg that is passed through without modification), default to
      // VECTOR since no compute op is associated with it.
      if (Operation *def = operand.getDefiningOp()) {
        OpCoreType ct = getCoreType(def);
        if (ct == OP_CUBE_ONLY) {
          coreTypes.push_back(OP_CUBE_ONLY);
        } else {
          coreTypes.push_back(OP_VECTOR_ONLY);
        }
      } else {
        // BlockArgument (e.g., iter_arg passed through scf.for) -> VECTOR
        coreTypes.push_back(OP_VECTOR_ONLY);
      }
    }
  }

  // Write the core type onto the yield op and its parent scf op. Never packed
  // into a scope, so no pre-classified guard is needed here.
  if (!coreTypes.empty()) {
    std::string coreTypeStr = joinCoreTypes(coreTypes);
    op->setAttr(kCoreType, StringAttr::get(op->getContext(), coreTypeStr));

    OpCoreType opCt = (coreTypeStr.find("CUBE") != std::string::npos)
                          ? OP_CUBE_ONLY
                          : OP_VECTOR_ONLY;
    opCoreTypes[op] = opCt;

    if (parentOp && llvm::isa<scf::SCFDialect>(parentOp->getDialect())) {
      parentOp->setAttr(kCoreType,
                        StringAttr::get(parentOp->getContext(), coreTypeStr));
      opCoreTypes[parentOp] = opCt;
    }
  }
}

// ============================================================================
// Step 5: Process SCF Yield Operations
// ============================================================================
// Entry point for yield processing. Walks all scf ops and sets core_type on
// their yield terminators and on the ops themselves.
// Processing order
//   1. All scf.if ops: process then-region yield first (no thenYieldForElse),
//      then process else-region yield (passing thenYieldForElse for type
//      reference).
//   2. Remaining scf.yield ops not inside scf.if (e.g., scf.for terminators).
// After this step, every scf.yield and its parent scf.if/scf.for carry a
// ssbuffer.core_type attribute reflecting the core_type of their result
// values (derived from the defining ops of each yield operand).
int OpClassifierPass::handleSCFYield() {
  // Collect all scf.if operations
  llvm::SmallVector<scf::IfOp> ifOps;
  for (Operation *op : allOps) {
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      ifOps.push_back(ifOp);
    }
  }

  // Process scf.if operations: first then region, then else region
  for (scf::IfOp ifOp : ifOps) {
    Operation *thenYield = nullptr;
    if (!ifOp.getThenRegion().empty()) {
      thenYield = ifOp.getThenRegion().back().getTerminator();
    }

    if (isa<scf::YieldOp>(thenYield)) {
      processYieldOperation(thenYield, nullptr);
    }

    if (!ifOp.getElseRegion().empty()) {
      Operation *elseYield = ifOp.getElseRegion().back().getTerminator();
      if (isa<scf::YieldOp>(elseYield)) {
        processYieldOperation(elseYield, thenYield);
      }
    }
  }

  // Process remaining scf.yield operations (not inside scf.if, e.g. scf.for)
  for (Operation *op : allOps) {
    if (!isa<scf::YieldOp>(op)) {
      continue;
    }

    Operation *parentOp = op->getParentOp();
    if (dyn_cast_or_null<scf::IfOp>(parentOp)) {
      continue;
    }

    processYieldOperation(op, nullptr);
  }

  return 0;
}

bool OpClassifierPass::isVectorProducerOp(Operation *def) const {
  if (!def) {
    return false;
  }
  // Region containers are excluded: the default sweep marks them VECTOR
  // even when their body is CUBE, so they are not trusted as a producer
  // signal.
  if (def->getNumRegions() > 0) {
    return false;
  }
  if (isTensorArithOrMathOp(def)) {
    return true;
  }
  return getCoreType(def) == OP_VECTOR_ONLY;
}

OpCoreType OpClassifierPass::getForInitCoreType(OpOperand *operand) const {
  // Unified handling for scf.for and scf.while using the tied loop interface
  Operation *owner = operand->getOwner();

  if (auto forOp = dyn_cast<scf::ForOp>(owner)) {
    auto iterArg = forOp.getTiedLoopRegionIterArg(operand);
    if (!iterArg) {
      return OP_UNDETERMINED;
    }
    auto sourceOperand = forOp.getTiedLoopYieldedValue(iterArg);
    if (!sourceOperand) {
      return OP_UNDETERMINED;
    }
    auto defOp = sourceOperand->get().getDefiningOp();
    if (!defOp) {
      return OP_UNDETERMINED;
    }
    return getCoreType(defOp);
  }

  if (auto whileOp = dyn_cast<scf::WhileOp>(owner)) {
    auto iterArg = whileOp.getTiedLoopRegionIterArg(operand);
    if (!iterArg) {
      return OP_UNDETERMINED;
    }
    auto sourceOperand = whileOp.getTiedLoopYieldedValue(iterArg);
    if (!sourceOperand) {
      return OP_UNDETERMINED;
    }
    auto defOp = sourceOperand->get().getDefiningOp();
    if (!defOp) {
      return OP_UNDETERMINED;
    }
    return getCoreType(defOp);
  }

  return OP_UNDETERMINED;
}

// ============================================================================
// Step 7: CUBE_AND_VECTOR Operation Handling
// ============================================================================
// Problem: an operation (e.g., linalg.fill) is used by both CUBE users
// (linalg.matmul) and VECTOR users (arith.addf) simultaneously.
// Both cores cannot share the same op instance.
// Solution: clone the op into two versions.
//   - Original op  → reclassified as OP_CUBE_ONLY  → CUBE users keep using it
//   - Cloned op    → classified as OP_VECTOR_ONLY → VECTOR users switched to it
// Example
//       shared_fill (CUBE_AND_VECTOR)
//          ↑              ↑
//      matmul(CUBE)   arith.addf(VECTOR)
//       shared_fill (CUBE_ONLY)    → matmul (CUBE)
//       shared_fill_vector_clone   → arith.addf (VECTOR)
//         (VECTOR_ONLY)
// This step runs after step 6 (VECTOR propagation) and before the SCF yield
// handling. Only an op whose core type is CUBE_AND_VECTOR is duplicated.
// ============================================================================

void OpClassifierPass::splitOperationForCubeAndVector(
    Operation *op, llvm::DenseSet<Operation *> &processedOps,
    llvm::DenseMap<Operation *, Operation *> &opToVectorClone) {
  // Guard against double-processing the same op
  if (processedOps.count(op)) {
    return;
  }
  processedOps.insert(op);

  // Only split ops explicitly marked CUBE_AND_VECTOR
  if (opCoreTypes[op] != OP_CUBE_AND_VECTOR) {
    return;
  }

  // ------------------------------------------------------------------
  // Phase 0: A split of a pure dataflow op must leave the CUBE original
  // with at least one CUBE-side user. When every user of every result is
  // VECTOR (e.g. a view op colored CUBE upstream whose consumers are all
  // VECTOR), Phase 4 would redirect all users to the VECTOR clone and
  // leave a dead CUBE original. That dead op later forms a phantom CUBE
  // block that CloneCubeDepInIf and DataDependencyAnalysis cannot tell
  // apart from a real one, materializing duplicate transfer/sync chains.
  // Reclassify to VECTOR instead: no clone, users stay in place.
  // Exemptions:
  //   - pre-classified ops: an explicit core_type stamp is authoritative
  //     and must still run on the cores it demands;
  //   - memory-buffer ops (to_tensor / memref results / scope load units):
  //     their CUBE copy is a buffer placement consumed by the memory-side
  //     passes (cross-core multi-buffer recurrences), not by IR users, so
  //     the user census below cannot judge them dead;
  //   - zero-result ops (e.g. sync ops split on purpose for core pairing):
  //     their split is not driven by result uses;
  //   - ops whose scalar chain feeds a memref computation (see
  //     feedsMemrefComputation): their dead CUBE original declines the
  //     dynamic pipeline to legacy SSBUFFER, the safety net block-pointer
  //     kernels (fused attention) need, so those ops keep the split.
  // ------------------------------------------------------------------
  if (op->getNumResults() > 0 && !preClassifiedOps.contains(op) &&
      !isMemoryBufferOp(op)) {
    bool hasCubeUser = false;
    for (unsigned i = 0; i < op->getNumResults() && !hasCubeUser; ++i) {
      for (OpOperand &use : op->getResult(i).getUses()) {
        Operation *user = use.getOwner();
        if (!user) {
          continue;
        }
        OpCoreType coreType = getCoreType(user);
        if (llvm::isa<scf::ForOp, scf::WhileOp>(user)) {
          coreType = getForInitCoreType(&use);
        }
        if (coreType == OP_CUBE_ONLY) {
          hasCubeUser = true;
          break;
        }
      }
    }
    if (!hasCubeUser) {
      if (feedsMemrefComputation(op)) {
        LOG_DEBUG("keep split for " << *op
                                    << ": no CUBE user but its scalar chain "
                                       "feeds a memref computation (the "
                                       "cross-block memref dep that declines "
                                       "the dynamic pipeline)\n");
      } else {
        opCoreTypes[op] = OP_VECTOR_ONLY;
        LOG_DEBUG("skip split for " << *op
                                    << ": no CUBE user, reclassified as "
                                       "VECTOR\n");
        return;
      }
    }
  }

  // ------------------------------------------------------------------
  // Phase 1: Recursively handle CUBE_AND_VECTOR operands first
  // ------------------------------------------------------------------
  // An operand of this op might itself be CUBE_AND_VECTOR (shared upstream).
  // We must split the operand's chain before we can split this op, because
  // when we build the operand mapping below, we need the VECTOR clone of
  // the operand to be available. Process operands depth-first.
  for (Value operand : op->getOperands()) {
    if (Operation *def = operand.getDefiningOp()) {
      if (opCoreTypes[def] == OP_CUBE_AND_VECTOR) {
        splitOperationForCubeAndVector(def, processedOps, opToVectorClone);
      }
    }
  }

  // ------------------------------------------------------------------
  // Phase 2: Build IRMapping — redirect operands to VECTOR clones
  // ------------------------------------------------------------------
  // When cloning this op for VECTOR users, any operand that already has
  // a VECTOR clone (produced by a recursive call above) must be replaced
  // with that clone so the cloned op uses the VECTOR-side values.
  IRMapping mapping;
  for (Value operand : op->getOperands()) {
    if (Operation *def = operand.getDefiningOp()) {
      auto it = opToVectorClone.find(def);
      if (it != opToVectorClone.end()) {
        // Operand has a VECTOR clone — use it in the cloned op
        Operation *vectorClone = it->second;
        for (unsigned i = 0; i < def->getNumResults(); ++i) {
          if (def->getResult(i) == operand) {
            mapping.map(operand, vectorClone->getResult(i));
            break;
          }
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // Phase 3: Clone the op for VECTOR users
  // ------------------------------------------------------------------
  OpBuilder builder(op);
  Operation *vectorOp = builder.clone(*op, mapping);

  // Reclassify: original → CUBE_ONLY, clone → VECTOR_ONLY
  opCoreTypes[op] = OP_CUBE_ONLY;
  opCoreTypes[vectorOp] = OP_VECTOR_ONLY;
  opToVectorClone[op] = vectorOp; // record for callers' operand mapping
  allOps.push_back(vectorOp);     // track new op so it gets core_type stamped
  CloneOpMap[op] = vectorOp;      // record for laterClone map
  CloneOpMap[vectorOp] = op;      // record for laterClone map

  // ------------------------------------------------------------------
  // Phase 4: Redirect VECTOR-only users to the cloned result
  // ------------------------------------------------------------------
  // VECTOR users of the original result must now use the cloned result.
  // CUBE users still use the original. We iterate through all result uses
  // and switch VECTOR-only users over to vectorOp's corresponding result.
  for (unsigned i = 0; i < op->getNumResults(); ++i) {
    Value originalResult = op->getResult(i);
    Value vectorResult = vectorOp->getResult(i);

    llvm::SmallVector<OpOperand *> usesToUpdate;
    for (OpOperand &use : originalResult.getUses()) {
      Operation *user = use.getOwner();
      if (!user || user == vectorOp) {
        continue;
      }
      OpCoreType coreType = getCoreType(user);
      if (llvm::isa<scf::ForOp, scf::WhileOp>(user)) {
        coreType = getForInitCoreType(&use);
      }
      if (coreType == OP_VECTOR_ONLY) {
        usesToUpdate.push_back(&use);
      }
    }

    for (OpOperand *use : usesToUpdate) {
      use->set(vectorResult); // redirect to VECTOR clone
    }
  }
}

// ============================================================================
// handleCubeAndVector: entry point for CUBE_AND_VECTOR splitting
// ============================================================================
// A single-core marker (CUBE / VECTOR) is authoritative: it is never
// duplicated. Only a CUBE_AND_VECTOR op is split into a CUBE copy and a VECTOR
// copy. Cross-core consumption of a single-core op travels along the dependency
// chain, not through OpClassifier.
int OpClassifierPass::handleCubeAndVector() {
  // One pass suffices: a split only yields CUBE_ONLY / VECTOR_ONLY, so it can
  // never create a new candidate. The candidates are snapshotted first because
  // `splitOperationForCubeAndVector` appends the VECTOR clone to `allOps`.
  llvm::SmallVector<Operation *> cubeAndVectorOps;
  for (Operation *op : allOps) {
    if (opCoreTypes[op] == OP_CUBE_AND_VECTOR) {
      cubeAndVectorOps.push_back(op);
    }
  }

  llvm::DenseMap<Operation *, Operation *> opToVectorClone;
  llvm::DenseSet<Operation *> processedOps;
  for (Operation *op : cubeAndVectorOps) {
    if (processedOps.count(op)) {
      continue;
    }
    splitOperationForCubeAndVector(op, processedOps, opToVectorClone);
  }
  return 0;
}

// ============================================================================
// Step 7.5: Repair fill guards after the CUBE_AND_VECTOR split
// ============================================================================
// The boundary-masked load zero-pad idiom lowers to
//   %alloc = memref.alloc()
//   scf.if %rare { linalg.fill 0.0, outs(%alloc) }   // zero-pad guard
//   memref.copy %src, subview(%alloc)
//   %t = bufferization.to_tensor %alloc
// When %t feeds both a CUBE consumer (linalg.matmul) and a VECTOR consumer
// (e.g. linalg.reduce), handleCubeAndVector splits the buffer chain into a
// CUBE-side original and a VECTOR-side clone. The guard stays CUBE_ONLY: it
// is result-less (never on a value def chain) and the fill is not the buffer's
// last writer (the copy is), so VECTOR propagation never reaches it. Only the
// CUBE-side buffer is zero-filled; the VECTOR clone keeps uninitialized
// out-of-bounds data.
//
// The fix clones the guard for the VECTOR side: the cloned scf.if keeps its
// fill, redirected to the VECTOR buffer clone and stamped VECTOR_ONLY; the
// condition is shared (not cloned) and SeparateCVScope keeps one guard per
// scope.
int OpClassifierPass::repairSplitFillGuards() {
  LLVM_DEBUG(DBGS() << "--- Step 7.5: repair fill guards after split --->\n");

  // Collect candidates first: the emission loop below appends new ops to
  // allOps, so it must not run while iterating over it.
  llvm::SmallVector<std::pair<scf::IfOp, linalg::FillOp>> guards;
  for (Operation *op : allOps) {
    if (!op || !op->getBlock()) {
      continue;
    }
    auto ifOp = dyn_cast<scf::IfOp>(op);
    // Only result-less CUBE guards; real control flow keeps its classification.
    if (!ifOp || !ifOp.getResults().empty() ||
        opCoreTypes.lookup(ifOp) != OP_CUBE_ONLY ||
        preClassifiedOps.contains(ifOp)) {
      continue;
    }
    // Match the bug shape exactly: one fill and nothing else in the body.
    llvm::SmallVector<Operation *> bodyOps;
    for (Region &region : ifOp->getRegions()) {
      for (Block &block : region) {
        for (Operation &inner : block) {
          if (!inner.hasTrait<OpTrait::IsTerminator>()) {
            bodyOps.push_back(&inner);
          }
        }
      }
    }
    if (bodyOps.size() != 1) {
      continue;
    }
    auto fillOp = dyn_cast<linalg::FillOp>(bodyOps.front());
    if (!fillOp) {
      continue;
    }
    // Only the direct-memref form (the verified bug shape). A fill through a
    // subview would need that view rebuilt on the VECTOR clone and is left to
    // the old behaviour.
    Value outs = fillOp.getDpsInits().front();
    Operation *outsDef = outs.getDefiningOp();
    Operation *rootDef = getViewSource(outs).getDefiningOp();
    if (!outsDef || outsDef != rootDef || !CloneOpMap.count(rootDef)) {
      continue;
    }
    guards.push_back({ifOp, fillOp});
  }

  // Track VECTOR-side buffers that already got a repair fill.
  llvm::DenseSet<Operation *> repairedAllocs;
  for (auto [ifOp, fillOp] : guards) {
    Operation *rootDef =
        getViewSource(fillOp.getDpsInits().front()).getDefiningOp();
    Operation *partner = CloneOpMap.lookup(rootDef);
    Operation *vectorAlloc = nullptr;
    if (opCoreTypes.lookup(rootDef) == OP_VECTOR_ONLY) {
      vectorAlloc = rootDef;
    } else if (opCoreTypes.lookup(partner) == OP_VECTOR_ONLY) {
      vectorAlloc = partner;
    }
    if (!vectorAlloc) {
      continue;
    }
    // Only the constant form (the actual zero-pad idiom) is repaired.
    // Reusing a non-constant scalar could break dominance (it may be defined
    // inside the guard) or leak a CUBE-side value into the VECTOR pipe, so
    // those are conservatively left to the old behaviour.
    Value fillValue = fillOp.getDpsInputs().front();
    auto constOp = fillValue.getDefiningOp<arith::ConstantOp>();
    if (!constOp) {
      continue;
    }
    // At most one repair fill per VECTOR-side buffer.
    if (!repairedAllocs.insert(vectorAlloc).second) {
      continue;
    }

    // Emit a VECTOR-side copy of the guard: clone the scf.if (regions and all)
    // and redirect the cloned fill's output to the VECTOR-side buffer. The
    // condition %rare is deliberately NOT mapped: both guards share it, and the
    // scope-splitting pass forwards it (control-flow gating uses) into
    // whichever scope holds the guard body.
    OpBuilder builder(ifOp);
    // The VECTOR side gets its own copy of the constant so no CUBE-side value
    // leaks into the VECTOR pipe.
    Operation *newConst = builder.clone(*constOp);
    opCoreTypes[newConst] = OP_VECTOR_ONLY;
    allOps.push_back(newConst);
    IRMapping mapping;
    mapping.map(constOp->getResult(0), newConst->getResult(0));
    mapping.map(fillOp.getDpsInits().front(), vectorAlloc->getResult(0));
    Operation *newIf = builder.clone(*ifOp.getOperation(), mapping);
    // Find the cloned fill inside the cloned guard and stamp it VECTOR so the
    // scope-splitting pass keeps this guard in the VECTOR scope.
    // The guard was matched as exactly one fill, so walk over the clone to
    // find it (a FillOp is never a terminator, so no terminator check needed).
    linalg::FillOp newFill;
    newIf->walk([&](linalg::FillOp candidate) { newFill = candidate; });
    if (!newFill) {
      // The guard was matched as exactly one fill, so the clone must contain
      // one; bail out defensively rather than leaving an unstamped fill.
      newIf->erase();
      continue;
    }
    opCoreTypes[newFill.getOperation()] = OP_VECTOR_ONLY;
    allOps.push_back(newFill.getOperation());
    LLVM_DEBUG(DBGS() << "repair VECTOR-side guard: " << *newIf << "\n");
  }

  return 0;
}

// ============================================================================
// Step 9: Stamp Core Type to IR
// ============================================================================

int OpClassifierPass::stampToIR() {
  for (Operation *op : allOps) {
    if (!op || !op->getBlock()) {
      continue;
    }

    auto it = opCoreTypes.find(op);
    if (it == opCoreTypes.end()) {
      continue;
    }
    OpCoreType coreType = it->second;

    // Skip most scf dialect operations except scf.condition (terminator in
    // while's before region)
    if (llvm::isa<scf::SCFDialect>(op->getDialect()) &&
        !llvm::isa<scf::ConditionOp>(op)) {
      continue;
    }

    // scf.condition is always VECTOR (it's the condition check in while's
    // before region)
    if (llvm::isa<scf::ConditionOp>(op)) {
      coreType = OP_VECTOR_ONLY;
    }

    // Skip linalg operations' internal block operations
    Operation *parent = op->getParentOp();
    bool isInsideLinalgBlock = false;
    while (parent) {
      if (llvm::isa<linalg::LinalgDialect>(parent->getDialect())) {
        isInsideLinalgBlock = true;
        break;
      }
      parent = parent->getParentOp();
    }
    if (isInsideLinalgBlock) {
      continue;
    }

    // Skip builtin.module, func.func, and tt.func operations
    if (isa<ModuleOp, func::FuncOp>(op)) {
      continue;
    }

    op->setAttr(kCoreType,
                StringAttr::get(op->getContext(), coreTypeToString(coreType)));
  }

  return 0;
}

// ============================================================================
// Step 1: Mark Synchronization Op
// ============================================================================
llvm::LogicalResult OpClassifierPass::markSynchronizationOp() {
  ModuleOp module = getOperation();
  CVPipeline::ComputeBlockIdManager bm(module);

  for (Operation *op : allOps) {
    if (!isSyncOp(op)) {
      continue;
    }
    if (isa<gpu::BarrierOp>(op)) {
      setCoreType(op, OP_CUBE_AND_VECTOR);
      LLVM_DEBUG(DBGS() << "Barrier classified as CUBE_AND_VECTOR: " << *op
                        << "\n");
    }
    // Pre-existing hivm.sync_block_set/wait carry an explicit tcore_type
    // operand.
    else if (isa<hivm::SyncBlockSetOp, hivm::SyncBlockWaitOp>(op)) {
      auto tcoreAttr = op->getAttrOfType<hivm::TCoreTypeAttr>("tcore_type");
      if (!tcoreAttr) {
        continue;
      }
      switch (tcoreAttr.getTcoretype()) {
      case hivm::TCoreType::CUBE:
        setCoreType(op, OP_CUBE_ONLY);
        break;
      case hivm::TCoreType::VECTOR:
        setCoreType(op, OP_VECTOR_ONLY);
        break;
      default:
        // CUBE_OR_VECTOR / CUBE_AND_VECTOR are not produced by the sync
        // frontend; let the default-VECTOR sweep decide.
        break;
      }
      LOG_DEBUG("sync block set/wait classified by tcore_type: " << *op
                                                                 << "\n");
    } else {
      // Pre-existing hivm.sync_block_all carry an explicit SyncBlockMode
      // attribute Its core type is decided by this attribute
      auto syncBlock = dyn_cast<hivm::SyncBlockOp>(op);
      if (!syncBlock) {
        continue;
      }
      switch (syncBlock.getSyncBlockModeAttr().getSyncMode()) {
      case hivm::SyncBlockMode::ALL_CUBE:
        // stamped as "CUBE" by stampToIR
        setCoreType(op, OP_CUBE_ONLY);
        break;
      case hivm::SyncBlockMode::ALL_VECTOR:
        [[fallthrough]];
      case hivm::SyncBlockMode::ALL_SUB_VECTOR:
        // stamped as "VECTOR" by stampToIR
        setCoreType(op, OP_VECTOR_ONLY);
        break;
      case hivm::SyncBlockMode::ALL:
        // handleCubeAndVector splits it into a CUBE copy + a VECTOR copy that
        // keep the same block id; the degrade pass re-pairs them by block id.
        setCoreType(op, OP_CUBE_AND_VECTOR);
        break;
      default:
        // BARRIER_CUBE / BARRIER_VECTOR are not planned by this pipeline.
        break;
      }
    }

    LOG_DEBUG("sync_block_all classified by mode: " << *op << "\n");

    // Give every debug barrier / sync block its own unique block id so the sync
    // ops lowered from it inherit a block id that no other op shares. Sync ops
    // that OpClassifier already stamped (e.g. hivm.sync_block_all) keep their
    // id; markOpBlockId would fail on them because they are already recorded.
    if (llvm::failed(bm.markOpBlockId(op))) {
      return failure();
    }
    LOG_DEBUG("======== Assigned unique block_id for synchronization op "
              << *op << "\n");
    op->setAttr(CVPipeline::kExternalSync,
                IntegerAttr::get(IntegerType::get(op->getContext(), 32), 1));
  }

  return success();
}

// Run the pass
void OpClassifierPass::runOnOperation() {
  ModuleOp module = getOperation();

  if (CVPipeline::hasFallbackAttr(module)) {
    return;
  }

  LLVM_DEBUG(DBGS() << "\n--- Before Plan Compute Block  --->\n");
  LLVM_DEBUG(DBGS() << module << "\n");

  LLVM_DEBUG(DBGS() << "\n--- Running OpClassifierPass --->\n");

  // Initialize memory dependence graph for tracking memory side effects
  aliasAnalysis = std::make_shared<AliasAnalysis>(module);
  memDepGraph = std::make_shared<CVPipeline::MemoryDependenceGraph>(
      module, *aliasAnalysis);

  // Initialize the pass
  initializePass(module);

  // Step 1: Mark synchronization ops at the very beginning
  if (failed(markSynchronizationOp())) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 2: Pattern match around each linalg.matmul to find CUBE seeds
  if (patternMatchCUBE() != 0) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 3: CUBE upstream BFS from seed loads
  if (propagateCubeUpstream() != 0) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 4: Penetrate CUBE coloring into pure loader for-loops.
  if (penetrateCubeIntoForLoops().failed()) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 5: Mark remaining operations as VECTOR
  if (markRemainingAsVector() != 0) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 6: VECTOR upstream BFS
  if (propagateVectorUpstream() != 0) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 7: Handle CUBE_AND_VECTOR operations
  if (handleCubeAndVector() != 0) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 7.5: Repair single-fill zero-pad guards on the split VECTOR clones
  if (repairSplitFillGuards() != 0) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 8: Process SCF yield results
  if (handleSCFYield() != 0) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  // Step 9: Stamp to IR
  if (stampToIR() != 0) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
    return;
  }

  LLVM_DEBUG(DBGS() << "\n--- OpClassifierPass: end --->\n");
}

// Create the pass
namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createOpClassifierPass() {
  return std::make_unique<OpClassifierPass>();
}

void registerAddOpClassifierPasses() {
  registerPass(
      []() -> std::unique_ptr<mlir::Pass> { return createOpClassifierPass(); });
}

} // namespace triton
} // namespace mlir
