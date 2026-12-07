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

#include "ascend/include/TritonToLinalg/LoadStoreConverter.h"
#include "TritonMemoryAccess/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils.h"
#include "Utils/PtrAnalysisUtils.h"
#include "ascend/include/TritonToLinalg/MaskAnalysis.h"
#include "ascend/include/TritonToLinalg/TritonToLinalgPass.h"
#include "ascend/include/Utils/DebugUtils.h"
#include "ascend/include/Utils/InterleaveOptimization.h"
#include "ascend/include/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include <cstdlib>

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "Utils/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"

#include "llvm/Support/Debug.h"

#include <cassert>
#include <numeric>
#include <type_traits>

#define DEBUG_TYPE "triton-load-store-converter"

namespace LoadStoreConverter {
using namespace mlir;
using namespace triton;

const std::string MayImplicitTransposeWithLastAxisTAG =
    "MayImplicitTransposeWithLastAxis";
static constexpr llvm::StringLiteral kAlreadySyncAttr = "already_sync";

// During dialect conversion the adaptor may expose the converted memref
// directly, while a failed rewrite later leaves a one-input, one-output UCC in
// the diagnostic IR. Accept both representations, but only for the canonical
// i1-to-i8 scalar pointer normalization.
static Value
unwrapCanonicalI8ScalarPointerMaterialization(Value originalPointer,
                                              Value convertedPointer) {
  auto bitcastOp = originalPointer.getDefiningOp<triton::BitcastOp>();
  if (!bitcastOp)
    return nullptr;

  auto sourceType = dyn_cast<triton::PointerType>(bitcastOp.getSrc().getType());
  auto resultType = dyn_cast<triton::PointerType>(originalPointer.getType());
  if (!sourceType || !resultType || !sourceType.getPointeeType().isInteger(1) ||
      !resultType.getPointeeType().isInteger(8))
    return nullptr;

  Value memref = convertedPointer;
  if (auto castOp = memref.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (castOp.getInputs().size() != 1 || castOp.getOutputs().size() != 1 ||
        castOp.getOutputs().front() != memref)
      return nullptr;
    memref = castOp.getInputs().front();
  }

  auto memrefType = dyn_cast<MemRefType>(memref.getType());
  if (!memrefType || memrefType.getRank() != 1 ||
      !memrefType.getElementType().isInteger(8) ||
      !memrefType.getLayout().isIdentity() || memrefType.getMemorySpace() ||
      memrefType.getDimSize(0) != ShapedType::kDynamic)
    return nullptr;

  return memref;
}

// Each extracted loop must advance a distinct unit-size slice dimension.
// This is the form emitted by Unstructure; arbitrary insert_slice offsets may
// revisit a destination and still require padding on every iteration.
static bool hasDisjointLoopSlices(scf::ForOp innerLoop, scf::ForOp outerLoop,
                                  tensor::InsertSliceOp insertSlice) {
  auto offsets = insertSlice.getMixedOffsets();
  auto sizes = insertSlice.getMixedSizes();
  auto strides = insertSlice.getMixedStrides();
  for (scf::ForOp loop = innerLoop; loop;
       loop = dyn_cast<scf::ForOp>(loop->getParentOp())) {
    if (!isConstantIntValue(loop.getStep(), 1))
      return false;
    bool advancesSlice = llvm::any_of(
        llvm::zip_equal(offsets, sizes, strides), [&](auto dimension) {
          auto [offset, size, stride] = dimension;
          return dyn_cast<Value>(offset) == loop.getInductionVar() &&
                 isConstantIntValue(size, 1) && isConstantIntValue(stride, 1);
        });
    if (!advancesSlice)
      return false;
    if (loop == outerLoop)
      return true;
  }
  return false;
}

static bool samePaddingValue(Value left, Value right) {
  if (!left || !right)
    return false;
  if (left == right)
    return true;
  Attribute leftAttr, rightAttr;
  return matchPattern(left, m_Constant(&leftAttr)) &&
         matchPattern(right, m_Constant(&rightAttr)) && leftAttr == rightAttr;
}

namespace {
// Expand the memory operation, rather than a shared addptr producer. Multiple
// users retain their original ordering, predicates, and atomic attributes.
template <typename OpTy>
LogicalResult scalarizeIndirectAccess(OpTy op, IRRewriter &rewriter) {
  auto type = dyn_cast<RankedTensorType>(op.getPtr().getType());
  if (!type)
    return success();
  rewriter.setInsertionPoint(op);
  FailureOr<mlir::triton::ptr::PtrInfo> info = failure();
  {
    mlir::triton::ptr::PtrAnalysis analysis(rewriter);
    if (failed(importPointerDescriptorFacts(
            op->template getParentOfType<triton::FuncOp>(), analysis)))
      return failure();
    info = analysis.analyze(op.getPtr());
  }
  if (failed(info))
    return op.emitError("cannot analyze the indirect access pointer");
  if (info->hasScalarBase() && info->offsets.hasStructuredForm())
    return success();
  if (!info->hasScalarBase())
    return op.emitError("per-lane pointer bases require Unstructure lowering");
  if (!type.hasStaticShape())
    return op.emitError("indirect access requires a static tile shape");

  auto loc = op.getLoc();
  bool hasResult = op->getNumResults() != 0;
  auto element =
      cast<triton::PointerType>(type.getElementType()).getPointeeType();
  Value accumulator;
  if (hasResult)
    accumulator =
        rewriter.create<tensor::EmptyOp>(loc, type.getShape(), element);
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  SmallVector<Value> indices;
  std::function<Value(unsigned, Value)> emit = [&](unsigned dimension,
                                                   Value carried) -> Value {
    if (dimension != type.getRank()) {
      Value upper = rewriter.create<arith::ConstantIndexOp>(
          loc, type.getDimSize(dimension));
      auto loop = rewriter.create<scf::ForOp>(
          loc, zero, upper, one, carried ? ValueRange{carried} : ValueRange{});
      {
        // Attach the loop before materializing offsets. The dominance check
        // must see both its induction variable and the enclosing source SSA.
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(loop.getBody());
        indices.push_back(loop.getInductionVar());
        Value result =
            emit(dimension + 1,
                 carried ? loop.getRegionIterArgs().front() : Value());
        indices.pop_back();
        if (!loop.getBody()->empty() &&
            isa<scf::YieldOp>(loop.getBody()->back()))
          rewriter.eraseOp(&loop.getBody()->back());
        rewriter.setInsertionPointToEnd(loop.getBody());
        rewriter.create<scf::YieldOp>(loc, result ? ValueRange{result}
                                                  : ValueRange{});
      }
      loop->setAttr("ExtractedLoadOrStore", rewriter.getUnitAttr());
      return carried ? loop.getResult(0) : Value();
    }
    auto offset = mlir::triton::ptr::materializeOffsetAt(info->offsets, indices,
                                                         rewriter, loc);
    assert(succeeded(offset) && "complete offset and dominating indices");
    Value scalarOffset =
        getValueOrCreateConstantIndexOp(rewriter, loc, *offset);
    scalarOffset =
        *castIntegerLike(rewriter, loc, scalarOffset, rewriter.getI64Type());
    Value pointer = rewriter.create<triton::AddPtrOp>(loc, info->base.getType(),
                                                      info->base, scalarOffset);
    auto extract = [&](Value value) -> Value {
      if (!value || !isa<RankedTensorType>(value.getType()))
        return value;
      return rewriter.create<tensor::ExtractOp>(loc, value, indices);
    };
    Operation *access;
    if constexpr (std::is_same_v<OpTy, triton::LoadOp>)
      access = rewriter.create<triton::LoadOp>(
          loc, pointer, extract(op.getMask()), extract(op.getOther()),
          op.getCache(), op.getEvict(), op.getIsVolatile());
    else if constexpr (std::is_same_v<OpTy, triton::StoreOp>)
      access = rewriter.create<triton::StoreOp>(
          loc, pointer, extract(op.getValue()), extract(op.getMask()),
          op.getCache(), op.getEvict());
    else if constexpr (std::is_same_v<OpTy, triton::AtomicRMWOp>)
      access = rewriter.create<triton::AtomicRMWOp>(
          loc, element, op.getAtomicRmwOp(), pointer, extract(op.getVal()),
          extract(op.getMask()), op.getSem(), op.getScope());
    else
      access = rewriter.create<triton::AtomicCASOp>(
          loc, element, pointer, extract(op.getCmp()), extract(op.getVal()),
          op.getSem(), op.getScope());
    access->setAttr(ConverterUtils::discreteAttrName, rewriter.getUnitAttr());
    if (hasResult)
      return rewriter.create<tensor::InsertOp>(loc, access->getResult(0),
                                               carried, indices);
    return {};
  };
  Value result = emit(0, accumulator);
  if (hasResult)
    rewriter.replaceOp(op, result);
  else
    rewriter.eraseOp(op);
  return success();
}
} // namespace

LogicalResult scalarizeIndirectAccesses(ModuleOp module) {
  SmallVector<Operation *> accesses;
  module.walk([&](Operation *op) {
    if (isa<triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp,
            triton::AtomicCASOp>(op))
      accesses.push_back(op);
  });
  IRRewriter rewriter(module.getContext());
  for (Operation *op : accesses) {
    LogicalResult result =
        llvm::TypeSwitch<Operation *, LogicalResult>(op)
            .Case<triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp,
                  triton::AtomicCASOp>([&](auto access) {
              return scalarizeIndirectAccess(access, rewriter);
            });
    if (failed(result))
      return failure();
  }
  return success();
}

LogicalResult LoadConverter::toTensorAndReplace(
    triton::LoadOp &op, RankedTensorType &tensorType, Value localMem,
    bool mayImplicitTransposeWithLastAxis, const Location &loc,
    ConversionPatternRewriter &rewriter) const {
  Value loadedTensor = rewriter.create<bufferization::ToTensorOp>(
      loc, tensorType, localMem, true, true);
  propagateWasBoolToInt8Attr(op.getOperation(), loadedTensor.getDefiningOp(),
                             rewriter);

  if (mayImplicitTransposeWithLastAxis) {
    auto markOp = rewriter.create<annotation::MarkOp>(loc, loadedTensor);
    markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                    UnitAttr::get(rewriter.getContext()));
  }
  rewriter.replaceOp(op, loadedTensor);
  return success();
}

void LoadConverter::propagateWasBoolToInt8Attr(
    Operation *srcLoadOp, Operation *dstOp, PatternRewriter &rewriter) const {
  const std::string WasBoolToInt8TAG = "was_bool_to_int8";
  if (!srcLoadOp || !dstOp)
    return;
  if (srcLoadOp->hasAttr(WasBoolToInt8TAG)) {
    dstOp->setAttr(WasBoolToInt8TAG, rewriter.getBoolAttr(true));
  }
}

void LoadConverter::fillTensorWithOtherForMaskScenario(
    Value other, Value localMem, ArrayRef<OpFoldResult> maskDim,
    ConversionPatternRewriter &rewriter) const {
  auto loc = localMem.getLoc();
  MemRefType originalType = cast<MemRefType>(localMem.getType());
  assert(originalType.hasStaticShape() && "only support static shape");
  assert(originalType.getRank() == maskDim.size() &&
         "shape and mask must have same rank");

  auto fillFlag =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(false))
          .getResult();

  for (size_t i = 0; i < originalType.getShape().size(); ++i) {
    // Use dynamic value to judge whether overstep boundary
    auto shapeVal = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIndexAttr(originalType.getDimSize(i)));

    Value maskDimVal;
    if (isa<Attribute>(maskDim[i]))
      maskDimVal = rewriter.create<arith::ConstantOp>(
          loc, cast<IntegerAttr>(cast<Attribute>(maskDim[i])));
    else
      maskDimVal = cast<Value>(maskDim[i]);

    auto curCmp = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                 maskDimVal, shapeVal);

    fillFlag = rewriter.create<arith::OrIOp>(loc, fillFlag, curCmp.getResult())
                   .getResult();
  }
  auto ifOp = rewriter.create<scf::IfOp>(loc, fillFlag);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    rewriter.create<linalg::FillOp>(loc, ValueRange{other},
                                    ValueRange{localMem});
  }
  ifOp->setAttr(rewriter.getStringAttr("hivm.unlikely_condition"),
                UnitAttr::get(rewriter.getContext()));
}

// [TAIL-FILL] A deferred tail fill writes the subview [valid_k, padded_k).
// The vectorized fill skips a non-32B-aligned head chunk, so only defer when
// every valid extent is a whole number of 32B vectors; otherwise keep the
// legacy whole-buffer fill before the copy.
static bool tailFillDimsAligned(MemRefType bufTy,
                                ArrayRef<OpFoldResult> maskDim) {
  Type elem = bufTy.getElementType();
  if (!elem.isIntOrFloat())
    return false;
  unsigned bits = elem.getIntOrFloatBitWidth();
  if (bits < 8 || bits % 8 != 0)
    return false;
  int64_t elemsPer32B = 32 / (bits / 8);
  for (const auto &d : maskDim) {
    auto v = getConstantIntValue(d);
    if (!v || *v % elemsPer32B != 0)
      return false;
  }
  return true;
}

// [TAIL-FILL] Cost model helpers. The rewrite saves roughly `valid` elements
// of fill work (the prefix the copy overwrites) plus the MTE2/V overlap
// window; when that is tiny the extra control flow costs more than it saves,
// so keep the legacy whole-buffer fill instead.
static int64_t tailFillElemBytes(Type elemTy) {
  if (!elemTy.isIntOrFloat())
    return 0;
  unsigned bits = elemTy.getIntOrFloatBitWidth();
  return bits == 0 ? 0 : static_cast<int64_t>((bits + 7) / 8);
}

static int64_t tailFillBufferBytes(MemRefType ty) {
  int64_t bytes = tailFillElemBytes(ty.getElementType());
  if (bytes == 0)
    return 0;
  for (int64_t dim : ty.getShape()) {
    if (dim <= 0)
      return 0;
    bytes *= dim;
  }
  return bytes;
}

// [TAIL-FILL] Every static mask extent fully covers its buffer dim: there is
// nothing to pad, so the load must not defer its fill (that would only block
// the deinterleave fast path).
static bool tailFillStaticAllFull(MemRefType bufTy,
                                  ArrayRef<OpFoldResult> maskDim) {
  if (maskDim.size() != static_cast<size_t>(bufTy.getRank()))
    return false;
  for (unsigned i = 0; i < maskDim.size(); ++i) {
    auto v = getConstantIntValue(maskDim[i]);
    if (!v || *v != bufTy.getDimSize(i))
      return false;
  }
  return true;
}

// [TAIL-FILL] Bytes copied by the prefix copy (static mask extents).
static int64_t tailFillStaticValidBytes(MemRefType bufTy,
                                        ArrayRef<OpFoldResult> maskDim) {
  int64_t bytes = tailFillElemBytes(bufTy.getElementType());
  if (bytes == 0)
    return 0;
  for (const auto &d : maskDim) {
    auto v = getConstantIntValue(d);
    if (!v || *v <= 0)
      return 0;
    bytes *= *v;
  }
  return bytes;
}

// [TAIL-FILL] Cross-layer contract with GraphSyncSolver: the copy and the tail
// fill of the same buffer are complementary by construction, so tag them with
// a shared group id. The sync solver can then prove the two write ranges are
// disjoint even when their bounds are runtime values.
static constexpr const char *kTailFillGroupAttr = "hivm.tail_fill_group";
static constexpr const char *kPrefixCopyAttr = "hivm.prefix_copy";
static constexpr const char *kTailFillAttr = "hivm.tail_fill";
static constexpr const char *kTailFillScopeAttr = "hivm.tail_fill_scope";
static constexpr const char *kTailFillGroupCounter =
    "hivm.tail_fill_group_counter";

// Group ids only need to be unique per compilation unit; keep the counter on
// the root operation so it survives without extra pass state.
static int64_t nextTailFillGroup(Operation *anchor) {
  Operation *top = anchor;
  while (top->getParentOp())
    top = top->getParentOp();
  int64_t id = 0;
  if (auto attr = top->getAttrOfType<IntegerAttr>(kTailFillGroupCounter))
    id = attr.getInt();
  top->setAttr(
      kTailFillGroupCounter,
      IntegerAttr::get(IntegerType::get(anchor->getContext(), 64), id + 1));
  return id;
}

// [TAIL-FILL] Fill only the pad complement of a prefix-masked buffer,
// generalized to rank-N. For each dim k where valid_k < padded_k, emit one
// strip fill: dims < k keep their valid length, dim k covers
// [valid_k, padded_k), dims > k span the full extent. Strips are pairwise
// disjoint and disjoint from the copy region [0, valid_0) x ... , so a
// preceding memref::CopyOp into that region is order-independent (disjoint
// writes) and the downstream sync solver may overlap MTE2(copy) with V(fill).
// Rank-1 reduces to the single tail [valid, padded); a fully-valid dim
// contributes no strip (legacy emitted a dead scf.if(false) fill there).
static void
fillTailWithOtherForMaskScenario(Value other, Value localMem,
                                 ArrayRef<OpFoldResult> maskDim,
                                 ConversionPatternRewriter &rewriter) {
  auto loc = localMem.getLoc();
  auto memRefType = cast<MemRefType>(localMem.getType());
  unsigned rank = memRefType.getRank();

  // Defensive: all dims statically known and in range (eligibility is
  // re-checked by the caller).
  llvm::SmallVector<int64_t> valid;
  valid.reserve(rank);
  for (unsigned k = 0; k < rank; ++k) {
    auto v = getConstantIntValue(maskDim[k]);
    if (!v || *v < 0 || *v > memRefType.getDimSize(k))
      return;
    valid.push_back(*v);
  }

  for (unsigned k = 0; k < rank; ++k) {
    if (valid[k] == memRefType.getDimSize(k))
      continue; // dim not clipped: no strip needed

    llvm::SmallVector<OpFoldResult> offsets, sizes, strides;
    offsets.reserve(rank);
    sizes.reserve(rank);
    strides.reserve(rank);
    for (unsigned d = 0; d < rank; ++d) {
      strides.push_back(rewriter.getIndexAttr(1));
      if (d < k) { // keep valid prefix of earlier dims
        offsets.push_back(rewriter.getIndexAttr(0));
        sizes.push_back(rewriter.getIndexAttr(valid[d]));
      } else if (d == k) { // the clipped dim: [valid_k, padded_k)
        offsets.push_back(rewriter.getIndexAttr(valid[k]));
        sizes.push_back(
            rewriter.getIndexAttr(memRefType.getDimSize(k) - valid[k]));
      } else { // later dims span the full extent (covers the corner)
        offsets.push_back(rewriter.getIndexAttr(0));
        sizes.push_back(rewriter.getIndexAttr(memRefType.getDimSize(d)));
      }
    }
    // inferResultType bakes static offsets into the type, e.g.
    // memref<6x64xf16, strided<[64, 1], offset: 640>>
    auto stripType = cast<MemRefType>(memref::SubViewOp::inferResultType(
        memRefType, offsets, sizes, strides));
    auto strip = rewriter.create<memref::SubViewOp>(loc, stripType, localMem,
                                                    offsets, sizes, strides);
    rewriter.create<linalg::FillOp>(loc, ValueRange{other}, ValueRange{strip});
  }
}

// [TAIL-FILL-DYN] Eligibility for the dynamic-prefix relaxation: rank-1
// static-shaped buffer with int/float elements whose size divides 32B. The
// last dim of mstate.dims may be a runtime SSA value; prefix-from-zero is
// checked by the caller.
// [P3] Compile-time full-tile detection: if the SOURCE tensor's last dim
// (N_COLS) is a compile-time constant AND is divisible by the padded
// buffer's last dim (BLOCK), every strip is provably full (V == P).
// Skip the dynamic branch entirely - no minui/guard/head/tail emitted.
static bool tailFillCompileTimeFullTile(Value ptr, MemRefType bufTy) {
  Value src = ptr;
  for (int i = 0; i < 4; ++i) {
    if (auto cast =
            dyn_cast_or_null<memref::ReinterpretCastOp>(src.getDefiningOp())) {
      src = cast.getSource();
    } else {
      break;
    }
  }
  auto srcTy = dyn_cast<MemRefType>(src.getType());
  if (!srcTy || srcTy.getRank() == 0 || bufTy.getRank() == 0)
    return false;
  int64_t srcLast = srcTy.getShape().back();
  int64_t bufLast = bufTy.getShape().back();
  if (srcLast == ShapedType::kDynamic || bufLast == ShapedType::kDynamic ||
      bufLast <= 0)
    return false;
  return srcLast % bufLast == 0;
}

static bool dynamicTailFillEligible(Value localMem) {
  auto memRefType = dyn_cast<MemRefType>(localMem.getType());
  if (!memRefType || !memRefType.hasStaticShape())
    return false;
  if (memRefType.getRank() != 1)
    return false;
  auto elemTy = memRefType.getElementType();
  if (!elemTy.isIntOrFloat())
    return false;
  unsigned bits = elemTy.getIntOrFloatBitWidth();
  if (bits == 0 || (32 * 8) % bits != 0)
    return false;
  return true;
}

// [TAIL-FILL-DYN] Emit the complement fill AFTER the copy for a dynamic
// prefix mask (valid is a runtime value):
//   copy region : [0, valid)         (MTE2, emitted by the caller before)
//   narrow head : [valid, alignUp)   scalar loop, no alignment hazard
//   main tail   : [alignUp, padded)  linalg.fill, 32B-aligned start
// with K = 32B/elemBytes, alignUp = valid + ((K - valid % K) % K), clamped to
// padded. Regions are pairwise disjoint from the copy region, so the copy
// carries no ordering dependency on the fill. The scalar narrow head (at
// most K-1 iterations) removes the 32B head-hole hazard that the static-only
// path guards against via tailFillDimsAligned.
// [TAIL-FILL][NO-TAIL-GUARD] True when the main tail [alignUp, padded) is
// empty (valid sits at/after the last 32B-aligned boundary). Without a main
// tail there is no copy||tail parallelism to win, and head-early would only
// add a serialized full-vector head write, so the caller keeps the legacy
// whole-buffer fill for that shape.
static bool tailFillHasNoMainTail(int64_t valid, int64_t padded, unsigned elemBits) {
  const int64_t K = static_cast<int64_t>((32 * 8) / elemBits);
  if (valid >= padded)
    return true;
  int64_t alignUp = ((valid + K - 1) / K) * K;
  if (alignUp > padded)
    alignUp = padded;
  return alignUp >= padded;
}

// [TAIL-FILL][HEAD-EARLY] For a STATIC unaligned mask the head subview
// [validVal, alignUp) starts at a non-32B-aligned offset, and the NPUIR
// vectorizer folds the constant predicate + byte count into a NOP store
// (observed: pge.b16(0,0) + const 16 -> head region stays uninit). Emit the
// head BEFORE the copy from an ALIGNED base instead:
//   head = fill [alignDown(validVal, H), alignUp)   (H = 256B vector width)
// so the vectorizer keeps a real vector store (vstsx1), and the [alignDown,
// validVal) overlap is harmless because the following copy overwrites it.
static void emitStaticHeadEarly(OpBuilder &b, Location loc, Value other,
                                Value localMem, Value validVal,
                                int64_t padded, unsigned elemBits,
                                int64_t group) {
  const int64_t K = static_cast<int64_t>((32 * 8) / elemBits);
  // H = vector width in elements (256B). bf16/f16 -> 128, f32/i32 -> 64.
  const int64_t H = static_cast<int64_t>(256 * 8 / elemBits);
  Value paddedVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(padded));
  Value zeroVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(0));
  Value kMinusOneVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(K - 1));
  Value kAlignMaskVal = b.create<arith::ConstantOp>(
      loc, b.getIndexAttr(~static_cast<int64_t>(K - 1)));
  Value hAlignMaskVal = b.create<arith::ConstantOp>(
      loc, b.getIndexAttr(~static_cast<int64_t>(H - 1)));

  // validClamped = min(max(valid, 0), padded)
  Value validLo = b.create<arith::MaxSIOp>(loc, validVal, zeroVal);
  Value validClamped = b.create<arith::MinSIOp>(loc, validLo, paddedVal);

  // alignUp = (valid + K - 1) & ~(K - 1), clamped to padded
  Value alignBias = b.create<arith::AddIOp>(loc, validClamped, kMinusOneVal);
  Value alignRaw = b.create<arith::AndIOp>(loc, alignBias, kAlignMaskVal);
  Value alignUp = b.create<arith::MinSIOp>(loc, alignRaw, paddedVal);
  // [ATTR-FORM] emitStaticHeadEarly only runs for a STATIC unaligned mask
  // (validVal is a compile-time constant), so compute the aligned head bounds
  // here and build the subview with ATTRIBUTE operands. A value-form subview
  // gets canonicalized: the constant operands fold into attributes, a NEW op
  // replaces the old one, and the hivm tag is NOT inherited -> GSS never
  // claims the head fill -> bare vectorizer path -> pge(0,0) NOP.
  if (auto cst = getConstantIntValue(validVal)) {
    const int64_t v = *cst;
    const int64_t alignDownV = v & ~(H - 1);
    int64_t alignUpV = ((v + K - 1) / K) * K;
    if (alignUpV > padded)
      alignUpV = padded;
    int64_t headSizeV = padded - alignDownV;
    if (headSizeV < 0)
      headSizeV = 0;
    if (headSizeV > H)
      headSizeV = H;
    auto headView = b.create<memref::SubViewOp>(
        loc, localMem,
        ArrayRef<OpFoldResult>{b.getIndexAttr(alignDownV)},
        ArrayRef<OpFoldResult>{b.getIndexAttr(headSizeV)},
        ArrayRef<OpFoldResult>{b.getIndexAttr(1)});
    if (group >= 0)
      headView->setAttr(kTailFillGroupAttr, b.getI64IntegerAttr(group));
    b.create<linalg::FillOp>(loc, ValueRange{other},
                             ValueRange{headView.getResult()});
  } else {
    // Defensive fallback (unreachable for the static-unaligned caller).
    Value alignDown = b.create<arith::AndIOp>(loc, validClamped, hAlignMaskVal);
    Value hVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(H));
    Value room = b.create<arith::SubIOp>(loc, paddedVal, alignDown);
    Value headSize = b.create<arith::MinSIOp>(loc, hVal, room);
    auto headView = b.create<memref::SubViewOp>(
        loc, localMem, ArrayRef<OpFoldResult>{alignDown},
        ArrayRef<OpFoldResult>{headSize},
        ArrayRef<OpFoldResult>{b.getIndexAttr(1)});
    if (group >= 0)
      headView->setAttr(kTailFillGroupAttr, b.getI64IntegerAttr(group));
    b.create<linalg::FillOp>(loc, ValueRange{other},
                             ValueRange{headView.getResult()});
  }
}

// [TAIL-FILL-DYN] Emit clamp + narrow head + aligned tail at the builder's
// current insertion point.
static void emitDynamicTailSegments(OpBuilder &b, Location loc, Value other,
                                    Value localMem, Value validVal,
                                    int64_t padded, unsigned elemBits,
                                    int64_t group, bool skipHead = false) {
  const int64_t K = static_cast<int64_t>((32 * 8) / elemBits);
  Value paddedVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(padded));
  Value kVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(K));
  (void)kVal; // [P1] modulo chain replaced by mask form below
  Value oneVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(1));
  Value zeroVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(0));

  // validClamped = min(max(valid, 0), padded)
  Value validLo = b.create<arith::MaxSIOp>(loc, validVal, zeroVal);
  Value validClamped = b.create<arith::MinSIOp>(loc, validLo, paddedVal);

  // [TAIL-FILL][P1] K is a compile-time power of two, so
  //   alignUp = v + ((K - v % K) % K)
  // is exactly  (v + K - 1) & ~(K - 1), then clamped to padded.
  // The mask form lowers to one ADD + one AND (+ the existing MIN) instead of
  // two REM + SUB + ADD, which used to be expanded into a long sequence of
  // shift / insert / saturating ops on the scalar unit (measured ~+78
  // instructions per deferred load before this change).
  Value kMinusOneVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(K - 1));
  Value kAlignMaskVal = b.create<arith::ConstantOp>(
      loc, b.getIndexAttr(~static_cast<int64_t>(K - 1)));
  Value alignBias = b.create<arith::AddIOp>(loc, validClamped, kMinusOneVal);
  Value alignRaw = b.create<arith::AndIOp>(loc, alignBias, kAlignMaskVal);
  Value alignUp = b.create<arith::MinSIOp>(loc, alignRaw, paddedVal);

  // 1) narrow head: ONE linalg.fill on the small subview [validVal, alignUp).
  // Replaces the scalar scf.for loop (~32 instrs) with a single IR op.
  // The NPUIR lowers it to 1-2 vector ops if possible, or a short loop
  // at worst (still cheaper than the manual scalar loop).
  // [HEAD-EARLY] For a static unaligned mask the head is emitted BEFORE the
  // copy from an aligned base (see emitStaticHeadEarly), so skip it here.
  if (!skipHead) {
    Value headSize = b.create<arith::SubIOp>(loc, alignUp, validVal);
    auto headView = b.create<memref::SubViewOp>(
        loc, localMem, ArrayRef<OpFoldResult>{validVal},
        ArrayRef<OpFoldResult>{headSize},
        ArrayRef<OpFoldResult>{b.getIndexAttr(1)});
    if (group >= 0) {
      headView->setAttr(kTailFillGroupAttr, b.getI64IntegerAttr(group));
    }
    b.create<linalg::FillOp>(loc, ValueRange{other},
                             ValueRange{headView.getResult()});
  }

  // 2) main tail: linalg.fill on [alignUp, padded).
  Value tailSize = b.create<arith::SubIOp>(loc, paddedVal, alignUp);
  auto subView = b.create<memref::SubViewOp>(
      loc, localMem, ArrayRef<OpFoldResult>{alignUp},
      ArrayRef<OpFoldResult>{tailSize},
      ArrayRef<OpFoldResult>{b.getIndexAttr(1)});
  if (group >= 0) {
    subView->setAttr(kTailFillGroupAttr, b.getI64IntegerAttr(group));
  }
  b.create<linalg::FillOp>(loc, ValueRange{other},
                           ValueRange{subView.getResult()});
}

static void fillTailWithOtherDynamicScenario(
    Value other, Value localMem, ArrayRef<OpFoldResult> maskDim,
    ConversionPatternRewriter &rewriter, int64_t group,
    bool skipHead = false) {
  auto loc = localMem.getLoc();
  auto memRefType = cast<MemRefType>(localMem.getType());
  const int64_t padded = memRefType.getShape().back();
  const unsigned elemBits = memRefType.getElementType().getIntOrFloatBitWidth();

  Value validVal;
  if (isa<Attribute>(maskDim.back())) {
    validVal = rewriter.create<arith::ConstantOp>(
        loc, cast<IntegerAttr>(cast<Attribute>(maskDim.back())));
  } else {
    validVal = cast<Value>(maskDim.back());
  }
  if (!validVal.getType().isIndex()) {
    validVal = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(),
                                                   validVal);
  }

  // Conditional form: a mask-saturated iteration skips head/tail entirely.
  Value paddedVal =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(padded));
  Value needFill = rewriter.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::slt, validVal, paddedVal);
  auto ifOp = rewriter.create<scf::IfOp>(loc, needFill);
  if (group >= 0)
    ifOp->setAttr(kTailFillScopeAttr, rewriter.getUnitAttr());
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    emitDynamicTailSegments(rewriter, loc, other, localMem, validVal, padded,
                            elemBits, group, skipHead);
  }
}

// Masked load whose `other` is a non-scalar tensor.
// ---------------------------------------------------------------------------
// Case 1: other = mask   (Python: tl.load(ptr, mask=mask, other=mask))
//
// DSL:
//   mask = offs < N
//   x = tl.load(in_ptr + offs, mask=mask, other=mask)
//   tl.store(out_ptr + offs, x, mask=mask)
//
// TTIR (fp 锟?uitofp; int 锟?extui/extsi):
//   %mask  = arith.cmpi slt, %offs, %N : tensor<Nx i1>
//   %other = arith.uitofp %mask 锟?           // or arith.extui for i8
//   %x     = tt.load %ptr, %mask, %other
//
// Lowering (linalg):
//   %alloc = memref.alloc()
//   memref.copy %src_view, %dst_view         // active SRC only
//   %loaded = bufferization.to_tensor %alloc
//   %zeros  = linalg.fill 0                  // [OTHER] cast(mask)锟? on pad
//   %x = arith.select %mask, %loaded, %zeros
// ---------------------------------------------------------------------------
// Case 2: other = prior tensor
//   (Python: other = tl.load(fill_ptr+offs); x = tl.load(ptr, mask=mask,
//   other=other); tl.store(out, x)  # full store 锟?pad must stay OTHER)
//
// TTIR:
//   %other = tt.load %fill_ptr
//   %x     = tt.load %ptr, %mask, %other
//
// Lowering:
//   %other_t = bufferization.to_tensor 锟?   // prior load
//   %alloc = memref.alloc()
//   memref.copy 锟?                          // active SRC
//   %loaded = bufferization.to_tensor %alloc
//   %x = arith.select %mask, %loaded, %other_t
// ---------------------------------------------------------------------------
LogicalResult LoadConverter::replaceMaskedLoadWithTensorOther(
    triton::LoadOp op, Value alloc, bool mayImplicitTransposeWithLastAxis,
    ConversionPatternRewriter &rewriter) const {
  auto loc = op.getLoc();
  auto tensorType = cast<RankedTensorType>(op.getResult().getType());
  Value mask = op.getMask();
  Value tensorOther = op.getOther();
  if (!mask || !tensorOther) {
    return rewriter.notifyMatchFailure(
        op,
        "replaceMaskedLoadWithTensorOther requires non-null mask and other");
  }

  Value loadedTensor = rewriter.create<bufferization::ToTensorOp>(
      loc, tensorType, alloc, true, true);
  propagateWasBoolToInt8Attr(op.getOperation(), loadedTensor.getDefiningOp(),
                             rewriter);
  if (mayImplicitTransposeWithLastAxis) {
    auto markOp = rewriter.create<annotation::MarkOp>(loc, loadedTensor);
    markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                    UnitAttr::get(rewriter.getContext()));
  }

  // Case 1: cast(mask) 锟?inactive is 0. Cover fp (uitofp/sitofp) and int
  // (extui/extsi). Case 2: keep prior tensor as-is.
  Value otherVal = tensorOther;
  if (Value remappedOther = rewriter.getRemappedValue(tensorOther))
    otherVal = remappedOther;

  bool otherIsZeroOnInactive = false;
  if (auto uitofp = tensorOther.getDefiningOp<arith::UIToFPOp>())
    otherIsZeroOnInactive = (uitofp.getIn() == mask);
  else if (auto sitofp = tensorOther.getDefiningOp<arith::SIToFPOp>())
    otherIsZeroOnInactive = (sitofp.getIn() == mask);
  else if (auto extui = tensorOther.getDefiningOp<arith::ExtUIOp>())
    otherIsZeroOnInactive = (extui.getIn() == mask);
  else if (auto extsi = tensorOther.getDefiningOp<arith::ExtSIOp>())
    otherIsZeroOnInactive = (extsi.getIn() == mask);

  if (otherIsZeroOnInactive) {
    auto empty = rewriter.create<tensor::EmptyOp>(loc, tensorType.getShape(),
                                                  tensorType.getElementType());
    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getZeroAttr(tensorType.getElementType()));
    otherVal =
        rewriter
            .create<linalg::FillOp>(loc, ValueRange{zero}, ValueRange{empty})
            .getResult(0);
  }

  if (Value remappedMask = rewriter.getRemappedValue(mask))
    mask = remappedMask;

  Value result =
      rewriter.create<arith::SelectOp>(loc, mask, loadedTensor, otherVal);
  rewriter.replaceOp(op, result);
  return success();
}

static bool skipNonComplementaryStaticDeinterleave(triton::LoadOp lhs) {
  if (lhs->hasAttr("skip_deinterleave"))
    return true;
  auto lhsAddPtr = lhs.getPtr().getDefiningOp<triton::AddPtrOp>();
  if (!lhsAddPtr)
    return false;
  auto lhsOffset = getConstantIntValue(lhsAddPtr.getOffset());
  if (!lhsOffset)
    return false;
  auto pairBase = [](int64_t offset) {
    int64_t lane = offset % 2;
    return offset - (lane < 0 ? lane + 2 : lane);
  };

  for (triton::LoadOp rhs : lhs->getBlock()->getOps<triton::LoadOp>()) {
    if (lhs == rhs || rhs.getMask() || rhs.getOther() ||
        lhs.getResult().getType() != rhs.getResult().getType())
      continue;
    auto rhsAddPtr = rhs.getPtr().getDefiningOp<triton::AddPtrOp>();
    if (!rhsAddPtr || lhsAddPtr.getPtr() != rhsAddPtr.getPtr())
      continue;
    auto rhsOffset = getConstantIntValue(rhsAddPtr.getOffset());
    if (!rhsOffset)
      continue;
    if (lhsOffset.value() != rhsOffset.value() &&
        pairBase(lhsOffset.value()) == pairBase(rhsOffset.value()))
      continue;
    // The first load can be rewritten before its sibling; tag both now.
    auto skipAttr = UnitAttr::get(lhs->getContext());
    lhs->setAttr("skip_deinterleave", skipAttr);
    rhs->setAttr("skip_deinterleave", skipAttr);
    return true;
  }
  return false;
}

LogicalResult
LoadConverter::matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                               ConversionPatternRewriter &rewriter) const {
  if (!pointerInfos &&
      succeeded(rewriteLegacyIndirectLoad(op, adaptor, rewriter)))
    return success();

  auto ptr = adaptor.getPtr();
  auto mask = op.getMask();
  auto other = op.getOther();
  auto loc = op.getLoc();
  insertDebugNopForMask(mask, rewriter);

  bool isScalarLoad = !isa<ShapedType>(op.getResult().getType());
  Value normalizedScalarMemref;
  if (isScalarLoad && op.getResult().getType().isInteger(8))
    normalizedScalarMemref =
        unwrapCanonicalI8ScalarPointerMaterialization(op.getPtr(), ptr);

  SmallVector<ClampedPointerAxis> clampedAxes;
  if (normalizedScalarMemref) {
    ptr = normalizedScalarMemref;
  } else if (pointerInfos) {
    auto resolved = materializeBoundaryCheckedMemoryPointer(
        op.getPtr(), ptr, op.getBoundaryCheck(), *pointerInfos, rewriter);
    if (failed(resolved))
      return rewriter.notifyMatchFailure(
          op, "unable to materialize the load pointer as a memref");
    ptr = resolved->view;
    clampedAxes = std::move(resolved->clampedAxes);
  } else {
    auto resolved = materializeLegacyPointer(op, ptr, rewriter);
    if (failed(resolved))
      return rewriter.notifyMatchFailure(
          op, "unable to materialize the load pointer as a memref");
    ptr = *resolved;
  }
  // handling scalar
  if (isScalarLoad) {
    Value scalarMemref = ptr;

    auto resTy = op.getResult().getType();
    auto idxZero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(0));
    auto createScalarLoad = [&]() -> Value {
      auto load = rewriter.create<memref::LoadOp>(loc, resTy, scalarMemref,
                                                  idxZero.getResult());
      propagateWasBoolToInt8Attr(op.getOperation(), load.getOperation(),
                                 rewriter);
      return load.getResult();
    };
    if (!mask) {
      rewriter.replaceOp(op, createScalarLoad());
      return success();
    }

    // Keep scalar results scalar, and guard the access itself: a select after
    // an unconditional load would still read a masked-off, possibly invalid
    // address.
    auto ifOp = rewriter.create<scf::IfOp>(loc, TypeRange{resTy},
                                           adaptor.getMask(), true);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      rewriter.create<scf::YieldOp>(loc, createScalarLoad());

      rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
      Value inactiveValue = adaptor.getOther();
      if (!inactiveValue) {
        // Without `other`, the inactive value is undefined. Choose zero
        // without accessing memory or introducing a tensor temporary.
        inactiveValue = rewriter.create<arith::ConstantOp>(
            loc, resTy, rewriter.getZeroAttr(resTy));
      }
      rewriter.create<scf::YieldOp>(loc, inactiveValue);
    }
    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }

  int64_t lastStride = -1;
  if (isa<BlockArgument>(ptr)) {
    auto u = ptr;
    while (auto blkArg = dyn_cast<BlockArgument>(u)) {
      if (auto forOp = dyn_cast<scf::ForOp>(blkArg.getOwner()->getParentOp())) {
        auto prt = forOp->getOperand(3 + blkArg.getArgNumber() - 1);
        u = prt;
      } else {
        u = nullptr;
        break;
      }
    }
    if (u && isa<memref::ReinterpretCastOp>(u.getDefiningOp())) {
      auto ret = mlir::ConverterUtils::getLastStrideOfReinterpretCastOp(
          dyn_cast<memref::ReinterpretCastOp>(u.getDefiningOp()));
      if (ret.has_value())
        lastStride = *ret;
    }
  }

  // handling no mask
  auto memRefType = dyn_cast<MemRefType>(ptr.getType());
  if (!memRefType) {
    return rewriter.notifyMatchFailure(
        op, "LoadOp expects a memref, not a memref of pointers");
  }
  if (!op->hasAttr(ConverterUtils::GeneratedByMakeTensorPtrTAG)) {
    auto memrefOp = dyn_cast<memref::ReinterpretCastOp>(ptr.getDefiningOp());
    auto ret = mlir::ConverterUtils::getLastStrideOfReinterpretCastOp(memrefOp);
    if (ret.has_value())
      lastStride = *ret;
  }
  bool mayImplicitTransposeWithLastAxis =
      (existDotFlag) &&
      (!op->hasAttr(ConverterUtils::GeneratedByMakeTensorPtrTAG)) &&
      (lastStride != 1 &&
       mlir::ConverterUtils::isaPermutedMemRefType(memRefType));
  auto memRefShape = memRefType.getShape();
  auto memRefElementType = memRefType.getElementType();

  Value allocOp;
  Value allocOpTmp;
  Value reusablePadding;
  auto parentLoop = dyn_cast<scf::ForOp>(op->getParentOp());
  bool hasValidDiscreteLoop = op->hasAttr(ConverterUtils::discreteAttrName) &&
                              parentLoop &&
                              parentLoop->hasAttr("ExtractedLoadOrStore");
  tensor::InsertSliceOp insertSliceOp;
  if (hasValidDiscreteLoop) {
    if (op->hasOneUse())
      insertSliceOp = dyn_cast<tensor::InsertSliceOp>(*op->getUsers().begin());
    // Only replace the loop accumulator when its row insertion is known.
    // Otherwise retain the tensor result and the original insert_slice.
    hasValidDiscreteLoop =
        insertSliceOp && parentLoop.getNumRegionIterArgs() == 1 &&
        insertSliceOp.getSource() == op.getResult() &&
        insertSliceOp.getDest() == parentLoop.getRegionIterArgs()[0];
  }
  if (hasValidDiscreteLoop) {
    Operation *loop = op->getParentOp();
    int extractedLoopCount = 1;
    for (auto parentOp = loop->getParentOp();
         parentOp->hasAttr("ExtractedLoadOrStore");
         parentOp = parentOp->getParentOp()) {
      loop = parentOp;
      extractedLoopCount++;
    }
    rewriter.setInsertionPoint(loop);
    auto loopOp = cast<scf::ForOp>(loop);
    auto fullMemRefShape =
        cast<RankedTensorType>(loopOp.getInitArgs()[0].getType()).getShape();
    auto fullMemRefType = MemRefType::get(fullMemRefShape, memRefElementType);
    bool isIndexSelectScenario =
        (extractedLoopCount == 1) && (fullMemRefShape.size() > 1u);
    if (isIndexSelectScenario)
      loopOp->setAttr("hivm.parallel_loop", rewriter.getUnitAttr());
    allocOp = rewriter.create<memref::AllocOp>(loc, fullMemRefType);
    // Preserve a filled loop accumulator on the DMA allocation that replaces
    // the loop result, including zero-iteration loops. Do not copy the initial
    // tensor: for dot inputs that could become L1->L1.
    if (auto fill = loopOp.getInitArgs()[0].getDefiningOp<linalg::FillOp>()) {
      if (fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>()) {
        rewriter.create<linalg::FillOp>(loc, fill.getInputs(),
                                        ValueRange{allocOp});
        if (hasDisjointLoopSlices(parentLoop, loopOp, insertSliceOp))
          reusablePadding = fill.getInputs()[0];
      }
    }
    allocOpTmp = allocOp;
    rewriter.setInsertionPointAfter(loop);
    auto toTensorOp = rewriter.create<bufferization::ToTensorOp>(
        loc, RankedTensorType::get(fullMemRefShape, memRefElementType), allocOp,
        true, true);
    rewriter.replaceAllUsesWith(loopOp->getResult(0), toTensorOp->getResult(0));
    auto offsets = insertSliceOp.getMixedOffsets();
    auto sizes = insertSliceOp.getMixedSizes();
    auto strides = insertSliceOp.getMixedStrides();
    auto allocType = memref::SubViewOp::inferResultType(fullMemRefType, offsets,
                                                        sizes, strides);
    rewriter.setInsertionPoint(op);
    allocOp = rewriter.create<memref::SubViewOp>(
        loc, cast<MemRefType>(allocType), allocOp, offsets, sizes, strides);
    rewriter.replaceAllUsesExcept(insertSliceOp.getResult(),
                                  insertSliceOp.getDest(), insertSliceOp);
    rewriter.eraseOp(insertSliceOp);
  } else {
    allocOp = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(memRefShape, memRefElementType));
  }

  // Deinterleaving must preserve the write that replaced the discrete loop's
  // insert_slice. Ordinary loads only need their tensor result.
  Value writebackDest = hasValidDiscreteLoop ? allocOp : Value{};
  auto tensorType = RankedTensorType::get(memRefShape, memRefElementType);
  // boundary check
  auto boundaryCheck = op.getBoundaryCheck();
  if (!boundaryCheck.empty()) {
    SmallVector<OpFoldResult> srcOffsets, dstOffsets, boundarySizes;
    if (pointerInfos) {
      auto boundary = getMemoryBoundary(op.getPtr(), boundaryCheck, clampedAxes,
                                        *pointerInfos, rewriter);
      if (failed(boundary))
        return rewriter.notifyMatchFailure(op, "missing block boundary facts");
      srcOffsets = std::move(boundary->gmStarts);
      dstOffsets = std::move(boundary->tileStarts);
      boundarySizes = std::move(boundary->sizes);
    } else {
      getLegacyBoundary(op, ptr, rewriter, srcOffsets, dstOffsets,
                        boundarySizes);
    }
    Value deferredBoundaryTailFill;
    auto padding = op.getPadding();
    if (padding.has_value()) {
      TypedAttr padAttr = rewriter.getZeroAttr(memRefElementType);
      // triton already ensure only NAN and ZERO are passed in
      if (padding.value() == triton::PaddingOption::PAD_NAN) {
        // FIXME: Why NaN requires elemTy to be non-int or non-index?
        assert(!memRefElementType.isIntOrIndex());
        auto apNaN = llvm::APFloat::getNaN(
            cast<FloatAttr>(padAttr).getValue().getSemantics());
        padAttr = rewriter.getFloatAttr(memRefElementType, apNaN);
      }
      auto padVal = rewriter.create<arith::ConstantOp>(loc, padAttr);

      // [TAIL-FILL-BC] boundaryCheck path: defer fill when eligible
      bool bcTailFillEligible = false;
      {
        bool allStaticSizes = true;
        bool allZeroOffsets = true;
        for (const auto &sz : boundarySizes)
          allStaticSizes =
              allStaticSizes && getConstantIntValue(sz).has_value();
        for (const auto &off : dstOffsets)
          allZeroOffsets = allZeroOffsets && isConstantIntValue(off, 0);
        if (auto bcTy = dyn_cast<MemRefType>(allocOp.getType())) {
          const bool rankOk =
              static_cast<size_t>(bcTy.getRank()) == boundarySizes.size();
          const bool allFull = allStaticSizes && bcTy.hasStaticShape() &&
                               rankOk &&
                               tailFillStaticAllFull(bcTy, boundarySizes);
          if (allStaticSizes && allZeroOffsets && bcTy.hasStaticShape() &&
              rankOk && !allFull && tailFillDimsAligned(bcTy, boundarySizes))
            bcTailFillEligible = true;
        }
      }
      if (bcTailFillEligible) {
        deferredBoundaryTailFill = padVal;
      } else {
        fillTensorWithOtherForMaskScenario(padVal, allocOp, boundarySizes,
                                           rewriter);
      }
    }
    auto srcSubView = mlir::ConverterUtils::makeSubViewOp(
        ptr, srcOffsets, boundarySizes, loc, rewriter);
    auto dstSubview = mlir::ConverterUtils::makeSubViewOp(
        allocOp, dstOffsets, boundarySizes, loc, rewriter);
    auto copyOp = rewriter.create<memref::CopyOp>(loc, srcSubView, dstSubview);
    propagateWasBoolToInt8Attr(op.getOperation(), copyOp.getOperation(),
                               rewriter);
    // [TAIL-FILL-BC] strip fills AFTER the copy
    if (deferredBoundaryTailFill) {
      fillTailWithOtherForMaskScenario(deferredBoundaryTailFill, allocOp,
                                       boundarySizes, rewriter);
    }
    if (mayImplicitTransposeWithLastAxis) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, dstSubview);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    }
    return this->toTensorAndReplace(op, tensorType, allocOp,
                                    mayImplicitTransposeWithLastAxis, loc,
                                    rewriter);
  }

  if (!mask) {
    assert(!other && "can not input 'other' when 'mask' is not set");
    if (auto unrealizedCastOp =
            ptr.getDefiningOp<UnrealizedConversionCastOp>()) {
      // TODO : not support handle  associate with "module"
      // hint : can be handled in Linearize
      op->emitError("meeting unexpected UCC in LoadConverter!");
      return failure();
    } else {
      // If last dimension stride equals 2, try deinterleave optimization.
      auto [ptrStrides, ptrOffsets] = memRefType.getStridesAndOffset();
      if (ptrStrides.back() == 2 && (memRefShape.back() % 2 == 0) &&
          !skipNonComplementaryStaticDeinterleave(op) &&
          mlir::triton::DeinterleaveStatusOptimization(op, ptr, rewriter,
                                                       writebackDest)
              .succeeded()) {
        return success();
      }
      auto copyOp = rewriter.create<memref::CopyOp>(loc, ptr, allocOp);
      propagateWasBoolToInt8Attr(op.getOperation(), copyOp.getOperation(),
                                 rewriter);
      if (mayImplicitTransposeWithLastAxis &&
          allocOp.getDefiningOp<memref::AllocOp>()) {
        auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOp);
        markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                        UnitAttr::get(rewriter.getContext()));
      } else if (mayImplicitTransposeWithLastAxis &&
                 allocOp.getDefiningOp<memref::SubViewOp>()) {
        auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOpTmp);
        markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                        UnitAttr::get(rewriter.getContext()));
      }
    }

    return this->toTensorAndReplace(op, tensorType, allocOp,
                                    mayImplicitTransposeWithLastAxis, loc,
                                    rewriter);
  }

  MaskState mstate;
  auto isContMask = mstate.parse(mask, loc, rewriter);
  if (isContMask.failed()) {
    return rewriter.notifyMatchFailure(
        op, "can not lower uncontinuout masked loads");
  }

  auto [ptrStrides, ptrOffset] = memRefType.getStridesAndOffset();
  bool mayDeinterleave =
      !ptrStrides.empty() && mstate.getRank() == memRefType.getRank() &&
      isConstantIntValue(mstate.offsets.back(), 0) &&
      isConstantIntValue(mstate.dims.back(), memRefType.getShape().back()) &&
      ptrStrides.back() == 2 && memRefType.getShape().back() % 2 == 0;

  Value tensorOtherBase;
  Value deferredTailFillOther;  // [TAIL-FILL] non-null => fill deferred to
                                // after the copy op
  bool dynamicTailFill = false; // [TAIL-FILL-DYN] use the 3-segment form
  bool staticUnaligned = false; // [TAIL-FILL] static mask, not 32B-aligned
                                // (Branch 2): head is emitted early from an
                                // aligned base so the NPUIR vectorizer keeps
                                // a real vector store instead of folding the
                                // predicate to a NOP.
  int64_t tailFillGroup = -1;   // [TAIL-FILL] contract id, -1 = untagged
  if (other) {
    auto scalarOther =
        mlir::ConverterUtils::getScalarValue(other, loc, rewriter);
    if (scalarOther) {
      // [TAIL-FILL] rank-N static zero-offset prefix + switch on =>
      // defer the fill: emit strip-only fills AFTER the copy instead of a
      // whole-buffer fill BEFORE it. Disjoint write regions remove the
      // ordering dependency between MTE2(copy) and V(fill).
      bool tailFillEligible = false;
      {
        bool allZeroOffset = true;
        bool allStaticDims = true;
        for (const auto &off : mstate.offsets)
          allZeroOffset = allZeroOffset && isConstantIntValue(off, 0);
        for (const auto &dim : mstate.dims)
          allStaticDims = allStaticDims && getConstantIntValue(dim).has_value();
        if (auto bufTy = dyn_cast<MemRefType>(allocOp.getType())) {
          const bool rankOk =
              mstate.getRank() == static_cast<int64_t>(bufTy.getRank());
          const bool shapeOk = bufTy.hasStaticShape();
          // [TAIL-FILL][BF16-REDUCTION-GUARD] bf16 loads whose result feeds a
          // reduction (rmsnorm row window + tl.sum) are mis-scheduled by GSS:
          // the deferred fill ends up AFTER the reduction, so the reduction
          // reads an uninitialized [alignUp, padded) region. Until the NPUIR
          // fix (hard fill->consumer dependency) lands from load_mask5, keep
          // the legacy whole-buffer fill for this shape only.
          bool bf16ReductionConsumed = false;
          if (bufTy.getElementType().isBF16()) {
            // [TAIL-FILL][BF16-REDUCTION-GUARD] Walk def->use chains instead
            // of only direct users: rmsnorm-style consumption goes through
            // elementwise intermediates (load -> x*x -> tl.sum), which the
            // direct-only match missed, so bf16 reductions still hit the
            // GSS mis-order and read an uninitialized tail. Bounded BFS over
            // the dataflow; any reachable triton::ReduceOp counts.
            SmallVector<Operation *, 16> visited;
            SmallVector<Operation *, 16> worklist;
            for (OpOperand &use : op.getResult().getUses())
              worklist.push_back(use.getOwner());
            for (int depth = 0; depth < 6 && !worklist.empty() &&
                                 !bf16ReductionConsumed;
                 ++depth) {
              SmallVector<Operation *, 16> next;
              for (Operation *cur : worklist) {
                if (llvm::is_contained(visited, cur))
                  continue;
                visited.push_back(cur);
                if (isa<triton::ReduceOp>(cur)) {
                  bf16ReductionConsumed = true;
                  break;
                }
                for (Value res : cur->getResults())
                  for (Operation *u : res.getUsers())
                    next.push_back(u);
              }
              worklist = next;
            }
          }
          // [TAIL-FILL] Nothing to pad: leave the legacy (dead) fill alone so
          // the deinterleave fast path stays available.
          const bool allFull = allZeroOffset && allStaticDims && shapeOk &&
                               rankOk &&
                               tailFillStaticAllFull(bufTy, mstate.dims);
          // Dynamic extents cannot be priced at compile time; fall back to the
          // buffer-size gate below for them.
          // Deferred fill is a pure reorder for static paths and
          // adds ~3 scalar ops for dynamic; the disjoint-write
          // parallelism holds for every size. No byte gate needed.
          const bool staticCostOk = true;
          // [TAIL-FILL] Deinterleave keeps priority: it consumes the pre-copy
          // whole-buffer fill and saves MTE2 bandwidth, which outweighs the
          // tail-fill win for the same load. Only skip deferral when the load
          // really looks deinterleavable (stride-2 source, full last dim).
          bool deinterleaveCandidate = false;
          if (allZeroOffset && shapeOk && rankOk &&
              ptr.getDefiningOp<memref::ReinterpretCastOp>() &&
              bufTy.getRank() > 0) {
            const int64_t lastDim = memRefType.getRank() - 1;
            auto stridesAndOffset = memRefType.getStridesAndOffset();
            deinterleaveCandidate =
                stridesAndOffset.first.back() == 2 &&
                memRefType.getShape().back() % 2 == 0 &&
                isConstantIntValue(mstate.offsets[lastDim], 0) &&
                isConstantIntValue(mstate.dims[lastDim],
                                   memRefType.getShape().back());
          }
          if (allZeroOffset && allStaticDims && shapeOk && rankOk && !allFull &&
              !deinterleaveCandidate && staticCostOk &&
              !bf16ReductionConsumed &&
              tailFillDimsAligned(bufTy, mstate.dims)) {
            tailFillEligible = true;
          } else if (allZeroOffset && allStaticDims && shapeOk && rankOk &&
                     !allFull && !deinterleaveCandidate && staticCostOk &&
                     !bf16ReductionConsumed &&
                     dynamicTailFillEligible(allocOp) &&
                     !tailFillCompileTimeFullTile(ptr, bufTy)) {
            // [TAIL-FILL-DYN][static-unaligned] The 32B-aligned head-hole
            // hazard is handled by the 3-segment form (narrow head fill
            // [valid, alignUp) + aligned main tail), so a *static* mask whose
            // valid extent is not 32B-aligned can also defer the fill through
            // it. The head is at most K-1 elements, the main tail starts at a
            // 32B boundary, and both are disjoint from the prefix copy.
            // [NO-TAIL-GUARD] Without a main tail there is no copy||tail
            // parallelism; keep the legacy whole-buffer fill instead.
            dynamicTailFill = true;
            if (getConstantIntValue(mstate.dims.back()).has_value()) {
              // [CI-SAFE] Any static (compile-time) unaligned mask keeps the
              // legacy whole-buffer fill: the stock CI NPUIR neither claims
              // the deferred linalg.fill writers (94a85ee67 is lm4-only)
              // nor executes the unrolled single-trip head fill
              // (device-verified 12-05/07: the -8192 marker scan shows the
              // unrolled head VF writes nothing while the looped main-tail
              // VF does). The 3-segment form stays dormant until the NPUIR
              // side ships in the CI compiler.
              tailFillEligible = false;
              (void)tailFillHasNoMainTail(
                  *getConstantIntValue(mstate.dims.back()),
                  bufTy.getShape().back(),
                  bufTy.getElementType().getIntOrFloatBitWidth());
            } else {
              staticUnaligned = true;
              tailFillEligible = true;
            }
            Operation *allocDef = allocOp.getDefiningOp();
            tailFillGroup = allocDef ? nextTailFillGroup(allocDef) : -1;
          } else if (allZeroOffset && shapeOk && rankOk && !allFull &&
                     !deinterleaveCandidate && staticCostOk &&
                     !bf16ReductionConsumed &&
                     dynamicTailFillEligible(allocOp) &&
                     !tailFillCompileTimeFullTile(ptr, bufTy)) {
            // [TAIL-FILL-DYN] relax the static-dims gate: rank-1 with a
            // runtime last-dim prefix (e.g. col < n_cols) defers the fill
            // through the 3-segment dynamic form instead of falling back to
            // the whole-buffer fill guarded by scf.if.
            dynamicTailFill = true;
            tailFillEligible = true;
            Operation *allocDef = allocOp.getDefiningOp();
            tailFillGroup = allocDef ? nextTailFillGroup(allocDef) : -1;
            // [TAIL-FILL] Clamp the runtime valid extent to the padded size so
            // a malformed mask (valid > padded) can never produce an
            // out-of-bounds copy. The clamped value is the single SSA used by
            // copy / head / tail, preserving the GSS adjacency proof.
            if (auto v = mstate.dims.back().dyn_cast<Value>()) {
              if (!v.getType().isIndex())
                v = rewriter.create<arith::IndexCastOp>(
                    loc, rewriter.getIndexType(), v);
              Value paddedC = rewriter.create<arith::ConstantOp>(
                  loc,
                  rewriter.getIndexAttr(bufTy.getDimSize(bufTy.getRank() - 1)));
              mstate.dims.back() =
                  rewriter.create<arith::MinUIOp>(loc, v, paddedC).getResult();
            }
          }
        }
      }
      // Prefer the allocation's pre-existing padding (discrete-loop
      // accumulator pre-fill) over a deferred strip fill: re-filling the
      // complement of an already-filled buffer is pure overhead. Keep row
      // fills for the deinterleave consumer.
      if (tailFillEligible && !samePaddingValue(reusablePadding, scalarOther)) {
        deferredTailFillOther = scalarOther;
      } else if (mayDeinterleave ||
                 !samePaddingValue(reusablePadding, scalarOther)) {
        fillTensorWithOtherForMaskScenario(scalarOther, allocOp, mstate.dims,
                                           rewriter);
      }
    } else if (isa<RankedTensorType>(other.getType())) {
      tensorOtherBase = other;
    } else {
      return rewriter.notifyMatchFailure(
          op, "other value used in masked load produced by unsupported "
              "instruction");
    }
  }

  // To enable deinterleave optimization with mask load, mask state along last
  // dimension couldn't be split, which means `dims.back()` must be equal to
  // origin type last dimension constant size and `offsets.back()` must be 0.
  //
  // The basis is that last dimension range comparison would generate
  // unaccepted discontinuous mask.
  if (!tensorOtherBase && !deferredTailFillOther && mayDeinterleave &&
      succeeded(DeinterleaveStatusWithMaskOptimization(
          op, ptr, rewriter, mstate, allocOp, writebackDest)))
    return success();

  if (auto unrealizedCastOp = ptr.getDefiningOp<UnrealizedConversionCastOp>()) {
    // TODO : not support handle  associate with "module"
    // hint : can be handled in Linearize
    op->emitError("meeting unexpected UCC in LoadConverter!");
    return failure();
  } else {
    if (mstate.isMemrefSubviewValid(ptr, rewriter)) {
      memref::SubViewOp srcSubView = mstate.getSubview(ptr, loc, rewriter);
      memref::SubViewOp dstSubView = mstate.getSubview(allocOp, loc, rewriter);
      if (tailFillGroup >= 0) {
        dstSubView->setAttr(kTailFillGroupAttr,
                            rewriter.getI64IntegerAttr(tailFillGroup));
      }
      // [HEAD-EARLY] Static unaligned mask: emit the head from an aligned
      // base BEFORE the copy, so the NPUIR vectorizer keeps a real vector
      // store (vstsx1). The [alignDown, validVal) overlap is harmless: the
      // copy that follows overwrites it with source data.
      if (deferredTailFillOther && staticUnaligned) {
        auto headValid = mstate.dims.back();
        Value hv;
        if (isa<Attribute>(headValid)) {
          hv = rewriter.create<arith::ConstantOp>(
              loc, cast<IntegerAttr>(cast<Attribute>(headValid)));
        } else {
          hv = cast<Value>(headValid);
        }
        if (!hv.getType().isIndex())
          hv = rewriter.create<arith::IndexCastOp>(
              loc, rewriter.getIndexType(), hv);
        auto bufTy0 = mlir::cast<MemRefType>(allocOp.getType());
        const unsigned eBits =
            bufTy0.getElementType().getIntOrFloatBitWidth();
        emitStaticHeadEarly(rewriter, loc, deferredTailFillOther, allocOp, hv,
                            bufTy0.getShape().back(), eBits, tailFillGroup);
      }
      MemRefType dstSubViewType = mlir::cast<MemRefType>(dstSubView.getType());

      auto [srcStrides, srcOffset] = dstSubViewType.getStridesAndOffset();
      MemRefType castType = MemRefType::get(
          dstSubViewType.getShape(), dstSubViewType.getElementType(),
          makeStridedLinearLayoutMap(srcStrides, srcOffset,
                                     rewriter.getContext()));
      auto castOp = rewriter.create<memref::CastOp>(loc, castType, dstSubView);
      auto copyOp = rewriter.create<memref::CopyOp>(loc, srcSubView, castOp);
      propagateWasBoolToInt8Attr(op.getOperation(), copyOp.getOperation(),
                                 rewriter);
      // [TAIL-FILL] tail-only fill AFTER the copy: [0, valid) and
      // [valid, padded) are disjoint, so MTE2(copy) and V(fill) carry no
      // ordering dependency and the downstream sync solver may overlap
      // them.
      if (deferredTailFillOther) {
        if (dynamicTailFill)
          fillTailWithOtherDynamicScenario(deferredTailFillOther, allocOp,
                                           mstate.dims, rewriter,
                                           tailFillGroup, staticUnaligned);
        else
          fillTailWithOtherForMaskScenario(deferredTailFillOther, allocOp,
                                           mstate.dims, rewriter);
      }
    } else if (deferredTailFillOther) {
      // [TAIL-FILL] fallback: subview invalid => no copy will be emitted;
      // keep the legacy whole-buffer fill so semantics are unchanged.
      fillTensorWithOtherForMaskScenario(deferredTailFillOther, allocOp,
                                         mstate.dims, rewriter);
    }

    if (mayImplicitTransposeWithLastAxis &&
        allocOp.getDefiningOp<memref::AllocOp>()) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOp);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    } else if (mayImplicitTransposeWithLastAxis &&
               allocOp.getDefiningOp<memref::SubViewOp>()) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOpTmp);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    }
  }

  if (!tensorOtherBase) {
    return this->toTensorAndReplace(op, tensorType, allocOp,
                                    mayImplicitTransposeWithLastAxis, loc,
                                    rewriter);
  }

  return replaceMaskedLoadWithTensorOther(
      op, allocOp, mayImplicitTransposeWithLastAxis, rewriter);
}

// lowering tt.atomicRMW to linalg.generic
// If atomic op's return value is used by other op as it's the old value stored
// at the ptrwe will use tt.load to get it
//
// example:
// input:
//  %return_value = tt.atomic_rmw fadd, acq_rel, gpu,
//     %output_memref, %input_tensor, %mask :
//             (tensor<256x!tt.ptr<f32>>, tensor<256xf32>, tensor<256xi1>)
//                       -> tensor<256xf32>
//
// output:
//  memref.copy %output_memref, %ub_buf : memref<?xf32> to memref<?xf32>
//  %17 = bufferization.to_tensor %alloc_3 restrict writable : memref<256xf32>
//  linalg.generic
//    {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}
//    ins(%output_memref, %masked_input_memref : memref<?xf32>, memref<?xf32>)
//    outs(%subview_2 : memref<?xf32>)
//    attrs = {GenericAtomicRMW = "fadd", MemSemantic = "acq_rel",
//                                        MemSyncScope = "gpu"} {
//    ^bb0(%in: f32, %in_9: f32, %out: f32):
//      %25 = arith.addf %in, %in_9 : f32
//      linalg.yield %25 : f32
//    }
LogicalResult
AtomicRMWConverter::matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  auto ptr = adaptor.getPtr();
  auto val = op.getVal();
  auto loc = op.getLoc();
  auto mask = op.getMask();
  auto rmwOp = op.getAtomicRmwOp();
  auto resType = dyn_cast<TensorType>(op.getResult().getType());
  insertDebugNop(loc, rewriter);
  insertDebugNopForMask(mask, rewriter);

  FailureOr<Value> resolvedPtr =
      materializeMemoryPointer(op.getPtr(), ptr, pointerInfos, rewriter);
  if (failed(resolvedPtr))
    return rewriter.notifyMatchFailure(
        op, "unable to materialize the atomic RMW pointer as a memref");
  ptr = *resolvedPtr;
  auto ptrType = dyn_cast<MemRefType>(ptr.getType());
  if (!resType)
    return rewriter.notifyMatchFailure(
        op, "atomicRMWConverter: scalar will be handled by "
            "ScalarAtomicRMWCanonicalizer");
  if (!ptrType)
    return rewriter.notifyMatchFailure(
        op, "AtomicRMWOp expects a memref, not a memref of pointers");

  const std::map<RMWOp, hivm::AtomicKind> atomicKindMap = {
      {RMWOp::ADD, hivm::AtomicKind::ADD},
      {RMWOp::FADD, hivm::AtomicKind::ADD},
      {RMWOp::OR, hivm::AtomicKind::OR},
      {RMWOp::XOR, hivm::AtomicKind::XOR},
      {RMWOp::AND, hivm::AtomicKind::AND},
      {RMWOp::MIN, hivm::AtomicKind::MIN},
      {RMWOp::UMIN, hivm::AtomicKind::UMIN},
      {RMWOp::MAX, hivm::AtomicKind::MAX},
      {RMWOp::UMAX, hivm::AtomicKind::UMAX},
      {RMWOp::XCHG, hivm::AtomicKind::XCHG},
  };
  const std::map<RMWOp, hfusion::AtomicKind> hfusionAtomicKindMap = {
      {RMWOp::ADD, hfusion::AtomicKind::ADD},
      {RMWOp::FADD, hfusion::AtomicKind::ADD},
      {RMWOp::OR, hfusion::AtomicKind::OR},
      {RMWOp::XOR, hfusion::AtomicKind::XOR},
      {RMWOp::AND, hfusion::AtomicKind::AND},
      {RMWOp::MIN, hfusion::AtomicKind::MIN},
      {RMWOp::UMIN, hfusion::AtomicKind::UMIN},
      {RMWOp::MAX, hfusion::AtomicKind::MAX},
      {RMWOp::UMAX, hfusion::AtomicKind::UMAX},
      {RMWOp::XCHG, hfusion::AtomicKind::XCHG},
  };
  assert(atomicKindMap.find(rmwOp) != atomicKindMap.end());
  auto atomicKind =
      hivm::AtomicKindAttr::get(rewriter.getContext(), atomicKindMap.at(rmwOp));
  assert(hfusionAtomicKindMap.find(rmwOp) != hfusionAtomicKindMap.end());
  auto hfusionAtomicKind = hfusion::AtomicKindAttr::get(
      rewriter.getContext(), hfusionAtomicKindMap.at(rmwOp));

  auto dstMemref = ptr;
  Value inputVal = val;

  // Tensor inputs use dense local storage. Destination GM offsets and strides
  // belong to the pointer operand and must not be copied into this buffer type.
  auto getInputMemref = [&]() -> Value {
    if (isa<MemRefType>(inputVal.getType()))
      return inputVal;
    auto tensorType = cast<RankedTensorType>(inputVal.getType());
    auto inputType =
        MemRefType::get(tensorType.getShape(), tensorType.getElementType());
    if (rmwOp == RMWOp::XCHG && !compileOn91095Flag) {
      // A2/A3 dead-store elimination can erase XCHG on a direct allocation
      // because the backend op lacks read effects. Preserve the legacy view
      // boundary, with strides from the value rather than the GM pointer.
      auto layout =
          StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic,
                                 inputType.getStridesAndOffset().first);
      inputType = MemRefType::get(tensorType.getShape(),
                                  tensorType.getElementType(), layout);
    }
    return rewriter.create<bufferization::ToMemrefOp>(loc, inputType, inputVal);
  };
  auto inputMemref = getInputMemref();
  auto inputMemrefType = cast<MemRefType>(inputMemref.getType());
  auto elementType = inputMemrefType.getElementType();
  auto isHardwareSupported =
      (rmwOp == RMWOp::ADD || rmwOp == RMWOp::FADD || rmwOp == RMWOp::MAX ||
       rmwOp == RMWOp::MIN) &&
      (elementType.isF16() || elementType.isBF16() || elementType.isF32() ||
       elementType.isInteger(8) || elementType.isInteger(16) ||
       elementType.isInteger(32));

  bool isDiscreteMask = false;
  bool hasContinuousMaskSubview = false;
  bool hasUsedReturn = !op.getResult().use_empty();
  MaskState mstate;
  if (mask) {
    auto constantMask = mask.getDefiningOp<arith::ConstantOp>();
    if (constantMask && !isConstantMaskTrue(mask)) {
      rewriter.eraseOp(op);
      return success();
    }
    isDiscreteMask = mstate.parse(mask, loc, rewriter).failed();
    if (!constantMask && !isDiscreteMask) {
      // For dstMemref (store output), use subview to maintain reference to
      // original memref. For inputVal (store input), use tensor.extract_slice
      // to keep tensor semantics.
      dstMemref = mstate.getSubview(ptr, loc, rewriter);
      hasContinuousMaskSubview = true;
      if (isHardwareSupported) {
        auto inputTensorType = RankedTensorType::get(
            inputMemrefType.getShape(), inputMemrefType.getElementType());
        if (!isa<RankedTensorType>(inputVal.getType()))
          inputVal = rewriter.create<bufferization::ToTensorOp>(
              loc, inputTensorType, inputMemref, true, true);
        inputVal = mstate.getExtractSlice(inputVal, loc, rewriter);
      } else {
        inputMemref = mstate.getSubview(inputMemref, loc, rewriter);
      }
    }
  }

  bool needsReturnValueLock =
      hasUsedReturn && hasContinuousMaskSubview && isHardwareSupported;
  auto markUnordered = [&](Operation *lockOp) {
    lockOp->setAttr(hivm::SyncBlockLockUnorderedAttr::name,
                    rewriter.getUnitAttr());
  };
  Value returnValueLock;
  if (hasUsedReturn) {
    auto tensorType =
        RankedTensorType::get(ptrType.getShape(), ptrType.getElementType());
    auto alloc = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(ptrType.getShape(), ptrType.getElementType()));
    Value copySrc = ptr;
    Value copyDst = alloc;
    if (hasContinuousMaskSubview) {
      // Masked-off atomic results are undefined. Copy only the active region
      // so the old-value read and the atomic store use the same address view.
      copySrc = dstMemref;
      copyDst = mstate.getSubview(alloc, loc, rewriter);
    }
    if (needsReturnValueLock) {
      auto lockType = MemRefType::get({1}, rewriter.getI64Type());
      auto lockVar =
          rewriter.create<hivm::CreateSyncBlockLockOp>(loc, lockType, Value());
      markUnordered(lockVar);
      returnValueLock = lockVar.getResult();
      markUnordered(
          rewriter.create<hivm::SyncBlockLockOp>(loc, returnValueLock));
    }
    rewriter.create<memref::CopyOp>(loc, copySrc, copyDst);
    Value tensorToReplace = rewriter.create<bufferization::ToTensorOp>(
        loc, tensorType, alloc, true /* restrict */, true /* writable */);
    rewriter.replaceOp(op, tensorToReplace);
  }

  if (isDiscreteMask) {
    if (rmwOp != RMWOp::XCHG) {
      return op.emitError(
          "Discrete mask is only expected for XCHG; other atomics "
          "should be lowered without discrete masks");
    }
    Value memrefMask = mask;
    if (auto maskTypeT = dyn_cast<TensorType>(mask.getType())) {
      MemRefType maskTypeM =
          MemRefType::get(maskTypeT.getShape(), maskTypeT.getElementType());
      memrefMask =
          rewriter.create<bufferization::ToMemrefOp>(loc, maskTypeM, mask);
    }
    rewriter.create<hfusion::AtomicXchgOp>(op.getLoc(), TypeRange(),
                                           inputMemref, dstMemref, memrefMask);
  } else {
    if (isHardwareSupported) {
      auto storeOp = rewriter.create<hivm::StoreOp>(
          op.getLoc(), TypeRange{}, inputVal, dstMemref, atomicKind);
      if (needsReturnValueLock) {
        // The return-value copy and the atomic update must be one critical
        // section. Mark the store so HIVM does not add another lock.
        storeOp->setAttr(kAlreadySyncAttr, rewriter.getUnitAttr());
        markUnordered(
            rewriter.create<hivm::SyncBlockUnlockOp>(loc, returnValueLock));
      }
    } else if (rmwOp == RMWOp::XCHG)
      rewriter.create<hfusion::AtomicXchgOp>(op.getLoc(), TypeRange(),
                                             inputMemref, dstMemref);
    else {
      if (rmwOp == RMWOp::OR || rmwOp == RMWOp::XOR || rmwOp == RMWOp::AND) {
        if (!elementType.isSignlessIntOrIndex()) {
          return op->emitOpError()
                 << "must be signless-integer-like, but got " << elementType;
        }
      }
      // Currently, for atomic kind and element type that is not supported by
      // the hardware, we use software to simulate the computation. However,
      // decompose now happens in both HFusion and HIVM, and is not consistent
      // for 910B and 91095. Therefore, we convert to different atomic/store ops
      // for now. This should be unified and refactored later.
      if (compileOn91095Flag) {
        rewriter.create<hfusion::StoreOp>(
            op.getLoc(), TypeRange{}, ValueRange{inputMemref},
            ValueRange{dstMemref}, hfusionAtomicKind,
            ArrayRef<NamedAttribute>{});
      } else {
        rewriter.create<hfusion::AtomicRMWOp>(op.getLoc(), TypeRange(),
                                              inputMemref, dstMemref,
                                              hfusionAtomicKind);
      }
    }
  }

  if (op.getResult().use_empty()) {
    rewriter.eraseOp(op);
  }
  return success();
}

LogicalResult
AtomicCASConverter::matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  // If the result of AtomicCASOp is not used, we don't need to load the old
  // data stored at the ptr
  auto ptr = adaptor.getPtr();
  auto cmp = op.getCmp();
  auto val = op.getVal();
  auto loc = op.getLoc();

  FailureOr<Value> resolvedPtr =
      materializeMemoryPointer(op.getPtr(), ptr, pointerInfos, rewriter);
  if (failed(resolvedPtr))
    return rewriter.notifyMatchFailure(
        op, "unable to materialize the atomic CAS pointer as a memref");
  ptr = *resolvedPtr;
  auto resType = dyn_cast<TensorType>(op.getResult().getType());
  if (!resType) {
    return rewriter.notifyMatchFailure(
        op, "atomicCASConverter: scalar will be handled by "
            "ScalarAtomicCASCanonicalizer");
  }

  // 1. Simple case where no mask is used.
  auto type = dyn_cast<MemRefType>(ptr.getType());
  if (!type) {
    // Seen when implicit broadcasting is done late in a chain of
    // operations. The workaround is to broadcast the pointers early in the
    // address calculation. A proper fix is complicated, but at least we can
    // provide a better error message.
    return rewriter.notifyMatchFailure(
        op, "AtomicCASOp expects a memref, not a memref of pointers");
  }

  auto dstMemref = ptr;
  // Well, linalg structure op wouldn't support mixed tensor/buffer semantics
  // any more in latest LLVM(triton LLVM dependency has involed this), so we
  // need to convert tensor to buffer early.
  auto dstOriType = cast<MemRefType>(dstMemref.getType());
  MemRefType dstType =
      MemRefType::get(dstOriType.getShape(), dstOriType.getElementType());
  Value inputMemref =
      rewriter.create<bufferization::ToMemrefOp>(loc, dstType, val);

  Value cmpMemref =
      rewriter.create<bufferization::ToMemrefOp>(loc, dstType, cmp);

  // create element-wise map
  int64_t rank = type.getRank();
  SmallVector<AffineExpr> inputDims;
  auto context = rewriter.getContext();

  for (int i = 0; i < rank; i++) {
    inputDims.push_back(getAffineDimExpr(i, context));
  }

  SmallVector<AffineMap> indexingMaps;
  // As mask has been erased for now
  // the number of input must be 2
  // the input memref is also the output memref
  // Thus, there are a total of four inputs and outputs.
  // so here we have 4 map to create
  for (int i = 0; i < 4; i++) { // 4: 3 input and 1 output
    indexingMaps.push_back(AffineMap::get(rank, 0, inputDims, context));
  }

  if (!op.getResult().use_empty()) {
    auto tensorType =
        RankedTensorType::get(type.getShape(), type.getElementType());
    auto alloc = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(type.getShape(), type.getElementType()));

    // For the return value, don't need to care about mask for now
    // this op don't support other, so we best not fill it
    rewriter.create<memref::CopyOp>(loc, ptr, alloc);
    Value tensor = rewriter.create<bufferization::ToTensorOp>(
        loc, tensorType, alloc, true /* restrict */, true /* writable */);
    rewriter.replaceOp(op, tensor);
  }

  auto linalgOp = rewriter.create<linalg::GenericOp>(
      loc, ValueRange{dstMemref, cmpMemref, inputMemref},
      mlir::ValueRange{dstMemref}, indexingMaps,
      mlir::ConverterUtils::getNParallelLoopsAttrs(rank),
      [&](OpBuilder &nestedBuilder, Location nestedLoc, ValueRange blockArgs) {
        Value lhs = blockArgs[0];
        Value rhs = blockArgs[1];
        Value setValue = blockArgs[2];
        Value cond;
        if (mlir::isa<mlir::FloatType>(lhs.getType())) {
          cond = nestedBuilder.create<arith::CmpFOp>(
              nestedLoc, arith::CmpFPredicate::UEQ, lhs, rhs);
        } else {
          cond = nestedBuilder.create<arith::CmpIOp>(
              nestedLoc, arith::CmpIPredicate::eq, lhs, rhs);
        }
        auto ifOp = nestedBuilder.create<scf::IfOp>(
            nestedLoc, TypeRange{setValue.getType()}, cond, true);
        {
          OpBuilder::InsertionGuard guard(nestedBuilder);
          nestedBuilder.setInsertionPointToEnd(&ifOp.getThenRegion().front());
          nestedBuilder.create<scf::YieldOp>(nestedLoc, setValue);
        }
        {
          OpBuilder::InsertionGuard guard(nestedBuilder);
          nestedBuilder.setInsertionPointToEnd(&ifOp.getElseRegion().front());
          nestedBuilder.create<scf::YieldOp>(nestedLoc, lhs);
        }
        nestedBuilder.setInsertionPointToEnd(nestedBuilder.getBlock());
        nestedBuilder.create<mlir::linalg::YieldOp>(nestedLoc,
                                                    ifOp.getResult(0));
      });

  const StringRef genericAtomicRMW = "GenericAtomicRMW";
  const StringRef memSemantic = "MemSemantic";
  const StringRef memSyncScope = "MemSyncScope";
  auto attr = mlir::StringAttr::get(context, "cas");

  linalgOp->setAttr(genericAtomicRMW, attr);
  linalgOp->setAttr(memSemantic,
                    rewriter.getStringAttr(stringifyEnum(op.getSem())));
  linalgOp->setAttr(memSyncScope,
                    rewriter.getStringAttr(stringifyEnum(op.getScope())));

  linalgOp->setAttr("Software", rewriter.getUnitAttr());

  // tt.atomicRMW op has two part of feature
  // 1. load the old data at the ptr
  // 2. atomically store the data on ub to the ptr
  //    at the same time it perform the action it has been assigned
  // So we lower this op to load + atomically store
  //
  // The first part is not necessary when the returned value of atomic op
  // is not used, it will be deleted cause it's meaningless
  // Here, we preemptively determine whether it will be used
  // and decide whether it is necessary to create the load process based on
  // this assessment.
  //
  // logic of handling is copied
  if (op.getResult().use_empty()) {
    rewriter.eraseOp(op);
  }
  return success();
}

LogicalResult
ScalarStoreCanonicalizer::matchAndRewrite(triton::StoreOp op,
                                          PatternRewriter &rewriter) const {
  if (!op.getValue().getType().isIntOrIndexOrFloat()) {
    return rewriter.notifyMatchFailure(
        op, "ScalarStoreCanonicalizer handles scalar store scene!");
  }
  auto ptr = op.getPtr();
  auto mask = op.getMask();
  auto value = op.getValue();
  if (mask) {
    rewriter.replaceOpWithNewOp<scf::IfOp>(
        op, mask, [&](OpBuilder &b, Location loc) {
          b.create<triton::StoreOp>(loc, ptr, value, op.getCache(),
                                    op.getEvict());
          b.create<scf::YieldOp>(loc);
        });
    return success();
  }

  auto ptrTy = RankedTensorType::get({(int64_t)1}, ptr.getType());
  auto ptrSplat = rewriter.create<triton::SplatOp>(op.getLoc(), ptrTy, ptr);
  auto valTy = RankedTensorType::get({(int64_t)1}, value.getType());
  auto valSplat = rewriter.create<triton::SplatOp>(op.getLoc(), valTy, value);
  auto newStoreOp = rewriter.create<triton::StoreOp>(
      op.getLoc(), ptrSplat, valSplat, op.getCache(), op.getEvict());
  rewriter.replaceOp(op, newStoreOp);
  return success();
}

LogicalResult
ScalarAtomicRMWCanonicalizer::matchAndRewrite(triton::AtomicRMWOp op,
                                              PatternRewriter &rewriter) const {
  if (!op.getVal().getType().isIntOrIndexOrFloat()) {
    return rewriter.notifyMatchFailure(
        op, "ScalarAtomicRMWCanonicalizer handles scalar atomic rmw op scene!");
  }

  auto ptr = op.getPtr();
  auto ptrTy = RankedTensorType::get({(int64_t)1}, ptr.getType());
  auto ptrSplat = rewriter.create<triton::SplatOp>(op.getLoc(), ptrTy, ptr);
  auto valTy = RankedTensorType::get({(int64_t)1}, op.getVal().getType());
  auto valSplat =
      rewriter.create<triton::SplatOp>(op.getLoc(), valTy, op.getVal());
  Value maskSplat;
  if (Value mask = op.getMask()) {
    auto maskTy = RankedTensorType::get({1}, mask.getType());
    maskSplat = rewriter.create<triton::SplatOp>(op.getLoc(), maskTy, mask);
  }

  auto newAtomicOp = rewriter.create<triton::AtomicRMWOp>(
      op.getLoc(), valTy, op.getAtomicRmwOp(), ptrSplat, valSplat, maskSplat,
      op.getSem(), op.getScope());
  auto idxZero =
      rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getIndexAttr(0));
  rewriter.replaceOpWithNewOp<tensor::ExtractOp>(op, newAtomicOp,
                                                 ValueRange({idxZero}));
  return success();
}

LogicalResult
ScalarAtomicCASCanonicalizer::matchAndRewrite(triton::AtomicCASOp op,
                                              PatternRewriter &rewriter) const {
  if (!op.getVal().getType().isIntOrIndexOrFloat() &&
      !op.getCmp().getType().isIntOrIndexOrFloat()) {
    return rewriter.notifyMatchFailure(
        op, "ScalarAtomicCASCanonicalizer handles scalar atomic cas op scene!");
  }

  auto ptr = op.getPtr();
  auto ptrTy = RankedTensorType::get({(int64_t)1}, ptr.getType());
  auto ptrSplat = rewriter.create<triton::SplatOp>(op.getLoc(), ptrTy, ptr);
  auto cmpTy = RankedTensorType::get({(int64_t)1}, op.getCmp().getType());
  auto cmpSplat =
      rewriter.create<triton::SplatOp>(op.getLoc(), cmpTy, op.getCmp());
  auto valTy = RankedTensorType::get({(int64_t)1}, op.getVal().getType());
  auto valSplat =
      rewriter.create<triton::SplatOp>(op.getLoc(), valTy, op.getVal());

  auto newAtomicOp = rewriter.create<triton::AtomicCASOp>(
      op.getLoc(), valTy, ptrSplat, cmpSplat, valSplat, op.getSem(),
      op.getScope());
  auto idxZero =
      rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getIndexAttr(0));
  rewriter.replaceOpWithNewOp<tensor::ExtractOp>(op, newAtomicOp,
                                                 ValueRange({idxZero}));
  return success();
}

// The atomic max op with float input will be devided into
// two atomic max ops with integer input
// One handles the part of the tensor greater than zero
// the other deals with the part less than zero
// It will lead to maskAnalysis failure
// So here we need to revert the procedures in semantics.py
// The triton IR is like
//
// %cst_0 = arith.constant dense<0.000000e+00> : tensor<1x256xf32>
// %1 = tt.bitcast %value : tensor<1x256xf32> -> tensor<1x256xi32>
// %2 = tt.bitcast %ptr : tensor<1x256x!tt.ptr<f32>> ->
// tensor<1x256x!tt.ptr<i32>> %3 = arith.cmpf oge, %1, %cst_0 %4 = arith.cmpf
// olt, %1, %cst_0 %5 = arith.andi %8, %3 %6 = tt.atomic_rmw max, acq_rel, gpu,
// %2, %1, %5 :
//    (tensor<1x256x!tt.ptr<i32>>, tensor<1x256xi32>, tensor<1x256xi1>) ->
//    tensor<1x256xi32>
// %7 = arith.andi %8, %4
// %8 = tt.atomic_rmw umin, acq_rel, gpu, %2, %1, %7 :
//    (tensor<1x256x!tt.ptr<i32>>, tensor<1x256xi32>, tensor<1x256xi1>) ->
//    tensor<1x256xi32>
//
// it's hard to handle and meaningless complicated for our device
// so we revert it to
// %0 = tt.atomic_rmw max, acq_rel, gpu, %23, %21, %8 :
//    (tensor<1x256x!tt.ptr<f32>>, tensor<1x256xf32>, tensor<1x256xi1>) ->
//    tensor<1x256xf32>
LogicalResult
AtomicMaxMinCanonicalizer::matchAndRewrite(triton::AtomicRMWOp op,
                                           PatternRewriter &rewriter) const {
  // Revert the op to its original form
  auto ptrBitcastOp = op.getPtr().getDefiningOp<triton::BitcastOp>();
  triton::SplatOp ptrSplatOp;
  if (!ptrBitcastOp) {
    // For tensor atomics on a scalar base pointer, semantic.py emits
    //   splat(bitcast(ptr<f32> -> ptr<i32>))
    // instead of
    //   bitcast(tensor<ptr<f32>> -> tensor<ptr<i32>>).
    // Accept both forms so the expanded integer atomics can be fused before
    // discrete-mask conversion.
    ptrSplatOp = op.getPtr().getDefiningOp<triton::SplatOp>();
    if (ptrSplatOp)
      ptrBitcastOp = ptrSplatOp.getSrc().getDefiningOp<triton::BitcastOp>();
  }
  auto valueBitcastOp = op.getVal().getDefiningOp<triton::BitcastOp>();
  if (!ptrBitcastOp || !valueBitcastOp) {
    return failure();
  }

  auto eraseDeadPointerCasts = [&]() {
    if (ptrSplatOp && ptrSplatOp->use_empty())
      rewriter.eraseOp(ptrSplatOp);
    if (ptrBitcastOp->use_empty())
      rewriter.eraseOp(ptrBitcastOp);
  };

  // We only need to handle the op when the element type is float
  auto elementType = getElementTypeOrSelf(valueBitcastOp.getSrc().getType());
  if (!isa<FloatType>(elementType)) {
    return failure();
  }

  auto rmwOp = op.getAtomicRmwOp();
  // here we know that atomic UMAX/UMIN
  // is created by special logic of triton right now
  // so we can simply delete it
  if (rmwOp == triton::RMWOp::UMAX || rmwOp == triton::RMWOp::UMIN) {
    // if the return value of op is used, we can't simply erase it
    if (op.getResult().use_empty()) {
      rewriter.eraseOp(op);
      eraseDeadPointerCasts();
      return success();
    }
    return failure();
  }

  if (rmwOp != triton::RMWOp::MAX && rmwOp != triton::RMWOp::MIN) {
    return failure();
  }

  // 1. Though semantic interpreter will generate full true tensor as original
  // mask if atomicrmwOp don't have it, above float devision process will also
  // generate positive and negative comparison mask, which will cause to fold
  // true mask.
  // 2. While if atomicrmwOp has original mask, there exists andiop between
  // original mask and positive/negative comparison mask
  //
  // Here wanna extract original mask
  Value originalMask = op.getMask();
  auto createAllTrueMask = [&]() -> Value {
    Type maskType = op.getMask().getType();
    if (auto shapedMaskType = dyn_cast<ShapedType>(maskType)) {
      return rewriter.create<arith::ConstantOp>(
          op->getLoc(), DenseElementsAttr::get(shapedMaskType, true));
    }
    if (maskType.isInteger(1)) {
      return rewriter.create<arith::ConstantOp>(op->getLoc(),
                                                rewriter.getBoolAttr(true));
    }
    return {};
  };

  if (auto andOp = originalMask.getDefiningOp<arith::AndIOp>())
    // LHS is convention in semantic interpreter
    originalMask = andOp.getLhs();
  else if (auto xorOp = originalMask.getDefiningOp<arith::XOrIOp>()) {
    // Current f32 atomic_min uses !signbit as the positive mask:
    //   shrui(value_bits, 31) -> cmpi ne 0 -> xori true.
    if ((rmwOp != triton::RMWOp::MIN && rmwOp != triton::RMWOp::MAX) ||
        (!elementType.isF32() && !elementType.isF64()) ||
        !matchPattern(xorOp.getRhs(), m_One())) {
      return failure();
    }

    auto cmpOp = xorOp.getLhs().getDefiningOp<arith::CmpIOp>();
    if (!cmpOp || cmpOp.getPredicate() != arith::CmpIPredicate::ne ||
        !matchPattern(cmpOp.getRhs(), m_Zero()))
      return op->emitError("Illegal mask for atomicrmwOp of float type");

    auto shiftOp = cmpOp.getLhs().getDefiningOp<arith::ShRUIOp>();
    if (!shiftOp || shiftOp.getLhs() != valueBitcastOp.getResult())
      return op->emitError("Illegal mask for atomicrmwOp of float type");

    // Restore the implicit all-true mask.
    originalMask = createAllTrueMask();
    if (!originalMask)
      return failure();
  } else if (auto cmpOp = originalMask.getDefiningOp<arith::CmpIOp>()) {
    // Scalar floating-point atomic max/min represents !signbit as:
    //   shrui(value_bits, 31/63) -> cmpi eq 0.
    if (cmpOp.getPredicate() != arith::CmpIPredicate::eq ||
        !matchPattern(cmpOp.getRhs(), m_Zero()))
      return failure();

    auto shiftOp = cmpOp.getLhs().getDefiningOp<arith::ShRUIOp>();
    if (!shiftOp || shiftOp.getLhs() != valueBitcastOp.getResult())
      return failure();

    originalMask = createAllTrueMask();
    if (!originalMask)
      return failure();
  } else if (auto cmpOp = originalMask.getDefiningOp<arith::CmpFOp>()) {
    if (cmpOp.getPredicate() != mlir::arith::CmpFPredicate::OGE ||
        !matchPattern(cmpOp.getRhs(),
                      /*positive float zero matcher*/ m_PosZeroFloat()))
      // Here recheck frontend interpreter generation in no manual mask state
      return op->emitError("Illegal mask for atomicrmwOp of float type");
    // Restore original true mask
    originalMask = createAllTrueMask();
    if (!originalMask)
      return failure();
  } else
    return op->emitError("Illegal mask for atomicrmwOp of float type");

  Value originalPtr = ptrBitcastOp.getSrc();
  if (ptrSplatOp) {
    auto ptrTensorType = dyn_cast<RankedTensorType>(op.getPtr().getType());
    if (!ptrTensorType)
      return failure();
    auto originalPtrType = RankedTensorType::get(
        ptrTensorType.getShape(), ptrBitcastOp.getSrc().getType(),
        ptrTensorType.getEncoding());
    originalPtr = rewriter.create<triton::SplatOp>(op.getLoc(), originalPtrType,
                                                   ptrBitcastOp.getSrc());
  }

  auto originAtomicOp = rewriter.create<triton::AtomicRMWOp>(
      op.getLoc(), valueBitcastOp.getSrc().getType(), op.getAtomicRmwOp(),
      originalPtr, valueBitcastOp.getSrc(), originalMask, op.getSem(),
      op.getScope());

  // if the return value of op is used
  // we need to handle its usage
  // In semantic.py, if the atomic Max/Min with float input is used
  // It will use select + bitcast to get float value
  // so here we need to revert it too
  //
  // For example:
  // %0 = tt.atomic_rmw max, acq_rel, gpu, %gm, %input, %mask1 :
  // (tensor<32x!tt.ptr<i32>>... %1 = tt.atomic_rmw umin, acq_rel, gpu, %gm,
  // %input, %mask2 : (tensor<32x!tt.ptr<i32>>... %2 = arith.select
  // %devidedMask, %0, %1 : tensor<32xi1>, tensor<32xi32> %3 = tt.bitcast %2 :
  // tensor<32xi32> -> tensor<32xf32> tt.store %outputMemref, %3 :
  // tensor<32x!tt.ptr<f32>>
  //
  // will be revert to:
  // %0 = tt.atomic_rmw max, acq_rel, gpu, %gm, %input, %mask :
  // (tensor<32x!tt.ptr<f32>>... tt.store %outputMemref, %0 :
  // tensor<32x!tt.ptr<f32>>
  //
  if (!op.getResult().use_empty()) {
    for (OpOperand &use : op->getUses()) {
      auto selectOp = dyn_cast<arith::SelectOp>(use.getOwner());
      if (!selectOp)
        continue;

      for (OpOperand &selectUse : selectOp->getUses()) {
        if (auto bitcastOp =
                dyn_cast<triton::BitcastOp>(selectUse.getOwner())) {
          bitcastOp.getResult().replaceAllUsesWith(originAtomicOp);
        }
      }
    }
    rewriter.replaceOp(op, originAtomicOp);
  } else {
    rewriter.eraseOp(op);
  }

  // The restored atomic uses the original floating-point GM pointer. Remove
  // the expanded pointer splat/bitcast once the paired integer atomic is gone.
  eraseDeadPointerCasts();

  return success();
}

// getMemoryBoundary clips each checked axis to the tile. A unit axis thus
// contains either no element or its complete element at offset zero. Guard the
// store itself so the backend sees static storage, rather than deriving a
// buffer capacity from a dynamic 0/1 slice on Ascend950.
static LogicalResult
storeWithUnitBoundaryGuard(triton::StoreOp op, Value value, Value pointer,
                           ArrayRef<OpFoldResult> offsets,
                           ArrayRef<OpFoldResult> sizes,
                           ConversionPatternRewriter &rewriter) {
  if (!hacc::utils::isAscend910_95(op->getParentOfType<ModuleOp>()))
    return failure();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape())
    return failure();

  SmallVector<OpFoldResult> guardedSizes;
  for (auto [dim, extent] : llvm::enumerate(type.getShape())) {
    if (isConstantIntValue(offsets[dim], 0) &&
        isConstantIntValue(sizes[dim], extent))
      continue;
    if (extent != 1)
      return failure();
    guardedSizes.push_back(sizes[dim]);
  }
  if (guardedSizes.empty())
    return failure();

  Location loc = op.getLoc();
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value active;
  for (OpFoldResult size : guardedSizes) {
    Value length = getValueOrCreateConstantIndexOp(rewriter, loc, size);
    Value full = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                length, one);
    if (active)
      full = rewriter.create<arith::AndIOp>(loc, active, full);
    active = full;
  }
  auto guard = rewriter.create<scf::IfOp>(loc, active);
  {
    OpBuilder::InsertionGuard insertionGuard(rewriter);
    rewriter.setInsertionPointToStart(guard.thenBlock());
    auto store = rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, value, pointer);
    store.setWritable(true);
  }
  rewriter.eraseOp(op);
  return success();
}

LogicalResult
StoreConverter::matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {

  // triton store op basic
  auto mask = op.getMask();
  auto loc = op.getLoc();
  insertDebugNopForMask(mask, rewriter);
  auto ptr = adaptor.getPtr();
  auto val = adaptor.getValue();

  auto boundaryCheck = op.getBoundaryCheck();
  auto resolved = materializeBoundaryCheckedMemoryPointer(
      op.getPtr(), ptr, boundaryCheck, pointerInfos, rewriter);
  if (failed(resolved))
    return rewriter.notifyMatchFailure(
        op, "unable to materialize the store pointer as a memref");
  ptr = resolved->view;
  // 1. boundary size check
  if (!boundaryCheck.empty()) {
    auto boundary =
        getMemoryBoundary(op.getPtr(), boundaryCheck, resolved->clampedAxes,
                          pointerInfos, rewriter);
    if (failed(boundary))
      return rewriter.notifyMatchFailure(op, "missing block boundary facts");
    if (succeeded(storeWithUnitBoundaryGuard(op, val, ptr, boundary->tileStarts,
                                             boundary->sizes, rewriter)))
      return success();
    auto srcSlice = mlir::ConverterUtils::makeExtractSliceOp(
        val, boundary->tileStarts, boundary->sizes, loc, rewriter);
    auto dstSubview = mlir::ConverterUtils::makeSubViewOp(
        ptr, boundary->gmStarts, boundary->sizes, loc, rewriter);
    auto storeOp = rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, srcSlice, dstSubview);
    storeOp.setWritable(true);
    rewriter.eraseOp(op);
    return success();
  }

  // 2. Simple load with no mask
  if (!mask) {
    auto storeOp = rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, val, ptr);
    storeOp.setWritable(true);
    rewriter.eraseOp(op);
    return success();
  }

  // 3. Continuous masked stores.
  // Analyze the mask operand to determine at runtime the size of the data we
  // are moving.
  MaskState mstate;
  auto isContMask = mstate.parse(mask, loc, rewriter);

  if (isContMask.failed()) {
    return failure();
  }
  LLVM_DEBUG({ llvm::dbgs() << *getModuleOpFromOperation(op) << "\n"; });
  auto srcSlice = mstate.getExtractSlice(val, loc, rewriter);
  auto dstSubview = mstate.getSubview(ptr, loc, rewriter);
  auto storeOp = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, srcSlice, dstSubview);
  storeOp.setWritable(true);
  rewriter.eraseOp(op);
  return success();
}

bool ReinterpretCastStrideCanonicalizer::hasFixableZeroStride(
    memref::ReinterpretCastOp op) {
  auto staticSizes = op.getStaticSizes();
  auto staticStrides = op.getStaticStrides();
  auto dynamicStrides = op.getStrides();

  if (staticSizes.size() != staticStrides.size())
    return false;

  // now handle: size all static
  if (llvm::any_of(staticSizes, ShapedType::isDynamic))
    return false;

  unsigned dynStrideIdx = 0;
  for (unsigned i = 0; i < staticStrides.size(); ++i) {
    // now handle: dynamic stride 0 with static size 1
    if (!ShapedType::isDynamic(staticStrides[i]))
      continue;

    if (dynStrideIdx >= dynamicStrides.size())
      return false;

    Value st = dynamicStrides[dynStrideIdx];
    dynStrideIdx++;
    if (staticSizes[i] == 1 && mlir::isZero(OpFoldResult(st)))
      return true;
  }
  return false;
}

LogicalResult ReinterpretCastStrideCanonicalizer::matchAndRewrite(
    memref::ReinterpretCastOp op, PatternRewriter &rewriter) const {
  if (!hasFixableZeroStride(op))
    return failure();

  auto staticSizes = op.getStaticSizes();
  auto staticStrides = op.getStaticStrides();
  auto dynamicStrides = op.getStrides();

  SmallVector<Value> newDynamicStrides;
  newDynamicStrides.reserve(dynamicStrides.size());

  unsigned dynStrideIdx = 0;
  bool changed = false;
  Value c1 =
      rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getIndexAttr(1));

  for (unsigned i = 0, e = staticStrides.size(); i < e; ++i) {
    if (!ShapedType::isDynamic(staticStrides[i]))
      continue;

    if (dynStrideIdx >= dynamicStrides.size())
      return failure();

    Value oldStride = dynamicStrides[dynStrideIdx];
    dynStrideIdx++;
    if (staticSizes[i] == 1 && mlir::isZero(OpFoldResult(oldStride))) {
      newDynamicStrides.push_back(c1);
      changed = true;
    } else {
      newDynamicStrides.push_back(oldStride);
    }
  }

  // all dynStride should be visited, and at least one should be changed
  if (dynStrideIdx != dynamicStrides.size())
    return failure();
  if (!changed)
    return failure();

  auto newReinterpretCast = rewriter.create<memref::ReinterpretCastOp>(
      op.getLoc(), cast<MemRefType>(op.getResult().getType()), op.getSource(),
      op.getOffsets(), op.getSizes(), newDynamicStrides, op.getStaticOffsets(),
      op.getStaticSizes(), op.getStaticStrides());

  rewriter.replaceOp(op, newReinterpretCast.getResult());

  return success();
}

} // namespace LoadStoreConverter
