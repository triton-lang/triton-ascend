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

#include "IndirectAccess.h"
#include "AccessLoops.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::memory_access {

void emitIndirectCall(Operation *op, StringRef symbol, ValueRange arguments,
                      std::optional<bool> isVolatile,
                      ConversionPatternRewriter &rewriter) {
  auto loc = op->getLoc();
  auto type =
      rewriter.getFunctionType(arguments.getTypes(), op->getResultTypes());
  auto fn = rewriter.create<func::FuncOp>(loc, symbol, type);
  fn.setPrivate();
  rewriter.setInsertionPoint(op);
  auto call = rewriter.create<func::CallOp>(loc, fn, arguments);
  if (isVolatile) {
    auto attr = rewriter.getBoolAttr(*isVolatile);
    fn->setAttr("isVolatile", attr);
    call->setAttr("isVolatile", attr);
  }
  rewriter.replaceOp(op, call.getResults());
}

template <typename Op>
LogicalResult emitIndirectTemplate(Op op, typename Op::Adaptor adaptor,
                                   const ptr::PtrInfo &info, bool isVolatile,
                                   ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value base = rewriter.getRemappedValue(info.base);
  auto type = base ? dyn_cast<MemRefType>(base.getType()) : MemRefType();
  if (!type || type.getRank() != 1)
    return failure();
  Value offsets = remapField(info.offsets.fullOffsets, loc, rewriter);
  if (!offsets)
    return failure();
  // Templates start at the aligned pointer. Account for a base view that
  // already carries a displacement, in addition to this addptr's offsets.
  if (type.getStridesAndOffset().second != 0) {
    Value off = rewriter.create<memref::ExtractStridedMetadataOp>(loc, base)
                    .getOffset();
    auto offsetType = cast<RankedTensorType>(offsets.getType());
    if (!offsetType.getElementType().isInteger(64)) {
      offsetType = offsetType.clone(rewriter.getI64Type());
      offsets = rewriter.create<arith::ExtSIOp>(loc, offsetType, offsets);
    }
    Value i64 =
        rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), off);
    Value splat = rewriter.create<triton::SplatOp>(loc, offsetType, i64);
    offsets = rewriter.create<arith::AddIOp>(loc, offsets, splat);
  }
  SmallVector<Value> args{base, offsets};
  StringRef name;
  if constexpr (std::is_same_v<Op, LoadOp>) {
    name = "triton_indirect_load";
    if (adaptor.getMask())
      args.push_back(adaptor.getMask());
    if (adaptor.getOther())
      args.push_back(adaptor.getOther());
  } else {
    name = "triton_indirect_store";
    args.push_back(adaptor.getValue());
    if (adaptor.getMask())
      args.push_back(adaptor.getMask());

    // A vector expanded with singleton dimensions is still one sequence
    // of lanes. Drop those dimensions together on offsets, values and mask
    // before handing the store to the indirect template.
    auto shape = cast<RankedTensorType>(offsets.getType()).getShape();
    if (shape.size() > 1 &&
        llvm::count_if(shape, [](int64_t n) { return n != 1; }) == 1) {
      ReassociationIndices axes;
      for (unsigned i = 0; i < shape.size(); ++i)
        axes.push_back(i);
      for (Value &arg : llvm::drop_begin(args))
        arg = rewriter.create<tensor::CollapseShapeOp>(
            loc, arg, ArrayRef<ReassociationIndices>{axes});
    }
  }
  ModuleOp module = op->template getParentOfType<ModuleOp>();
  rewriter.setInsertionPointToEnd(module.getBody());
  auto symbol = ConverterUtils::generateUniqueFuncName(module, name);
  std::optional<bool> volatileAttr;
  if constexpr (std::is_same_v<Op, LoadOp>)
    volatileAttr = isVolatile;
  emitIndirectCall(op, symbol.str(), args, volatileAttr, rewriter);
  return success();
}

template LogicalResult
emitIndirectTemplate(LoadOp, LoadOp::Adaptor, const ptr::PtrInfo &info, bool,
                     ConversionPatternRewriter &rewriter);

template LogicalResult
emitIndirectTemplate(StoreOp, StoreOp::Adaptor, const ptr::PtrInfo &info, bool,
                     ConversionPatternRewriter &rewriter);
} // namespace mlir::triton::memory_access
