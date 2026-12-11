/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright (c) Microsoft Corporation.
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

#ifndef TRITON_MEMORY_ACCESS_POINTER_CONVERTER_H
#define TRITON_MEMORY_ACCESS_POINTER_CONVERTER_H

#include "TritonMemoryAccess/Conversion/MemoryPointer.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace PointerConverter {
using namespace mlir;
using namespace triton;

// These predicates select only scalar !tt.ptr<T> transports. A
// tensor<...x!tt.ptr<T>> follows the separate tensor-pointer lowering.
bool hasScalarPointerResult(scf::IfOp op);
bool isScalarPointerSelect(arith::SelectOp op);

// Marks an scf.if temporarily rebuilt by IfConverter. Its scalar-pointer
// results are represented as complete i64 addresses, so only its own yields
// require the matching pointer-to-address conversion.
inline constexpr llvm::StringLiteral kScalarPointerCarrierBoundaryAttr =
    "ScalarPointerCarrierBoundary";

// Rebuild an scf.if with scalar-pointer results so the boundary carries
// complete i64 addresses and reconstructs memrefs only after the join.
// The original branch regions are moved into the new operation, preserving
// side effects and allowing the conversion driver to rewrite each scf.yield
// operand in place.
//
// Example:
//   %base = scf.if %cond -> !tt.ptr<f32> {
//     scf.yield %lhs : !tt.ptr<f32>
//   } else {
//     scf.yield %rhs : !tt.ptr<f32>
//   }
//   %ptr = tt.make_tensor_ptr %base, ...
// becomes an scf.if returning i64 plus one hivm.pointer_cast after the if.
class IfConverter : public OpConversionPattern<scf::IfOp> {
public:
  using OpConversionPattern<scf::IfOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

// Convert a scalar-pointer select into a select over complete integer addresses
// and reconstruct one memref after the selection. This handles both BlockPtr
// bases and ordinary scalar pointers without asking the backend to merge two
// memory objects.
//
// Example:
//   %base = arith.select %cond, %lhs, %rhs : !tt.ptr<f32>
//   %ptr = tt.make_tensor_ptr %base, ...
// becomes:
//   %lhs_addr = memref.extract_aligned_pointer_as_index %lhs
//   %rhs_addr = memref.extract_aligned_pointer_as_index %rhs
//   %selected_addr = arith.select %cond, %lhs_addr, %rhs_addr : i64
//   %base = hivm.pointer_cast %selected_addr : i64 to memref<?xf32>
class PointerSelectConverter : public OpConversionPattern<arith::SelectOp> {
public:
  PointerSelectConverter(const TypeConverter &converter, MLIRContext *context,
                         const MemoryPointerInfos &infos,
                         PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<arith::SelectOp>(converter, context, benefit),
        pointerInfos(infos) {}

  LogicalResult
  matchAndRewrite(arith::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  const MemoryPointerInfos &pointerInfos;
};

// Convert the yields of an IfConverter-created scf.if to its carrier result
// types. In particular, a yielded scalar pointer becomes its complete i64
// address. Yields belonging to ordinary ifs or loops are intentionally left to
// their owning conversions.
class YieldConverter : public OpConversionPattern<scf::YieldOp> {
public:
  YieldConverter(MLIRContext *context, const MemoryPointerInfos &infos,
                 PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<scf::YieldOp>(context, benefit),
        pointerInfos(infos) {}

  LogicalResult
  matchAndRewrite(scf::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  const MemoryPointerInfos &pointerInfos;
};

class BitcastCanonicalizer : public OpRewritePattern<triton::BitcastOp> {
public:
  using OpRewritePattern<triton::BitcastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(triton::BitcastOp bitcastOp,
                                PatternRewriter &rewriter) const override;
};

class PtrToIntConverter : public OpConversionPattern<triton::PtrToIntOp> {
public:
  PtrToIntConverter(MLIRContext *context, const MemoryPointerInfos &infos,
                    PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::PtrToIntOp>(context, benefit),
        pointerInfos(infos) {}

  LogicalResult
  matchAndRewrite(triton::PtrToIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  const MemoryPointerInfos &pointerInfos;
};

class IntToPtrConverter : public OpConversionPattern<triton::IntToPtrOp> {
public:
  using OpConversionPattern<triton::IntToPtrOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(triton::IntToPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

class BitcastConverter : public OpConversionPattern<triton::BitcastOp> {
public:
  BitcastConverter(MLIRContext *context, const MemoryPointerInfos &infos,
                   PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::BitcastOp>(context, benefit),
        pointerInfos(infos) {}

  LogicalResult
  matchAndRewrite(triton::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  const MemoryPointerInfos &pointerInfos;
};

} // namespace PointerConverter
#endif
