/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "TritonToLinalg/TritonOpConverter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

using namespace mlir;

TEST(SelectCanonicalizer, FailedMatchLeavesEntireModuleUnchanged) {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, func::FuncDialect,
                      triton::TritonDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @unrelated(%x: i32) {
        %shared = arith.addi %x, %x : i32
        %dead = arith.muli %shared, %shared : i32
        return
      }
      func.func @select(%flag: i1, %x: tensor<8xf32>, %y: tensor<8xf32>)
          -> (tensor<8xf32>, tensor<8xf32>) {
        %active = tt.splat %flag : i1 -> tensor<8xi1>
        %zero = arith.constant dense<0> : tensor<8xi32>
        %one = arith.constant dense<1> : tensor<8xi32>
        %bits = arith.select %active, %one, %zero : tensor<8xi1>, tensor<8xi32>
        %roundtrip = arith.cmpi ne, %bits, %zero : tensor<8xi32>
        %a = arith.andi %active, %roundtrip : tensor<8xi1>
        %empty = arith.constant dense<false> : tensor<8xi1>
        %b = arith.andi %active, %empty : tensor<8xi1>
        %r0 = arith.select %a, %x, %y : tensor<8xi1>, tensor<8xf32>
        %r1 = arith.select %b, %x, %y : tensor<8xi1>, tensor<8xf32>
        return %r0, %r1 : tensor<8xf32>, tensor<8xf32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);

  // Invoke the pattern directly so greedy DCE cannot hide a modification
  // to the other function. Both masks build bounds for the dynamic splat.
  // The first fails parsing the RHS, the second has an empty interval.
  TTOpConverters::SelectCanonicalizer pattern(&context, true);
  PatternRewriter rewriter(&context);
  auto func = module->lookupSymbol<func::FuncOp>("select");
  ASSERT_TRUE(func);
  OperationFingerPrint before(*module);
  for (Value result : func.front().getTerminator()->getOperands()) {
    auto op = result.getDefiningOp<arith::SelectOp>();
    ASSERT_TRUE(op);
    ASSERT_TRUE(triton::isSliceableSelectMask(op.getCondition()));
    rewriter.setInsertionPoint(op);
    EXPECT_TRUE(failed(pattern.matchAndRewrite(op, rewriter)));
    EXPECT_EQ(before, OperationFingerPrint(*module));
    EXPECT_TRUE(func.getArgument(0).hasOneUse());
    ASSERT_TRUE(succeeded(verify(*module)));
  }
}
