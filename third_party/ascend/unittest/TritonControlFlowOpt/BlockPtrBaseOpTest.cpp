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

#include "TritonControlFlowOpt/BlockPtrDecompose.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::triton;

namespace {

TEST(BlockPtrBaseOp, LoadUsesDependentBaseAndPreservesTileLayout) {
  MLIRContext context;
  context.loadDialect<TritonDialect>();
  // Model the downstream operation without depending on the distributed
  // dialect.
  context.allowUnregisteredDialects();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    tt.func @consume(%base: !tt.ptr<f32>, %token: i32, %m: i64, %n: i64,
                     %s0: i64, %s1: i64, %i: i32, %j: i32) -> tensor<4x8xf32> {
      %ptr = tt.make_tensor_ptr %base, [%m, %n], [%s0, %s1], [%i, %j]
          {order = array<i32: 1, 0>} : !tt.ptr<tensor<4x8xf32>>
      %ready = "test.consume"(%ptr, %token) {tag = "keep"}
          : (!tt.ptr<tensor<4x8xf32>>, i32) -> !tt.ptr<tensor<4x8xf32>>
      %tile = tt.load %ready : !tt.ptr<tensor<4x8xf32>>
      tt.return %tile : tensor<4x8xf32>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      succeeded(controlflow::rewriteBlockPtrBaseOps(*module, "test.consume")));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto func = module->lookupSymbol<FuncOp>("consume");
  auto &body = func.getBody().front();
  auto load = cast<LoadOp>(body.getTerminator()->getOperand(0).getDefiningOp());
  auto ptr = load.getPtr().getDefiningOp<MakeTensorPtrOp>();
  ASSERT_TRUE(ptr);
  auto *consume = ptr.getBase().getDefiningOp();
  ASSERT_NE(consume, nullptr);
  ASSERT_EQ(consume->getName().getStringRef(), "test.consume");
  ASSERT_EQ(consume->getNumOperands(), 2u);
  EXPECT_EQ(consume->getOperand(0), body.getArgument(0));
  EXPECT_EQ(consume->getOperand(1), body.getArgument(1));
  EXPECT_EQ(consume->getResult(0).getType(), body.getArgument(0).getType());
  EXPECT_EQ(consume->getAttr("tag"), StringAttr::get(&context, "keep"));
  EXPECT_TRUE(llvm::equal(ptr.getShape(), body.getArguments().slice(2, 2)));
  EXPECT_TRUE(llvm::equal(ptr.getStrides(), body.getArguments().slice(4, 2)));
  EXPECT_TRUE(llvm::equal(ptr.getOffsets(), body.getArguments().slice(6, 2)));
  EXPECT_EQ(ptr.getOrder(), (ArrayRef<int32_t>{1, 0}));
}

} // namespace
