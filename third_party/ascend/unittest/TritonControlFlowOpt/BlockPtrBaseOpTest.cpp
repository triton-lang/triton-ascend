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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::triton;

namespace {

class BlockPtrBaseOp : public ::testing::Test {
protected:
  MLIRContext context;

  void SetUp() override {
    context.loadDialect<TritonDialect, scf::SCFDialect, arith::ArithDialect>();
    // Model the downstream operation without depending on its dialect.
    context.allowUnregisteredDialects();
  }
};

TEST_F(BlockPtrBaseOp, LoadUsesDependentBaseAndPreservesTileLayout) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    tt.func @consume(%base: !tt.ptr<f32>, %token: i32, %m: i64, %n: i64,
                     %s0: i64, %s1: i64, %i: i32, %j: i32) -> tensor<4x8xf32> {
      %scalar = "test.consume"(%base, %token)
          : (!tt.ptr<f32>, i32) -> !tt.ptr<f32>
      %ptr = tt.make_tensor_ptr %scalar, [%m, %n], [%s0, %s1], [%i, %j]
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
  // The existing scalar overload is outside the block-pointer rewrite.
  auto *scalar = consume->getOperand(0).getDefiningOp();
  ASSERT_NE(scalar, nullptr);
  ASSERT_EQ(scalar->getName().getStringRef(), "test.consume");
  EXPECT_EQ(scalar->getOperand(0), body.getArgument(0));
  EXPECT_EQ(scalar->getOperand(1), body.getArgument(1));
  EXPECT_EQ(consume->getOperand(1), body.getArgument(1));
  EXPECT_EQ(consume->getResult(0).getType(), body.getArgument(0).getType());
  EXPECT_EQ(consume->getAttr("tag"), StringAttr::get(&context, "keep"));
  EXPECT_TRUE(llvm::equal(ptr.getShape(), body.getArguments().slice(2, 2)));
  EXPECT_TRUE(llvm::equal(ptr.getStrides(), body.getArguments().slice(4, 2)));
  EXPECT_TRUE(llvm::equal(ptr.getOffsets(), body.getArguments().slice(6, 2)));
  EXPECT_EQ(ptr.getOrder(), (ArrayRef<int32_t>{1, 0}));
}

TEST_F(BlockPtrBaseOp, ConsumeUsesBranchSelectedBaseAndOffset) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    tt.func @select(%lhs: !tt.ptr<f32>, %rhs: !tt.ptr<f32>, %cond: i1,
                    %i: i32, %j: i32, %size: i64, %stride: i64,
                    %token: i32) -> tensor<8xf32> {
      %ptr = scf.if %cond -> (!tt.ptr<tensor<8xf32>>) {
        %a = tt.make_tensor_ptr %lhs, [%size], [%stride], [%i]
            {order = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
        scf.yield %a : !tt.ptr<tensor<8xf32>>
      } else {
        %b = tt.make_tensor_ptr %rhs, [%size], [%stride], [%j]
            {order = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
        scf.yield %b : !tt.ptr<tensor<8xf32>>
      }
      %ready = "test.consume"(%ptr, %token)
          : (!tt.ptr<tensor<8xf32>>, i32) -> !tt.ptr<tensor<8xf32>>
      %tile = tt.load %ready : !tt.ptr<tensor<8xf32>>
      tt.return %tile : tensor<8xf32>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      succeeded(controlflow::rewriteBlockPtrBaseOps(*module, "test.consume")));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto &body = module->lookupSymbol<FuncOp>("select").getBody().front();
  auto load = *body.getOps<LoadOp>().begin();
  auto ptr = load.getPtr().getDefiningOp<MakeTensorPtrOp>();
  ASSERT_TRUE(ptr);
  auto *consume = ptr.getBase().getDefiningOp();
  ASSERT_NE(consume, nullptr);
  ASSERT_EQ(consume->getName().getStringRef(), "test.consume");
  EXPECT_EQ(consume->getOperand(1), body.getArgument(7));
  auto base = consume->getOperand(0).getDefiningOp<IntToPtrOp>();
  ASSERT_TRUE(base);
  auto branch = base.getSrc().getDefiningOp<scf::IfOp>();
  ASSERT_TRUE(branch);
  ASSERT_EQ(branch.getNumResults(), 2u);
  EXPECT_EQ(base.getSrc(), branch.getResult(0));
  EXPECT_EQ(ptr.getOffsets().front(), branch.getResult(1));
  for (auto [index, yield] : llvm::enumerate(
           SmallVector<scf::YieldOp>{branch.thenYield(), branch.elseYield()})) {
    auto addr = yield.getOperand(0).getDefiningOp<PtrToIntOp>();
    ASSERT_TRUE(addr);
    EXPECT_EQ(addr.getSrc(), body.getArgument(index));
    EXPECT_EQ(yield.getOperand(1), body.getArgument(3 + index));
  }
}

TEST_F(BlockPtrBaseOp, LoopCarriesConsumedBaseAndAdvancedOffset) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    tt.func @loop(%base: !tt.ptr<f32>, %size: i64, %stride: i64, %offset: i32,
                  %delta: i32, %token: i32, %n: index) -> tensor<8xf32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %init = tt.make_tensor_ptr %base, [%size], [%stride], [%offset]
          {order = array<i32: 0>} : !tt.ptr<tensor<8xf32>>
      %final = scf.for %i = %c0 to %n step %c1 iter_args(%p = %init)
          -> (!tt.ptr<tensor<8xf32>>) {
        %advanced = tt.advance %p, [%delta] : !tt.ptr<tensor<8xf32>>
        %ready = "test.consume"(%advanced, %token)
            : (!tt.ptr<tensor<8xf32>>, i32) -> !tt.ptr<tensor<8xf32>>
        scf.yield %ready : !tt.ptr<tensor<8xf32>>
      }
      %tile = tt.load %final : !tt.ptr<tensor<8xf32>>
      tt.return %tile : tensor<8xf32>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      succeeded(controlflow::rewriteBlockPtrBaseOps(*module, "test.consume")));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto &body = module->lookupSymbol<FuncOp>("loop").getBody().front();
  auto loop = *body.getOps<scf::ForOp>().begin();
  ASSERT_EQ(loop.getNumResults(), 2u);
  auto initial = loop.getInitArgs()[0].getDefiningOp<PtrToIntOp>();
  ASSERT_TRUE(initial);
  EXPECT_EQ(initial.getSrc(), body.getArgument(0));
  EXPECT_EQ(loop.getInitArgs()[1], body.getArgument(3));

  auto *yield = loop.getBody()->getTerminator();
  auto ready = yield->getOperand(0).getDefiningOp<PtrToIntOp>();
  ASSERT_TRUE(ready);
  auto *consume = ready.getSrc().getDefiningOp();
  ASSERT_NE(consume, nullptr);
  ASSERT_EQ(consume->getName().getStringRef(), "test.consume");
  EXPECT_EQ(consume->getBlock(), loop.getBody());
  EXPECT_EQ(consume->getOperand(1), body.getArgument(5));
  auto base = consume->getOperand(0).getDefiningOp<IntToPtrOp>();
  ASSERT_TRUE(base);
  EXPECT_EQ(base.getSrc(), loop.getRegionIterArgs()[0]);
  auto offset = yield->getOperand(1).getDefiningOp<arith::AddIOp>();
  ASSERT_TRUE(offset);
  EXPECT_EQ(offset.getLhs(), loop.getRegionIterArgs()[1]);
  EXPECT_EQ(offset.getRhs(), body.getArgument(4));

  auto load = *body.getOps<LoadOp>().begin();
  auto ptr = load.getPtr().getDefiningOp<MakeTensorPtrOp>();
  ASSERT_TRUE(ptr);
  auto finalBase = ptr.getBase().getDefiningOp<IntToPtrOp>();
  ASSERT_TRUE(finalBase);
  EXPECT_EQ(finalBase.getSrc(), loop.getResult(0));
  EXPECT_EQ(ptr.getOffsets().front(), loop.getResult(1));
}

} // namespace
