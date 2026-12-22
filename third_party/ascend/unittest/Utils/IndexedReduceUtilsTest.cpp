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

#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "gtest/gtest.h"

using namespace mlir;

namespace {
class IndexedReduceUtilsTest : public testing::Test {
protected:
  void SetUp() override {
    context.loadDialect<arith::ArithDialect, func::FuncDialect,
                        linalg::LinalgDialect, tensor::TensorDialect,
                        triton::TritonDialect>();
    // Keep tt.reduce operands static here because upstream
    // lib/Dialect/Triton/IR/Traits.cpp::verifyTensorSize triggers signed
    // overflow on ShapedType::kDynamic. Dynamic shapes are supplied separately
    // via func.func arguments to exercise Utils helpers without verifier UB.
    module = parseSourceString<ModuleOp>(R"mlir(
      module {
        func.func @static_indexed(%v: tensor<2x4xi32>, %idx: tensor<2x4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
          %0:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
          ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
            %eq = arith.cmpi eq, %a, %b : i32
            %lt = arith.cmpi slt, %ia, %ib : i32
            %tie = arith.andi %eq, %lt : i1
            %gt = arith.cmpi sgt, %a, %b : i32
            %choose = arith.ori %gt, %tie : i1
            %ov = arith.select %choose, %a, %b : i32
            %oi = arith.select %choose, %ia, %ib : i32
            tt.reduce.return %ov, %oi : i32, i32
          }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
          return %0#0, %0#1 : tensor<4xi32>, tensor<4xi32>
        }

        func.func @static_indexed_1x1(
            %v: tensor<1x1xi32>, %idx: tensor<1x1xi32>)
            -> (tensor<1xi32>, tensor<1xi32>) {
          %0:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
          ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
            %eq = arith.cmpi eq, %a, %b : i32
            %lt = arith.cmpi slt, %ia, %ib : i32
            %tie = arith.andi %eq, %lt : i1
            %gt = arith.cmpi sgt, %a, %b : i32
            %choose = arith.ori %gt, %tie : i1
            %ov = arith.select %choose, %a, %b : i32
            %oi = arith.select %choose, %ia, %ib : i32
            tt.reduce.return %ov, %oi : i32, i32
          }) : (tensor<1x1xi32>, tensor<1x1xi32>) -> (tensor<1xi32>, tensor<1xi32>)
          return %0#0, %0#1 : tensor<1xi32>, tensor<1xi32>
        }

        func.func @fast_notie_right(%v: tensor<4xi32>, %idx: tensor<4xi32>) -> (i32, i32) {
          %0:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
          ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
            %gt = arith.cmpi sgt, %a, %b : i32
            %ov = arith.select %gt, %a, %b : i32
            %oi = arith.select %gt, %ia, %ib : i32
            tt.reduce.return %ov, %oi : i32, i32
          }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
          return %0#0, %0#1 : i32, i32
        }

        func.func @fast_notie_left(%v: tensor<4xi32>, %idx: tensor<4xi32>) -> (i32, i32) {
          %0:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
          ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
            %gt = arith.cmpi sgt, %b, %a : i32
            %ov = arith.select %gt, %b, %a : i32
            %oi = arith.select %gt, %ib, %ia : i32
            tt.reduce.return %ov, %oi : i32, i32
          }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
          return %0#0, %0#1 : i32, i32
        }

        func.func @dynamic_carriers(
            %dv: tensor<2x?xi32>, %di: tensor<2x?xi32>,
            %sv: tensor<1x1xi32>, %di_mixed: tensor<1x?xi32>) {
          return
        }
      }
    )mlir",
                                         &context);
    ASSERT_TRUE(module);
    ASSERT_TRUE(succeeded(verify(*module)));
    staticFunc = module->lookupSymbol<func::FuncOp>("static_indexed");
    static1x1Func = module->lookupSymbol<func::FuncOp>("static_indexed_1x1");
    fastRightFunc = module->lookupSymbol<func::FuncOp>("fast_notie_right");
    fastLeftFunc = module->lookupSymbol<func::FuncOp>("fast_notie_left");
    dynamicFunc = module->lookupSymbol<func::FuncOp>("dynamic_carriers");
    ASSERT_TRUE(staticFunc);
    ASSERT_TRUE(static1x1Func);
    ASSERT_TRUE(fastRightFunc);
    ASSERT_TRUE(fastLeftFunc);
    ASSERT_TRUE(dynamicFunc);
    staticReduceOp = *staticFunc.getOps<triton::ReduceOp>().begin();
    staticReduce1x1Op = *static1x1Func.getOps<triton::ReduceOp>().begin();
    fastRightReduceOp = *fastRightFunc.getOps<triton::ReduceOp>().begin();
    fastLeftReduceOp = *fastLeftFunc.getOps<triton::ReduceOp>().begin();
    ASSERT_TRUE(staticReduceOp);
    ASSERT_TRUE(staticReduce1x1Op);
    ASSERT_TRUE(fastRightReduceOp);
    ASSERT_TRUE(fastLeftReduceOp);
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  func::FuncOp staticFunc;
  func::FuncOp static1x1Func;
  func::FuncOp fastRightFunc;
  func::FuncOp fastLeftFunc;
  func::FuncOp dynamicFunc;
  triton::ReduceOp staticReduceOp;
  triton::ReduceOp staticReduce1x1Op;
  triton::ReduceOp fastRightReduceOp;
  triton::ReduceOp fastLeftReduceOp;
};

TEST_F(IndexedReduceUtilsTest, RejectsMixedStaticAndDynamicOperands) {
  Value sv = dynamicFunc.getArgument(2);
  Value diMixed = dynamicFunc.getArgument(3);
  // staticReduce1x1Op has result shape {1} matching sv's reduced shape along
  // axis 1, so only the operand-shape equality check distinguishes {sv,
  // diMixed} from the valid static control.
  EXPECT_TRUE(succeeded(validateIndexedReduceGeometry(
      staticReduce1x1Op, staticReduce1x1Op.getOperands(), 1, {1})));
  EXPECT_TRUE(failed(
      validateIndexedReduceGeometry(staticReduce1x1Op, {sv, diMixed}, 1, {1})));
  auto paramsOrErr = getReduceWithIndexParams(staticReduce1x1Op);
  ASSERT_TRUE(succeeded(paramsOrErr));
  OpBuilder builder(&context);
  EXPECT_TRUE(failed(initIndexedReduceAccumulators(
      builder, builder.getUnknownLoc(), staticReduce1x1Op, {sv, diMixed}, 1,
      {1}, *paramsOrErr)));
  EXPECT_TRUE(succeeded(validateIndexedReduceGeometry(
      staticReduceOp, staticReduceOp.getOperands(), 0, {4})));
}

TEST_F(IndexedReduceUtilsTest, NoTieBreakMatchesAccumulatorFirstOrder) {
  auto rightParams = getReduceWithIndexParams(fastRightReduceOp);
  ASSERT_TRUE(succeeded(rightParams));
  EXPECT_EQ(rightParams->withIndexType, ReduceWithIndexType::MAX);
  EXPECT_FALSE(rightParams->hasTieBreak);
  EXPECT_EQ(rightParams->tieBreakType, TieBreakType::RIGHT);

  auto leftParams = getReduceWithIndexParams(fastLeftReduceOp);
  ASSERT_TRUE(succeeded(leftParams));
  EXPECT_EQ(leftParams->withIndexType, ReduceWithIndexType::MAX);
  EXPECT_FALSE(leftParams->hasTieBreak);
  EXPECT_EQ(leftParams->tieBreakType, TieBreakType::LEFT);
}

TEST_F(IndexedReduceUtilsTest, MaterializesDynamicRetainedDimsInAccumulators) {
  Value dv = dynamicFunc.getArgument(0);
  OpBuilder builder(&context);
  Block &entry = dynamicFunc.getBody().front();
  builder.setInsertionPoint(entry.getTerminator());

  auto paramsOrErr = getReduceWithIndexParams(staticReduceOp);
  ASSERT_TRUE(succeeded(paramsOrErr));
  auto initsOrErr = createIndexedReduceInitTensors(
      builder, builder.getUnknownLoc(), dv, 0, {ShapedType::kDynamic},
      builder.getI32Type(), builder.getI32Type(), *paramsOrErr);
  ASSERT_TRUE(succeeded(initsOrErr));
  ASSERT_EQ(initsOrErr->size(), 2u);
  EXPECT_TRUE(succeeded(verify(*module)));

  unsigned dimOps = 0;
  unsigned emptyOps = 0;
  unsigned fillOps = 0;
  entry.walk([&](Operation *op) {
    if (isa<tensor::DimOp>(op))
      ++dimOps;
    else if (isa<tensor::EmptyOp>(op))
      ++emptyOps;
    else if (isa<linalg::FillOp>(op))
      ++fillOps;
  });
  EXPECT_EQ(dimOps, 1u);
  EXPECT_EQ(emptyOps, 2u);
  EXPECT_EQ(fillOps, 2u);
}

TEST_F(IndexedReduceUtilsTest, ClonesTritonReduceBodyInAccThenCurOrder) {
  OpBuilder builder(&context);
  Block &entry = staticFunc.getBody().front();
  builder.setInsertionPoint(entry.getTerminator());

  ValueRange staticOperands = staticReduceOp.getOperands();
  auto initEmpty = builder.create<tensor::EmptyOp>(
      builder.getUnknownLoc(), ArrayRef<int64_t>{4}, builder.getI32Type());
  auto linalgOp = builder.create<linalg::ReduceOp>(
      builder.getUnknownLoc(), staticOperands,
      ValueRange{initEmpty.getResult(), initEmpty.getResult()},
      SmallVector<int64_t>{0},
      [&](OpBuilder &b, Location blockLoc, ValueRange linalgInputs) {
        auto results = cloneTritonReduceBodyToLinalg(
            staticReduceOp.getBody(), linalgInputs, staticOperands.size(), b);
        b.create<linalg::YieldOp>(blockLoc, results);
      });

  Block *linalgBlock = linalgOp.getBody();
  Value inVal = linalgBlock->getArgument(0);
  Value accVal = linalgBlock->getArgument(2);
  arith::CmpIOp gtOp;
  linalgBlock->walk([&](arith::CmpIOp cmp) {
    if (cmp.getPredicate() == arith::CmpIPredicate::sgt) {
      gtOp = cmp;
    }
  });
  ASSERT_TRUE(gtOp);
  EXPECT_EQ(gtOp.getLhs(), accVal);
  EXPECT_EQ(gtOp.getRhs(), inVal);
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(IndexedReduceUtilsTest, PositionalReduceIndexGuardsBackendLowering) {
  static constexpr const char *kPositionalIR = R"mlir(
module {
  func.func @positional_r1(%v: tensor<4xi32>) -> (i32, i32) {
    %idx = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %r:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
      %gt = arith.cmpi sgt, %a, %b : i32
      %eq = arith.cmpi eq, %a, %b : i32
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eq, %lt : i1
      %ch = arith.ori %gt, %tie : i1
      %ov = arith.select %ch, %a, %b : i32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
    return %r#0, %r#1 : i32, i32
  }

  func.func @positional_r2_i64(%v: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi64>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %r64 = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %exp = tt.expand_dims %r64 {axis = 0 : i32} : tensor<4xi64> -> tensor<1x4xi64>
    %idx = tt.broadcast %exp : tensor<1x4xi64> -> tensor<2x4xi64>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %ia: i64, %b: i32, %ib: i64):
      %gt = arith.cmpi sgt, %a, %b : i32
      %eq = arith.cmpi eq, %a, %b : i32
      %lt = arith.cmpi slt, %ia, %ib : i64
      %tie = arith.andi %eq, %lt : i1
      %ch = arith.ori %gt, %tie : i1
      %ov = arith.select %ch, %a, %b : i32
      %oi = arith.select %ch, %ia, %ib : i64
      tt.reduce.return %ov, %oi : i32, i64
    }) : (tensor<2x4xi32>, tensor<2x4xi64>) -> (tensor<2xi32>, tensor<2xi64>)
    return %res#0, %res#1 : tensor<2xi32>, tensor<2xi64>
  }

  func.func @arbitrary_labels(%v: tensor<2x4xi32>, %labels: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
    %res:2 = "tt.reduce"(%v, %labels) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
      %gt = arith.cmpi sgt, %a, %b : i32
      %eq = arith.cmpi eq, %a, %b : i32
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eq, %lt : i1
      %ch = arith.ori %gt, %tie : i1
      %ov = arith.select %ch, %a, %b : i32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i32, i32
    }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xi32>, tensor<2xi32>
  }

  func.func @nonzero_start(%v: tensor<4xi32>) -> (i32, i32) {
    %idx = tt.make_range {end = 8 : i32, start = 4 : i32} : tensor<4xi32>
    %r:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
      %gt = arith.cmpi sgt, %a, %b : i32
      %ov = arith.select %gt, %a, %b : i32
      %oi = arith.select %gt, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (i32, i32)
    return %r#0, %r#1 : i32, i32
  }

  func.func @value_only_int(%v: tensor<4xi8>, %labels: tensor<4xi32>) -> i8 {
    %r:2 = "tt.reduce"(%v, %labels) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %ia: i32, %b: i8, %ib: i32):
      %gt = arith.cmpi sgt, %a, %b : i8
      %eq = arith.cmpi eq, %a, %b : i8
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eq, %lt : i1
      %ch = arith.ori %gt, %tie : i1
      %ov = arith.select %ch, %a, %b : i8
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i8, i32
    }) : (tensor<4xi8>, tensor<4xi32>) -> (i8, i32)
    return %r#0 : i8
  }

  func.func @lowered_positional_r2(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
    %empty1 = tensor.empty() : tensor<4xi32>
    %gen = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]}
        outs(%empty1 : tensor<4xi32>)
        attrs = {tt.from_make_range, tt.make_range_offset = 0 : index,
                 tt.make_range_size = 4 : index} {
    ^bb0(%out: i32):
      %idx = linalg.index 0 : index
      %i32 = arith.index_cast %idx : index to i32
      linalg.yield %i32 : i32
    } -> tensor<4xi32>
    %exp = tensor.expand_shape %gen [[0, 1]] output_shape [1, 4] : tensor<4xi32> into tensor<1x4xi32>
    %col = tensor.collapse_shape %exp [[0, 1]] : tensor<1x4xi32> into tensor<4xi32>
    %empty2 = tensor.empty() : tensor<2x4xi32>
    %bcast = linalg.broadcast ins(%col : tensor<4xi32>) outs(%empty2 : tensor<2x4xi32>) dimensions = [0]
    %res:2 = "tt.reduce"(%v, %bcast) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %gt = arith.cmpf ogt, %a, %b : f32
      %ov = arith.select %gt, %a, %b : f32
      %oi = arith.select %gt, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xf32>, tensor<2xi32>
  }
}
)mlir";

  OwningOpRef<ModuleOp> posMod =
      parseSourceString<ModuleOp>(kPositionalIR, &context);
  ASSERT_TRUE(posMod);
  auto findReduce = [&](StringRef name) -> triton::ReduceOp {
    auto fn = posMod->lookupSymbol<func::FuncOp>(name);
    EXPECT_TRUE(fn);
    triton::ReduceOp found;
    if (fn) {
      fn.walk([&](triton::ReduceOp op) { found = op; });
    }
    return found;
  };

  triton::ReduceOp r1 = findReduce("positional_r1");
  triton::ReduceOp r2 = findReduce("positional_r2_i64");
  triton::ReduceOp arb = findReduce("arbitrary_labels");
  triton::ReduceOp nz = findReduce("nonzero_start");
  triton::ReduceOp valOnly = findReduce("value_only_int");
  triton::ReduceOp loweredR2 = findReduce("lowered_positional_r2");
  ASSERT_TRUE(r1 && r2 && arb && nz && valOnly && loweredR2);

  EXPECT_TRUE(isPositionalReduceIndex(r1.getOperand(1), 0, 4));
  EXPECT_TRUE(canUsePositionalIndexedReduce(r1, 0));

  EXPECT_TRUE(isPositionalReduceIndex(r2.getOperand(1), 1, 4));
  EXPECT_FALSE(isPositionalReduceIndex(r2.getOperand(1), 0, 2));
  EXPECT_TRUE(canUsePositionalIndexedReduce(r2, 1));

  EXPECT_FALSE(isPositionalReduceIndex(arb.getOperand(1), 1, 4));
  EXPECT_FALSE(canUsePositionalIndexedReduce(arb, 1));

  EXPECT_FALSE(isPositionalReduceIndex(nz.getOperand(1), 0, 4));
  EXPECT_FALSE(canUsePositionalIndexedReduce(nz, 0));

  EXPECT_FALSE(isPositionalReduceIndex(valOnly.getOperand(1), 0, 4));
  EXPECT_TRUE(canUsePositionalIndexedReduce(valOnly, 0));

  EXPECT_TRUE(isPositionalReduceIndex(loweredR2.getOperand(1), 1, 4));
  EXPECT_FALSE(isPositionalReduceIndex(loweredR2.getOperand(1), 0, 2));
  EXPECT_TRUE(canUsePositionalIndexedReduce(loweredR2, 1));
}

TEST_F(IndexedReduceUtilsTest, BackendIndexedReduceGuardsFloatNaNPolicy) {
  static constexpr const char *kPolicyIR = R"mlir(
module {
  func.func @int_right(%v: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
      %gt = arith.cmpi sgt, %a, %b : i32
      %ov = arith.select %gt, %a, %b : i32
      %oi = arith.select %gt, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i32, i32
    }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xi32>, tensor<2xi32>
  }

  func.func @f32_nan_wins_left_r2_a1(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %c1 = arith.constant true
      %gt = arith.cmpf ogt, %a, %b : f32
      %eq = arith.cmpf oeq, %a, %b : f32
      %an = arith.cmpf une, %a, %a : f32
      %bn = arith.cmpf une, %b, %b : f32
      %nbn = arith.xori %bn, %c1 : i1
      %awn = arith.andi %an, %nbn : i1
      %mn = arith.ori %gt, %awn : i1
      %both = arith.andi %an, %bn : i1
      %eqn = arith.ori %eq, %both : i1
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eqn, %lt : i1
      %ch = arith.ori %mn, %tie : i1
      %ov = arith.select %ch, %a, %b : f32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xf32>, tensor<2xi32>
  }

  func.func @f16_nan_wins_left_r1(%v: tensor<4xf16>) -> (f16, i32) {
    %idx = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: f16, %ia: i32, %b: f16, %ib: i32):
      %c1 = arith.constant true
      %gt = arith.cmpf ogt, %a, %b : f16
      %eq = arith.cmpf oeq, %a, %b : f16
      %an = arith.cmpf une, %a, %a : f16
      %bn = arith.cmpf une, %b, %b : f16
      %nbn = arith.xori %bn, %c1 : i1
      %awn = arith.andi %an, %nbn : i1
      %mn = arith.ori %gt, %awn : i1
      %both = arith.andi %an, %bn : i1
      %eqn = arith.ori %eq, %both : i1
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eqn, %lt : i1
      %ch = arith.ori %mn, %tie : i1
      %ov = arith.select %ch, %a, %b : f16
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f16, i32
    }) : (tensor<4xf16>, tensor<4xi32>) -> (f16, i32)
    return %res#0, %res#1 : f16, i32
  }

  func.func @f32_ordered_fast(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %gt = arith.cmpf ogt, %a, %b : f32
      %ov = arith.select %gt, %a, %b : f32
      %oi = arith.select %gt, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xf32>, tensor<2xi32>
  }

  func.func @f32_ordered_left(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %eq = arith.cmpf oeq, %a, %b : f32
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eq, %lt : i1
      %gt = arith.cmpf ogt, %a, %b : f32
      %ch = arith.ori %gt, %tie : i1
      %ov = arith.select %ch, %a, %b : f32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xf32>, tensor<2xi32>
  }

  func.func @f32_nan_wins_no_tie(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %safe = arith.cmpf ogt, %a, %b : f32
      %an = arith.cmpf uno, %a, %a : f32
      %bn = arith.cmpf ord, %b, %b : f32
      %win = arith.andi %an, %bn : i1
      %ch = arith.ori %safe, %win : i1
      %ov = arith.select %ch, %a, %b : f32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xf32>, tensor<2xi32>
  }

  func.func @f32_nan_wins_right(%v: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %c1 = arith.constant true
      %gt = arith.cmpf ogt, %a, %b : f32
      %eq = arith.cmpf oeq, %a, %b : f32
      %an = arith.cmpf une, %a, %a : f32
      %bn = arith.cmpf une, %b, %b : f32
      %nbn = arith.xori %bn, %c1 : i1
      %awn = arith.andi %an, %nbn : i1
      %mn = arith.ori %gt, %awn : i1
      %both = arith.andi %an, %bn : i1
      %eqn = arith.ori %eq, %both : i1
      %igt = arith.cmpi sgt, %ia, %ib : i32
      %tie = arith.andi %eqn, %igt : i1
      %ch = arith.ori %mn, %tie : i1
      %ov = arith.select %ch, %a, %b : f32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xf32>, tensor<2xi32>
  }

  func.func @fp8_nan_wins_left(%v: tensor<2x4xf8E4M3FN>) -> (tensor<2xf8E4M3FN>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: f8E4M3FN, %ia: i32, %b: f8E4M3FN, %ib: i32):
      %c1 = arith.constant true
      %gt = arith.cmpf ogt, %a, %b : f8E4M3FN
      %eq = arith.cmpf oeq, %a, %b : f8E4M3FN
      %an = arith.cmpf une, %a, %a : f8E4M3FN
      %bn = arith.cmpf une, %b, %b : f8E4M3FN
      %nbn = arith.xori %bn, %c1 : i1
      %awn = arith.andi %an, %nbn : i1
      %mn = arith.ori %gt, %awn : i1
      %both = arith.andi %an, %bn : i1
      %eqn = arith.ori %eq, %both : i1
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eqn, %lt : i1
      %ch = arith.ori %mn, %tie : i1
      %ov = arith.select %ch, %a, %b : f8E4M3FN
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f8E4M3FN, i32
    }) : (tensor<2x4xf8E4M3FN>, tensor<2x4xi32>) -> (tensor<2xf8E4M3FN>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xf8E4M3FN>, tensor<2xi32>
  }

  func.func @f32_nan_wins_left_r2_a0(%v: tensor<4x2xf32>) -> (tensor<2xf32>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %idx = tt.broadcast %exp : tensor<4x1xi32> -> tensor<4x2xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %ia: i32, %b: f32, %ib: i32):
      %c1 = arith.constant true
      %gt = arith.cmpf ogt, %a, %b : f32
      %eq = arith.cmpf oeq, %a, %b : f32
      %an = arith.cmpf une, %a, %a : f32
      %bn = arith.cmpf une, %b, %b : f32
      %nbn = arith.xori %bn, %c1 : i1
      %awn = arith.andi %an, %nbn : i1
      %mn = arith.ori %gt, %awn : i1
      %both = arith.andi %an, %bn : i1
      %eqn = arith.ori %eq, %both : i1
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eqn, %lt : i1
      %ch = arith.ori %mn, %tie : i1
      %ov = arith.select %ch, %a, %b : f32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : f32, i32
    }) : (tensor<4x2xf32>, tensor<4x2xi32>) -> (tensor<2xf32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xf32>, tensor<2xi32>
  }
}
)mlir";

  OwningOpRef<ModuleOp> policyMod =
      parseSourceString<ModuleOp>(kPolicyIR, &context);
  ASSERT_TRUE(policyMod);
  auto checkBackendEligible = [&](StringRef name, bool expectedPositional,
                                  bool expectedBackend) {
    auto fn = policyMod->lookupSymbol<func::FuncOp>(name);
    ASSERT_TRUE(fn) << name.str();
    triton::ReduceOp found;
    fn.walk([&](triton::ReduceOp op) { found = op; });
    ASSERT_TRUE(found) << name.str();
    auto params = getReduceWithIndexParams(found);
    ASSERT_TRUE(succeeded(params)) << name.str();
    EXPECT_EQ(canUsePositionalIndexedReduce(found, found.getAxis()),
              expectedPositional)
        << name.str();
    EXPECT_EQ(canUseBackendIndexedReduce(found, found.getAxis(),
                                         found.getOperands(), *params),
              expectedBackend)
        << name.str();
  };

  checkBackendEligible("int_right", true, true);
  checkBackendEligible("f32_nan_wins_left_r2_a1", true, true);
  checkBackendEligible("f16_nan_wins_left_r1", true, true);
  checkBackendEligible("f32_ordered_fast", true, false);
  checkBackendEligible("f32_ordered_left", true, false);
  checkBackendEligible("f32_nan_wins_no_tie", true, false);
  checkBackendEligible("f32_nan_wins_right", true, false);
  checkBackendEligible("fp8_nan_wins_left", true, false);
  checkBackendEligible("f32_nan_wins_left_r2_a0", true, false);
}

TEST_F(IndexedReduceUtilsTest, BackendIndexedReduceGuardsUnsignedSource) {
  static constexpr const char *kUnsignedIR = R"mlir(
module {
  func.func @min_u64(%v: tensor<64xi64>) -> (i64, i32) {
    %idx = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %r:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: i64, %ia: i32, %b: i64, %ib: i32):
      %eq = arith.cmpi eq, %a, %b : i64
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eq, %lt : i1
      %ult = arith.cmpi ult, %a, %b : i64
      %ch = arith.ori %ult, %tie : i1
      %ov = arith.select %ch, %a, %b : i64
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i64, i32
    }) : (tensor<64xi64>, tensor<64xi32>) -> (i64, i32)
    return %r#0, %r#1 : i64, i32
  }

  func.func @max_u16(%v: tensor<64xi16>) -> (i16, i32) {
    %idx = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %r:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: i16, %ia: i32, %b: i16, %ib: i32):
      %eq = arith.cmpi eq, %a, %b : i16
      %lt = arith.cmpi slt, %ia, %ib : i32
      %tie = arith.andi %eq, %lt : i1
      %ugt = arith.cmpi ugt, %a, %b : i16
      %ch = arith.ori %ugt, %tie : i1
      %ov = arith.select %ch, %a, %b : i16
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i16, i32
    }) : (tensor<64xi16>, tensor<64xi32>) -> (i16, i32)
    return %r#0, %r#1 : i16, i32
  }

  func.func @max_u32_reordered(%v: tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %idx = tt.broadcast %exp : tensor<1x4xi32> -> tensor<2x4xi32>
    %res:2 = "tt.reduce"(%v, %idx) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
      %lt = arith.cmpi slt, %ia, %ib : i32
      %ugt = arith.cmpi ugt, %a, %b : i32
      %eq = arith.cmpi eq, %a, %b : i32
      %tie = arith.andi %eq, %lt : i1
      %ch = arith.ori %ugt, %tie : i1
      %ov = arith.select %ch, %a, %b : i32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i32, i32
    }) : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<2xi32>, tensor<2xi32>)
    return %res#0, %res#1 : tensor<2xi32>, tensor<2xi32>
  }

  func.func @max_s32_unsigned_idx(%v: tensor<64xi32>) -> (i32, i32) {
    %idx = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %r:2 = "tt.reduce"(%v, %idx) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %ia: i32, %b: i32, %ib: i32):
      %eq = arith.cmpi eq, %a, %b : i32
      %ult = arith.cmpi ult, %ia, %ib : i32
      %tie = arith.andi %eq, %ult : i1
      %sgt = arith.cmpi sgt, %a, %b : i32
      %ch = arith.ori %sgt, %tie : i1
      %ov = arith.select %ch, %a, %b : i32
      %oi = arith.select %ch, %ia, %ib : i32
      tt.reduce.return %ov, %oi : i32, i32
    }) : (tensor<64xi32>, tensor<64xi32>) -> (i32, i32)
    return %r#0, %r#1 : i32, i32
  }
}
)mlir";

  OwningOpRef<ModuleOp> mod =
      parseSourceString<ModuleOp>(kUnsignedIR, &context);
  ASSERT_TRUE(mod);
  auto checkUnsigned = [&](StringRef name, bool expectedUnsignedSrc,
                           bool expectedUnsignedIdx, bool expectedBackend) {
    auto fn = mod->lookupSymbol<func::FuncOp>(name);
    ASSERT_TRUE(fn) << name.str();
    triton::ReduceOp found;
    fn.walk([&](triton::ReduceOp op) { found = op; });
    ASSERT_TRUE(found) << name.str();
    auto params = getReduceWithIndexParams(found);
    ASSERT_TRUE(succeeded(params)) << name.str();
    EXPECT_EQ(params->isUnsignedSrc, expectedUnsignedSrc) << name.str();
    EXPECT_EQ(params->isUnsignedIdx, expectedUnsignedIdx) << name.str();
    EXPECT_TRUE(canUsePositionalIndexedReduce(found, found.getAxis()))
        << name.str();
    EXPECT_EQ(canUseBackendIndexedReduce(found, found.getAxis(),
                                         found.getOperands(), *params),
              expectedBackend)
        << name.str();
  };

  checkUnsigned("min_u64", true, false, false);
  checkUnsigned("max_u16", true, false, false);
  checkUnsigned("max_u32_reordered", true, false, false);
  checkUnsigned("max_s32_unsigned_idx", false, true, true);
}
} // namespace
