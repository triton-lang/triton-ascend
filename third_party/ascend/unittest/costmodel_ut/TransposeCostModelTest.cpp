#include "AscendModel/RouteModel/Transpose/TransposeCostModel.h"
#include "AscendModel/Analysis/StagePartitioner.h"
#include "AscendModel/RouteModel/StageCostModels.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"

#include "llvm/Support/Error.h"
#include <gtest/gtest.h>

namespace {

using mlir::ascend::evaluateTransposeWorkload;
using mlir::ascend::HardwareProfile;
using mlir::ascend::LogicalStage;
using mlir::ascend::StageCostEvaluator;
using mlir::ascend::StageCostModelKind;
using mlir::ascend::StageCostTable;
using mlir::ascend::StageImplementationCost;
using mlir::ascend::StageMode;
using mlir::ascend::StagePartition;
using mlir::ascend::StageScheduleKind;
using mlir::ascend::StageWorkloadAnalysis;
using mlir::ascend::TransposePricingMode;
using mlir::ascend::TransposeWorkload;

HardwareProfile makeTransposeProfile() {
  HardwareProfile profile;
  profile.profileVersion = "transpose-ut-v1";
  profile.target = "Ascend950PR/dav-c310";
  profile.superblockUsefulFactorLimit = 4;
  profile.superblockPersistentStatePressureFreeFactor = 2;
  profile.superblockPersistentStateBytesPerCycle = 8.0;
  auto init = [](auto &mode) {
    mode.setupCycles = 10.0;
    mode.vectorWidthBits = 2048;
    mode.vectorWidth = 64;
    mode.issueWidth = 64;
    mode.operationRates["f32.add"] = {1.0, 1.0};
    mode.operationRates["convert.cast"] = {1.0, 1.0};
    mode.loadBytesPerCycle = 32.0;
    mode.storeBytesPerCycle = 16.0;
    mode.loadWarpInstructionsPerCycle = 1.0;
    mode.storeWarpInstructionsPerCycle = 1.0;
    mode.predicateOperationsPerCycle = 1.0;
    mode.reductionLaneStepsPerCycle = 1.0;
    mode.shuffleLanesPerCycle = 32.0;
    mode.prefixScanStepLatencyCycles = 2.0;
    mode.dotSetupCycles = 8.0;
    mode.dotFlopsPerCycle = 64.0;
    mode.issueOperationsPerCycle = 4.0;
    mode.spillTransactionsPerCycle = 1.0;
    mode.indirectLoadTransactionsPerCycle = 0.5;
    mode.indirectStoreTransactionsPerCycle = 0.5;
    mode.indirectDependencyLatencyCycles = 20.0;
    mode.atomicRates["default"] = {8.0, 0.0, 0.0, 1.0};
    mode.controlFlow = {2.0, 3.0, 10.0, 7.0};
  };
  init(profile.simd);
  init(profile.simt);
  profile.simt.vectorWidth = 1;
  profile.simt.vectorWidthBits = 1;
  profile.simt.issueWidth = 32;
  // Ascend950PR legacy rates for `layout.transpose`:
  // SIMD: 0.79375 vector ops/cycle (vectorWidth = 64); SIMT: 50.8 ops/cycle.
  profile.simd.operationRates["layout.transpose"] = {0.79375, 1.0};
  profile.simt.operationRates["layout.transpose"] = {50.8, 1.0};
  return profile;
}

void analyzeSingleStageFromIR(llvm::StringRef ir, mlir::MLIRContext &context,
                              mlir::OwningOpRef<mlir::ModuleOp> &mod,
                              StagePartition &partition) {
  context.allowUnregisteredDialects();
  context.getOrLoadDialect<mlir::arith::ArithDialect>();
  context.getOrLoadDialect<mlir::func::FuncDialect>();
  context.getOrLoadDialect<mlir::triton::TritonDialect>();
  mod = mlir::parseSourceString<mlir::ModuleOp>(ir, &context);
  ASSERT_TRUE(static_cast<bool>(mod));

  partition = StagePartition{};
  partition.operationOwnershipComplete = true;
  LogicalStage stage;
  stage.id = "transpose_stage";
  stage.costModelKind = StageCostModelKind::VectorIssue;
  stage.scheduleKind = StageScheduleKind::StraightLine;
  stage.iterationCount = 1;
  stage.simdLegal = true;
  stage.simtLegal = true;
  stage.legalSimtFactors = {1};
  stage.workload.paysKernelSetup = false;

  auto fn = mod->lookupSymbol<mlir::func::FuncOp>("kernel");
  ASSERT_TRUE(static_cast<bool>(fn));
  for (mlir::Operation &op : fn.getBody().front().without_terminator())
    stage.operations.push_back(&op);
  partition.stages.push_back(std::move(stage));

  llvm::Error err = StageWorkloadAnalysis().analyze(partition);
  ASSERT_FALSE(static_cast<bool>(err)) << llvm::toString(std::move(err));
}

const StageImplementationCost *findImpl(const StageCostTable &table,
                                        StageMode mode) {
  for (const StageImplementationCost &impl :
       table.stages.front().implementations)
    if (impl.implementation.mode == mode && !impl.implementation.localScope &&
        impl.implementation.superblockFactor == 1)
      return &impl;
  return nullptr;
}

TEST(TransposeCostModelTest, LogicalCountsDecoupledFromLegacyFallback) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition partition;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%a: tensor<4x128xf32>, %b: tensor<128x4xf32>,
                        %c: tensor<128x128xbf16>) {
        %t0 = tt.trans %a {order = array<i32: 1, 0>} : tensor<4x128xf32> -> tensor<128x4xf32>
        %t1 = tt.trans %b {order = array<i32: 1, 0>} : tensor<128x4xf32> -> tensor<4x128xf32>
        %t2 = tt.trans %c {order = array<i32: 1, 0>} : tensor<128x128xbf16> -> tensor<128x128xbf16>
        return
      }
    }
  )mlir",
                                                   context, mod, partition));

  const auto &work = partition.stages.front().workload;
  ASSERT_EQ(work.transposeWorkloads.size(), 3u);

  EXPECT_EQ(work.transposeWorkloads[0].inputShape,
            (std::vector<int64_t>{4, 128}));
  EXPECT_EQ(work.transposeWorkloads[0].order, (std::vector<int32_t>{1, 0}));
  EXPECT_EQ(work.transposeWorkloads[0].elementBits, 32);
  EXPECT_EQ(work.transposeWorkloads[0].logicalElements, 512);
  EXPECT_FALSE(work.transposeWorkloads[0].preservesInnermostAxis);
  EXPECT_TRUE(work.transposeWorkloads[0].hasStaticGeometry);
  EXPECT_EQ(work.transposeWorkloads[0].legacyFallbackWorkElements(), 65536);

  EXPECT_EQ(work.transposeWorkloads[1].logicalElements, 512);
  EXPECT_EQ(work.transposeWorkloads[1].legacyFallbackWorkElements(), 2048);

  EXPECT_EQ(work.transposeWorkloads[2].logicalElements, 16384);
  EXPECT_EQ(work.transposeWorkloads[2].elementBits, 16);
  EXPECT_EQ(work.transposeWorkloads[2].legacyFallbackWorkElements(), 2097152);

  // operationCounts stores true logical elements rather than logical * inner.
  auto it = work.operationCounts.find("layout.transpose");
  ASSERT_NE(it, work.operationCounts.end());
  EXPECT_DOUBLE_EQ(it->second.at(512), 2.0);
  EXPECT_DOUBLE_EQ(it->second.at(16384), 1.0);
  EXPECT_EQ(it->second.size(), 2u);
}

TEST(TransposeCostModelTest, IdentityAndEmptyTransposesProduceZeroWork) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition partition;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%a: tensor<64x32xf32>, %b: tensor<2x4x8xf16>,
                        %empty: tensor<0x32xf32>) {
        %id2 = tt.trans %a {order = array<i32: 0, 1>} : tensor<64x32xf32> -> tensor<64x32xf32>
        %id3 = tt.trans %b {order = array<i32: 0, 1, 2>} : tensor<2x4x8xf16> -> tensor<2x4x8xf16>
        %emp = tt.trans %empty {order = array<i32: 1, 0>} : tensor<0x32xf32> -> tensor<32x0xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, partition));

  const auto &work = partition.stages.front().workload;
  EXPECT_TRUE(work.transposeWorkloads.empty());
  EXPECT_EQ(work.operationCounts.find("layout.transpose"),
            work.operationCounts.end());

  auto table = StageCostEvaluator().evaluate(partition, makeTransposeProfile());
  ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
  const StageImplementationCost *simd = findImpl(*table, StageMode::SIMD);
  const StageImplementationCost *simt = findImpl(*table, StageMode::SIMT);
  ASSERT_NE(simd, nullptr);
  ASSERT_NE(simt, nullptr);
  EXPECT_DOUBLE_EQ(simd->resources.compute, 0.0);
  EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
  EXPECT_DOUBLE_EQ(simd->resources.issue, 0.0);
  EXPECT_DOUBLE_EQ(simt->resources.compute, 0.0);
  EXPECT_DOUBLE_EQ(simt->resources.transpose, 0.0);
  EXPECT_DOUBLE_EQ(simt->resources.issue, 0.0);
}

TEST(TransposeCostModelTest, ThreeDimInnermostPreservingAndDynamicShape) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition partition;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%x3d: tensor<4x8x16xf32>, %dyn: tensor<?x32xf32>) {
        %p3d = tt.trans %x3d {order = array<i32: 1, 0, 2>} : tensor<4x8x16xf32> -> tensor<8x4x16xf32>
        %pdyn = tt.trans %dyn {order = array<i32: 1, 0>} : tensor<?x32xf32> -> tensor<32x?xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, partition));

  const auto &work = partition.stages.front().workload;
  ASSERT_EQ(work.transposeWorkloads.size(), 2u);

  const TransposeWorkload &t3d = work.transposeWorkloads[0];
  EXPECT_EQ(t3d.inputShape, (std::vector<int64_t>{4, 8, 16}));
  EXPECT_EQ(t3d.order, (std::vector<int32_t>{1, 0, 2}));
  EXPECT_EQ(t3d.logicalElements, 512);
  EXPECT_TRUE(t3d.preservesInnermostAxis);
  EXPECT_TRUE(t3d.hasStaticGeometry);

  const TransposeWorkload &tdyn = work.transposeWorkloads[1];
  EXPECT_FALSE(tdyn.hasStaticGeometry);
  EXPECT_FALSE(tdyn.preservesInnermostAxis);
  EXPECT_EQ(tdyn.legacyInnermostExtent, 1);
  EXPECT_GE(tdyn.logicalElements, 1);
  EXPECT_TRUE(work.isFiniteAndNonNegative());
}

TEST(TransposeCostModelTest,
     Materialized64x32FallbackPreservesUpstream1290Cycles) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition partition;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%x: tensor<64x32xf32>) {
        %y = tt.trans %x {order = array<i32: 1, 0>} : tensor<64x32xf32> -> tensor<32x64xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, partition));

  const auto &work = partition.stages.front().workload;
  ASSERT_EQ(work.transposeWorkloads.size(), 1u);
  EXPECT_EQ(work.transposeWorkloads.front().logicalElements, 2048);
  EXPECT_EQ(work.transposeWorkloads.front().legacyFallbackWorkElements(),
            65536);

  auto table = StageCostEvaluator().evaluate(partition, makeTransposeProfile());
  ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
  const StageImplementationCost *simd = findImpl(*table, StageMode::SIMD);
  const StageImplementationCost *simt = findImpl(*table, StageMode::SIMT);
  ASSERT_NE(simd, nullptr);
  ASSERT_NE(simt, nullptr);

  constexpr double kExpectedCycles = 1024.0 / 0.79375;
  EXPECT_NEAR(simd->resources.compute, kExpectedCycles, 1e-6);
  EXPECT_NEAR(simd->resources.transpose, kExpectedCycles, 1e-6);
  EXPECT_NEAR(simt->resources.compute, kExpectedCycles, 1e-6);
  EXPECT_NEAR(simt->resources.transpose, kExpectedCycles, 1e-6);
  EXPECT_NE(
      simd->formulaEvidence.find("transpose:legacy_materialized_fallback"),
      std::string::npos);
  EXPECT_NE(
      simt->formulaEvidence.find("transpose:legacy_materialized_fallback"),
      std::string::npos);
}

TEST(TransposeCostModelTest, WorkloadSerializationAndLegacyEvaluatorContract) {
  HardwareProfile profile = makeTransposeProfile();
  TransposeWorkload tw;
  tw.inputShape = {4, 128};
  tw.order = {1, 0};
  tw.elementBits = 32;
  tw.logicalElements = 512;
  tw.legacyInnermostExtent = 128;
  tw.hasStaticGeometry = true;
  ASSERT_TRUE(tw.isValid());

  llvm::json::Object workloadJSON = tw.toJSON();
  EXPECT_EQ(workloadJSON.getInteger("logical_elements"),
            std::optional<int64_t>(512));
  EXPECT_EQ(workloadJSON.getInteger("legacy_fallback_work_elements"),
            std::optional<int64_t>(65536));
  EXPECT_EQ(workloadJSON.getInteger("element_bits"),
            std::optional<int64_t>(32));

  auto simdRes = evaluateTransposeWorkload(tw, profile.simd, StageMode::SIMD);
  EXPECT_EQ(simdRes.pricingMode,
            TransposePricingMode::LegacyMaterializedFallback);
  EXPECT_TRUE(simdRes.hasPricingRate);
  EXPECT_TRUE(simdRes.triggersGridStrideStartup);
  EXPECT_DOUBLE_EQ(simdRes.issueWorkElements, 65536.0);
  EXPECT_NEAR(simdRes.tTransposeSystemCycles, 1024.0 / 0.79375, 1e-6);
}

} // namespace
