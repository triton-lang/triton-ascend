#include "AscendModel/RouteModel/Transpose/TransposeCostModel.h"
#include "AscendModel/Analysis/StagePartitioner.h"
#include "AscendModel/RouteModel/SimdSimtCostModel.h"
#include "AscendModel/RouteModel/StageCostModels.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"

#include "llvm/Support/Error.h"
#include <gtest/gtest.h>

namespace {

using mlir::ascend::analyzeSimdSimtCandidates;
using mlir::ascend::evaluateTransposeWorkload;
using mlir::ascend::HardwareProfile;
using mlir::ascend::isVerifiedSimdCubeDotRhsTarget;
using mlir::ascend::LogicalStage;
using mlir::ascend::LogicalStageCost;
using mlir::ascend::SimdSimtCostModelOptions;
using mlir::ascend::SimdSimtCostReport;
using mlir::ascend::SimtAnchorDescriptor;
using mlir::ascend::SimtAnchorKind;
using mlir::ascend::SimtAnchorPlan;
using mlir::ascend::StageCostEvaluator;
using mlir::ascend::StageCostModelKind;
using mlir::ascend::StageCostTable;
using mlir::ascend::StageImplementationCost;
using mlir::ascend::StageMode;
using mlir::ascend::StagePartition;
using mlir::ascend::StagePartitioner;
using mlir::ascend::StagePartitionerOptions;
using mlir::ascend::StageScheduleKind;
using mlir::ascend::StageWorkloadAnalysis;
using mlir::ascend::TransposePricingMode;
using mlir::ascend::TransposeWorkload;

HardwareProfile makeTransposeProfile(bool verifiedCubeDotRhsAbsorption = true) {
  HardwareProfile profile;
  profile.profileVersion = "transpose-ut-v1";
  profile.target = "Ascend950PR/dav-c310";
  profile.simdCubeDotRhsTransposeAbsorptionVerified =
      verifiedCubeDotRhsAbsorption;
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

void parseTritonModule(llvm::StringRef ir, mlir::MLIRContext &context,
                       mlir::OwningOpRef<mlir::ModuleOp> &mod) {
  context.allowUnregisteredDialects();
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::scf::SCFDialect, mlir::triton::TritonDialect>();
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
  mod = mlir::parseSourceString<mlir::ModuleOp>(ir, &context);
  ASSERT_TRUE(static_cast<bool>(mod));
}

void analyzeSingleStageFromIR(llvm::StringRef ir, mlir::MLIRContext &context,
                              mlir::OwningOpRef<mlir::ModuleOp> &mod,
                              StagePartition &partition) {
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(ir, context, mod));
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

void partitionWithLocalSimtLoop(llvm::StringRef ir, mlir::MLIRContext &context,
                                mlir::OwningOpRef<mlir::ModuleOp> &mod,
                                bool anchorLoopAsLocalSimt,
                                StagePartition &part) {
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(ir, context, mod));
  SimtAnchorPlan plan;
  StagePartitionerOptions opts;
  if (anchorLoopAsLocalSimt) {
    mlir::Operation *loopOp = nullptr;
    mod->walk([&](mlir::scf::ForOp loop) { loopOp = loop; });
    ASSERT_NE(loopOp, nullptr);
    SimtAnchorDescriptor anchor;
    anchor.operation = loopOp;
    anchor.scopeOperations.push_back(loopOp);
    anchor.scopeInsertionPoint = loopOp;
    anchor.kind = SimtAnchorKind::LoadedIndexDependentMemory;
    anchor.lowerability.mixed = true;
    anchor.materializable = true;
    plan.anchors.push_back(anchor);
    opts.scopeSuperblockMaterializable = true;
  }
  auto partOrErr = StagePartitioner().partition(*mod, plan, opts);
  ASSERT_TRUE(static_cast<bool>(partOrErr))
      << llvm::toString(partOrErr.takeError());
  part = std::move(*partOrErr);
}

const StageImplementationCost *findImpl(const StageCostTable &table,
                                        StageMode mode,
                                        llvm::StringRef stageId = "") {
  for (const LogicalStageCost &entry : table.stages) {
    if (!stageId.empty() && entry.id != stageId)
      continue;
    for (const StageImplementationCost &impl : entry.implementations)
      if (impl.implementation.mode == mode && !impl.implementation.localScope &&
          impl.implementation.superblockFactor == 1)
        return &impl;
  }
  return nullptr;
}

constexpr llvm::StringLiteral kLoopHoistedDotRhsIR = R"mlir(
  module {
    tt.func public @kernel(%pa: tensor<16x32x!tt.ptr<f16>>,
                           %pb: tensor<16x32x!tt.ptr<f16>>,
                           %po: tensor<16x16x!tt.ptr<f32>>) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c4 = arith.constant 4 : i32
      %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
      %a = tt.load %pa : tensor<16x32x!tt.ptr<f16>>
      %b = tt.load %pb : tensor<16x32x!tt.ptr<f16>>
      %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<16x32xf16> -> tensor<32x16xf16>
      scf.for %i = %c0 to %c4 step %c1 : i32 {
        %d = tt.dot %a, %bt, %cst : tensor<16x32xf16> * tensor<32x16xf16> -> tensor<16x16xf32>
        tt.store %po, %d : tensor<16x16x!tt.ptr<f32>>
      }
      tt.return
    }
  }
)mlir";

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
  for (StageMode mode : {StageMode::SIMD, StageMode::SIMT}) {
    const StageImplementationCost *impl = findImpl(*table, mode);
    ASSERT_NE(impl, nullptr);
    EXPECT_DOUBLE_EQ(impl->resources.compute, 0.0);
    EXPECT_DOUBLE_EQ(impl->resources.transpose, 0.0);
    EXPECT_DOUBLE_EQ(impl->resources.issue, 0.0);
  }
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
  constexpr double kExpectedCycles = 1024.0 / 0.79375;
  for (StageMode mode : {StageMode::SIMD, StageMode::SIMT}) {
    const StageImplementationCost *impl = findImpl(*table, mode);
    ASSERT_NE(impl, nullptr);
    EXPECT_NEAR(impl->resources.compute, kExpectedCycles, 1e-6);
    EXPECT_NEAR(impl->resources.transpose, kExpectedCycles, 1e-6);
    EXPECT_NE(
        impl->formulaEvidence.find("transpose:legacy_materialized_fallback"),
        std::string::npos);
  }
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
  EXPECT_EQ(workloadJSON.getBoolean("direct_simd_cube_dot_rhs_only"),
            std::optional<bool>(false));

  auto simdRes =
      evaluateTransposeWorkload(tw, profile.simd, StageMode::SIMD, true);
  EXPECT_EQ(simdRes.pricingMode,
            TransposePricingMode::LegacyMaterializedFallback);
  EXPECT_TRUE(simdRes.hasPricingRate);
  EXPECT_TRUE(simdRes.triggersGridStrideStartup);
  EXPECT_DOUBLE_EQ(simdRes.issueWorkElements, 65536.0);
  EXPECT_NEAR(simdRes.tTransposeSystemCycles, 1024.0 / 0.79375, 1e-6);
}

TEST(TransposeCostModelTest, SimdCubeAbsorbsVerifiedDotRhsAndRejectsSimt) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> transMod, ctrlMod;
  StagePartition transPart, ctrlPart;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%q: tensor<16x128xbf16>, %k: tensor<128x128xbf16>,
                        %acc: tensor<16x128xf32>) {
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<128x128xbf16> -> tensor<128x128xbf16>
        %out = tt.dot %q, %kt, %acc : tensor<16x128xbf16> * tensor<128x128xbf16> -> tensor<16x128xf32>
        return
      }
    }
  )mlir",
                                                   context, transMod,
                                                   transPart));
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%q: tensor<16x128xbf16>, %kt: tensor<128x128xbf16>,
                        %acc: tensor<16x128xf32>) {
        %out = tt.dot %q, %kt, %acc : tensor<16x128xbf16> * tensor<128x128xbf16> -> tensor<16x128xf32>
        return
      }
    }
  )mlir",
                                                   context, ctrlMod, ctrlPart));

  const auto &transWork = transPart.stages.front().workload;
  ASSERT_EQ(transWork.transposeWorkloads.size(), 1u);
  EXPECT_EQ(transWork.transposeWorkloads.front().logicalElements, 16384);
  EXPECT_TRUE(transWork.transposeWorkloads.front().directSimdCubeDotRhsOnly);

  HardwareProfile profile = makeTransposeProfile();
  auto transTable = StageCostEvaluator().evaluate(transPart, profile);
  auto ctrlTable = StageCostEvaluator().evaluate(ctrlPart, profile);
  ASSERT_TRUE(static_cast<bool>(transTable))
      << llvm::toString(transTable.takeError());
  ASSERT_TRUE(static_cast<bool>(ctrlTable))
      << llvm::toString(ctrlTable.takeError());

  const StageImplementationCost *transSimd =
      findImpl(*transTable, StageMode::SIMD);
  const StageImplementationCost *ctrlSimd =
      findImpl(*ctrlTable, StageMode::SIMD);
  const StageImplementationCost *transSimt =
      findImpl(*transTable, StageMode::SIMT);
  const StageImplementationCost *ctrlSimt =
      findImpl(*ctrlTable, StageMode::SIMT);
  ASSERT_NE(transSimd, nullptr);
  ASSERT_NE(ctrlSimd, nullptr);
  ASSERT_NE(transSimt, nullptr);
  ASSERT_NE(ctrlSimt, nullptr);

  EXPECT_DOUBLE_EQ(transSimd->resources.transpose, 0.0);
  EXPECT_DOUBLE_EQ(transSimd->resources.compute, ctrlSimd->resources.compute);
  EXPECT_DOUBLE_EQ(transSimd->resources.issue, ctrlSimd->resources.issue);
  EXPECT_DOUBLE_EQ(transSimd->resources.dot, ctrlSimd->resources.dot);
  EXPECT_GT(transSimd->resources.dot, 0.0);
  EXPECT_NE(transSimd->formulaEvidence.find("transpose:cube_dot_rhs_absorbed"),
            std::string::npos);

  EXPECT_GT(transSimt->resources.transpose, 0.0);
  EXPECT_GT(transSimt->resources.compute, ctrlSimt->resources.compute);
  EXPECT_GT(transSimt->resources.issue, ctrlSimt->resources.issue);
  EXPECT_NE(
      transSimt->formulaEvidence.find("transpose:legacy_materialized_fallback"),
      std::string::npos);
}

TEST(TransposeCostModelTest,
     InputSourceReusedStillAllowsSimdCubeDotRhsAbsorption) {
  // Original input `%k` is reused by a second dot, while `%kt` feeds only the
  // first dot's RHS.
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition partition;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%q: tensor<16x512xbf16>, %p: tensor<16x16xbf16>,
                        %k: tensor<16x512xbf16>, %acc0: tensor<16x16xf32>,
                        %acc1: tensor<16x512xf32>) {
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<16x512xbf16> -> tensor<512x16xbf16>
        %s = tt.dot %q, %kt, %acc0 : tensor<16x512xbf16> * tensor<512x16xbf16> -> tensor<16x16xf32>
        %o = tt.dot %p, %k, %acc1 : tensor<16x16xbf16> * tensor<16x512xbf16> -> tensor<16x512xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, partition));

  const auto &work = partition.stages.front().workload;
  ASSERT_EQ(work.transposeWorkloads.size(), 1u);
  EXPECT_EQ(work.transposeWorkloads.front().logicalElements, 8192);
  EXPECT_TRUE(work.transposeWorkloads.front().directSimdCubeDotRhsOnly);

  auto table = StageCostEvaluator().evaluate(partition, makeTransposeProfile());
  ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
  const StageImplementationCost *simd = findImpl(*table, StageMode::SIMD);
  const StageImplementationCost *simt = findImpl(*table, StageMode::SIMT);
  ASSERT_NE(simd, nullptr);
  ASSERT_NE(simt, nullptr);
  EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
  EXPECT_GT(simt->resources.transpose, 0.0);
}

TEST(TransposeCostModelTest, NegativeGuardrailsRejectUnsafeAbsorption) {
  auto checkRefused = [](llvm::StringRef label, llvm::StringRef ir) {
    SCOPED_TRACE(label.str());
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition partition;
    ASSERT_NO_FATAL_FAILURE(
        analyzeSingleStageFromIR(ir, context, mod, partition));
    const auto &work = partition.stages.front().workload;
    ASSERT_EQ(work.transposeWorkloads.size(), 1u);
    EXPECT_FALSE(work.transposeWorkloads.front().directSimdCubeDotRhsOnly);

    auto table =
        StageCostEvaluator().evaluate(partition, makeTransposeProfile());
    ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
    const StageImplementationCost *simd = findImpl(*table, StageMode::SIMD);
    const StageImplementationCost *simt = findImpl(*table, StageMode::SIMT);
    ASSERT_NE(simd, nullptr);
    ASSERT_NE(simt, nullptr);
    EXPECT_GT(simd->resources.transpose, 0.0);
    EXPECT_GT(simt->resources.transpose, 0.0);
    EXPECT_NE(
        simd->formulaEvidence.find("transpose:legacy_materialized_fallback"),
        std::string::npos);
  };

  checkRefused("dot_and_store_multi_consumer", R"mlir(
    module {
      func.func @kernel(%q: tensor<16x128xbf16>, %k: tensor<128x128xbf16>,
                        %acc: tensor<16x128xf32>, %ptr: tensor<128x128x!tt.ptr<bf16>>) {
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<128x128xbf16> -> tensor<128x128xbf16>
        %out = tt.dot %q, %kt, %acc : tensor<16x128xbf16> * tensor<128x128xbf16> -> tensor<16x128xf32>
        tt.store %ptr, %kt : tensor<128x128x!tt.ptr<bf16>>
        return
      }
    }
  )mlir");

  checkRefused("intermediate_cast_chain", R"mlir(
    module {
      func.func @kernel(%q: tensor<16x128xf16>, %k: tensor<128x128xf32>,
                        %acc: tensor<16x128xf32>) {
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<128x128xf32> -> tensor<128x128xf32>
        %kc = arith.truncf %kt : tensor<128x128xf32> to tensor<128x128xf16>
        %out = tt.dot %q, %kc, %acc : tensor<16x128xf16> * tensor<128x128xf16> -> tensor<16x128xf32>
        return
      }
    }
  )mlir");

  checkRefused("intermediate_pointwise_chain", R"mlir(
    module {
      func.func @kernel(%q: tensor<16x128xf16>, %k: tensor<128x128xf16>,
                        %bias: tensor<128x128xf16>, %acc: tensor<16x128xf32>) {
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<128x128xf16> -> tensor<128x128xf16>
        %ka = arith.addf %kt, %bias : tensor<128x128xf16>
        %out = tt.dot %q, %ka, %acc : tensor<16x128xf16> * tensor<128x128xf16> -> tensor<16x128xf32>
        return
      }
    }
  )mlir");

  checkRefused("unverified_lhs_dot_operand", R"mlir(
    module {
      func.func @kernel(%q: tensor<128x16xbf16>, %k: tensor<128x128xbf16>,
                        %acc: tensor<16x128xf32>) {
        %qt = tt.trans %q {order = array<i32: 1, 0>} : tensor<128x16xbf16> -> tensor<16x128xbf16>
        %out = tt.dot %qt, %k, %acc : tensor<16x128xbf16> * tensor<128x128xbf16> -> tensor<16x128xf32>
        return
      }
    }
  )mlir");

  checkRefused("materialized_non_dot_consumer", R"mlir(
    module {
      func.func @kernel(%x: tensor<4x128xf32>) {
        %xt = tt.trans %x {order = array<i32: 1, 0>} : tensor<4x128xf32> -> tensor<128x4xf32>
        %y = arith.truncf %xt : tensor<128x4xf32> to tensor<128x4xf16>
        return
      }
    }
  )mlir");

  checkRefused("unverified_fp32_dot_rhs", R"mlir(
    module {
      func.func @kernel(%q: tensor<16x64xf32>, %k: tensor<64x64xf32>,
                        %acc: tensor<16x64xf32>) {
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<64x64xf32> -> tensor<64x64xf32>
        %out = tt.dot %q, %kt, %acc : tensor<16x64xf32> * tensor<64x64xf32> -> tensor<16x64xf32>
        return
      }
    }
  )mlir");

  checkRefused("unverified_dot_scaled_rhs", R"mlir(
    module {
      func.func @kernel(%q: tensor<16x64xbf16>, %k: tensor<64x64xbf16>,
                        %acc: tensor<16x64xf32>) {
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<64x64xbf16> -> tensor<64x64xbf16>
        %out = tt.dot_scaled %q, %kt, %acc lhs = bf16 rhs = bf16 {fastMath = false} : tensor<16x64xbf16> * tensor<64x64xbf16> -> tensor<16x64xf32>
        return
      }
    }
  )mlir");
}

TEST(TransposeCostModelTest, UnknownOrNon950PrTargetRefusesCubeAbsorption) {
  EXPECT_TRUE(isVerifiedSimdCubeDotRhsTarget("Ascend950PR_9579"));
  for (llvm::StringRef target :
       {"", "Ascend950PR/dav-c310", "Ascend950PR", "Ascend950PR_unknown",
        "Ascend950PR_9589", "Ascend910_95", "Ascend910_9589", "dav-c310",
        "Ascend950DT", "Ascend950DT_9582", "Ascend910B3", "test"})
    EXPECT_FALSE(isVerifiedSimdCubeDotRhsTarget(target)) << target.str();

  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition partition;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%q: tensor<16x32xf16>, %k: tensor<32x32xf16>,
                        %acc: tensor<16x32xf32>) {
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
        %out = tt.dot %q, %kt, %acc : tensor<16x32xf16> * tensor<32x32xf16> -> tensor<16x32xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, partition));
  ASSERT_EQ(partition.stages.front().workload.transposeWorkloads.size(), 1u);
  EXPECT_TRUE(partition.stages.front()
                  .workload.transposeWorkloads.front()
                  .directSimdCubeDotRhsOnly);

  for (llvm::StringRef profileTarget : {"Ascend950PR/dav-c310", "Ascend950DT",
                                        "Ascend910B3", "unknown_target"}) {
    SCOPED_TRACE(profileTarget.str());
    HardwareProfile profile =
        makeTransposeProfile(/*verifiedCubeDotRhsAbsorption=*/false);
    profile.target = profileTarget.str();
    auto table = StageCostEvaluator().evaluate(partition, profile);
    ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
    const StageImplementationCost *simd = findImpl(*table, StageMode::SIMD);
    ASSERT_NE(simd, nullptr);
    EXPECT_GT(simd->resources.transpose, 0.0);
    EXPECT_NE(
        simd->formulaEvidence.find("transpose:legacy_materialized_fallback"),
        std::string::npos);
    EXPECT_EQ(simd->formulaEvidence.find("transpose:cube_dot_rhs_absorbed"),
              std::string::npos);
  }
}

TEST(TransposeCostModelTest, LoopHoistedDotRhsAbsorbedOnSimdAndGuardedOnSimt) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(
      partitionWithLocalSimtLoop(kLoopHoistedDotRhsIR, context, mod,
                                 /*anchorLoopAsLocalSimt=*/false, part));

  const LogicalStage *txStage = nullptr;
  for (const LogicalStage &st : part.stages)
    if (!st.workload.transposeWorkloads.empty())
      txStage = &st;
  ASSERT_NE(txStage, nullptr);
  ASSERT_EQ(txStage->workload.transposeWorkloads.size(), 1u);
  EXPECT_EQ(txStage->workload.transposeWorkloads.front().logicalElements, 512);
  EXPECT_TRUE(
      txStage->workload.transposeWorkloads.front().directSimdCubeDotRhsOnly);

  auto table = StageCostEvaluator().evaluate(part, makeTransposeProfile());
  ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
  const StageImplementationCost *simd =
      findImpl(*table, StageMode::SIMD, txStage->id);
  const StageImplementationCost *simt =
      findImpl(*table, StageMode::SIMT, txStage->id);
  ASSERT_NE(simd, nullptr);
  ASSERT_NE(simt, nullptr);
  EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
  EXPECT_NE(simd->formulaEvidence.find("transpose:cube_dot_rhs_absorbed"),
            std::string::npos);
  EXPECT_GT(simt->resources.transpose, 0.0);
  EXPECT_NE(
      simt->formulaEvidence.find("transpose:legacy_materialized_fallback"),
      std::string::npos);
}

TEST(TransposeCostModelTest,
     CrossStageLocalSimtConsumerDisablesCubeAbsorption) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(
      partitionWithLocalSimtLoop(kLoopHoistedDotRhsIR, context, mod,
                                 /*anchorLoopAsLocalSimt=*/true, part));

  const LogicalStage *txStage = nullptr;
  const LogicalStage *dotStage = nullptr;
  for (const LogicalStage &st : part.stages) {
    if (!st.workload.transposeWorkloads.empty())
      txStage = &st;
    if (st.features.hasDot)
      dotStage = &st;
  }
  ASSERT_NE(txStage, nullptr);
  ASSERT_NE(dotStage, nullptr);
  EXPECT_TRUE(dotStage->localSimtMaterializable);
  ASSERT_EQ(txStage->workload.transposeWorkloads.size(), 1u);
  EXPECT_FALSE(
      txStage->workload.transposeWorkloads.front().directSimdCubeDotRhsOnly);
}

TEST(TransposeCostModelTest,
     CrossStageGuardOnlyDisablesUnsafeTransposeInSameStage) {
  // Two identical-shape 16x32 f16 transposes in the same prologue Stage:
  // `%bt_safe` feeds a SIMD-legal non-local-SIMT loop `tt.dot`, while
  // `%bt_unsafe` feeds the second loop anchored as local-SIMT-materializable.
  // Only `%bt_unsafe` must fall back; `%bt_safe` must remain absorbed.
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(partitionWithLocalSimtLoop(R"mlir(
    module {
      tt.func public @kernel(%pa: tensor<16x32x!tt.ptr<f16>>,
                             %pb0: tensor<16x32x!tt.ptr<f16>>,
                             %pb1: tensor<16x32x!tt.ptr<f16>>,
                             %po0: tensor<16x16x!tt.ptr<f32>>,
                             %po1: tensor<16x16x!tt.ptr<f32>>) {
        %c0 = arith.constant 0 : i32
        %c1 = arith.constant 1 : i32
        %c4 = arith.constant 4 : i32
        %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
        %a = tt.load %pa : tensor<16x32x!tt.ptr<f16>>
        %b0 = tt.load %pb0 : tensor<16x32x!tt.ptr<f16>>
        %b1 = tt.load %pb1 : tensor<16x32x!tt.ptr<f16>>
        %bt_safe = tt.trans %b0 {order = array<i32: 1, 0>} : tensor<16x32xf16> -> tensor<32x16xf16>
        %bt_unsafe = tt.trans %b1 {order = array<i32: 1, 0>} : tensor<16x32xf16> -> tensor<32x16xf16>
        scf.for %i = %c0 to %c4 step %c1 : i32 {
          %d0 = tt.dot %a, %bt_safe, %cst : tensor<16x32xf16> * tensor<32x16xf16> -> tensor<16x16xf32>
          tt.store %po0, %d0 : tensor<16x16x!tt.ptr<f32>>
        }
        scf.for %j = %c0 to %c4 step %c1 : i32 {
          %d1 = tt.dot %a, %bt_unsafe, %cst : tensor<16x32xf16> * tensor<32x16xf16> -> tensor<16x16xf32>
          tt.store %po1, %d1 : tensor<16x16x!tt.ptr<f32>>
        }
        tt.return
      }
    }
  )mlir",
                                                     context, mod,
                                                     /*anchorLoopAsLocalSimt=*/
                                                     true, part));

  const LogicalStage *txStage = nullptr;
  int safeDotStages = 0;
  int localSimtDotStages = 0;
  for (const LogicalStage &st : part.stages) {
    if (!st.workload.transposeWorkloads.empty())
      txStage = &st;
    if (st.features.hasDot) {
      if (st.localSimtMaterializable)
        ++localSimtDotStages;
      else
        ++safeDotStages;
    }
  }
  ASSERT_NE(txStage, nullptr);
  EXPECT_EQ(safeDotStages, 1);
  EXPECT_EQ(localSimtDotStages, 1);
  ASSERT_EQ(txStage->workload.transposeWorkloads.size(), 2u);
  int absorbedCount = 0;
  int fallbackCount = 0;
  for (const TransposeWorkload &tw : txStage->workload.transposeWorkloads) {
    EXPECT_EQ(tw.logicalElements, 512);
    if (tw.directSimdCubeDotRhsOnly)
      ++absorbedCount;
    else
      ++fallbackCount;
  }
  EXPECT_EQ(absorbedCount, 1);
  EXPECT_EQ(fallbackCount, 1);
}

TEST(TransposeCostModelTest, CrossStageGuardClearsReductionExternalWorkload) {
  // Stage containing both an ordinary `tt.reduce` and a cross-stage
  // `tt.trans` feeding a local-SIMT loop `tt.dot`: both `stage.workload` and
  // `stage.reductionExternalWorkload` must clear `directSimdCubeDotRhsOnly`.
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(partitionWithLocalSimtLoop(R"mlir(
    module {
      tt.func public @kernel(%pa: tensor<16x32x!tt.ptr<f16>>,
                             %pb: tensor<16x32x!tt.ptr<f16>>,
                             %px: tensor<16x32x!tt.ptr<f32>>,
                             %pr: tensor<16x!tt.ptr<f32>>,
                             %po: tensor<16x16x!tt.ptr<f32>>) {
        %c0 = arith.constant 0 : i32
        %c1 = arith.constant 1 : i32
        %c4 = arith.constant 4 : i32
        %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
        %a = tt.load %pa : tensor<16x32x!tt.ptr<f16>>
        %b = tt.load %pb : tensor<16x32x!tt.ptr<f16>>
        %x = tt.load %px : tensor<16x32x!tt.ptr<f32>>
        %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
        ^bb0(%lhs: f32, %rhs: f32):
          %sum = arith.addf %lhs, %rhs : f32
          tt.reduce.return %sum : f32
        }) : (tensor<16x32xf32>) -> tensor<16xf32>
        tt.store %pr, %r : tensor<16x!tt.ptr<f32>>
        %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<16x32xf16> -> tensor<32x16xf16>
        scf.for %i = %c0 to %c4 step %c1 : i32 {
          %d = tt.dot %a, %bt, %cst : tensor<16x32xf16> * tensor<32x16xf16> -> tensor<16x16xf32>
          tt.store %po, %d : tensor<16x16x!tt.ptr<f32>>
        }
        tt.return
      }
    }
  )mlir",
                                                     context, mod,
                                                     /*anchorLoopAsLocalSimt=*/
                                                     true, part));

  const LogicalStage *txStage = nullptr;
  for (const LogicalStage &st : part.stages)
    if (!st.workload.transposeWorkloads.empty())
      txStage = &st;
  ASSERT_NE(txStage, nullptr);
  ASSERT_EQ(txStage->workload.transposeWorkloads.size(), 1u);
  EXPECT_FALSE(
      txStage->workload.transposeWorkloads.front().directSimdCubeDotRhsOnly);
  ASSERT_TRUE(txStage->reductionExternalWorkload.has_value());
  ASSERT_EQ(txStage->reductionExternalWorkload->transposeWorkloads.size(), 1u);
  EXPECT_FALSE(txStage->reductionExternalWorkload->transposeWorkloads.front()
                   .directSimdCubeDotRhsOnly);
}

TEST(TransposeCostModelTest,
     AllAbsorbedSkipsGridStrideStartupWhileMixedStagePreservesIt) {
  HardwareProfile profile = makeTransposeProfile();
  profile.simd.operationRates["layout.transpose"].startupCycles = 17.5;
  profile.simd.operationRates["layout.transpose"].minimumStartupElements = 1;
  profile.simd.operationRates["layout.transpose"]
      .gridStrideKernelStartupCycles = 43.0;

  // 1. All-absorbed stage skips transpose-only startup/completion.
  {
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> transMod, ctrlMod;
    StagePartition transPart, ctrlPart;
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
      module {
        func.func @kernel(%q: tensor<16x32xf16>, %k: tensor<32x32xf16>,
                          %acc: tensor<16x32xf32>) {
          %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
          %out = tt.dot %q, %kt, %acc : tensor<16x32xf16> * tensor<32x32xf16> -> tensor<16x32xf32>
          return
        }
      }
    )mlir",
                                                     context, transMod,
                                                     transPart));
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
      module {
        func.func @kernel(%q: tensor<16x32xf16>, %kt: tensor<32x32xf16>,
                          %acc: tensor<16x32xf32>) {
          %out = tt.dot %q, %kt, %acc : tensor<16x32xf16> * tensor<32x32xf16> -> tensor<16x32xf32>
          return
        }
      }
    )mlir",
                                                     context, ctrlMod,
                                                     ctrlPart));
    auto transTable = StageCostEvaluator().evaluate(transPart, profile);
    auto ctrlTable = StageCostEvaluator().evaluate(ctrlPart, profile);
    ASSERT_TRUE(static_cast<bool>(transTable))
        << llvm::toString(transTable.takeError());
    ASSERT_TRUE(static_cast<bool>(ctrlTable))
        << llvm::toString(ctrlTable.takeError());
    const StageImplementationCost *simd =
        findImpl(*transTable, StageMode::SIMD);
    const StageImplementationCost *ctrl = findImpl(*ctrlTable, StageMode::SIMD);
    ASSERT_NE(simd, nullptr);
    ASSERT_NE(ctrl, nullptr);
    EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
    EXPECT_DOUBLE_EQ(simd->resources.operationCompletion, 0.0);
    EXPECT_DOUBLE_EQ(simd->resources.gridStrideStartup, 0.0);
    EXPECT_DOUBLE_EQ(simd->resources.compute, ctrl->resources.compute);
    EXPECT_DOUBLE_EQ(simd->resources.issue, ctrl->resources.issue);
  }

  // 2. Mixed stage (one absorbed + one materialized) preserves startup for the
  //    materialized transpose while zeroing only the absorbed one.
  {
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mixedMod, matOnlyMod;
    StagePartition mixedPart, matOnlyPart;
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
      module {
        func.func @kernel(%q: tensor<16x32xf16>, %k: tensor<32x32xf16>,
                          %acc: tensor<16x32xf32>, %x: tensor<64x32xf32>,
                          %ptr: tensor<32x64x!tt.ptr<f32>>) {
          %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
          %out = tt.dot %q, %kt, %acc : tensor<16x32xf16> * tensor<32x32xf16> -> tensor<16x32xf32>
          %xt = tt.trans %x {order = array<i32: 1, 0>} : tensor<64x32xf32> -> tensor<32x64xf32>
          tt.store %ptr, %xt : tensor<32x64x!tt.ptr<f32>>
          return
        }
      }
    )mlir",
                                                     context, mixedMod,
                                                     mixedPart));
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
      module {
        func.func @kernel(%q: tensor<16x32xf16>, %kt: tensor<32x32xf16>,
                          %acc: tensor<16x32xf32>, %x: tensor<64x32xf32>,
                          %ptr: tensor<32x64x!tt.ptr<f32>>) {
          %out = tt.dot %q, %kt, %acc : tensor<16x32xf16> * tensor<32x32xf16> -> tensor<16x32xf32>
          %xt = tt.trans %x {order = array<i32: 1, 0>} : tensor<64x32xf32> -> tensor<32x64xf32>
          tt.store %ptr, %xt : tensor<32x64x!tt.ptr<f32>>
          return
        }
      }
    )mlir",
                                                     context, matOnlyMod,
                                                     matOnlyPart));
    ASSERT_EQ(mixedPart.stages.front().workload.transposeWorkloads.size(), 2u);
    EXPECT_TRUE(mixedPart.stages.front()
                    .workload.transposeWorkloads[0]
                    .directSimdCubeDotRhsOnly);
    EXPECT_FALSE(mixedPart.stages.front()
                     .workload.transposeWorkloads[1]
                     .directSimdCubeDotRhsOnly);

    auto mixedTable = StageCostEvaluator().evaluate(mixedPart, profile);
    auto matOnlyTable = StageCostEvaluator().evaluate(matOnlyPart, profile);
    ASSERT_TRUE(static_cast<bool>(mixedTable))
        << llvm::toString(mixedTable.takeError());
    ASSERT_TRUE(static_cast<bool>(matOnlyTable))
        << llvm::toString(matOnlyTable.takeError());
    const StageImplementationCost *mixedSimd =
        findImpl(*mixedTable, StageMode::SIMD);
    const StageImplementationCost *matOnlySimd =
        findImpl(*matOnlyTable, StageMode::SIMD);
    ASSERT_NE(mixedSimd, nullptr);
    ASSERT_NE(matOnlySimd, nullptr);

    EXPECT_NEAR(mixedSimd->resources.transpose, 1024.0 / 0.79375, 1e-6);
    EXPECT_DOUBLE_EQ(mixedSimd->resources.compute,
                     matOnlySimd->resources.compute);
    EXPECT_DOUBLE_EQ(mixedSimd->resources.issue, matOnlySimd->resources.issue);
    EXPECT_DOUBLE_EQ(mixedSimd->resources.operationCompletion, 17.5);
    EXPECT_DOUBLE_EQ(mixedSimd->resources.gridStrideStartup, 43.0);
    EXPECT_NE(mixedSimd->formulaEvidence.find(
                  "transpose:legacy_materialized_fallback"),
              std::string::npos);
    EXPECT_NE(
        mixedSimd->formulaEvidence.find("transpose:cube_dot_rhs_absorbed"),
        std::string::npos);
  }
}

TEST(TransposeCostModelTest,
     RealEntryGatesAbsorptionOnActualTargetWithoutCacheLeak) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> transMod, ctrlMod;
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(R"mlir(
    module {
      tt.func public @kernel(%pq: tensor<16x128x!tt.ptr<bf16>>,
                             %pk: tensor<128x128x!tt.ptr<bf16>>,
                             %po: tensor<16x128x!tt.ptr<f32>>) {
        %acc = arith.constant dense<0.000000e+00> : tensor<16x128xf32>
        %q = tt.load %pq : tensor<16x128x!tt.ptr<bf16>>
        %k = tt.load %pk : tensor<128x128x!tt.ptr<bf16>>
        %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<128x128xbf16> -> tensor<128x128xbf16>
        %out = tt.dot %q, %kt, %acc : tensor<16x128xbf16> * tensor<128x128xbf16> -> tensor<16x128xf32>
        tt.store %po, %out : tensor<16x128x!tt.ptr<f32>>
        tt.return
      }
    }
  )mlir",
                                            context, transMod));
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(R"mlir(
    module {
      tt.func public @kernel(%pq: tensor<16x128x!tt.ptr<bf16>>,
                             %pk: tensor<128x128x!tt.ptr<bf16>>,
                             %po: tensor<16x128x!tt.ptr<f32>>) {
        %acc = arith.constant dense<0.000000e+00> : tensor<16x128xf32>
        %q = tt.load %pq : tensor<16x128x!tt.ptr<bf16>>
        %kt = tt.load %pk : tensor<128x128x!tt.ptr<bf16>>
        %out = tt.dot %q, %kt, %acc : tensor<16x128xbf16> * tensor<128x128xbf16> -> tensor<16x128xf32>
        tt.store %po, %out : tensor<16x128x!tt.ptr<f32>>
        tt.return
      }
    }
  )mlir",
                                            context, ctrlMod));
  ASSERT_FALSE((*transMod)->hasAttr("hacc.target"));

  auto makeOpts = [](llvm::StringRef actualTarget) {
    SimdSimtCostModelOptions opts;
    opts.profilePath = TRITON_ASCEND_950PR_SIMD_SIMT_TEST_PROFILE_PATH;
    opts.actualTarget = actualTarget.str();
    opts.numWarps = 4;
    opts.compileOn91095 = true;
    opts.logicalProgramCountHint = 128;
    opts.physicalVectorCoreCountHint = 56;
    opts.physicalAiCoreCountHint = 28;
    return opts;
  };

  auto findSimdTransposeImpl =
      [](const SimdSimtCostReport &report) -> const StageImplementationCost * {
    for (const LogicalStageCost &stage : report.stageModel.stages) {
      if (stage.workload.transposeWorkloads.empty())
        continue;
      for (const StageImplementationCost &impl : stage.implementations)
        if (impl.implementation.mode == StageMode::SIMD &&
            !impl.implementation.localScope &&
            impl.implementation.superblockFactor == 1)
          return &impl;
    }
    return nullptr;
  };

  auto sumSimd = [](const SimdSimtCostReport &report) {
    std::array<double, 3> totals = {0.0, 0.0, 0.0};
    for (const LogicalStageCost &stage : report.stageModel.stages)
      for (const StageImplementationCost &impl : stage.implementations)
        if (impl.implementation.mode == StageMode::SIMD &&
            !impl.implementation.localScope &&
            impl.implementation.superblockFactor == 1) {
          totals[0] += impl.resources.compute;
          totals[1] += impl.resources.issue;
          totals[2] += impl.resources.transpose;
        }
    return totals;
  };

  auto ctrlOrErr =
      analyzeSimdSimtCandidates(*ctrlMod, makeOpts("Ascend950PR_9579"));
  ASSERT_TRUE(static_cast<bool>(ctrlOrErr))
      << llvm::toString(ctrlOrErr.takeError());
  const auto ctrlTotals = sumSimd(*ctrlOrErr);

  // Verified -> empty -> verified on the shared cached profile.
  auto firstVerified =
      analyzeSimdSimtCandidates(*transMod, makeOpts("Ascend950PR_9579"));
  ASSERT_TRUE(static_cast<bool>(firstVerified))
      << llvm::toString(firstVerified.takeError());
  const StageImplementationCost *firstSimd =
      findSimdTransposeImpl(*firstVerified);
  ASSERT_NE(firstSimd, nullptr);
  const auto firstTotals = sumSimd(*firstVerified);
  EXPECT_DOUBLE_EQ(firstSimd->resources.transpose, 0.0);
  EXPECT_DOUBLE_EQ(firstTotals[2], 0.0);
  EXPECT_NEAR(firstTotals[0], ctrlTotals[0], 1e-9);
  EXPECT_NEAR(firstTotals[1], ctrlTotals[1], 1e-9);
  EXPECT_NE(firstSimd->formulaEvidence.find("transpose:cube_dot_rhs_absorbed"),
            std::string::npos);

  auto emptyTarget = analyzeSimdSimtCandidates(*transMod, makeOpts(""));
  ASSERT_TRUE(static_cast<bool>(emptyTarget))
      << llvm::toString(emptyTarget.takeError());
  const StageImplementationCost *emptySimd =
      findSimdTransposeImpl(*emptyTarget);
  ASSERT_NE(emptySimd, nullptr);
  EXPECT_GT(emptySimd->resources.transpose, 0.0);
  EXPECT_GT(emptySimd->resources.compute, firstSimd->resources.compute);
  EXPECT_GT(emptySimd->resources.issue, firstSimd->resources.issue);
  EXPECT_GT(emptyTarget->candidateElapsedCosts.allSimd,
            firstVerified->candidateElapsedCosts.allSimd);
  EXPECT_NE(
      emptySimd->formulaEvidence.find("transpose:legacy_materialized_fallback"),
      std::string::npos);

  auto secondVerified =
      analyzeSimdSimtCandidates(*transMod, makeOpts("Ascend950PR_9579"));
  ASSERT_TRUE(static_cast<bool>(secondVerified))
      << llvm::toString(secondVerified.takeError());
  const StageImplementationCost *secondSimd =
      findSimdTransposeImpl(*secondVerified);
  ASSERT_NE(secondSimd, nullptr);
  EXPECT_DOUBLE_EQ(secondSimd->resources.transpose, 0.0);
  EXPECT_DOUBLE_EQ(secondSimd->resources.compute, firstSimd->resources.compute);
  EXPECT_DOUBLE_EQ(secondSimd->resources.issue, firstSimd->resources.issue);
  EXPECT_DOUBLE_EQ(secondVerified->candidateElapsedCosts.allSimd,
                   firstVerified->candidateElapsedCosts.allSimd);

  // Compatible-but-unverified targets enter the model and fall back.
  for (llvm::StringRef compatUnverified :
       {"Ascend950PR_unknown", "Ascend950PR_9589", "Ascend910_9589",
        "dav-c310"}) {
    SCOPED_TRACE(compatUnverified.str());
    auto rep = analyzeSimdSimtCandidates(*transMod, makeOpts(compatUnverified));
    ASSERT_TRUE(static_cast<bool>(rep)) << llvm::toString(rep.takeError());
    const StageImplementationCost *simd = findSimdTransposeImpl(*rep);
    ASSERT_NE(simd, nullptr);
    EXPECT_DOUBLE_EQ(simd->resources.transpose, emptySimd->resources.transpose);
    EXPECT_DOUBLE_EQ(simd->resources.compute, emptySimd->resources.compute);
    EXPECT_DOUBLE_EQ(simd->resources.issue, emptySimd->resources.issue);
    EXPECT_EQ(simd->formulaEvidence.find("transpose:cube_dot_rhs_absorbed"),
              std::string::npos);
  }

  // Incompatible targets retain entry-level rejection.
  for (llvm::StringRef incompatible :
       {"Ascend950DT_9582", "Ascend910B3", "Ascend950PR/dav-c310"}) {
    SCOPED_TRACE(incompatible.str());
    auto rep = analyzeSimdSimtCandidates(*transMod, makeOpts(incompatible));
    ASSERT_FALSE(static_cast<bool>(rep));
    const std::string err = llvm::toString(rep.takeError());
    EXPECT_NE(err.find("not compatible with actual target"), std::string::npos)
        << err;
  }
}

static std::shared_ptr<mlir::ascend::TransposeProfile> testCalibration() {
  auto p = std::make_shared<mlir::ascend::TransposeProfile>();
  p->systemMHz = 1000;
  return p;
}
TEST(TransposeCostModelTest, HostEvidenceCannotMergeAcrossReadsOrConsumers) {
  TransposeWorkload t;
  t.hasStaticGeometry = true;
  t.inputShape = {32, 64};
  t.order = {1, 0};
  t.elementBits = 32;
  t.logicalElements = 2048;
  t.legacyInnermostExtent = 64;
  t.loadOrdinal = 3;
  t.simdCandidate = mlir::ascend::SimdHostCandidate::TransposeRead;
  t.mixedVectorUse = true;
  t.lastInnerExtent = t.inputShape.back();
  EXPECT_TRUE(t.canMergeWith(t));
  auto other = t;
  other.loadOrdinal = 4;
  EXPECT_FALSE(t.canMergeWith(other));
  other = t;
  other.simtCandidate = mlir::ascend::SimtHostCandidate::PointwiseDot;
  EXPECT_FALSE(t.canMergeWith(other));
  auto json = other.toJSON();
  EXPECT_EQ(json.getString("simt_host_candidate").value_or(""),
            "pointwise_dot");
  EXPECT_EQ(json.getString("simd_host_candidate").value_or(""),
            "mixed_transpose_read");
  EXPECT_FALSE(json.getBoolean("single_use_dot_rhs").value_or(true));
  EXPECT_FALSE(other.directSimdCubeDotRhsOnly);
  other = t;
  other.lastInnerExtent = 36;
  EXPECT_FALSE(t.canMergeWith(other));
  EXPECT_FALSE(other.fullInnerTiles());
  auto tail = other.toJSON();
  EXPECT_EQ(tail.getInteger("last_inner_extent").value_or(-1), 36);
  EXPECT_EQ(tail.getString("inner_tile_status").value_or(""), "partial");
  other = t;
  other.groupOrdinal = 42;
  EXPECT_FALSE(t.canMergeWith(other));
  other = t;
  other.groupSize = 2;
  EXPECT_FALSE(t.canMergeWith(other));
  other = t;
  other.implicitRead = true;
  EXPECT_FALSE(t.canMergeWith(other));
  other = t;
  other.simdCandidate = mlir::ascend::SimdHostCandidate::None;
  EXPECT_FALSE(t.canMergeWith(other));
}

TEST(TransposeCostModelTest, ReplaceOnlyBoundReadsAndKeepOtherLoads) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%x: tensor<32x64xf32>) {
        %a = tt.trans %x {order = array<i32: 1, 0>} : tensor<32x64xf32> -> tensor<64x32xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, part));
  auto &st = part.stages.front();
  st.iterationCount = 2;
  st.costModelKind = StageCostModelKind::LoopCarriedRecurrence;
  auto &w = st.workload;
  w.dotOperations = 1;
  w.loadOperations = 3;
  w.loadBytes = 3 * 8192;
  w.loadWarpInstructions = 3 * 64;
  w.operationCounts["layout.transpose"][2048] = 2;
  auto t = w.transposeWorkloads.front();
  w.transposeWorkloads.clear();
  t.simdCandidate = mlir::ascend::SimdHostCandidate::TransposeRead;
  t.simtCandidate = mlir::ascend::SimtHostCandidate::PointwiseDot;
  t.lastInnerExtent = t.inputShape.back();
  t.mixedVectorUse = true;
  t.groupOrdinal = 3;
  t.groupSize = 2;
  mlir::ascend::StageMemoryAccess a;
  a.shape = t.inputShape;
  a.elementBits = 32;
  a.isFloatElement = true;
  a.strides = {4096, 1};
  w.memoryAccesses.push_back(a);
  for (int i : {3, 4}) {
    a.transposeSourceOrdinal = t.loadOrdinal = i;
    w.transposeWorkloads.push_back(t);
    w.memoryAccesses.push_back(a);
  }
  auto hw = makeTransposeProfile();
  hw.baseSimtWarpCount = 4;
  hw.cvAivSubblocks = 2;
  auto p = testCalibration();
  hw.transposeProfile = p;
  p->alignmentBytes = 128;
  p->groupBaseNs = 369;
  p->groupElementNs = 1. / 32;
  p->descriptorNs = 160;
  p->groupSplitNs = 43;
  p->minSlice = 16;
  p->maxSlice = 32;
  p->maxReads = 4;
  auto check = [&](bool dma, unsigned views) {
    auto res = StageCostEvaluator().evaluate(part, hw);
    ASSERT_TRUE(bool(res)) << llvm::toString(res.takeError());
    for (auto mode : {StageMode::SIMD, StageMode::SIMT}) {
      auto *path = findImpl(*res, mode);
      ASSERT_NE(path, nullptr);
      const auto &r = path->resources;
      bool vector = mode == StageMode::SIMD;
      ASSERT_EQ(r.transposeHosts.size(), vector ? unsigned(dma) : views);
      if (vector && dma) {
        EXPECT_EQ(r.transposeHosts.front().ordinals,
                  (std::vector<int64_t>{3, 4}));
        EXPECT_DOUBLE_EQ(r.transposeHosts.front().serviceNs, 401);
        EXPECT_GT(r.load, 401);
      }
      EXPECT_EQ(r.transpose == 0, vector ? dma : views == 2);
    }
    EXPECT_EQ(w.memoryAccesses.size(), 3u);
    EXPECT_EQ(w.loadBytes, 3 * 8192);
  };
  check(false, 0);
  p->hosts = true;
  check(true, 2);
  w.memoryAccesses.back().transposeSourceOrdinal = 3;
  check(false, 0);
  w.memoryAccesses.back().transposeSourceOrdinal = 4;
  auto &y = w.transposeWorkloads.back();
  y.simtCandidate = mlir::ascend::SimtHostCandidate::None;
  check(true, 1);
  y.lastInnerExtent = 36;
  check(false, 0);
  y.lastInnerExtent = 0;
  check(false, 0);
  y.lastInnerExtent = 64;
  y.groupSize = 3;
  check(false, 0); // a descriptor in another stage
  y.groupSize = 2;
  y.groupOrdinal = -1;
  check(false, 0); // an intervening wait
  y.groupOrdinal = 3;
  y.mixedVectorUse = false;
  check(false, 0);
  y.mixedVectorUse = true;
  w.memoryAccesses[1].strides[0] = 4032;
  check(true, 1);
  w.memoryAccesses[1].strides[0] = 4033;
  check(false, 0); // do not mix pitch regimes within one service
}

static void makeCvReadStage(mlir::MLIRContext &context,
                            mlir::OwningOpRef<mlir::ModuleOp> &mod,
                            StagePartition &part) {
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%x: tensor<32x64xf32>) {
        %a = tt.trans %x {order = array<i32: 1, 0>} : tensor<32x64xf32> -> tensor<64x32xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, part));
  auto &s = part.stages.front();
  s.localSimtMaterializable = false;
  s.iterationCount = 1;
  auto &w = s.workload;
  w.loadOperations = 1;
  w.loadBytes = 8192;
  w.loadWarpInstructions = 64;
  auto &t = w.transposeWorkloads.front();
  t.simdCandidate = mlir::ascend::SimdHostCandidate::TransposeRead;
  t.simtCandidate = mlir::ascend::SimtHostCandidate::PointwiseDot;
  t.lastInnerExtent = 64;
  t.mixedVectorUse = true;
  t.loadOrdinal = t.groupOrdinal = 3;
  t.groupSize = 1;
  mlir::ascend::StageMemoryAccess a;
  a.transposeSourceOrdinal = 3;
  a.shape = t.inputShape;
  a.elementBits = 32;
  a.isFloatElement = true;
  a.strides = {4096, 1};
  w.memoryAccesses.push_back(a);
}

TEST(TransposeCostModelTest, AViewRequiresAnActualServiceOnlyForFusedReads) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(makeCvReadStage(context, mod, part));
  auto &stage = part.stages.front();
  auto &w = stage.workload;
  auto &t = w.transposeWorkloads.front();
  auto hw = makeTransposeProfile();
  hw.cvAivSubblocks = 2;
  auto p = testCalibration();
  hw.transposeProfile = p;
  p->hosts = true;
  p->alignmentBytes = 128;
  p->minSlice = 16;
  p->maxSlice = 32;
  p->maxReads = 4;
  auto &one = p->single;
  one.maxSlice = 64;
  one.base = 188;
  one.element = .078125;
  one.firstFloor = 294;
  one.firstElement = .04;
  one.crossSetup = 75;
  one.crossRow = 2;
  auto check = [&](double service, bool view) {
    auto table = StageCostEvaluator().evaluate(part, hw);
    ASSERT_TRUE(bool(table)) << llvm::toString(table.takeError());
    auto *simd = findImpl(*table, StageMode::SIMD);
    auto *simt = findImpl(*table, StageMode::SIMT);
    ASSERT_TRUE(simd && simt);
    ASSERT_EQ(simd->resources.transposeHosts.size(), service > 0 ? 1u : 0u);
    if (service > 0)
      EXPECT_NEAR(simd->resources.transposeHosts.front().serviceNs, service,
                  1e-7);
    EXPECT_EQ(simt->resources.transposeHosts.size(), view ? 1u : 0u);
    EXPECT_EQ(simt->resources.transpose == 0, view);
    EXPECT_EQ(simd->resources.transpose == 0, service > 0);
  };
  check(0, false);
  t.groupSize = 5;
  check(0, false);
  t.groupSize = 1;
  t.mixedVectorUse = false;
  check(0, true); // A non-fused SIMD path need not own a read.
  t.mixedVectorUse = true;
  one.domains = {"small.aligned.float"};
  check(334.96, true);
  stage.iterationCount = 2;
  check(301.48, true);
  t.simtCandidate = mlir::ascend::SimtHostCandidate::None;
  check(301.48, false); // Keep the real SIMT exchange.
  t.simtCandidate = mlir::ascend::SimtHostCandidate::PointwiseDot;
  w.memoryAccesses.back().strides[0] = 4112;
  check(0, false);
  one.domains.push_back("small.split.float");
  check(375, true); // 16 rows cross a line.
  w.memoryAccesses.back().strides[0] = 4113;
  check(0, false);
  t.lastInnerExtent = 36;
  check(0, false);
}

TEST(TransposeCostModelTest, WideReadNeedsOnePitchAndAnAdmittedService) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(makeCvReadStage(context, mod, part));
  auto &w = part.stages.front().workload;
  auto hw = makeTransposeProfile();
  hw.cvAivSubblocks = 2;
  auto p = testCalibration();
  hw.transposeProfile = p;
  p->hosts = true;
  p->alignmentBytes = 128;
  p->minSlice = 16;
  p->maxSlice = 32;
  p->maxReads = 4;
  auto &v = p->wideRead;
  v.maxSlice = 64;
  v.pageBytes = 4096;
  v.base = 100;
  v.row = 1;
  v.element = .125;
  v.wide = 8;
  v.descriptor = 12;
  v.stream = .25;
  v.oddScale = .9;
  v.pageScale = .8;
  v.splitScale = .95;

  auto &a = w.memoryAccesses.front();
  auto &t = w.transposeWorkloads.front();
  t.inputShape = a.shape = {32, 128};
  t.logicalElements = 4096;
  t.lastInnerExtent = 128;
  w.loadBytes = 16384;
  w.loadWarpInstructions = 128;
  w.operationCounts["layout.transpose"].clear();
  w.operationCounts["layout.transpose"][4096] = 1;
  auto check = [&](double expected) {
    auto table = StageCostEvaluator().evaluate(part, hw);
    ASSERT_TRUE(bool(table)) << llvm::toString(table.takeError());
    auto *simd = findImpl(*table, StageMode::SIMD);
    auto *simt = findImpl(*table, StageMode::SIMT);
    ASSERT_TRUE(simd && simt);
    auto &services = simd->resources.transposeHosts;
    ASSERT_EQ(services.size(), expected > 0 ? 1u : 0u);
    EXPECT_EQ(simt->resources.transposeHosts.size(),
              expected > 0 ? w.transposeWorkloads.size() : 0u);
    if (expected > 0) {
      EXPECT_EQ(services.front().ordinals.size(), w.transposeWorkloads.size());
      EXPECT_NEAR(services.front().serviceNs, expected, 1e-6);
    }
  };
  check(0);
  v.domains = {"single.page.float"};
  check(396 * .8);
  a.strides[0] = 1056;
  check(0);
  v.domains.push_back("single.odd.float");
  check(396 * .9);
  a.strides[0] = 1040;
  t.groupSize = 2;
  w.loadBytes *= 2;
  w.loadWarpInstructions *= 2;
  w.loadOperations = 2;
  w.operationCounts["layout.transpose"][4096] = 2;
  w.memoryAccesses.push_back(a);
  w.transposeWorkloads.push_back(t);
  w.memoryAccesses.back().transposeSourceOrdinal = 4;
  w.transposeWorkloads.back().loadOrdinal = 4;
  check(0);
  v.domains.push_back("group.split.float");
  check((396 + 524) * .95);
  // Matching line phase alone cannot establish a shared stream.
  w.memoryAccesses.back().strides[0] = 1072;
  check(0);
  w.memoryAccesses.front().strides[0] = 1073;
  w.memoryAccesses.back().strides[0] = 1073;
  check(0);
}

TEST(TransposeCostModelTest, SplitCompletionRequiresSimdForEveryMember) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(makeCvReadStage(context, mod, part));
  part.stages.front().workload.transposeWorkloads.front().groupSize = 2;
  auto second = part.stages.front();
  second.id = "trailing_read";
  second.workload.transposeWorkloads.front().loadOrdinal = 4;
  second.workload.memoryAccesses.back().transposeSourceOrdinal = 4;
  part.stages.push_back(std::move(second));
  auto hw = makeTransposeProfile();
  hw.cvAivSubblocks = 2;
  auto p = testCalibration();
  hw.transposeProfile = p;
  p->hosts = true;
  p->alignmentBytes = 128;
  p->minSlice = 16;
  p->maxSlice = 32;
  p->maxReads = 4;
  p->groupBaseNs = 430;
  p->groupElementNs = .06;
  p->descriptorNs = 165;
  p->groupSplitNs = 43;
  auto check = [&](bool joined) {
    auto table = StageCostEvaluator().evaluate(part, hw);
    ASSERT_TRUE(bool(table)) << llvm::toString(table.takeError());
    for (unsigned index : {0u, 1u}) {
      const auto &s = part.stages[index];
      for (auto mode : {StageMode::SIMD, StageMode::SIMT}) {
        auto *impl = findImpl(*table, mode, s.id);
        ASSERT_NE(impl, nullptr);
        auto &r = impl->resources;
        ASSERT_EQ(r.transposeHosts.size(), joined ? 1u : 0u);
        if (joined && mode == StageMode::SIMD)
          EXPECT_NEAR(r.transposeHosts.front().serviceNs, index ? 491.44 : 0.,
                      1e-7);
        EXPECT_EQ(r.transpose == 0, joined);
      }
    }
  };
  check(true);
  for (unsigned index : {0u, 1u}) {
    auto &member = part.stages[index];
    member.localSimtMaterializable = true;
    member.localSimtFactors = {1};
    check(false);
    member.localSimtMaterializable = false;
    member.localSimtFactors.clear();
  }
}

TEST(TransposeCostModelTest, InversePermutationRequiresAnExclusiveEdge) {
  for (bool shared : {false, true}) {
    std::string code = R"mlir(
      module {
        func.func @kernel(%x: tensor<16x32xf32>) {
          %a = tt.trans %x {order = array<i32: 1, 0>} : tensor<16x32xf32> -> tensor<32x16xf32>
          %b = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x16xf32> -> tensor<16x32xf32>
          return
        }
      }
    )mlir";
    if (shared)
      code.insert(code.find("return"),
                  "%extra = arith.addf %a, %a : tensor<32x16xf32>\n");
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition part;
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(code, context, mod, part));
    double count = 0;
    for (const auto &stage : part.stages)
      for (const auto &t : stage.workload.transposeWorkloads)
        count += t.count;
    EXPECT_EQ(count, shared ? 2 : 0);
  }
}

TEST(TransposeCostModelTest, DualFixpipeChargesHostAndKeepsSimtExchange) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%x: tensor<32x64xf32>) {
        %a = tt.trans %x {order = array<i32: 1, 0>} : tensor<32x64xf32> -> tensor<64x32xf32>
        return
      }
    }
    )mlir",
                                                   context, mod, part));
  auto &t = part.stages.front().workload.transposeWorkloads.front();
  t.simdCandidate = mlir::ascend::SimdHostCandidate::FixpipeUB;
  auto hw = makeTransposeProfile();
  hw.cvAivSubblocks = 2;
  auto p = testCalibration();
  hw.transposeProfile = p;
  p->hosts = true;
  p->alignmentBytes = 128;
  p->ubSetupNs = 25;
  p->ubWideNs = 8;
  p->ubElementNs = 1. / 128;
  auto res = StageCostEvaluator().evaluate(part, hw);
  ASSERT_TRUE(bool(res)) << llvm::toString(res.takeError());
  auto *a = findImpl(*res, StageMode::SIMD);
  auto *b = findImpl(*res, StageMode::SIMT);
  ASSERT_TRUE(a && b);
  EXPECT_EQ(a->resources.transpose, 0);
  ASSERT_EQ(a->resources.transposeHosts.size(), 1u);
  EXPECT_DOUBLE_EQ(a->resources.transposeHosts.front().serviceNs, 41);
  EXPECT_GE(a->resources.operationCompletion, 41);
  EXPECT_GT(b->resources.transpose, 0);
  EXPECT_TRUE(b->resources.transposeHosts.empty());
}

TEST(TransposeCostModelTest, ReadCandidateFollowsPointwiseUseToDot) {
  const char *ir = R"mlir(
    module {
      func.func @kernel(%ptr: !tt.ptr<bf16>, %scale: bf16,
                        %lhs: tensor<16x32xbf16>, %acc: tensor<16x16xf32>,
                        %peer: tensor<32x16xbf16>) {
        %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
        %j = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %s = arith.constant dense<2048> : tensor<16xi32>
        %r = arith.muli %i, %s : tensor<16xi32>
        %x = tt.expand_dims %r {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
        %y = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %bx = tt.broadcast %x : tensor<16x1xi32> -> tensor<16x32xi32>
        %by = tt.broadcast %y : tensor<1x32xi32> -> tensor<16x32xi32>
        %offset = arith.addi %bx, %by : tensor<16x32xi32>
        %base = tt.splat %ptr : !tt.ptr<bf16> -> tensor<16x32x!tt.ptr<bf16>>
        %p = tt.addptr %base, %offset : tensor<16x32x!tt.ptr<bf16>>, tensor<16x32xi32>
        %a = tt.load %p : tensor<16x32x!tt.ptr<bf16>>
        %t = tt.trans %a {order = array<i32: 1, 0>} : tensor<16x32xbf16> -> tensor<32x16xbf16>
        %b = tt.splat %scale : bf16 -> tensor<32x16xbf16>
        %rhs = arith.mulf %t, %b : tensor<32x16xbf16>
        %dot = tt.dot %lhs, %rhs, %acc : tensor<16x32xbf16> * tensor<32x16xbf16> -> tensor<16x16xf32>
        return
      }
    }
  )mlir";
  for (bool conflict : {false, true}) {
    std::string text(ir);
    if (conflict)
      text.replace(text.find("%t, %b :"), 6, "%t, %peer");
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition part;
    ASSERT_NO_FATAL_FAILURE(
        partitionWithLocalSimtLoop(text, context, mod, false, part));
    unsigned transposes = 0;
    for (const auto &st : part.stages) {
      for (const auto &t : st.workload.transposeWorkloads) {
        ++transposes;
        EXPECT_EQ(t.simdCandidate,
                  mlir::ascend::SimdHostCandidate::TransposeRead);
        EXPECT_TRUE(t.soleDotRhs);
        EXPECT_EQ(t.simtCandidate,
                  conflict ? mlir::ascend::SimtHostCandidate::None
                           : mlir::ascend::SimtHostCandidate::PointwiseDot);
      }
    }
    EXPECT_EQ(transposes, 1u);
  }
}

} // namespace
