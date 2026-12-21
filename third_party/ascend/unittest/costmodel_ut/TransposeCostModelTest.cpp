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
#include "llvm/Support/MemoryBuffer.h"
#include <gtest/gtest.h>

namespace {

using mlir::ascend::analyzeSimdSimtCandidates;
using mlir::ascend::evaluateTransposeSequence;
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
using mlir::ascend::TransposeSequenceInput;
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
  p->simtMHz = 2000;
  p->applySingle = true;
  p->fusedFixed = 10;
  p->fusedSlope = 1;
  p->gatherFixed = 5;
  p->gatherStride = 1;
  p->gatherUnaligned = 2;
  p->copyFixed = 7;
  p->copyRow = 1;
  p->w4Fixed = 20;
  p->w4Pair = 3;
  p->w1Fixed = 10;
  p->w1Pair = 2;
  p->w1Inactive = 1;
  p->w1Bandwidth = 2;
  p->w1Tail = 1;
  p->groupKnee = 4;
  return p;
}

static TransposeWorkload fusedWork() {
  TransposeWorkload t;
  t.hasStaticGeometry = true;
  t.inputShape = {4, 128};
  t.order = {1, 0};
  t.elementBits = 32;
  t.logicalElements = 512;
  t.legacyInnermostExtent = 128;
  t.sourceType = t.outputType = "f16";
  t.transposeType = "f32";
  t.inputDivisibility = t.outputDivisibility = 16;
  t.layout = mlir::ascend::TransposeLayout::DynamicMaskedTrunc;
  t.truncSegment = 512;
  t.truncElementBits = 16;
  return t;
}

TEST(TransposeCostModelTest, FusedTruncOwnedExactlyOnceOnlyOnAppliedSimd) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%x: tensor<4x128xf16>, %z: tensor<128x4xf32>) {
        %a = arith.extf %x : tensor<4x128xf16> to tensor<4x128xf32>
        %b = tt.trans %a {order = array<i32: 1, 0>} : tensor<4x128xf32> -> tensor<128x4xf32>
        %c = arith.truncf %b : tensor<128x4xf32> to tensor<128x4xf16>
        %d = arith.truncf %z : tensor<128x4xf32> to tensor<128x4xf16>
        return
      }
    }
  )mlir",
                                                   context, mod, part));
  auto &work = part.stages.front().workload;
  ASSERT_EQ(work.transposeWorkloads.size(), 1u);
  ASSERT_EQ(work.operationCounts["convert.cast"][512], 3);
  // Inject a proved address class to isolate stage accounting from extraction.
  work.transposeWorkloads.front() = fusedWork();
  auto hw = makeTransposeProfile();
  auto baseline = StageCostEvaluator().evaluate(part, hw);
  ASSERT_TRUE(bool(baseline)) << llvm::toString(baseline.takeError());
  auto p = testCalibration();
  hw.transposeProfile = p;
  // Exercise the applied pair and its exact fallback ledger.
  hw.logicalProgramCountHint = hw.physicalCoreCountHint = 56;
  p->applyFusedAndW1 = true;
  auto model = StageCostEvaluator().evaluate(part, hw);
  ASSERT_TRUE(bool(model)) << llvm::toString(model.takeError());
  for (StageMode mode : {StageMode::SIMD, StageMode::SIMT}) {
    auto *before = findImpl(*baseline, mode);
    auto *after = findImpl(*model, mode);
    ASSERT_NE(before, nullptr);
    ASSERT_NE(after, nullptr);
    const auto &a = before->resources;
    const auto &b = after->resources;
    ASSERT_EQ(b.transposeQuotes.size(), 1u);
    if (mode == StageMode::SIMD) {
      EXPECT_TRUE(b.transposeQuotes[0].ownsTrunc);
      EXPECT_DOUBLE_EQ(b.transpose, 394);
      EXPECT_NEAR(a.compute - a.transpose - (b.compute - b.transpose), 4, 1e-8);
      EXPECT_NEAR(a.issue - b.issue, (1024.0 + 4) / 4, 1e-8);
    } else {
      EXPECT_TRUE(b.transposeQuotes[0].applied);
      EXPECT_FALSE(b.transposeQuotes[0].ownsTrunc);
      EXPECT_NEAR(a.compute - a.transpose, b.compute - b.transpose, 1e-8);
      EXPECT_NEAR(a.issue - b.issue,
                  (65536.0 / hw.simt.issueWidth) /
                      hw.simt.issueOperationsPerCycle,
                  1e-8);
    }
  }
  EXPECT_EQ(work.operationCounts["convert.cast"][512], 3);
  work.operationCounts["f32.add"][512] = 7;
  auto extra = StageCostEvaluator().evaluate(part, hw);
  ASSERT_TRUE(bool(extra)) << llvm::toString(extra.takeError());
  const auto &extraSimd = findImpl(*extra, StageMode::SIMD)->resources;
  const auto &origSimd = findImpl(*model, StageMode::SIMD)->resources;
  EXPECT_DOUBLE_EQ(extraSimd.transpose, origSimd.transpose);
  EXPECT_GT(extraSimd.compute, origSimd.compute);
  work.operationCounts.erase("f32.add");
  p->applyFusedAndW1 = false;
  auto disabled = StageCostEvaluator().evaluate(part, hw);
  ASSERT_TRUE(bool(disabled)) << llvm::toString(disabled.takeError());
  const auto &simd = findImpl(*disabled, StageMode::SIMD)->resources;
  const auto &old = findImpl(*baseline, StageMode::SIMD)->resources;
  EXPECT_DOUBLE_EQ(simd.compute, old.compute);
  EXPECT_DOUBLE_EQ(simd.issue, old.issue);
  p->applyFusedAndW1 = true;
  work.transposeWorkloads.front().truncSegment = 1;
  auto mismatch = StageCostEvaluator().evaluate(part, hw);
  ASSERT_TRUE(bool(mismatch)) << llvm::toString(mismatch.takeError());
  const auto &guard = findImpl(*mismatch, StageMode::SIMD)->resources;
  EXPECT_DOUBLE_EQ(guard.compute, old.compute);
  EXPECT_DOUBLE_EQ(guard.issue, old.issue);
}

TEST(TransposeCostModelTest,
     GeneralPricingLeavesBothFusedCompetitorsUnchanged) {
  auto hw = makeTransposeProfile();
  auto p = testCalibration();
  hw.transposeProfile = p;
  hw.logicalProgramCountHint = hw.physicalCoreCountHint = 56;
  auto t = fusedWork();
  for (auto y : {64, 128, 256}) {
    t.inputShape[1] = t.legacyInnermostExtent = y;
    t.logicalElements = t.truncSegment = 4 * y;
    for (auto mode : {StageMode::SIMD, StageMode::SIMT}) {
      const auto &profile = mode == StageMode::SIMD ? hw.simd : hw.simt;
      auto legacy = evaluateTransposeWorkload(t, profile, mode);
      auto cost = evaluateTransposeWorkload(t, profile, mode, false, 1, &hw);
      EXPECT_EQ(cost.pricingMode,
                TransposePricingMode::LegacyMaterializedFallback);
      EXPECT_DOUBLE_EQ(cost.tTransposeSystemCycles,
                       legacy.tTransposeSystemCycles);
      EXPECT_DOUBLE_EQ(cost.issueWorkElements, legacy.issueWorkElements);
      if (mode == StageMode::SIMT && y == 64) {
        EXPECT_FALSE(cost.quote);
        continue;
      }
      ASSERT_TRUE(cost.quote);
      EXPECT_GT(cost.quote->systemCycles, 0);
      EXPECT_FALSE(cost.quote->applied);
      EXPECT_FALSE(cost.quote->ownsTrunc);
    }
  }
}

TEST(TransposeCostModelTest, GroupTimeIsNotMultipliedTwiceOrExtrapolated) {
  auto hw = makeTransposeProfile();
  auto p = testCalibration();
  hw.transposeProfile = p;
  hw.physicalCoreCountHint = 56;
  hw.logicalProgramCountHint = 1024;
  auto t = fusedWork();
  auto eval = [&](int64_t f) {
    return evaluateTransposeWorkload(t, hw.simt, StageMode::SIMT, true, f, &hw);
  };
  auto shadow = eval(16);
  ASSERT_TRUE(shadow.quote);
  EXPECT_FALSE(shadow.quote->applied);
  EXPECT_EQ(shadow.pricingMode,
            TransposePricingMode::LegacyMaterializedFallback);
  p->applyFusedAndW1 = true;
  auto enabled = eval(16);
  ASSERT_TRUE(enabled.quote);
  EXPECT_EQ(enabled.quote->programsPerSlot, 19);
  EXPECT_DOUBLE_EQ(enabled.quote->fullCycles, 325);
  EXPECT_DOUBLE_EQ(enabled.quote->tailCycles, 123.5);
  EXPECT_DOUBLE_EQ(enabled.quote->systemCycles, (325 + 123.5) / 2);
  EXPECT_DOUBLE_EQ(enabled.tTransposeSystemCycles * 16,
                   enabled.quote->systemCycles);
  EXPECT_EQ(enabled.quote->lastSlotPrograms, 17);
  EXPECT_DOUBLE_EQ(enabled.quote->lastSlotMeanCycles, (325 + 92.5) / 2);
  EXPECT_FALSE(eval(32).quote);
  hw.logicalProgramCountHint = 56;
  EXPECT_FALSE(eval(4).quote);
  hw.baseSimtWarpCount = 2;
  EXPECT_FALSE(eval(1).quote);
  hw.baseSimtWarpCount = 1;
  t.elementBits = 16;
  EXPECT_FALSE(eval(1).quote);
  t.elementBits = 32;
  t.legacyFallbackElementsOverride = 10;
  EXPECT_FALSE(eval(1).quote);
  t = fusedWork();
  t.logicalElements = 1024;
  t.inputShape[1] = 256;
  EXPECT_TRUE(eval(1).quote);
  EXPECT_FALSE(eval(16).quote);
  TransposeSequenceInput seq;
  seq.fullGroupCount = 1;
  seq.fullGroupFactor = 16;
  seq.fullGroupTTransposeSystemCycles = 256;
  seq.verifiedSingleGroup = true;
  EXPECT_TRUE(evaluateTransposeSequence(seq).applicable);
  seq.tailActivePrograms = 3;
  EXPECT_FALSE(evaluateTransposeSequence(seq).applicable);
  seq.fullGroupCount = 2;
  seq.tailActivePrograms = 0;
  EXPECT_FALSE(evaluateTransposeSequence(seq).applicable);
}

TEST(TransposeCostModelTest, ByteSegmentsAndOuterLoopsKeepLayoutGuards) {
  auto hw = makeTransposeProfile();
  auto profile = testCalibration();
  profile->copyLoop = 3;
  hw.baseSimtWarpCount = 4;
  hw.transposeProfile = profile;
  TransposeWorkload t;
  t.hasStaticGeometry = true;
  t.inputDivisibility = t.outputDivisibility = 16;
  t.sourceType = t.transposeType = t.outputType = "f32";
  t.elementBits = 32;
  t.layout = mlir::ascend::TransposeLayout::Dense;
  t.inputShape = {96, 32};
  t.order = {1, 0};
  t.logicalElements = 3072;
  auto eval = [&]() {
    return evaluateTransposeWorkload(t, hw.simd, StageMode::SIMD, true, 1, &hw);
  };
  ASSERT_TRUE(eval().quote);
  EXPECT_DOUBLE_EQ(eval().quote->systemCycles, 3077);
  t.layout = mlir::ascend::TransposeLayout::DenseRows;
  EXPECT_FALSE(eval().quote);
  t.layout = mlir::ascend::TransposeLayout::Dense;
  t.sourceType = t.transposeType = t.outputType = "bf16";
  t.elementBits = 16;
  ASSERT_TRUE(eval().quote);
  EXPECT_DOUBLE_EQ(eval().quote->systemCycles, 1541);
  EXPECT_EQ(eval().quote->outputRowBytes, 192);
  t.outputType = "f16";
  EXPECT_FALSE(eval().quote);
  t.sourceType = t.transposeType = t.outputType = "f32";
  t.elementBits = 32;
  t.inputShape = {2, 5, 8, 16};
  t.order = {0, 2, 1, 3};
  t.logicalElements = 1280;
  ASSERT_TRUE(eval().quote);
  EXPECT_DOUBLE_EQ(eval().quote->systemCycles, 135);
  t.inputShape.back() = 32;
  t.logicalElements *= 2;
  EXPECT_FALSE(eval().quote);
}

TEST(TransposeCostModelTest, BarrierGroupsRejectPartialSlotsAndMixedWidths) {
  auto hw = makeTransposeProfile();
  auto profile = testCalibration();
  profile->barFixed = 10;
  profile->barSlope = 2;
  profile->barWarp = 5;
  profile->parallelSlope = 3;
  hw.transposeProfile = profile;
  hw.logicalProgramCountHint = 448;
  hw.physicalCoreCountHint = 56;
  hw.baseSimtWarpCount = 4;
  TransposeWorkload t;
  t.hasStaticGeometry = true;
  t.inputDivisibility = t.outputDivisibility = 16;
  t.sourceType = t.transposeType = t.outputType = "f32";
  t.elementBits = 32;
  t.layout = mlir::ascend::TransposeLayout::Dense;
  t.inputShape = {128, 16};
  t.order = {1, 0};
  t.logicalElements = 2048;
  auto eval = [&](int f) {
    return evaluateTransposeWorkload(t, hw.simd, StageMode::SIMT, true, f, &hw);
  };
  ASSERT_TRUE(eval(4).quote);
  EXPECT_DOUBLE_EQ(eval(4).quote->systemCycles, 242);
  EXPECT_EQ(eval(4).quote->internalBarriers, 1);
  hw.logicalProgramCountHint = 447;
  EXPECT_FALSE(eval(4).quote);
  hw.logicalProgramCountHint = 392;
  EXPECT_FALSE(eval(4).quote);
  hw.logicalProgramCountHint = 448;
  t.inputShape = {2, 8, 32};
  t.order = {0, 2, 1};
  t.logicalElements = 512;
  ASSERT_TRUE(eval(1).quote);
  EXPECT_DOUBLE_EQ(eval(1).quote->systemCycles, 16);
  EXPECT_FALSE(eval(4).quote);
  hw.baseSimtWarpCount = 2;
  t.inputShape = {8, 64};
  t.order = {1, 0};
  t.layout = mlir::ascend::TransposeLayout::StridedHalf;
  t.inputDivisibility = 8;
  t.outputDivisibility = 2;
  t.elementBits = 16;
  t.sourceType = t.transposeType = t.outputType = "f16";
  ASSERT_TRUE(eval(2).quote);
  EXPECT_DOUBLE_EQ(eval(2).quote->systemCycles, 79);
  EXPECT_DOUBLE_EQ(eval(2).tTransposeSystemCycles, 39.5);
  t.sourceType = "bf16";
  EXPECT_FALSE(eval(2).quote);
}

TEST(TransposeCostModelTest, DensePriceDependsOnLayoutNotPeripheralWork) {
  auto hw = makeTransposeProfile();
  hw.baseSimtWarpCount = 4;
  hw.transposeProfile = testCalibration();
  TransposeWorkload t;
  t.hasStaticGeometry = true;
  t.sourceType = t.transposeType = t.outputType = "f32";
  t.inputDivisibility = t.outputDivisibility = 16;
  t.elementBits = 32;
  t.layout = mlir::ascend::TransposeLayout::Dense;
  t.inputShape = {64, 32};
  t.order = {1, 0};
  t.logicalElements = 2048;
  auto eval = [&](StageMode mode) {
    return evaluateTransposeWorkload(t, hw.simd, mode, true, 1, &hw);
  };
  EXPECT_DOUBLE_EQ(eval(StageMode::SIMD).tTransposeSystemCycles, 2053);
  EXPECT_DOUBLE_EQ(eval(StageMode::SIMT).tTransposeSystemCycles, 34);
  auto flat = t;
  for (int w : {1, 2, 4}) {
    hw.baseSimtWarpCount = w;
    for (auto layout : {mlir::ascend::TransposeLayout::Dense,
                        mlir::ascend::TransposeLayout::DenseRows}) {
      t.layout = layout;
      EXPECT_DOUBLE_EQ(eval(StageMode::SIMD).tTransposeSystemCycles, 2053);
    }
    EXPECT_FALSE(t.canMergeWith(flat));
    EXPECT_FALSE(eval(StageMode::SIMT).quote);
    EXPECT_FALSE(
        evaluateTransposeWorkload(t, hw.simd, StageMode::SIMD, true, 2, &hw)
            .quote);
  }
  t.inputDivisibility = 8;
  EXPECT_FALSE(eval(StageMode::SIMD).quote);
  t = flat;
  t.count = 17;
  auto repeated = eval(StageMode::SIMD);
  ASSERT_TRUE(repeated.quote);
  EXPECT_DOUBLE_EQ(repeated.quote->systemCycles, 2053);
  t.count = 1;
  auto other = t;
  t.outputDivisibility = 2;
  EXPECT_FALSE(t.canMergeWith(other));
  EXPECT_FALSE(eval(StageMode::SIMD).quote);
  t = other;
  t.inputShape = {12, 32};
  t.logicalElements = 384;
  EXPECT_DOUBLE_EQ(eval(StageMode::SIMD).tTransposeSystemCycles, 453);
  t.inputShape = {2, 12, 16};
  t.order = {1, 0, 2};
  EXPECT_DOUBLE_EQ(eval(StageMode::SIMD).tTransposeSystemCycles, 31);
  t.order = {0, 2, 1};
  EXPECT_FALSE(eval(StageMode::SIMD).quote);
  llvm::json::Object incomplete{{"version", 1},
                                {"target", "Ascend950PR_9579"},
                                {"apply_single", true},
                                {"apply_w1", false}};
  EXPECT_FALSE(mlir::ascend::readTransposeProfile(nullptr, 1000));
  EXPECT_FALSE(mlir::ascend::readTransposeProfile(&incomplete, 1000));
}

TEST(TransposeCostModelTest,
     Scatter32UsesLockedRatesAndRejectsOtherMechanisms) {
  auto buffer = llvm::MemoryBuffer::getFile(
      TRITON_ASCEND_950PR_SIMD_SIMT_TEST_PROFILE_PATH);
  ASSERT_TRUE(bool(buffer));
  auto value = llvm::json::parse((*buffer)->getBuffer());
  ASSERT_TRUE(bool(value)) << llvm::toString(value.takeError());
  auto *object = value->getAsObject()->getObject("transpose_physical");
  auto hw = makeTransposeProfile();
  hw.transposeProfile = mlir::ascend::readTransposeProfile(object, 1000);
  ASSERT_TRUE(hw.transposeProfile && hw.transposeProfile->applyFusedAndW1);
  hw.physicalCoreCountHint = 56;
  hw.logicalProgramCountHint = 1024;
  auto t = fusedWork();
  auto quote = [&](int64_t x, int64_t y, int64_t f) {
    t.inputShape = {x, y};
    t.logicalElements = x * y;
    return evaluateTransposeWorkload(t, hw.simt, StageMode::SIMT, false, f, &hw)
        .quote;
  };
  auto q = quote(4, 128, 4);
  ASSERT_TRUE(q);
  EXPECT_NEAR(q->fullCycles, 279.414, 0.001);
  EXPECT_NEAR(q->tailCycles, 247.730, 0.01);
  EXPECT_NEAR(quote(4, 128, 1)->systemCycles, 151.900, 0.001);
  EXPECT_EQ(q->lastSlotPrograms, 17);
  EXPECT_EQ(q->programsPerSlot, 19);
  EXPECT_FALSE(quote(4, 64, 1));
  EXPECT_FALSE(quote(4, 128, 32));
  EXPECT_FALSE(quote(4, 256, 16));
  EXPECT_FALSE(quote(4, 128, 64));

  t.layout = mlir::ascend::TransposeLayout::StridedHalf;
  t.outputDivisibility = 2;
  t.elementBits = 16;
  t.truncElementBits = t.truncSegment = 0;
  for (auto type : {"f16", "bf16"}) {
    t.sourceType = t.transposeType = t.outputType = type;
    EXPECT_TRUE(quote(2, 256, 16));
    EXPECT_TRUE(quote(4, 256, 8));
    EXPECT_FALSE(quote(8, 64, 4));
    EXPECT_FALSE(quote(16, 32, 4));
    EXPECT_FALSE(quote(2, 512, 1));
    EXPECT_FALSE(quote(4, 128, 3));
  }
  t.outputType = "f32";
  EXPECT_FALSE(quote(4, 128, 1));
  object->erase("w1_tail_ticks");
  EXPECT_FALSE(mlir::ascend::readTransposeProfile(object, 1000));
}

TEST(TransposeCostModelTest, MissingLegalPriceRejectsTheWholePair) {
  mlir::ascend::StageCostModelSummary summary;
  summary.allSimd.legal = summary.allSimt.legal = true;
  summary.allSimtFactorPlans[1].legal = true;
  auto &stage = summary.stages.emplace_back();
  stage.workload.transposeWorkloads.push_back(fusedWork());
  for (auto mode : {StageMode::SIMD, StageMode::SIMT}) {
    auto &cost = stage.implementations.emplace_back();
    cost.implementation.mode = mode;
    auto &q = cost.resources.transposeQuotes.emplace_back();
    q.factor = 1;
    q.programsPerSlot = 74;
    q.family = mode == StageMode::SIMD ? "fused_short" : "w1_b16";
    q.fullCycles = 10;
  }
  EXPECT_TRUE(summary.hasCompleteTransposePair(false));
  summary.allSimtFactorPlans[64].legal = true;
  EXPECT_FALSE(summary.hasCompleteTransposePair(false));
  summary.allSimtFactorPlans[64].legal = false;
  EXPECT_TRUE(summary.hasCompleteTransposePair(false));
  auto &simd = stage.implementations.front().resources.transposeQuotes.front();
  simd.applied = simd.ownsTrunc = true;
  EXPECT_FALSE(summary.hasCompleteTransposePair(true));
  stage.implementations.back().resources.transposeQuotes.front().applied = true;
  EXPECT_TRUE(summary.hasCompleteTransposePair(true));
  simd.ownsTrunc = false;
  EXPECT_FALSE(summary.hasCompleteTransposePair(true));
}

} // namespace
