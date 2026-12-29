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
using mlir::ascend::isVerifiedSimdCubeTransposeTarget;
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
using mlir::ascend::TransposeOwner;
using mlir::ascend::TransposePricingMode;
using mlir::ascend::TransposeWorkload;

HardwareProfile makeTransposeProfile(bool verifiedCubeAbsorption = true) {
  HardwareProfile profile;
  profile.profileVersion = "transpose-ut-v1";
  profile.target = "Ascend950PR/dav-c310";
  profile.simdCubeTransposeAbsorptionVerified = verifiedCubeAbsorption;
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

TEST(TransposeCostModelTest, SingletonMovesPreserveLinearOrder) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition partition;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%a: tensor<1x128xf16>, %b: tensor<512x1xf32>,
                        %c: tensor<2x1x2xf32>) {
        %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<1x128xf16> -> tensor<128x1xf16>
        %ar = tt.trans %at {order = array<i32: 1, 0>} : tensor<128x1xf16> -> tensor<1x128xf16>
        %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<512x1xf32> -> tensor<1x512xf32>
        %br = tt.trans %bt {order = array<i32: 1, 0>} : tensor<1x512xf32> -> tensor<512x1xf32>
        %ct = tt.trans %c {order = array<i32: 1, 0, 2>} : tensor<2x1x2xf32> -> tensor<1x2x2xf32>
        %swap = tt.trans %c {order = array<i32: 2, 1, 0>} : tensor<2x1x2xf32> -> tensor<2x1x2xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, partition));
  const auto &work = partition.stages.front().workload;
  ASSERT_EQ(work.transposeWorkloads.size(), 1u);
  EXPECT_EQ(work.transposeWorkloads.front().order.front(), 2);
  EXPECT_EQ(work.transposeWorkloads.front().logicalElements, 4);
  auto it = work.operationCounts.find("layout.transpose");
  ASSERT_NE(it, work.operationCounts.end());
  EXPECT_DOUBLE_EQ(it->second.at(4), 1.0);
}

TEST(TransposeCostModelTest,
     SingletonMoveZeroesCostAndMatchesDirectReadAcrossTargets) {
  {
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition partition;
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
      module {
        func.func @kernel(%a: tensor<1x128xf16>) {
          %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<1x128xf16> -> tensor<128x1xf16>
          return
        }
      }
    )mlir",
                                                     context, mod, partition));
    const auto &work = partition.stages.front().workload;
    EXPECT_TRUE(work.transposeWorkloads.empty());
    EXPECT_EQ(work.operationCounts.find("layout.transpose"),
              work.operationCounts.end());

    auto table =
        StageCostEvaluator().evaluate(partition, makeTransposeProfile());
    ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
    for (StageMode mode : {StageMode::SIMD, StageMode::SIMT}) {
      const StageImplementationCost *impl = findImpl(*table, mode);
      ASSERT_NE(impl, nullptr);
      EXPECT_DOUBLE_EQ(impl->resources.compute, 0.0);
      EXPECT_DOUBLE_EQ(impl->resources.transpose, 0.0);
      EXPECT_DOUBLE_EQ(impl->resources.issue, 0.0);
    }
  }

  // Singleton-axis elision is a pure linear-order identity and applies
  // identically on verified and unverified targets.
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> transMod, ctrlMod;
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(R"mlir(
    module {
      tt.func public @kernel(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) {
        %r = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
        %r0 = tt.expand_dims %r {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
        %r1 = tt.expand_dims %r {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
        %ps = tt.splat %src : !tt.ptr<f16> -> tensor<1x128x!tt.ptr<f16>>
        %pd = tt.splat %dst : !tt.ptr<f16> -> tensor<128x1x!tt.ptr<f16>>
        %p0 = tt.addptr %ps, %r0 : tensor<1x128x!tt.ptr<f16>>, tensor<1x128xi32>
        %p1 = tt.addptr %pd, %r1 : tensor<128x1x!tt.ptr<f16>>, tensor<128x1xi32>
        %x = tt.load %p0 : tensor<1x128x!tt.ptr<f16>>
        %t = tt.trans %x {order = array<i32: 1, 0>} : tensor<1x128xf16> -> tensor<128x1xf16>
        tt.store %p1, %t : tensor<128x1x!tt.ptr<f16>>
        tt.return
      }
    }
  )mlir",
                                            context, transMod));
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(R"mlir(
    module {
      tt.func public @kernel(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) {
        %r = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
        %r1 = tt.expand_dims %r {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
        %ps = tt.splat %src : !tt.ptr<f16> -> tensor<128x1x!tt.ptr<f16>>
        %pd = tt.splat %dst : !tt.ptr<f16> -> tensor<128x1x!tt.ptr<f16>>
        %p0 = tt.addptr %ps, %r1 : tensor<128x1x!tt.ptr<f16>>, tensor<128x1xi32>
        %p1 = tt.addptr %pd, %r1 : tensor<128x1x!tt.ptr<f16>>, tensor<128x1xi32>
        %x = tt.load %p0 : tensor<128x1x!tt.ptr<f16>>
        tt.store %p1, %x : tensor<128x1x!tt.ptr<f16>>
        tt.return
      }
    }
  )mlir",
                                            context, ctrlMod));

  for (llvm::StringRef target : {"Ascend950PR_9579", ""}) {
    SCOPED_TRACE(target.str());
    SimdSimtCostModelOptions opts;
    opts.profilePath = TRITON_ASCEND_950PR_SIMD_SIMT_TEST_PROFILE_PATH;
    opts.actualTarget = target.str();
    opts.numWarps = 4;
    opts.compileOn91095 = true;
    opts.wholeKernelSuperblockMaterializable = true;
    opts.logicalProgramCountHint = 112;
    opts.physicalVectorCoreCountHint = 56;
    opts.physicalAiCoreCountHint = 28;
    auto transRep = analyzeSimdSimtCandidates(*transMod, opts);
    auto ctrlRep = analyzeSimdSimtCandidates(*ctrlMod, opts);
    ASSERT_TRUE(static_cast<bool>(transRep))
        << llvm::toString(transRep.takeError());
    ASSERT_TRUE(static_cast<bool>(ctrlRep))
        << llvm::toString(ctrlRep.takeError());
    for (const LogicalStageCost &st : transRep->stageModel.stages)
      EXPECT_TRUE(st.workload.transposeWorkloads.empty());
    EXPECT_NEAR(transRep->candidateElapsedCosts.allSimd,
                ctrlRep->candidateElapsedCosts.allSimd, 1e-6);
    EXPECT_NEAR(transRep->candidateElapsedCosts.allSimtOnly,
                ctrlRep->candidateElapsedCosts.allSimtOnly, 1e-6);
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
  EXPECT_EQ(transWork.transposeWorkloads.front().owner, TransposeOwner::DotRhs);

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
  EXPECT_EQ(work.transposeWorkloads.front().owner, TransposeOwner::DotRhs);

  auto table = StageCostEvaluator().evaluate(partition, makeTransposeProfile());
  ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
  const StageImplementationCost *simd = findImpl(*table, StageMode::SIMD);
  const StageImplementationCost *simt = findImpl(*table, StageMode::SIMT);
  ASSERT_NE(simd, nullptr);
  ASSERT_NE(simt, nullptr);
  EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
  EXPECT_GT(simt->resources.transpose, 0.0);
}

TEST(TransposeCostModelTest, CubeOwnsDirectMatrixInputsOnVerifiedSimd) {
  auto check = [](llvm::StringRef ir, TransposeOwner owner) {
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition partition;
    ASSERT_NO_FATAL_FAILURE(
        analyzeSingleStageFromIR(ir, context, mod, partition));
    const auto &work = partition.stages.front().workload;
    ASSERT_EQ(work.transposeWorkloads.size(), 1u);
    const auto &tw = work.transposeWorkloads.front();
    EXPECT_EQ(tw.owner, owner);
    auto profile = makeTransposeProfile();
    EXPECT_GT(evaluateTransposeWorkload(tw, profile.simd, StageMode::SIMD)
                  .tTransposeSystemCycles,
              0.0);
    auto table = StageCostEvaluator().evaluate(partition, profile);
    ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
    auto *simd = findImpl(*table, StageMode::SIMD);
    auto *simt = findImpl(*table, StageMode::SIMT);
    ASSERT_NE(simd, nullptr);
    ASSERT_NE(simt, nullptr);
    EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
    EXPECT_GT(simt->resources.transpose, 0.0);
    EXPECT_TRUE(simd->resources.hasAbsorbedDotLhs);
    EXPECT_EQ(simd->resources.hasAbsorbedDotRhs,
              owner == TransposeOwner::DotBoth);
  };
  check(R"mlir(
    module {
      func.func @kernel(%q: tensor<128x16xbf16>, %k: tensor<128x128xbf16>,
                        %acc: tensor<16x128xf32>) {
        %qt = tt.trans %q {order = array<i32: 1, 0>} : tensor<128x16xbf16> -> tensor<16x128xbf16>
        %out = tt.dot %qt, %k, %acc : tensor<16x128xbf16> * tensor<128x128xbf16> -> tensor<16x128xf32>
        return
      }
    }
  )mlir",
        TransposeOwner::DotLhs);
  check(R"mlir(
    module {
      func.func @kernel(%a: tensor<32x32xf16>, %acc: tensor<32x32xf32>) {
        %t = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
        %x = tt.dot %t, %t, %acc : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        %y = tt.dot %a, %t, %x : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        return
      }
    }
  )mlir",
        TransposeOwner::DotBoth);
}

TEST(TransposeCostModelTest, DotLhsGuardrailsAndBothSerializationContract) {
  auto checkRefused = [](llvm::StringRef label, llvm::StringRef ir) {
    SCOPED_TRACE(label.str());
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition partition;
    ASSERT_NO_FATAL_FAILURE(
        analyzeSingleStageFromIR(ir, context, mod, partition));
    const auto &work = partition.stages.front().workload;
    ASSERT_EQ(work.transposeWorkloads.size(), 1u);
    EXPECT_EQ(work.transposeWorkloads.front().owner,
              TransposeOwner::Materialized);
  };
  checkRefused("lhs_non_f32_accumulator", R"mlir(
    module {
      func.func @kernel(%a: tensor<32x32xf16>, %b: tensor<32x32xf16>,
                        %acc: tensor<32x32xf16>) {
        %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
        %out = tt.dot %at, %b, %acc : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf16>
        return
      }
    }
  )mlir");
  checkRefused("lhs_fp32_input", R"mlir(
    module {
      func.func @kernel(%a: tensor<32x32xf32>, %b: tensor<32x32xf32>,
                        %acc: tensor<32x32xf32>) {
        %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x32xf32> -> tensor<32x32xf32>
        %out = tt.dot %at, %b, %acc : tensor<32x32xf32> * tensor<32x32xf32> -> tensor<32x32xf32>
        return
      }
    }
  )mlir");
  checkRefused("lhs_dot_scaled", R"mlir(
    module {
      func.func @kernel(%a: tensor<64x16xbf16>, %b: tensor<64x64xbf16>,
                        %acc: tensor<16x64xf32>) {
        %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<64x16xbf16> -> tensor<16x64xbf16>
        %out = tt.dot_scaled %at, %b, %acc lhs = bf16 rhs = bf16 {fastMath = false} : tensor<16x64xbf16> * tensor<64x64xbf16> -> tensor<16x64xf32>
        return
      }
    }
  )mlir");

  // Verify JSON fields, merge keys, and stage formulaEvidence for DotLhs and
  // DotBoth (including preserving `direct_simd_cube_dot_rhs_only == false`).
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition partition;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%a: tensor<32x32xf16>, %b: tensor<32x32xf16>,
                        %acc: tensor<32x32xf32>) {
        %tl = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
        %tb = tt.trans %b {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
        %x = tt.dot %tl, %b, %acc : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        %y = tt.dot %tb, %tb, %x : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        return
      }
    }
  )mlir",
                                                   context, mod, partition));
  const auto &work = partition.stages.front().workload;
  ASSERT_EQ(work.transposeWorkloads.size(), 2u);
  const auto &lhsWork = work.transposeWorkloads[0];
  const auto &bothWork = work.transposeWorkloads[1];
  EXPECT_EQ(lhsWork.owner, TransposeOwner::DotLhs);
  EXPECT_EQ(bothWork.owner, TransposeOwner::DotBoth);
  EXPECT_FALSE(lhsWork.canMergeWith(bothWork));

  llvm::json::Object lhsJson = lhsWork.toJSON();
  EXPECT_EQ(lhsJson.getBoolean("direct_simd_cube_dot_lhs_only"),
            std::optional<bool>(true));
  EXPECT_EQ(lhsJson.getBoolean("direct_simd_cube_dot_rhs_only"),
            std::optional<bool>(false));
  EXPECT_EQ(lhsJson.getBoolean("direct_simd_cube_dot_both"),
            std::optional<bool>(false));

  llvm::json::Object bothJson = bothWork.toJSON();
  EXPECT_EQ(bothJson.getBoolean("direct_simd_cube_dot_both"),
            std::optional<bool>(true));
  EXPECT_EQ(bothJson.getBoolean("direct_simd_cube_dot_rhs_only"),
            std::optional<bool>(false));
  EXPECT_EQ(bothJson.getBoolean("direct_simd_cube_dot_lhs_only"),
            std::optional<bool>(false));

  auto table = StageCostEvaluator().evaluate(partition, makeTransposeProfile());
  ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
  const StageImplementationCost *simd = findImpl(*table, StageMode::SIMD);
  ASSERT_NE(simd, nullptr);
  EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
  EXPECT_NE(simd->formulaEvidence.find("transpose:cube_dot_lhs_absorbed"),
            std::string::npos);
  EXPECT_NE(simd->formulaEvidence.find("transpose:cube_dot_rhs_absorbed"),
            std::string::npos);
}

TEST(TransposeCostModelTest,
     LoopHoistedDotLhsAbsorbedOnSimdAndGuardedByLocalSimt) {
  constexpr llvm::StringLiteral kLoopHoistedDotLhsIR = R"mlir(
    module {
      tt.func public @kernel(%pa: tensor<32x16x!tt.ptr<f16>>,
                             %pb: tensor<32x16x!tt.ptr<f16>>,
                             %po: tensor<16x16x!tt.ptr<f32>>) {
        %c0 = arith.constant 0 : i32
        %c1 = arith.constant 1 : i32
        %c4 = arith.constant 4 : i32
        %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
        %a = tt.load %pa : tensor<32x16x!tt.ptr<f16>>
        %b = tt.load %pb : tensor<32x16x!tt.ptr<f16>>
        %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x16xf16> -> tensor<16x32xf16>
        scf.for %i = %c0 to %c4 step %c1 : i32 {
          %d = tt.dot %at, %b, %cst : tensor<16x32xf16> * tensor<32x16xf16> -> tensor<16x16xf32>
          tt.store %po, %d : tensor<16x16x!tt.ptr<f32>>
        }
        tt.return
      }
    }
  )mlir";

  for (bool anchorLocalSimt : {false, true}) {
    SCOPED_TRACE(anchorLocalSimt ? "local_simt_guarded" : "simd_hoisted");
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition part;
    ASSERT_NO_FATAL_FAILURE(partitionWithLocalSimtLoop(
        kLoopHoistedDotLhsIR, context, mod, anchorLocalSimt, part));
    const LogicalStage *txStage = nullptr;
    for (const LogicalStage &st : part.stages)
      if (!st.workload.transposeWorkloads.empty())
        txStage = &st;
    ASSERT_NE(txStage, nullptr);
    ASSERT_EQ(txStage->workload.transposeWorkloads.size(), 1u);
    EXPECT_EQ(txStage->workload.transposeWorkloads.front().owner,
              anchorLocalSimt ? TransposeOwner::Materialized
                              : TransposeOwner::DotLhs);

    auto table = StageCostEvaluator().evaluate(part, makeTransposeProfile());
    ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
    const StageImplementationCost *simd =
        findImpl(*table, StageMode::SIMD, txStage->id);
    const StageImplementationCost *simt =
        findImpl(*table, StageMode::SIMT, txStage->id);
    ASSERT_NE(simd, nullptr);
    ASSERT_NE(simt, nullptr);
    EXPECT_GT(simt->resources.transpose, 0.0);
    if (anchorLocalSimt) {
      EXPECT_GT(simd->resources.transpose, 0.0);
    } else {
      EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
      EXPECT_NE(simd->formulaEvidence.find("transpose:cube_dot_lhs_absorbed"),
                std::string::npos);
    }
  }
}

TEST(TransposeCostModelTest,
     RealEntryGatesDotLhsOnActualTargetWithoutCacheLeak) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> transMod, ctrlMod;
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(R"mlir(
    module {
      tt.func public @kernel(%pa: tensor<32x32x!tt.ptr<bf16>>,
                             %pb: tensor<32x64x!tt.ptr<bf16>>,
                             %po: tensor<32x64x!tt.ptr<f32>>) {
        %acc = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
        %a = tt.load %pa : tensor<32x32x!tt.ptr<bf16>>
        %b = tt.load %pb : tensor<32x64x!tt.ptr<bf16>>
        %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x32xbf16> -> tensor<32x32xbf16>
        %out = tt.dot %at, %b, %acc : tensor<32x32xbf16> * tensor<32x64xbf16> -> tensor<32x64xf32>
        tt.store %po, %out : tensor<32x64x!tt.ptr<f32>>
        tt.return
      }
    }
  )mlir",
                                            context, transMod));
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(R"mlir(
    module {
      tt.func public @kernel(%pa: tensor<32x32x!tt.ptr<bf16>>,
                             %pb: tensor<32x64x!tt.ptr<bf16>>,
                             %po: tensor<32x64x!tt.ptr<f32>>) {
        %acc = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
        %at = tt.load %pa : tensor<32x32x!tt.ptr<bf16>>
        %b = tt.load %pb : tensor<32x64x!tt.ptr<bf16>>
        %out = tt.dot %at, %b, %acc : tensor<32x32xbf16> * tensor<32x64xbf16> -> tensor<32x64xf32>
        tt.store %po, %out : tensor<32x64x!tt.ptr<f32>>
        tt.return
      }
    }
  )mlir",
                                            context, ctrlMod));

  auto makeOpts = [](llvm::StringRef actualTarget) {
    SimdSimtCostModelOptions opts;
    opts.profilePath = TRITON_ASCEND_950PR_SIMD_SIMT_TEST_PROFILE_PATH;
    opts.actualTarget = actualTarget.str();
    opts.numWarps = 4;
    opts.compileOn91095 = true;
    opts.logicalProgramCountHint = 112;
    opts.physicalVectorCoreCountHint = 56;
    opts.physicalAiCoreCountHint = 28;
    return opts;
  };
  auto findSimdTx =
      [](const SimdSimtCostReport &report) -> const StageImplementationCost * {
    for (const LogicalStageCost &st : report.stageModel.stages) {
      if (st.workload.transposeWorkloads.empty())
        continue;
      for (const StageImplementationCost &impl : st.implementations)
        if (impl.implementation.mode == StageMode::SIMD &&
            !impl.implementation.localScope &&
            impl.implementation.superblockFactor == 1)
          return &impl;
    }
    return nullptr;
  };

  auto ctrl = analyzeSimdSimtCandidates(*ctrlMod, makeOpts("Ascend950PR_9579"));
  auto first =
      analyzeSimdSimtCandidates(*transMod, makeOpts("Ascend950PR_9579"));
  auto empty = analyzeSimdSimtCandidates(*transMod, makeOpts(""));
  auto second =
      analyzeSimdSimtCandidates(*transMod, makeOpts("Ascend950PR_9579"));
  auto unverified =
      analyzeSimdSimtCandidates(*transMod, makeOpts("Ascend950PR_9589"));
  ASSERT_TRUE(static_cast<bool>(ctrl)) << llvm::toString(ctrl.takeError());
  ASSERT_TRUE(static_cast<bool>(first)) << llvm::toString(first.takeError());
  ASSERT_TRUE(static_cast<bool>(empty)) << llvm::toString(empty.takeError());
  ASSERT_TRUE(static_cast<bool>(second)) << llvm::toString(second.takeError());
  ASSERT_TRUE(static_cast<bool>(unverified))
      << llvm::toString(unverified.takeError());

  const StageImplementationCost *firstSimd = findSimdTx(*first);
  const StageImplementationCost *emptySimd = findSimdTx(*empty);
  const StageImplementationCost *secondSimd = findSimdTx(*second);
  const StageImplementationCost *unverifiedSimd = findSimdTx(*unverified);
  ASSERT_NE(firstSimd, nullptr);
  ASSERT_NE(emptySimd, nullptr);
  ASSERT_NE(secondSimd, nullptr);
  ASSERT_NE(unverifiedSimd, nullptr);

  EXPECT_DOUBLE_EQ(firstSimd->resources.transpose, 0.0);
  EXPECT_NE(firstSimd->formulaEvidence.find("transpose:cube_dot_lhs_absorbed"),
            std::string::npos);
  EXPECT_NEAR(first->candidateElapsedCosts.allSimd,
              ctrl->candidateElapsedCosts.allSimd, 1e-6);

  EXPECT_GT(emptySimd->resources.transpose, 0.0);
  EXPECT_GT(empty->candidateElapsedCosts.allSimd,
            first->candidateElapsedCosts.allSimd);
  EXPECT_DOUBLE_EQ(unverifiedSimd->resources.transpose,
                   emptySimd->resources.transpose);
  EXPECT_DOUBLE_EQ(secondSimd->resources.transpose, 0.0);
  EXPECT_DOUBLE_EQ(second->candidateElapsedCosts.allSimd,
                   first->candidateElapsedCosts.allSimd);
}

TEST(TransposeCostModelTest, FixpipeRequiresExclusiveContiguousGmWrite) {
  constexpr llvm::StringLiteral plain = R"mlir(
    module {
      func.func @kernel(%p: !tt.ptr<f32>, %a: tensor<32x32xf16>,
                        %b: tensor<32x32xf16>, %bias: tensor<32x32xf32>,
                        %mask: tensor<32x32xi1>) {
        %zero = arith.constant dense<0.0> : tensor<32x32xf32>
        %pitch = arith.constant dense<32> : tensor<32x1xi32>
        %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %r = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %c = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %offset = arith.muli %r, %pitch : tensor<32x1xi32>
        %base = tt.splat %p : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
        %rp = tt.addptr %base, %offset : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
        %ptr = tt.broadcast %rp : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
        %col = tt.broadcast %c : tensor<1x32xi32> -> tensor<32x32xi32>
        %dst = tt.addptr %ptr, %col : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
        %d = tt.dot %a, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        %t = tt.trans %d {order = array<i32: 1, 0>} : tensor<32x32xf32> -> tensor<32x32xf32>
        tt.store %dst, %t : tensor<32x32x!tt.ptr<f32>>
        return
      }
    }
  )mlir";

  auto check = [&](llvm::StringRef before, llvm::StringRef after) {
    std::string ir = plain.str();
    bool accepted = before.empty();
    if (!accepted)
      ir.replace(ir.find(before.str()), before.size(), after.str());
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition part;
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(ir, context, mod, part));
    const auto &work = part.stages.front().workload;
    ASSERT_EQ(work.transposeWorkloads.size(), 1u);
    const auto &tw = work.transposeWorkloads.front();
    EXPECT_EQ(tw.owner, accepted ? TransposeOwner::FixpipeGM
                                 : TransposeOwner::Materialized);
    auto profile = makeTransposeProfile();
    for (bool verified : {true, false}) {
      for (auto mode : {StageMode::SIMD, StageMode::SIMT}) {
        auto price = evaluateTransposeWorkload(
            tw, mode == StageMode::SIMD ? profile.simd : profile.simt, mode,
            verified);
        bool absorbed = accepted && verified && mode == StageMode::SIMD;
        EXPECT_EQ(price.pricingMode == TransposePricingMode::FixpipeGMAbsorbed,
                  absorbed);
        EXPECT_EQ(price.tTransposeSystemCycles == 0, absorbed);
        EXPECT_EQ(price.issueWorkElements == 0, absorbed);
      }
    }
  };
  check("", "");
  check("dense<0.0>", "dense<-0.0>");
  check("dense<0.0>", "dense<1.0>");
  check("%b, %zero", "%b, %bias");
  check("dense<32>", "dense<64>");
  check("tt.store %dst, %t", "tt.store %dst, %t, %mask");
  check("%t = tt.trans", "%other = arith.negf %d : tensor<32x32xf32>\n"
                         "        %t = tt.trans");
  check("tt.store %dst", "%other = arith.negf %t : tensor<32x32xf32>\n"
                         "        tt.store %dst");
}

TEST(TransposeCostModelTest, FixpipeEnforcesTileAlignmentAndElementLimit) {
  auto checkShape = [](int64_t m, int64_t n, bool expected) {
    SCOPED_TRACE(std::to_string(m) + "x" + std::to_string(n));
    std::string ir =
        R"mlir(
      module {
        func.func @kernel(%p: !tt.ptr<f32>, %a: tensor<)mlir" +
        std::to_string(m) + R"mlir(x32xf16>,
                          %b: tensor<32x)mlir" +
        std::to_string(n) + R"mlir(xf16>) {
          %zero = arith.constant dense<0.0> : tensor<)mlir" +
        std::to_string(m) + "x" + std::to_string(n) + R"mlir(xf32>
          %pitch = arith.constant dense<)mlir" +
        std::to_string(m) + R"mlir(> : tensor<)mlir" + std::to_string(n) +
        R"mlir(x1xi32>
          %rn = tt.make_range {start = 0 : i32, end = )mlir" +
        std::to_string(n) + R"mlir( : i32} : tensor<)mlir" + std::to_string(n) +
        R"mlir(xi32>
          %rm = tt.make_range {start = 0 : i32, end = )mlir" +
        std::to_string(m) + R"mlir( : i32} : tensor<)mlir" + std::to_string(m) +
        R"mlir(xi32>
          %r = tt.expand_dims %rn {axis = 1 : i32} : tensor<)mlir" +
        std::to_string(n) + R"mlir(xi32> -> tensor<)mlir" + std::to_string(n) +
        R"mlir(x1xi32>
          %c = tt.expand_dims %rm {axis = 0 : i32} : tensor<)mlir" +
        std::to_string(m) + R"mlir(xi32> -> tensor<1x)mlir" +
        std::to_string(m) + R"mlir(xi32>
          %offset = arith.muli %r, %pitch : tensor<)mlir" +
        std::to_string(n) + R"mlir(x1xi32>
          %base = tt.splat %p : !tt.ptr<f32> -> tensor<)mlir" +
        std::to_string(n) + R"mlir(x1x!tt.ptr<f32>>
          %rp = tt.addptr %base, %offset : tensor<)mlir" +
        std::to_string(n) + R"mlir(x1x!tt.ptr<f32>>, tensor<)mlir" +
        std::to_string(n) + R"mlir(x1xi32>
          %ptr = tt.broadcast %rp : tensor<)mlir" +
        std::to_string(n) + R"mlir(x1x!tt.ptr<f32>> -> tensor<)mlir" +
        std::to_string(n) + "x" + std::to_string(m) +
        R"mlir(x!tt.ptr<f32>>
          %col = tt.broadcast %c : tensor<1x)mlir" +
        std::to_string(m) + R"mlir(xi32> -> tensor<)mlir" + std::to_string(n) +
        "x" + std::to_string(m) + R"mlir(xi32>
          %dst = tt.addptr %ptr, %col : tensor<)mlir" +
        std::to_string(n) + "x" + std::to_string(m) +
        R"mlir(x!tt.ptr<f32>>, tensor<)mlir" + std::to_string(n) + "x" +
        std::to_string(m) + R"mlir(xi32>
          %d = tt.dot %a, %b, %zero : tensor<)mlir" +
        std::to_string(m) + R"mlir(x32xf16> * tensor<32x)mlir" +
        std::to_string(n) + R"mlir(xf16> -> tensor<)mlir" + std::to_string(m) +
        "x" + std::to_string(n) + R"mlir(xf32>
          %t = tt.trans %d {order = array<i32: 1, 0>} : tensor<)mlir" +
        std::to_string(m) + "x" + std::to_string(n) +
        R"mlir(xf32> -> tensor<)mlir" + std::to_string(n) + "x" +
        std::to_string(m) + R"mlir(xf32>
          tt.store %dst, %t : tensor<)mlir" +
        std::to_string(n) + "x" + std::to_string(m) +
        R"mlir(x!tt.ptr<f32>>
          return
        }
      }
    )mlir";
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition part;
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(ir, context, mod, part));
    const auto &work = part.stages.front().workload;
    ASSERT_EQ(work.transposeWorkloads.size(), 1u);
    EXPECT_EQ(work.transposeWorkloads.front().owner,
              expected ? TransposeOwner::FixpipeGM
                       : TransposeOwner::Materialized);
  };
  checkShape(32, 32, true);
  checkShape(64, 32, true);
  checkShape(128, 64, true);
  checkShape(64, 128, true);
  checkShape(16, 32, false);
  checkShape(48, 32, false);
  checkShape(96, 96, false);
  checkShape(128, 128, false);
  checkShape(256, 32, false);
}

TEST(
    TransposeCostModelTest,
    FixpipePlainCubeBodyAcceptsAutoBlockifyAndInputTransRejectsVectorAndKLoop) {
  // Positive: AutoBlockify v1 loop with simultaneous A, B, and Fixpipe output
  // transposes (all three absorbed on verified SIMD).
  {
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition part;
    ASSERT_NO_FATAL_FAILURE(partitionWithLocalSimtLoop(R"mlir(
      module {
        tt.func public @kernel(%pa: tensor<32x32x!tt.ptr<f16>>,
                               %pb: tensor<32x32x!tt.ptr<f16>>,
                               %pd: !tt.ptr<f32>)
            attributes {ta.auto_blockify_v1, ta.auto_blockify_v1.superblock_factor = 1 : i32} {
          %c0 = arith.constant 0 : i32
          %c1 = arith.constant 1 : i32
          %c4 = arith.constant 4 : i32
          scf.for %iv = %c0 to %c4 step %c1 : i32 {
            %zero = arith.constant dense<0.0> : tensor<32x32xf32>
            %pitch = arith.constant dense<32> : tensor<32x1xi32>
            %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
            %r = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
            %c = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
            %off = arith.muli %r, %pitch : tensor<32x1xi32>
            %base = tt.splat %pd : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
            %rp = tt.addptr %base, %off : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
            %ptr = tt.broadcast %rp : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
            %col = tt.broadcast %c : tensor<1x32xi32> -> tensor<32x32xi32>
            %dst = tt.addptr %ptr, %col : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
            %a = tt.load %pa : tensor<32x32x!tt.ptr<f16>>
            %b = tt.load %pb : tensor<32x32x!tt.ptr<f16>>
            %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
            %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
            %d = tt.dot %at, %bt, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
            %dt = tt.trans %d {order = array<i32: 1, 0>} : tensor<32x32xf32> -> tensor<32x32xf32>
            tt.store %dst, %dt : tensor<32x32x!tt.ptr<f32>>
          } {ta.auto_blockify_v1.loop, ta.auto_blockify_v1.schedule, ta.auto_blockify_v1.superblock_factor = 1 : i32}
          tt.return
        }
      }
    )mlir",
                                                       context, mod, false,
                                                       part));
    bool sawLhs = false, sawRhs = false, sawFixpipe = false;
    for (const LogicalStage &st : part.stages) {
      for (const TransposeWorkload &tw : st.workload.transposeWorkloads) {
        if (tw.owner == TransposeOwner::DotLhs)
          sawLhs = true;
        if (tw.owner == TransposeOwner::DotRhs)
          sawRhs = true;
        if (tw.owner == TransposeOwner::FixpipeGM)
          sawFixpipe = true;
      }
    }
    EXPECT_TRUE(sawLhs);
    EXPECT_TRUE(sawRhs);
    EXPECT_TRUE(sawFixpipe);
    auto table = StageCostEvaluator().evaluate(part, makeTransposeProfile());
    ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());
    for (const LogicalStageCost &st : table->stages) {
      if (const StageImplementationCost *simd =
              findImpl(*table, StageMode::SIMD, st.id))
        EXPECT_DOUBLE_EQ(simd->resources.transpose, 0.0);
    }
  }

  // Negatives: K-loop epilogue, post-trans cast, pointwise addf in body, and
  // masked load in body must all stay Materialized.
  auto checkFixpipeRefused = [](llvm::StringRef label, llvm::StringRef ir) {
    SCOPED_TRACE(label.str());
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    StagePartition part;
    ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(ir, context, mod, part));
    ASSERT_EQ(part.stages.front().workload.transposeWorkloads.size(), 1u);
    EXPECT_EQ(part.stages.front().workload.transposeWorkloads.front().owner,
              TransposeOwner::Materialized);
  };
  checkFixpipeRefused("k_loop_accumulated_epilogue", R"mlir(
    module {
      func.func @kernel(%p: !tt.ptr<f32>, %a: tensor<32x32xf16>,
                        %b: tensor<32x32xf16>) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %zero = arith.constant dense<0.0> : tensor<32x32xf32>
        %pitch = arith.constant dense<32> : tensor<32x1xi32>
        %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %r = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %c = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %off = arith.muli %r, %pitch : tensor<32x1xi32>
        %base = tt.splat %p : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
        %rp = tt.addptr %base, %off : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
        %ptr = tt.broadcast %rp : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
        %col = tt.broadcast %c : tensor<1x32xi32> -> tensor<32x32xi32>
        %dst = tt.addptr %ptr, %col : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
        %acc = scf.for %iv = %c0 to %c4 step %c1 iter_args(%cur = %zero) -> (tensor<32x32xf32>) {
          %next = tt.dot %a, %b, %cur : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
          scf.yield %next : tensor<32x32xf32>
        }
        %t = tt.trans %acc {order = array<i32: 1, 0>} : tensor<32x32xf32> -> tensor<32x32xf32>
        tt.store %dst, %t : tensor<32x32x!tt.ptr<f32>>
        return
      }
    }
  )mlir");
  checkFixpipeRefused("post_trans_cast", R"mlir(
    module {
      func.func @kernel(%p: !tt.ptr<f16>, %a: tensor<32x32xf16>,
                        %b: tensor<32x32xf16>) {
        %zero = arith.constant dense<0.0> : tensor<32x32xf32>
        %pitch = arith.constant dense<32> : tensor<32x1xi32>
        %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %r = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %c = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %off = arith.muli %r, %pitch : tensor<32x1xi32>
        %base = tt.splat %p : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %rp = tt.addptr %base, %off : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %ptr = tt.broadcast %rp : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
        %col = tt.broadcast %c : tensor<1x32xi32> -> tensor<32x32xi32>
        %dst = tt.addptr %ptr, %col : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
        %d = tt.dot %a, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        %t = tt.trans %d {order = array<i32: 1, 0>} : tensor<32x32xf32> -> tensor<32x32xf32>
        %narrow = arith.truncf %t : tensor<32x32xf32> to tensor<32x32xf16>
        tt.store %dst, %narrow : tensor<32x32x!tt.ptr<f16>>
        return
      }
    }
  )mlir");
  checkFixpipeRefused("extra_vector_addf_in_body", R"mlir(
    module {
      func.func @kernel(%p: !tt.ptr<f32>, %a: tensor<32x32xf16>,
                        %b: tensor<32x32xf16>, %v: tensor<32x32xf32>) {
        %zero = arith.constant dense<0.0> : tensor<32x32xf32>
        %pitch = arith.constant dense<32> : tensor<32x1xi32>
        %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %r = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %c = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %off = arith.muli %r, %pitch : tensor<32x1xi32>
        %base = tt.splat %p : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
        %rp = tt.addptr %base, %off : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
        %ptr = tt.broadcast %rp : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
        %col = tt.broadcast %c : tensor<1x32xi32> -> tensor<32x32xi32>
        %dst = tt.addptr %ptr, %col : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
        %side = arith.addf %v, %zero : tensor<32x32xf32>
        %d = tt.dot %a, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        %t = tt.trans %d {order = array<i32: 1, 0>} : tensor<32x32xf32> -> tensor<32x32xf32>
        tt.store %dst, %t : tensor<32x32x!tt.ptr<f32>>
        return
      }
    }
  )mlir");
  checkFixpipeRefused("masked_load_in_body", R"mlir(
    module {
      func.func @kernel(%p: !tt.ptr<f32>, %pa: tensor<32x32x!tt.ptr<f16>>,
                        %m: tensor<32x32xi1>, %b: tensor<32x32xf16>) {
        %zero = arith.constant dense<0.0> : tensor<32x32xf32>
        %pitch = arith.constant dense<32> : tensor<32x1xi32>
        %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %r = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %c = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %off = arith.muli %r, %pitch : tensor<32x1xi32>
        %base = tt.splat %p : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
        %rp = tt.addptr %base, %off : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
        %ptr = tt.broadcast %rp : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
        %col = tt.broadcast %c : tensor<1x32xi32> -> tensor<32x32xi32>
        %dst = tt.addptr %ptr, %col : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
        %a = tt.load %pa, %m : tensor<32x32x!tt.ptr<f16>>
        %d = tt.dot %a, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        %t = tt.trans %d {order = array<i32: 1, 0>} : tensor<32x32xf32> -> tensor<32x32xf32>
        tt.store %dst, %t : tensor<32x32x!tt.ptr<f32>>
        return
      }
    }
  )mlir");
}

TEST(TransposeCostModelTest, FixpipeCrossStageGuardChecksConsumerStage) {
  constexpr llvm::StringLiteral kFixpipeIr = R"mlir(
    module {
      tt.func public @kernel(%pa: tensor<32x32x!tt.ptr<f16>>,
                             %pb: tensor<32x64x!tt.ptr<f16>>,
                             %p: !tt.ptr<f32>) {
        %zero = arith.constant dense<0.0> : tensor<32x64xf32>
        %pitch = arith.constant dense<32> : tensor<64x1xi32>
        %i32 = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %i64 = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
        %r = tt.expand_dims %i64 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
        %c = tt.expand_dims %i32 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %off = arith.muli %r, %pitch : tensor<64x1xi32>
        %base = tt.splat %p : !tt.ptr<f32> -> tensor<64x1x!tt.ptr<f32>>
        %rp = tt.addptr %base, %off : tensor<64x1x!tt.ptr<f32>>, tensor<64x1xi32>
        %ptr = tt.broadcast %rp : tensor<64x1x!tt.ptr<f32>> -> tensor<64x32x!tt.ptr<f32>>
        %col = tt.broadcast %c : tensor<1x32xi32> -> tensor<64x32xi32>
        %dst = tt.addptr %ptr, %col : tensor<64x32x!tt.ptr<f32>>, tensor<64x32xi32>
        %a = tt.load %pa : tensor<32x32x!tt.ptr<f16>>
        %b = tt.load %pb : tensor<32x64x!tt.ptr<f16>>
        %d = tt.dot %a, %b, %zero : tensor<32x32xf16> * tensor<32x64xf16> -> tensor<32x64xf32>
        %t = tt.trans %d {order = array<i32: 1, 0>} : tensor<32x64xf32> -> tensor<64x32xf32>
        tt.store %dst, %t : tensor<64x32x!tt.ptr<f32>>
        tt.return
      }
    }
  )mlir";

  for (bool anchorStoreLocalSimt : {false, true}) {
    SCOPED_TRACE(anchorStoreLocalSimt ? "store_local_simt" : "store_simd");
    mlir::MLIRContext context;
    mlir::OwningOpRef<mlir::ModuleOp> mod;
    ASSERT_NO_FATAL_FAILURE(parseTritonModule(kFixpipeIr, context, mod));
    SimtAnchorPlan plan;
    StagePartitionerOptions opts;
    if (anchorStoreLocalSimt) {
      mlir::Operation *storeOp = nullptr;
      mod->walk([&](mlir::Operation *op) {
        if (op->getName().getStringRef() == "tt.store")
          storeOp = op;
      });
      ASSERT_NE(storeOp, nullptr);
      SimtAnchorDescriptor anchor;
      anchor.operation = storeOp;
      anchor.scopeOperations.push_back(storeOp);
      anchor.scopeInsertionPoint = storeOp;
      anchor.kind = SimtAnchorKind::LoadedIndexDependentMemory;
      anchor.lowerability.mixed = true;
      anchor.materializable = true;
      plan.anchors.push_back(anchor);
      opts.scopeSuperblockMaterializable = true;
    }
    auto partOrErr = StagePartitioner().partition(*mod, plan, opts);
    ASSERT_TRUE(static_cast<bool>(partOrErr))
        << llvm::toString(partOrErr.takeError());
    const LogicalStage *txStage = nullptr;
    const LogicalStage *storeStage = nullptr;
    for (const LogicalStage &st : partOrErr->stages) {
      if (!st.workload.transposeWorkloads.empty())
        txStage = &st;
      if (st.workload.storeOperations > 0.0)
        storeStage = &st;
    }
    ASSERT_NE(txStage, nullptr);
    ASSERT_NE(storeStage, nullptr);
    ASSERT_NE(txStage, storeStage);
    EXPECT_EQ(storeStage->localSimtMaterializable, anchorStoreLocalSimt);
    ASSERT_EQ(txStage->workload.transposeWorkloads.size(), 1u);
    EXPECT_EQ(txStage->workload.transposeWorkloads.front().owner,
              anchorStoreLocalSimt ? TransposeOwner::Materialized
                                   : TransposeOwner::FixpipeGM);
  }
}

TEST(TransposeCostModelTest,
     RealEntryGatesFixpipeGmOnActualTargetWithoutCacheLeak) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  ASSERT_NO_FATAL_FAILURE(parseTritonModule(R"mlir(
    module {
      tt.func public @kernel(%pa: tensor<64x32x!tt.ptr<f16>>,
                             %pb: tensor<32x128x!tt.ptr<f16>>,
                             %p: !tt.ptr<f32>) {
        %zero = arith.constant dense<0.0> : tensor<64x128xf32>
        %pitch = arith.constant dense<64> : tensor<128x1xi32>
        %i64 = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
        %i128 = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
        %r = tt.expand_dims %i128 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
        %c = tt.expand_dims %i64 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
        %off = arith.muli %r, %pitch : tensor<128x1xi32>
        %base = tt.splat %p : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>>
        %rp = tt.addptr %base, %off : tensor<128x1x!tt.ptr<f32>>, tensor<128x1xi32>
        %ptr = tt.broadcast %rp : tensor<128x1x!tt.ptr<f32>> -> tensor<128x64x!tt.ptr<f32>>
        %col = tt.broadcast %c : tensor<1x64xi32> -> tensor<128x64xi32>
        %dst = tt.addptr %ptr, %col : tensor<128x64x!tt.ptr<f32>>, tensor<128x64xi32>
        %a = tt.load %pa : tensor<64x32x!tt.ptr<f16>>
        %b = tt.load %pb : tensor<32x128x!tt.ptr<f16>>
        %d = tt.dot %a, %b, %zero : tensor<64x32xf16> * tensor<32x128xf16> -> tensor<64x128xf32>
        %t = tt.trans %d {order = array<i32: 1, 0>} : tensor<64x128xf32> -> tensor<128x64xf32>
        tt.store %dst, %t : tensor<128x64x!tt.ptr<f32>>
        tt.return
      }
    }
  )mlir",
                                            context, mod));

  auto makeOpts = [](llvm::StringRef actualTarget) {
    SimdSimtCostModelOptions opts;
    opts.profilePath = TRITON_ASCEND_950PR_SIMD_SIMT_TEST_PROFILE_PATH;
    opts.actualTarget = actualTarget.str();
    opts.numWarps = 4;
    opts.compileOn91095 = true;
    opts.logicalProgramCountHint = 112;
    opts.physicalVectorCoreCountHint = 56;
    opts.physicalAiCoreCountHint = 28;
    return opts;
  };
  auto findSimdTx =
      [](const SimdSimtCostReport &report) -> const StageImplementationCost * {
    for (const LogicalStageCost &st : report.stageModel.stages) {
      if (st.workload.transposeWorkloads.empty())
        continue;
      for (const StageImplementationCost &impl : st.implementations)
        if (impl.implementation.mode == StageMode::SIMD &&
            !impl.implementation.localScope &&
            impl.implementation.superblockFactor == 1)
          return &impl;
    }
    return nullptr;
  };

  auto first = analyzeSimdSimtCandidates(*mod, makeOpts("Ascend950PR_9579"));
  auto empty = analyzeSimdSimtCandidates(*mod, makeOpts(""));
  auto second = analyzeSimdSimtCandidates(*mod, makeOpts("Ascend950PR_9579"));
  auto unverified =
      analyzeSimdSimtCandidates(*mod, makeOpts("Ascend950PR_9589"));
  ASSERT_TRUE(static_cast<bool>(first)) << llvm::toString(first.takeError());
  ASSERT_TRUE(static_cast<bool>(empty)) << llvm::toString(empty.takeError());
  ASSERT_TRUE(static_cast<bool>(second)) << llvm::toString(second.takeError());
  ASSERT_TRUE(static_cast<bool>(unverified))
      << llvm::toString(unverified.takeError());

  const StageImplementationCost *firstSimd = findSimdTx(*first);
  const StageImplementationCost *emptySimd = findSimdTx(*empty);
  const StageImplementationCost *secondSimd = findSimdTx(*second);
  const StageImplementationCost *unverifiedSimd = findSimdTx(*unverified);
  ASSERT_NE(firstSimd, nullptr);
  ASSERT_NE(emptySimd, nullptr);
  ASSERT_NE(secondSimd, nullptr);
  ASSERT_NE(unverifiedSimd, nullptr);

  EXPECT_DOUBLE_EQ(firstSimd->resources.transpose, 0.0);
  EXPECT_NE(firstSimd->formulaEvidence.find("transpose:fixpipe_gm_absorbed"),
            std::string::npos)
      << firstSimd->formulaEvidence;
  EXPECT_LT(first->candidateElapsedCosts.allSimd,
            first->candidateElapsedCosts.allSimtOnly);

  EXPECT_GT(emptySimd->resources.transpose, 0.0);
  EXPECT_GT(empty->candidateElapsedCosts.allSimd,
            first->candidateElapsedCosts.allSimd);
  EXPECT_DOUBLE_EQ(unverifiedSimd->resources.transpose,
                   emptySimd->resources.transpose);
  EXPECT_DOUBLE_EQ(secondSimd->resources.transpose, 0.0);
  EXPECT_DOUBLE_EQ(second->candidateElapsedCosts.allSimd,
                   first->candidateElapsedCosts.allSimd);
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
    EXPECT_EQ(work.transposeWorkloads.front().owner,
              TransposeOwner::Materialized);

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

  checkRefused("conditional_capture", R"mlir(
    module {
      func.func @kernel(%a: tensor<32x32xf16>, %acc: tensor<32x32xf32>, %c: i1) {
        %t = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
        scf.if %c {
          %x = tt.dot %t, %a, %acc : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
        }
        return
      }
    }
  )mlir");

  checkRefused("loop_carried_input", R"mlir(
    module {
      func.func @kernel(%a: tensor<32x32xf16>, %acc: tensor<32x32xf32>) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %t = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x32xf16> -> tensor<32x32xf16>
        %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%v = %t) -> (tensor<32x32xf16>) {
          %x = tt.dot %v, %a, %acc : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
          scf.yield %a : tensor<32x32xf16>
        }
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
  EXPECT_TRUE(isVerifiedSimdCubeTransposeTarget("Ascend950PR_9579"));
  for (llvm::StringRef target :
       {"", "Ascend950PR/dav-c310", "Ascend950PR", "Ascend950PR_unknown",
        "Ascend950PR_9589", "Ascend910_95", "Ascend910_9589", "dav-c310",
        "Ascend950DT", "Ascend950DT_9582", "Ascend910B3", "test"})
    EXPECT_FALSE(isVerifiedSimdCubeTransposeTarget(target)) << target.str();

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
  EXPECT_EQ(partition.stages.front().workload.transposeWorkloads.front().owner,
            TransposeOwner::DotRhs);

  for (llvm::StringRef profileTarget : {"Ascend950PR/dav-c310", "Ascend950DT",
                                        "Ascend910B3", "unknown_target"}) {
    SCOPED_TRACE(profileTarget.str());
    HardwareProfile profile =
        makeTransposeProfile(/*verifiedCubeAbsorption=*/false);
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
  EXPECT_EQ(txStage->workload.transposeWorkloads.front().owner,
            TransposeOwner::DotRhs);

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
  EXPECT_EQ(txStage->workload.transposeWorkloads.front().owner,
            TransposeOwner::Materialized);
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
    if (tw.owner == TransposeOwner::DotRhs)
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
  // `stage.reductionExternalWorkload` must restore materialized pricing.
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
  EXPECT_EQ(txStage->workload.transposeWorkloads.front().owner,
            TransposeOwner::Materialized);
  ASSERT_TRUE(txStage->reductionExternalWorkload.has_value());
  ASSERT_EQ(txStage->reductionExternalWorkload->transposeWorkloads.size(), 1u);
  EXPECT_EQ(
      txStage->reductionExternalWorkload->transposeWorkloads.front().owner,
      TransposeOwner::Materialized);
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
    EXPECT_EQ(mixedPart.stages.front().workload.transposeWorkloads[0].owner,
              TransposeOwner::DotRhs);
    EXPECT_EQ(mixedPart.stages.front().workload.transposeWorkloads[1].owner,
              TransposeOwner::Materialized);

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

TEST(TransposeCostModelTest, AbsorbedDotLhsCoexistsWithMaterializedTranspose) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mod;
  StagePartition part;
  ASSERT_NO_FATAL_FAILURE(analyzeSingleStageFromIR(R"mlir(
    module {
      func.func @kernel(%a: tensor<32x16xf16>, %b: tensor<32x32xf16>,
                        %acc: tensor<16x32xf32>, %x: tensor<64x32xf32>,
                        %ptr: tensor<32x64x!tt.ptr<f32>>) {
        %at = tt.trans %a {order = array<i32: 1, 0>} : tensor<32x16xf16> -> tensor<16x32xf16>
        %out = tt.dot %at, %b, %acc : tensor<16x32xf16> * tensor<32x32xf16> -> tensor<16x32xf32>
        %xt = tt.trans %x {order = array<i32: 1, 0>} : tensor<64x32xf32> -> tensor<32x64xf32>
        tt.store %ptr, %xt : tensor<32x64x!tt.ptr<f32>>
        return
      }
    }
  )mlir",
                                                   context, mod, part));
  auto &work = part.stages.front().workload;
  ASSERT_EQ(work.transposeWorkloads.size(), 2u);
  EXPECT_EQ(work.transposeWorkloads[0].owner, TransposeOwner::DotLhs);
  EXPECT_EQ(work.transposeWorkloads[1].owner, TransposeOwner::Materialized);
  auto table = StageCostEvaluator().evaluate(part, makeTransposeProfile());
  ASSERT_TRUE(static_cast<bool>(table)) << llvm::toString(table.takeError());

  const StageImplementationCost *simd = findImpl(*table, StageMode::SIMD);
  const StageImplementationCost *simt = findImpl(*table, StageMode::SIMT);
  ASSERT_NE(simd, nullptr);
  ASSERT_NE(simt, nullptr);
  EXPECT_TRUE(simd->resources.hasAbsorbedDotLhs);
  EXPECT_TRUE(simd->resources.hasLegacyTransposeFallback);
  EXPECT_NE(simd->formulaEvidence.find("transpose:cube_dot_lhs_absorbed"),
            std::string::npos);
  EXPECT_FALSE(simt->resources.hasAbsorbedDotLhs);
  EXPECT_TRUE(simt->resources.hasLegacyTransposeFallback);

  // SIMD absorbs the Dot input and still prices the separate 64x32 swap.
  // SIMT prices both swaps at the test profile's materialization rate.
  constexpr double materialized = 64.0 * 32 * 32;
  constexpr double dotInput = 32.0 * 16 * 16;
  EXPECT_NEAR(simd->resources.transpose, (materialized / 64.0) / 0.79375, 1e-6);
  EXPECT_NEAR(simt->resources.transpose, (materialized + dotInput) / 50.8,
              1e-6);
}

} // namespace
