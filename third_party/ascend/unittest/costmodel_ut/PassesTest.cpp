#include "AscendModel/Transforms/Passes.h"
#include "AscendModel/Analysis/SimtAnchorAnalysis.h"
#include "AscendModel/IR/AscendModelDialect.h"
#include "AscendModel/RouteModel/SimdSimtCostModel.h"
#include "AscendModel/Transforms/SimtSelection.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <utility>

using mlir::ModuleOp;
using mlir::Operation;
using mlir::OwningOpRef;
using mlir::Pass;
using mlir::PassManager;
using mlir::StringAttr;
using mlir::ascend::analyzeSimdSimtFeatures;
using mlir::ascend::buildMixedSimtAnchorPlan;
using mlir::ascend::createAssignOpIDsPass;
using mlir::ascend::createEstimateCyclesPass;
using mlir::ascend::createPerfReportPass;
using mlir::ascend::createPipelineAnalysisPass;
using mlir::ascend::createSelectSimdSimtCostModelPass;
using mlir::ascend::EstimateCyclesPassOptions;
using mlir::ascend::materializeSimtAnchorPlan;
using mlir::ascend::SelectSimdSimtCostModelPassOptions;

namespace {

constexpr const char *kVectorModule = R"mlir(
module {
  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
    %0 = ascend.vector_load %arg0 {bytes = 16 : i64} : tensor<4xf32> -> tensor<4xf32>
    %1 = ascend.add %0, %arg1 : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    ascend.vector_store %1 {bytes = 16 : i64} : tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
)mlir";

constexpr const char *kOutOfSimdSimtCoverageModule = R"mlir(
module {
  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
    %0 = arith.addf %arg0, %arg1 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)mlir";

void registerDialects(mlir::MLIRContext &context) {
  context.getOrLoadDialect<mlir::arith::ArithDialect>();
  context.getOrLoadDialect<mlir::ascend::AscendModelDialect>();
  context.getOrLoadDialect<mlir::func::FuncDialect>();
  context.getOrLoadDialect<mlir::scf::SCFDialect>();
  context.getOrLoadDialect<mlir::scope::ScopeDialect>();
}

OwningOpRef<ModuleOp> parseModule(mlir::MLIRContext &context,
                                  llvm::StringRef source) {
  registerDialects(context);
  return mlir::parseSourceString<ModuleOp>(source, &context);
}

template <typename... PassTs>
bool runPasses(ModuleOp module, PassTs &&...passes) {
  PassManager pm(module.getContext());
  (pm.addPass(std::forward<PassTs>(passes)), ...);
  return mlir::succeeded(pm.run(module));
}

Operation *findFirstOp(ModuleOp module, llvm::StringRef name) {
  Operation *result = nullptr;
  module.walk([&](Operation *op) {
    if (!result && op->getName().getStringRef() == name)
      result = op;
  });
  return result;
}

int64_t getI64Attr(Operation *op, llvm::StringRef name) {
  auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
  return attr ? attr.getInt() : -1;
}

} // namespace

TEST(CostModelPassesTest, AssignOpIDsPassAnnotatesAscendOpsOnly) {
  mlir::MLIRContext context;
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(%arg0: i32, %arg1: i32, %arg2: tensor<4xf32>) -> tensor<4xf32> {
    %c0 = arith.addi %arg0, %arg1 : i32
    %0 = ascend.add %arg2, %arg2 : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)mlir");
  ASSERT_TRUE(module);

  ASSERT_TRUE(runPasses(*module, createAssignOpIDsPass()));

  auto totalOps = module->getOperation()->getAttrOfType<mlir::IntegerAttr>(
      "ascend.total_ops");
  ASSERT_TRUE(totalOps);
  EXPECT_EQ(totalOps.getInt(), 1);

  Operation *addOp = findFirstOp(*module, "ascend.add");
  ASSERT_NE(addOp, nullptr);
  EXPECT_EQ(getI64Attr(addOp, "op_id"), 0);

  Operation *arithOp = findFirstOp(*module, "arith.addi");
  ASSERT_NE(arithOp, nullptr);
  EXPECT_FALSE(arithOp->hasAttr("op_id"));
}

TEST(CostModelPassesTest, EstimateCyclesAnnotatesComputeAndTransferOps) {
  mlir::MLIRContext context;
  auto module = parseModule(context, kVectorModule);
  ASSERT_TRUE(module);

  ASSERT_TRUE(runPasses(*module, createEstimateCyclesPass()));

  Operation *loadOp = findFirstOp(*module, "ascend.vector_load");
  Operation *addOp = findFirstOp(*module, "ascend.add");
  Operation *storeOp = findFirstOp(*module, "ascend.vector_store");
  ASSERT_NE(loadOp, nullptr);
  ASSERT_NE(addOp, nullptr);
  ASSERT_NE(storeOp, nullptr);

  EXPECT_GT(getI64Attr(loadOp, "estimated_cycles"), 0);
  EXPECT_GT(getI64Attr(addOp, "estimated_cycles"), 0);
  EXPECT_GT(getI64Attr(storeOp, "estimated_cycles"), 0);
  EXPECT_EQ(getI64Attr(loadOp, "bytes"), 16);
  EXPECT_EQ(getI64Attr(storeOp, "bytes"), 16);
  EXPECT_EQ(getI64Attr(addOp, "flops"), 4);
  EXPECT_TRUE(loadOp->getAttrOfType<StringAttr>("hw_unit"));
  EXPECT_TRUE(addOp->getAttrOfType<StringAttr>("hw_unit"));
  EXPECT_TRUE(storeOp->getAttrOfType<StringAttr>("hw_unit"));
}

TEST(CostModelPassesTest, DavidF32AddConsumesSharedThroughputInAbsoluteModel) {
  mlir::MLIRContext context;
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(%arg0: tensor<1024xf32>) -> tensor<1024xf32> {
    %0 = ascend.add %arg0, %arg0
      : (tensor<1024xf32>, tensor<1024xf32>) -> tensor<1024xf32>
    return %0 : tensor<1024xf32>
  }
}
)mlir");
  ASSERT_TRUE(module);

  EstimateCyclesPassOptions options;
  options.hardwareConfigPath = TRITON_ASCEND_DAVID_TEST_CONFIG_PATH;
  ASSERT_TRUE(runPasses(*module, createEstimateCyclesPass(options)));

  Operation *addOp = findFirstOp(*module, "ascend.add");
  ASSERT_NE(addOp, nullptr);
  // The absolute model uses the TileSim VADD table: 1024 f32 values / 64
  // lanes = 16 repeats, plus 35 startup cycles.
  EXPECT_EQ(getI64Attr(addOp, "estimated_cycles"), 51);
}

TEST(CostModelPassesTest,
     SimtFeatureExtractionUsesSSAProvenanceAndUniqueMasks) {
  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(
      %index_ptr: tensor<4x16xi64>,
      %data_ptr: tensor<4x16xi64>) -> tensor<4x16xf32> {
    %idx = "tt.load"(%index_ptr)
      : (tensor<4x16xi64>) -> tensor<4x16xi64>
    %addr = arith.addi %data_ptr, %idx : tensor<4x16xi64>
    %zero = arith.constant dense<0> : tensor<4x16xi64>
    %mask = arith.cmpi sge, %idx, %zero : tensor<4x16xi64>
    %data = "tt.load"(%addr, %mask)
      : (tensor<4x16xi64>, tensor<4x16xi1>) -> tensor<4x16xf32>
    %reduced = "tt.reduce"(%data) ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      "tt.reduce.return"(%sum) : (f32) -> ()
    }) {axis = 1 : i32}
      : (tensor<4x16xf32>) -> tensor<4xf32>
    return %data : tensor<4x16xf32>
  }
}
)mlir");
  ASSERT_TRUE(module);

  auto plan = buildMixedSimtAnchorPlan(*module, /*compileOn91095=*/true);
  ASSERT_EQ(plan.anchors.size(), 1u);
  EXPECT_EQ(plan.materializableRoots().size(), 1u);
  EXPECT_EQ(mlir::ascend::stringifySimtAnchorKind(plan.anchors[0].kind),
            "loaded_index_dependent_memory");

  auto features = analyzeSimdSimtFeatures(*module, plan);
  if (!features)
    FAIL() << llvm::toString(features.takeError());

  EXPECT_EQ(features->simtAnchors.count, 1);
}

TEST(CostModelPassesTest,
     LoopDependencyAnalysisSeparatesDataStateFromPointerInduction) {
  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(%base: tensor<4xi64>, %initial: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1 : i32
    %step = arith.constant dense<1> : tensor<4xi64>
    %ptr_result = scf.for %i = %c0 to %c4 step %c1
        iter_args(%ptr = %base) -> tensor<4xi64> {
      %loaded = "tt.load"(%ptr) : (tensor<4xi64>) -> tensor<4xf32>
      %next = "tt.addptr"(%ptr, %step)
        : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
      scf.yield %next : tensor<4xi64>
    }
    %sum = scf.for %i = %c0 to %c4 step %c1
        iter_args(%acc = %initial) -> i32 {
      %next = arith.addi %acc, %one : i32
      scf.yield %next : i32
    }
    return %sum : i32
  }
}
)mlir");
  ASSERT_TRUE(module);

  // Loop dependency classification is owned by StageFeatureAnalysis; the
  // kernel summary deliberately no longer duplicates it.
  auto plan = buildMixedSimtAnchorPlan(*module, /*compileOn91095=*/true);
  EXPECT_TRUE(plan.anchors.empty());
}

TEST(CostModelPassesTest, SimtAnchorAnalysisClassifiesHistogramLowerability) {
  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(%input: tensor<64xi32>) -> tensor<256xi32> {
    %histogram = "tt.histogram"(%input)
      : (tensor<64xi32>) -> tensor<256xi32>
    return %histogram : tensor<256xi32>
  }
}
)mlir");
  ASSERT_TRUE(module);

  auto plan = buildMixedSimtAnchorPlan(*module, /*compileOn91095=*/true);
  ASSERT_EQ(plan.anchors.size(), 1u);
  const auto &anchor = plan.anchors.front();
  EXPECT_EQ(anchor.kind, mlir::ascend::SimtAnchorKind::Histogram);
  EXPECT_FALSE(anchor.lowerability.allSimd);
  EXPECT_FALSE(anchor.lowerability.allSimtOnly);
  EXPECT_TRUE(anchor.lowerability.mixed);
  EXPECT_TRUE(anchor.materializable);
  EXPECT_FALSE(plan.kernelLowerability.allSimd);
  EXPECT_FALSE(plan.kernelLowerability.allSimtOnly);
  EXPECT_TRUE(plan.kernelLowerability.mixed);
}

TEST(CostModelPassesTest, SimtAnchorAnalysisClassifiesPlainCumsumLowerability) {
  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(%input: tensor<1x128x1xf32>)
      -> tensor<1x128x1xf32> {
    %cumsum = "tt.scan"(%input) ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      "tt.scan.return"(%sum) : (f32) -> ()
    }) {axis = 1 : i32, reverse = true}
      : (tensor<1x128x1xf32>) -> tensor<1x128x1xf32>
    return %cumsum : tensor<1x128x1xf32>
  }
}
)mlir");
  ASSERT_TRUE(module);

  auto plan = buildMixedSimtAnchorPlan(*module, /*compileOn91095=*/true);
  ASSERT_EQ(plan.anchors.size(), 1u);
  const auto &anchor = plan.anchors.front();
  EXPECT_EQ(anchor.kind,
            mlir::ascend::SimtAnchorKind::PlainOneDimensionalCumsum);
  EXPECT_TRUE(anchor.lowerability.allSimd);
  EXPECT_TRUE(anchor.lowerability.allSimtOnly);
  EXPECT_TRUE(anchor.lowerability.mixed);
  EXPECT_TRUE(anchor.materializable);
  EXPECT_TRUE(plan.kernelLowerability.allSimd);
  EXPECT_TRUE(plan.kernelLowerability.allSimtOnly);
  EXPECT_TRUE(plan.kernelLowerability.mixed);
}

TEST(CostModelPassesTest,
     SimtAnchorAnalysisClassifiesTensorAtomicLowerability) {
  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(
      %index_pointer: tensor<64xi64>,
      %base_pointer: tensor<64xi64>,
      %value: tensor<64xf32>) -> tensor<64xf32> {
    %index = "tt.load"(%index_pointer)
      : (tensor<64xi64>) -> tensor<64xi64>
    %address = "tt.addptr"(%base_pointer, %index)
      : (tensor<64xi64>, tensor<64xi64>) -> tensor<64xi64>
    %mask = arith.constant dense<true> : tensor<64xi1>
    %old = "tt.atomic_rmw"(%address, %value, %mask)
      {atomic_rmw_op = 5 : i32}
      : (tensor<64xi64>, tensor<64xf32>, tensor<64xi1>)
        -> tensor<64xf32>
    return %old : tensor<64xf32>
  }
}
)mlir");
  ASSERT_TRUE(module);

  auto plan = buildMixedSimtAnchorPlan(*module, /*compileOn91095=*/true);
  ASSERT_EQ(plan.anchors.size(), 1u);
  const auto &anchor = plan.anchors.front();
  EXPECT_EQ(anchor.kind, mlir::ascend::SimtAnchorKind::TensorAtomic);
  EXPECT_TRUE(anchor.lowerability.allSimd);
  EXPECT_TRUE(anchor.lowerability.allSimtOnly);
  EXPECT_TRUE(anchor.lowerability.mixed);
  EXPECT_TRUE(anchor.materializable);
  EXPECT_TRUE(plan.kernelLowerability.allSimd);
  EXPECT_TRUE(plan.kernelLowerability.allSimtOnly);
  EXPECT_TRUE(plan.kernelLowerability.mixed);
}

TEST(CostModelPassesTest,
     SimtAnchorAnalysisRecognizesTriangularSolveLoopGroup) {
  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(%input: tensor<16xi32>, %state: tensor<16x16xf32>,
                  %limit: index)
      -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %range = "tt.make_range"() {end = 16 : i32, start = 0 : i32}
      : () -> tensor<16xi32>
    %row = "tt.expand_dims"(%range) {axis = 1 : i32}
      : (tensor<16xi32>) -> tensor<16x1xi32>
    %column = "tt.expand_dims"(%range) {axis = 0 : i32}
      : (tensor<16xi32>) -> tensor<1x16xi32>
    %rows = "tt.broadcast"(%row)
      : (tensor<16x1xi32>) -> tensor<16x16xi32>
    %columns = "tt.broadcast"(%column)
      : (tensor<1x16xi32>) -> tensor<16x16xi32>
    %mask = arith.cmpi sgt, %rows, %columns : tensor<16x16xi32>
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %initial = "tt.load"(%state)
      : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %a = scf.for %i = %c0 to %limit step %c1 iter_args(%acc = %state)
        -> (tensor<16x16xf32>) {
      %load = "tt.load"(%input) : (tensor<16xi32>) -> tensor<16xf32>
      %red = "tt.reduce"(%acc) ({
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = arith.addf %lhs, %rhs : f32
        "tt.reduce.return"(%sum) : (f32) -> ()
      }) {axis = 0 : i32} : (tensor<16x16xf32>) -> tensor<16xf32>
      %sel = arith.select %mask, %acc, %zero : tensor<16x16xi1>, tensor<16x16xf32>
      scf.yield %sel : tensor<16x16xf32>
    }
    %b = scf.for %i = %c0 to %limit step %c1 iter_args(%acc = %a)
        -> (tensor<16x16xf32>) {
      %load = "tt.load"(%input) : (tensor<16xi32>) -> tensor<16xf32>
      %red = "tt.reduce"(%acc) ({
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = arith.addf %lhs, %rhs : f32
        "tt.reduce.return"(%sum) : (f32) -> ()
      }) {axis = 0 : i32} : (tensor<16x16xf32>) -> tensor<16xf32>
      %sel = arith.select %mask, %acc, %zero : tensor<16x16xi1>, tensor<16x16xf32>
      scf.yield %sel : tensor<16x16xf32>
    }
    %dot = "tt.dot"(%b, %b)
      : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    return %dot : tensor<16x16xf32>
  }
}
)mlir");
  ASSERT_TRUE(module);

  auto plan = buildMixedSimtAnchorPlan(*module, /*compileOn91095=*/true);
  ASSERT_EQ(plan.anchors.size(), 1u);
  EXPECT_EQ(plan.materializableRoots().size(), 1u);
  for (const auto &anchor : plan.anchors) {
    EXPECT_EQ(anchor.kind, mlir::ascend::SimtAnchorKind::TriangularSolveLoop);
    EXPECT_TRUE(anchor.lowerability.mixed);
    EXPECT_TRUE(anchor.materializable);
    // Both recurrence loops are one physical SIMT scope and therefore one
    // scored/materialized anchor, not two independent route decisions.
    EXPECT_GE(anchor.scopeOperations.size(), 2u);
    EXPECT_EQ(anchor.scopeInsertionPoint, anchor.operation);
    EXPECT_EQ(anchor.scopeOperations.front()->getName().getStringRef(),
              "tt.make_range");
    ASSERT_TRUE(anchor.triangularSolve);
    EXPECT_EQ(anchor.triangularSolve->blockRows, 16);
    EXPECT_EQ(anchor.triangularSolve->blockColumns, 16);
    EXPECT_EQ(anchor.triangularSolve->accumulatorType, "f32");
    EXPECT_EQ(anchor.triangularSolve->recurrenceStartRow, 2);
    // Two recurrence loops, each with 14 body iterations.
    EXPECT_EQ(anchor.triangularSolve->recurrenceLoopCount, 28);
    EXPECT_EQ(anchor.triangularSolve->denseDotTailOps, 1);
    EXPECT_TRUE(anchor.triangularSolve->requiresCubeTailPartition);
    EXPECT_TRUE(anchor.lowerability.allSimtOnly);
  }
  EXPECT_TRUE(plan.kernelLowerability.allSimtOnly);
  EXPECT_TRUE(plan.kernelLowerability.mixed);

  auto features = analyzeSimdSimtFeatures(*module, plan);
  if (!features)
    FAIL() << llvm::toString(features.takeError());
  EXPECT_EQ(features->simtAnchors.count, 1);
  ASSERT_TRUE(mlir::succeeded(materializeSimtAnchorPlan(*module, plan, 4)));
  Operation *scope = findFirstOp(*module, "scope.scope");
  ASSERT_NE(scope, nullptr);
  EXPECT_EQ(scope->getAttrOfType<mlir::StringAttr>("vector_mode").getValue(),
            "simt");
  EXPECT_EQ(
      scope->getAttrOfType<mlir::IntegerAttr>("ascend.scope_superblock.factor")
          .getInt(),
      4);
  Operation *initialLoad = findFirstOp(*module, "tt.load");
  ASSERT_NE(initialLoad, nullptr);
  EXPECT_NE(initialLoad->getParentOp(), scope);
  bool tensorMaskSetupMovedIntoScope = false;
  Operation *floatingZero = nullptr;
  module->walk([&](Operation *op) {
    if (op->getName().getStringRef() != "arith.constant" ||
        op->getNumResults() != 1)
      return;
    auto type =
        llvm::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (type && type.getElementType().isF32())
      floatingZero = op;
  });
  scope->walk([&](Operation *op) {
    if (op->getName().getStringRef() != "arith.cmpi" ||
        op->getNumResults() != 1)
      return;
    auto type =
        llvm::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (type && type.getElementType().isInteger(1))
      tensorMaskSetupMovedIntoScope = true;
  });
  EXPECT_TRUE(tensorMaskSetupMovedIntoScope);
  ASSERT_NE(floatingZero, nullptr);
  EXPECT_NE(floatingZero->getParentOp(), scope);
}

TEST(CostModelPassesTest, EstimateCyclesReportsInvalidArgBindings) {
  mlir::MLIRContext context;
  auto module = parseModule(context, kVectorModule);
  ASSERT_TRUE(module);

  EstimateCyclesPassOptions options;
  options.argBindingsStr = "arg0";

  EXPECT_FALSE(runPasses(*module, createEstimateCyclesPass(options)));
}

TEST(CostModelPassesTest, PipelineAnalysisSetsCycleSummaryAttrs) {
  mlir::MLIRContext context;
  auto module = parseModule(context, kVectorModule);
  ASSERT_TRUE(module);

  ASSERT_TRUE(runPasses(*module, createAssignOpIDsPass(),
                        createEstimateCyclesPass(),
                        createPipelineAnalysisPass()));

  auto scheduled = module->getOperation()->getAttrOfType<mlir::IntegerAttr>(
      "ascend.scheduled_cycles_one_iter");
  auto roofline = module->getOperation()->getAttrOfType<mlir::IntegerAttr>(
      "ascend.roofline_cycles");
  auto simple = module->getOperation()->getAttrOfType<mlir::IntegerAttr>(
      "ascend.simple_sum_cycles");
  ASSERT_TRUE(scheduled);
  ASSERT_TRUE(roofline);
  ASSERT_TRUE(simple);
  EXPECT_GT(scheduled.getInt(), 0);
  EXPECT_GT(roofline.getInt(), 0);
  EXPECT_GT(simple.getInt(), 0);
}

TEST(CostModelPassesTest, PerfReportPassAcceptsEstimatedPipeline) {
  mlir::MLIRContext context;
  auto module = parseModule(context, kVectorModule);
  ASSERT_TRUE(module);

  EXPECT_TRUE(runPasses(*module, createAssignOpIDsPass(),
                        createEstimateCyclesPass(),
                        createPipelineAnalysisPass(), createPerfReportPass()));
}

TEST(CostModelPassesTest, SimdSimtScoresGenericSemanticStages) {
  auto configureOptions = [](SelectSimdSimtCostModelPassOptions &options,
                             llvm::StringRef mode) {
    options.mode = mode.str();
    options.profilePath = TRITON_ASCEND_SIMD_SIMT_TEST_PROFILE_PATH;
    options.actualTarget = "Ascend950PR_9579";
    options.numWarps = 4;
    options.compileOn91095 = true;
  };

  mlir::MLIRContext autoContext;
  auto autoModule = parseModule(autoContext, kOutOfSimdSimtCoverageModule);
  ASSERT_TRUE(autoModule);
  SelectSimdSimtCostModelPassOptions autoOptions;
  configureOptions(autoOptions, "auto");
  ASSERT_TRUE(
      runPasses(*autoModule, createSelectSimdSimtCostModelPass(autoOptions)));

  auto autoEffective =
      (*autoModule)
          ->getAttrOfType<StringAttr>("ascend.simt_costmodel.effective");
  auto autoRecommended =
      (*autoModule)
          ->getAttrOfType<StringAttr>("ascend.simt_costmodel.recommended");
  auto autoReport =
      (*autoModule)
          ->getAttrOfType<StringAttr>("ascend.simt_costmodel.report_json");
  ASSERT_TRUE(autoEffective);
  ASSERT_TRUE(autoRecommended);
  ASSERT_TRUE(autoReport);
  EXPECT_NE(autoEffective.getValue(), "backend_default");
  EXPECT_EQ(autoEffective.getValue(), autoRecommended.getValue());
  EXPECT_TRUE((*autoModule)->hasAttr("ascend.simt_costmodel.all_simd_score"));
  auto autoJSON = llvm::json::parse(autoReport.getValue());
  ASSERT_TRUE(static_cast<bool>(autoJSON));
  auto *autoObject = autoJSON->getAsObject();
  ASSERT_NE(autoObject, nullptr);
  auto autoDecision = autoObject->getString("decision_kind");
  ASSERT_TRUE(autoDecision);
  EXPECT_NE(*autoDecision, "backend_default");
  auto autoReason = autoObject->getString("application_reason");
  ASSERT_TRUE(autoReason);
  EXPECT_EQ(*autoReason, "minimum_cost_candidate");

  mlir::MLIRContext reportContext;
  auto reportModule = parseModule(reportContext, kOutOfSimdSimtCoverageModule);
  ASSERT_TRUE(reportModule);
  SelectSimdSimtCostModelPassOptions reportOptions;
  configureOptions(reportOptions, "report");
  ASSERT_TRUE(runPasses(*reportModule,
                        createSelectSimdSimtCostModelPass(reportOptions)));

  auto reportEffective =
      (*reportModule)
          ->getAttrOfType<StringAttr>("ascend.simt_costmodel.effective");
  auto reportJSONAttr =
      (*reportModule)
          ->getAttrOfType<StringAttr>("ascend.simt_costmodel.report_json");
  ASSERT_TRUE(reportEffective);
  ASSERT_TRUE(reportJSONAttr);
  EXPECT_EQ(reportEffective.getValue(), "backend_default");
  EXPECT_TRUE((*reportModule)->hasAttr("ascend.simt_costmodel.all_simd_score"));
  auto reportJSON = llvm::json::parse(reportJSONAttr.getValue());
  ASSERT_TRUE(static_cast<bool>(reportJSON));
  auto *reportObject = reportJSON->getAsObject();
  ASSERT_NE(reportObject, nullptr);
  auto reportDecision = reportObject->getString("decision_kind");
  ASSERT_TRUE(reportDecision);
  EXPECT_NE(*reportDecision, "backend_default");
  auto reportReason = reportObject->getString("application_reason");
  ASSERT_TRUE(reportReason);
  EXPECT_EQ(*reportReason, "report_mode");
}

TEST(CostModelPassesTest, SimdSimtSelectionUsesExternalAnalysisIR) {
  mlir::MLIRContext context;
  auto module = parseModule(context, kOutOfSimdSimtCoverageModule);
  ASSERT_TRUE(module);

  llvm::SmallString<128> analysisPath;
  int analysisFd = -1;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile(
      "simd_simt_v1_analysis", "mlir", analysisFd, analysisPath));
  {
    llvm::raw_fd_ostream analysisFile(analysisFd, true);
    analysisFile << R"mlir(
module {
  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32>
      attributes {ta.auto_blockify_v1} {
    %0 = arith.addf %arg0, %arg1 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)mlir";
  }

  SelectSimdSimtCostModelPassOptions options;
  options.mode = "report";
  options.profilePath = TRITON_ASCEND_SIMD_SIMT_TEST_PROFILE_PATH;
  options.actualTarget = "Ascend950PR_9579";
  options.numWarps = 4;
  options.compileOn91095 = true;
  options.analysisModulePath = analysisPath.str().str();
  const bool succeeded =
      runPasses(*module, createSelectSimdSimtCostModelPass(options));
  llvm::sys::fs::remove(analysisPath);
  ASSERT_TRUE(succeeded);

  auto reportAttr =
      (*module)->getAttrOfType<StringAttr>("ascend.simt_costmodel.report_json");
  ASSERT_TRUE(reportAttr);
  auto report = llvm::json::parse(reportAttr.getValue());
  ASSERT_TRUE(static_cast<bool>(report));
  auto *object = report->getAsObject();
  ASSERT_NE(object, nullptr);
  auto analysisSource = object->getString("analysis_ir_source");
  ASSERT_TRUE(analysisSource);
  EXPECT_EQ(*analysisSource, "post_auto_blockify_v1_ttir");
  auto *features = object->getObject("features");
  ASSERT_NE(features, nullptr);
  auto *postTransform = features->getObject("post_transform");
  ASSERT_NE(postTransform, nullptr);
  auto v1Applied = postTransform->getBoolean("auto_blockify_v1_applied");
  ASSERT_TRUE(v1Applied);
  EXPECT_TRUE(*v1Applied);
}

TEST(CostModelPassesTest, ExternalAnalysisAndSourceShareLaunchBoundLoopFacts) {
  mlir::MLIRContext context;
  auto module = parseModule(context, R"mlir(
    module {
      func.func @main(%limit: i32, %initial: i32) -> i32 {
        %zero = arith.constant 0 : i32
        %step = arith.constant 128 : i32
        %result = scf.for %i = %zero to %limit step %step
            iter_args(%state = %initial) -> (i32) : i32 {
          %next = arith.addi %state, %i : i32
          scf.yield %next : i32
        }
        return %result : i32
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  llvm::SmallString<128> path;
  int fd = -1;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("launch_bound_analysis",
                                                  "mlir", fd, path));
  {
    llvm::raw_fd_ostream file(fd, true);
    (*module).print(file);
  }
  SelectSimdSimtCostModelPassOptions options;
  options.mode = "report";
  options.profilePath = TRITON_ASCEND_SIMD_SIMT_TEST_PROFILE_PATH;
  options.actualTarget = "Ascend950PR_9579";
  options.compileOn91095 = true;
  options.analysisModulePath = path.str().str();
  options.routeTransformCapabilityJSON =
      R"({"runtime_scalar_values":[{"argument_index":0,"value":1024}]})";
  const bool succeeded =
      runPasses(*module, createSelectSimdSimtCostModelPass(options));
  llvm::sys::fs::remove(path);
  ASSERT_TRUE(succeeded);
  auto attr =
      (*module)->getAttrOfType<StringAttr>("ascend.simt_costmodel.report_json");
  ASSERT_TRUE(attr);
  auto report = llvm::json::parse(attr.getValue());
  ASSERT_TRUE(static_cast<bool>(report));
  auto *object = report->getAsObject();
  ASSERT_NE(object, nullptr);
  auto *loops = object->getArray("loop_workload_expressions");
  ASSERT_NE(loops, nullptr);
  ASSERT_EQ(loops->size(), 1u);
  const auto *loop = loops->front().getAsObject();
  ASSERT_NE(loop, nullptr);
  EXPECT_EQ(loop->getInteger("launch_bound_trip_count"), 8);
  EXPECT_EQ(loop->getString("workload_count_kind"), "exact_launch_bound");
  auto function = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(function);
  EXPECT_FALSE(function.getArgAttr(0, "ascend.costmodel.runtime_value"));
}

TEST(CostModelPassesTest, MaterializeSimtScopePreservesEscapingSSAResult) {
  mlir::MLIRContext context;
  auto module = parseModule(context, R"mlir(
module attributes {
  ascend.simt_costmodel.effective = "mixed_simd_simt"
} {
  func.func @main(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.addi %arg0, %arg1 : i32
    %1 = arith.muli %0, %arg1 : i32
    return %1 : i32
  }
}
)mlir");
  ASSERT_TRUE(module);

  Operation *addBeforeMaterialization = findFirstOp(*module, "arith.addi");
  ASSERT_NE(addBeforeMaterialization, nullptr);
  mlir::ascend::SimtAnchorPlan plan;
  mlir::ascend::SimtAnchorDescriptor anchor;
  anchor.operation = addBeforeMaterialization;
  anchor.kind = mlir::ascend::SimtAnchorKind::DirectGather;
  anchor.materializable = true;
  plan.anchors.push_back(anchor);
  ASSERT_TRUE(mlir::succeeded(materializeSimtAnchorPlan(*module, plan)));

  Operation *scopeOp = findFirstOp(*module, "scope.scope");
  ASSERT_NE(scopeOp, nullptr);
  ASSERT_EQ(scopeOp->getNumRegions(), 1u);
  ASSERT_EQ(scopeOp->getNumResults(), 1u);
  ASSERT_TRUE(scopeOp->getAttrOfType<StringAttr>("vector_mode"));
  EXPECT_EQ(scopeOp->getAttrOfType<StringAttr>("vector_mode").getValue(),
            "simt");

  auto &scopeBody = scopeOp->getRegion(0).front();
  Operation *scopedAdd = nullptr;
  Operation *scopeReturn = nullptr;
  for (Operation &nested : scopeBody) {
    if (nested.getName().getStringRef() == "arith.addi")
      scopedAdd = &nested;
    if (nested.getName().getStringRef() == "scope.return")
      scopeReturn = &nested;
  }
  ASSERT_NE(scopedAdd, nullptr);
  ASSERT_NE(scopeReturn, nullptr);
  ASSERT_EQ(scopeReturn->getNumOperands(), 1u);
  EXPECT_EQ(scopeReturn->getOperand(0), scopedAdd->getResult(0));

  Operation *mulOp = findFirstOp(*module, "arith.muli");
  ASSERT_NE(mulOp, nullptr);
  ASSERT_EQ(mulOp->getNumOperands(), 2u);
  EXPECT_EQ(mulOp->getOperand(0), scopeOp->getResult(0));
  EXPECT_NE(mulOp->getParentOp(), scopeOp);

  EXPECT_FALSE(module->getOperation()->hasAttr(
      "ascend.simt_costmodel.scope_materialized"));
}

TEST(CostModelPassesTest, SameStageAnchorsMaterializeAsOneCompoundScope) {
  mlir::MLIRContext context;
  auto module = parseModule(context, R"mlir(
module {
  func.func @main(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.addi %arg0, %arg1 : i32
    %1 = arith.muli %0, %arg1 : i32
    %2 = arith.addi %1, %arg0 : i32
    %3 = arith.addi %0, %2 : i32
    return %3 : i32
  }
}
)mlir");
  ASSERT_TRUE(module);

  Operation *first = findFirstOp(*module, "arith.muli")->getPrevNode();
  Operation *middle = findFirstOp(*module, "arith.muli");
  Operation *second = middle->getNextNode();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(second, nullptr);

  mlir::ascend::SimtAnchorPlan plan;
  for (Operation *operation : {first, second}) {
    mlir::ascend::SimtAnchorDescriptor anchor;
    anchor.operation = operation;
    anchor.scopeOperations.push_back(operation);
    anchor.scopeInsertionPoint = operation;
    anchor.kind = mlir::ascend::SimtAnchorKind::LoadedIndexDependentMemory;
    anchor.materializable = true;
    plan.anchors.push_back(std::move(anchor));
  }

  auto merged = mlir::ascend::mergeSimtStageAnchors(plan, {0, 1});
  ASSERT_TRUE(merged);
  ASSERT_EQ(merged->scopeOperations.size(), 3u);
  EXPECT_EQ(merged->scopeOperations[0], first);
  EXPECT_EQ(merged->scopeOperations[1], middle);
  EXPECT_EQ(merged->scopeOperations[2], second);

  mlir::ascend::SimtAnchorPlan selected;
  selected.anchors.push_back(std::move(*merged));
  ASSERT_TRUE(mlir::succeeded(materializeSimtAnchorPlan(*module, selected, 2)));
  Operation *scope = findFirstOp(*module, "scope.scope");
  ASSERT_NE(scope, nullptr);
  EXPECT_EQ(
      scope->getAttrOfType<mlir::IntegerAttr>("ascend.scope_superblock.factor")
          .getInt(),
      2);
  EXPECT_EQ(middle->getParentOp(), scope);
  int64_t scopeCount = 0;
  module->walk([&](Operation *operation) {
    scopeCount += operation->getName().getStringRef() == "scope.scope";
  });
  EXPECT_EQ(scopeCount, 1);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*module)));
}

TEST(CostModelPassesTest, NativeWholeBodySimtScopeDetectionAndInlining) {
  mlir::MLIRContext context;
  auto module = parseModule(context, R"mlir(
module {
  func.func public @main(%arg0: i32) {
    %c1 = arith.constant 1 : i32
    "scope.scope"() ({
      "scope.scope"() ({
        %0 = arith.addi %arg0, %c1 : i32
        "scope.return"() : () -> ()
      }) {vector_mode = "simt"} : () -> ()
      "scope.return"() : () -> ()
    }) {vector_mode = "simt"} : () -> ()
    return
  }
}
)mlir");
  ASSERT_TRUE(module);

  Operation *scope = mlir::ascend::simt_selection::findWholeBodyVoidSimtScope(
      module->getOperation());
  ASSERT_NE(scope, nullptr);
  EXPECT_EQ(mlir::ascend::simt_selection::inlineVoidSimtScopesForPureSimt(
                module->getOperation()),
            2);
  EXPECT_EQ(findFirstOp(*module, "scope.scope"), nullptr);
  EXPECT_NE(findFirstOp(*module, "arith.addi"), nullptr);
  EXPECT_EQ(mlir::ascend::simt_selection::findWholeBodyVoidSimtScope(
                module->getOperation()),
            nullptr);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*module)));

  auto resultBearing = parseModule(context, R"mlir(
module {
  func.func public @main(%arg0: i32) -> i32 {
    %0 = "scope.scope"() ({
      "scope.return"(%arg0) : (i32) -> ()
    }) {vector_mode = "simt"} : () -> i32
    return %0 : i32
  }
}
)mlir");
  ASSERT_TRUE(resultBearing);
  EXPECT_EQ(mlir::ascend::simt_selection::findWholeBodyVoidSimtScope(
                resultBearing->getOperation()),
            nullptr);
  EXPECT_EQ(mlir::ascend::simt_selection::inlineVoidSimtScopesForPureSimt(
                resultBearing->getOperation()),
            0);
  EXPECT_NE(findFirstOp(*resultBearing, "scope.scope"), nullptr);
}

TEST(CostModelPassesTest, ModelControlledRoutingIgnoresLegacyGlobalForce) {
  mlir::MLIRContext context;
  auto module = parseModule(context, R"mlir(
module attributes {
  ascend.simt_costmodel.effective = "all_simd"
} {
  func.func @main(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.addi %arg0, %arg1 : i32
    return %0 : i32
  }
}
)mlir");
  ASSERT_TRUE(module);

  Operation *addOp = findFirstOp(*module, "arith.addi");
  ASSERT_NE(addOp, nullptr);
  EXPECT_TRUE(mlir::ascend::simt_selection::isModelControlled(addOp));
  EXPECT_FALSE(mlir::ascend::simt_selection::shouldUseSimtTemplate(
      addOp, /*legacyForceSimt=*/true));

  (*module)->setAttr(mlir::ascend::simt_selection::kEffectiveExecutionAttr,
                     mlir::StringAttr::get(&context, "mixed_simd_simt"));
  mlir::ascend::SimtAnchorPlan plan;
  mlir::ascend::SimtAnchorDescriptor anchor;
  anchor.operation = addOp;
  anchor.kind = mlir::ascend::SimtAnchorKind::DirectGather;
  anchor.materializable = true;
  plan.anchors.push_back(anchor);
  ASSERT_TRUE(mlir::succeeded(materializeSimtAnchorPlan(*module, plan)));
  addOp = findFirstOp(*module, "arith.addi");
  ASSERT_NE(addOp, nullptr);
  EXPECT_TRUE(mlir::ascend::simt_selection::shouldUseSimtTemplate(
      addOp, /*legacyForceSimt=*/false));

  (*module)->setAttr(mlir::ascend::simt_selection::kEffectiveExecutionAttr,
                     mlir::StringAttr::get(&context, "backend_default"));
  EXPECT_FALSE(mlir::ascend::simt_selection::isModelControlled(addOp));
  EXPECT_TRUE(mlir::ascend::simt_selection::shouldUseSimtTemplate(
      addOp, /*legacyForceSimt=*/true));
}

// An f16 cube dot whose operands are plain-pointer b16 loads: both loads feed
// tt.dot only, so the 950PR profile's nd2nz_fractal_load calibration owns
// their pricing.  Stripping the calibration block must move the all_simd
// score — the differential proves the measured curve reaches route selection.
TEST(CostModelPassesTest, SimdSimtSelectionReflectsNd2nzCalibration) {
  constexpr const char *kF16DotModule = R"mlir(
module {
  func.func @main(%arg0: !tt.ptr<tensor<128x64xf16>>,
                  %arg1: !tt.ptr<tensor<64x128xf16>>) -> tensor<128x128xf32>
      attributes {ta.auto_blockify_v1} {
    %acc = arith.constant dense<0.000000e+00> : tensor<128x128xf32>
    %a = tt.load %arg0 : !tt.ptr<tensor<128x64xf16>>
    %b = tt.load %arg1 : !tt.ptr<tensor<64x128xf16>>
    %d = tt.dot %a, %b, %acc : tensor<128x64xf16> * tensor<64x128xf16> -> tensor<128x128xf32>
    return %d : tensor<128x128xf32>
  }
}
)mlir";

  auto allSimdScoreFor =
      [](llvm::StringRef profilePath) -> std::optional<double> {
    mlir::MLIRContext context;
    context.getOrLoadDialect<mlir::triton::TritonDialect>();
    auto module = parseModule(context, kF16DotModule);
    if (!module)
      return std::nullopt;
    SelectSimdSimtCostModelPassOptions options;
    options.mode = "report";
    options.profilePath = profilePath.str();
    options.actualTarget = "Ascend950PR_9579";
    options.numWarps = 4;
    options.compileOn91095 = true;
    if (!runPasses(*module, createSelectSimdSimtCostModelPass(options)))
      return std::nullopt;
    auto attr = (*module)->getAttrOfType<mlir::FloatAttr>(
        "ascend.simt_costmodel.all_simd_score");
    if (!attr)
      return std::nullopt;
    return attr.getValue().convertToDouble();
  };

  // Copy of the shipped 950PR profile with the nd2nz block textually removed:
  // the calibration block sits directly before independent_loop_load_group.
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> profileBuffer =
      llvm::MemoryBuffer::getFile(TRITON_ASCEND_950PR_TEST_PROFILE_PATH);
  ASSERT_TRUE(profileBuffer && !profileBuffer->get()->getBuffer().empty());
  llvm::StringRef raw = profileBuffer->get()->getBuffer();
  const size_t begin = raw.find("\"nd2nz_fractal_load\"");
  ASSERT_NE(begin, std::string::npos);
  const size_t end = raw.find("\"independent_loop_load_group\"", begin);
  ASSERT_NE(end, std::string::npos);
  const std::string stripped = (raw.substr(0, begin) + raw.substr(end)).str();

  // The stripped profile must live in the SAME directory as the original:
  // its dependent profile references (prefixscan, ...) resolve relative to
  // the profile file's directory.
  llvm::StringRef profileDir =
      llvm::sys::path::parent_path(TRITON_ASCEND_950PR_TEST_PROFILE_PATH);
  llvm::SmallString<160> strippedPattern(profileDir);
  llvm::sys::path::append(strippedPattern, "ut_950pr_no_nd2nz-%%%%%%.json");
  llvm::SmallString<160> strippedPath;
  int strippedFd = -1;
  ASSERT_FALSE(llvm::sys::fs::createUniqueFile(strippedPattern, strippedFd,
                                               strippedPath));
  {
    llvm::raw_fd_ostream strippedFile(strippedFd, true);
    strippedFile << stripped;
  }

  auto calibrated = allSimdScoreFor(TRITON_ASCEND_950PR_TEST_PROFILE_PATH);
  auto generic = allSimdScoreFor(strippedPath);
  llvm::sys::fs::remove(strippedPath);
  ASSERT_TRUE(calibrated);
  ASSERT_TRUE(generic);
  EXPECT_NE(*calibrated, *generic);
  // Both 16KB operands: calibrated max(bytes/rate, floor)=100 per copy
  // versus generic setup+bytes=105.31+16384/167.56=203.1 — the calibrated
  // score must be the lower one.
  EXPECT_LT(*calibrated, *generic);
}
