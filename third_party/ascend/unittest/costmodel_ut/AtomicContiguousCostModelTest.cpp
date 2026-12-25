//===- AtomicContiguousCostModelTest.cpp - Contiguous atomic pricing UTs --===//

#include "AscendModel/RouteModel/AtomicMemoryCostModel.h"
#include "AscendModel/RouteModel/StageCostModels.h"
#include "AscendModel/RouteModel/StageRouteCostModel.h"

#include "gtest/gtest.h"

namespace mlir::ascend {
namespace {

AtomicWorkload makeContiguousAtomic(const std::string &kind,
                                    const std::string &dtype,
                                    double elements = 1024.0,
                                    int64_t physicalPrograms = 56,
                                    bool resultUsed = false) {
  AtomicWorkload w;
  w.kind = kind;
  w.dataType = dtype;
  w.memorySemantic = "acq_rel";
  w.memoryScope = "gpu";
  w.logicalElements = elements;
  w.logicalOperationInstances = 1.0;
  w.physicalProgramCount = physicalPrograms;
  w.provenContiguousRunWidth = elements;
  w.activeElementRatio = 1.0;
  w.resultUsed = resultUsed;
  w.addressDependsOnLoadedIndex = false;
  w.contentionUnknown = true;
  return w;
}

TEST(AtomicContiguousCostModelTest, PreservesUmaxUminAndFoldsFloatMinMax) {
  StageModeProfile simdProfile;
  StageAtomicRate hwRate;
  hwRate.logicalElementsPerCycle = 80.0;
  hwRate.operationStartupCycles = 600.0;
  simdProfile.atomicRates["max.i32.contiguous"] = hwRate;
  simdProfile.atomicRates["max.f32.contiguous"] = hwRate;

  StageAtomicRate swRate;
  swRate.logicalElementsPerCycle = 0.3097;
  swRate.operationStartupCycles = 52566.0;
  swRate.singlePhysicalProgramOperationStartupCycles = 380.0;
  swRate.singlePhysicalProgramLogicalElementsPerCycle = 30.0;
  simdProfile.atomicRates["umax.i32.contiguous"] = swRate;

  // u32 umax must hit its software-lock slot rather than signed max.i32.
  StageResourceCycles umaxRes;
  ASSERT_TRUE(accumulateAtomicWorkload(
      umaxRes, makeContiguousAtomic("umax", "i32", 1024.0, 56), simdProfile,
      StageMode::SIMD));
  EXPECT_GT(umaxRes.atomic, 50000.0);
  EXPECT_LT(umaxRes.singlePhysicalProgramAtomic, 1000.0);
  EXPECT_TRUE(umaxRes.hasSinglePhysicalProgramAtomicRate);

  // Complementary float max pair (max + umin) folds into one f32 atomic.
  AtomicWorkload a = makeContiguousAtomic("max", "i32", 1024.0, 56);
  AtomicWorkload b = makeContiguousAtomic("umin", "i32", 1024.0, 56);
  StageResourceCycles foldedRes;
  accumulateAtomicWorkloads(foldedRes, {a, b}, simdProfile, StageMode::SIMD);
  EXPECT_NEAR(foldedRes.atomic, 600.0 + 1024.0 / 80.0, 1e-6);
}

TEST(AtomicContiguousCostModelTest, AppliesCrossProgramSerializationAndResultUsed) {
  StageModeProfile simtProfile;
  StageAtomicRate casRate;
  casRate.logicalElementsPerCycle = 0.0230;
  casRate.operationStartupCycles = 0.0;
  casRate.perPhysicalProgramElementCycles = 0.00015;
  simtProfile.atomicRates["cas.i32.contiguous"] = casRate;

  StageAtomicRate addRate;
  addRate.logicalElementsPerCycle = 97.36;
  addRate.operationStartupCycles = 2707.0;
  simtProfile.atomicRates["fadd.f32.contiguous"] = addRate;

  StageAtomicRate usedDelta;
  usedDelta.logicalElementsPerCycle = 0.03194;
  usedDelta.operationStartupCycles = 0.0;
  simtProfile.atomicRates["fadd.f32.contiguous.result_used"] = usedDelta;

  StageResourceCycles p1, p56;
  ASSERT_TRUE(accumulateAtomicWorkload(
      p1, makeContiguousAtomic("cas", "i32", 1024.0, 1), simtProfile,
      StageMode::SIMT));
  ASSERT_TRUE(accumulateAtomicWorkload(
      p56, makeContiguousAtomic("cas", "i32", 1024.0, 56), simtProfile,
      StageMode::SIMT));
  EXPECT_NEAR(p56.atomic - p1.atomic, 55.0 * 1024.0 * 0.00015, 1e-6);

  StageResourceCycles u0, u1;
  ASSERT_TRUE(accumulateAtomicWorkload(
      u0, makeContiguousAtomic("fadd", "f32", 1024.0, 56, false), simtProfile,
      StageMode::SIMT));
  ASSERT_TRUE(accumulateAtomicWorkload(
      u1, makeContiguousAtomic("fadd", "f32", 1024.0, 56, true), simtProfile,
      StageMode::SIMT));
  EXPECT_NEAR(u1.atomic - u0.atomic, 1024.0 / 0.03194, 1e-6);
}

TEST(AtomicContiguousCostModelTest, ModelsL128StridedAndUnaligned32BCliff) {
  StageModeProfile simdProfile, simtProfile;
  StageAtomicRate hwRate;
  hwRate.logicalElementsPerCycle = 88.2;
  hwRate.operationStartupCycles = 600.0;
  simdProfile.atomicRates["fadd.f32.contiguous"] = hwRate;

  StageAtomicRate unkSimt;
  unkSimt.logicalElementsPerCycle = 0.5;
  unkSimt.operationStartupCycles = 1000.0;
  simtProfile.atomicRates["unknown_address"] = unkSimt;

  // 1. 2D non-32B-aligned row width degrades SIMD into scalar loop.
  AtomicWorkload aligned = makeContiguousAtomic("fadd", "f32", 256.0, 56);
  AtomicWorkload unaligned = aligned;
  unaligned.simdRowUnaligned32B = true;
  StageResourceCycles aRes, uRes;
  ASSERT_TRUE(
      accumulateAtomicWorkload(aRes, aligned, simdProfile, StageMode::SIMD));
  ASSERT_TRUE(
      accumulateAtomicWorkload(uRes, unaligned, simdProfile, StageMode::SIMD));
  EXPECT_LT(aRes.atomic, 1000.0);
  EXPECT_GT(uRes.atomic, 8000.0);

  // 2. 1D strided / implicit transpose scales linearly with L128 cache lines.
  AtomicWorkload s4 = makeContiguousAtomic("fadd", "f32", 1024.0, 56);
  s4.provenContiguousRunWidth = 1.0;
  s4.estimatedCacheLines128 = 128;
  AtomicWorkload s32 = s4;
  s32.estimatedCacheLines128 = 1024;
  StageResourceCycles r4, r32;
  ASSERT_TRUE(accumulateAtomicWorkload(r4, s4, simtProfile, StageMode::SIMT));
  ASSERT_TRUE(accumulateAtomicWorkload(r32, s32, simtProfile, StageMode::SIMT));
  EXPECT_NEAR(r32.atomic - r4.atomic, (1024.0 - 128.0) * 3.6, 1e-6);
}

} // namespace
} // namespace mlir::ascend
