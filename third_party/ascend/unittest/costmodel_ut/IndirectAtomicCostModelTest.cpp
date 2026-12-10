#include "AscendModel/RouteModel/Models/IndirectAtomicCostModel.h"
#include "AscendModel/RouteModel/AtomicMemoryCostModel.h"
#include "AscendModel/RouteModel/SimdSimtCostModel.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include <gtest/gtest.h>

using namespace mlir::ascend;

namespace {

std::string getCanonicalAtomicIndirectProfilePath() {
  llvm::SmallString<256> path(getDefaultSimdSimtProfilePath());
  llvm::sys::path::remove_filename(path);
  llvm::sys::path::append(path, "../atomic_indirect/ascend_950pr_v1.json");
  return path.str().str();
}

AtomicWorkload makeIndirectAtomic(llvm::StringRef kind, llvm::StringRef dtype,
                                  double elements = 1024.0,
                                  bool resultUsed = false,
                                  bool loadedIndex = true,
                                  double contiguousRunWidth = 1.0) {
  AtomicWorkload atomic;
  atomic.kind = kind.str();
  atomic.dataType = dtype.str();
  atomic.memorySemantic = "relaxed";
  atomic.memoryScope = "gpu";
  atomic.logicalElements = elements;
  atomic.logicalOperationInstances = 1.0;
  atomic.physicalProgramCount = 56;
  atomic.provenContiguousRunWidth = contiguousRunWidth;
  atomic.activeElementRatio = 1.0;
  atomic.resultUsed = resultUsed;
  atomic.addressDependsOnLoadedIndex = loadedIndex;
  atomic.contentionUnknown = true;
  return atomic;
}

} // namespace

TEST(IndirectAtomicCostModelTest, LoadsCanonicalAssetAndRejectsInvalidSchema) {
  const std::string source = getCanonicalAtomicIndirectProfilePath();
  auto loaded = IndirectAtomicParameters::load(source);
  ASSERT_TRUE(bool(loaded));
  EXPECT_FALSE((*loaded)->contentSha256.empty());

  auto buffer = llvm::MemoryBuffer::getFile(source);
  ASSERT_TRUE(bool(buffer));
  int fd = -1;
  llvm::SmallString<256> temporary;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("atomic-indirect", "json", fd,
                                                  temporary));
  llvm::sys::fs::closeFile(fd);
  llvm::FileRemover cleanup(temporary);

  for (int variant = 0; variant < 3; ++variant) {
    auto value = llvm::cantFail(llvm::json::parse((*buffer)->getBuffer()));
    auto &root = *value.getAsObject();
    auto &parameters = *root.getObject("parameters");
    switch (variant) {
    case 0:
      root["schema_version"] = 2;
      break;
    case 1:
      root["unit"] = "aicore_cycle";
      break;
    case 2:
      (*parameters.getObject("per_elem_ind")
            ->getObject("hw_rmw")
            ->getObject("i32"))["logical_elements_per_system_cycle"] = -1.0;
      break;
    }
    std::error_code error;
    {
      llvm::raw_fd_ostream out(temporary, error);
      out << value;
    }
    ASSERT_FALSE(error);
    auto invalid = IndirectAtomicParameters::load(temporary);
    EXPECT_FALSE(bool(invalid)) << variant;
    if (!invalid)
      llvm::consumeError(invalid.takeError());
  }
}

TEST(IndirectAtomicCostModelTest, EnforcesSimtTemplateApplicabilityGates) {
  auto params = llvm::cantFail(
      IndirectAtomicParameters::load(getCanonicalAtomicIndirectProfilePath()));

  // 1. StageMode::SIMD lowers via scf.for scalar/slice loops -> must decline.
  EXPECT_FALSE(IndirectAtomicCostModel::cost(makeIndirectAtomic("add", "i32"),
                                             StageMode::SIMD, *params));

  // 2. Direct (non-unstructured) atomic -> must decline.
  EXPECT_FALSE(IndirectAtomicCostModel::cost(
      makeIndirectAtomic("add", "i32", 1024.0, false, /*loadedIndex=*/false),
      StageMode::SIMT, *params));

  // 3. i8 and i16 (including cas.i16) are unsupported by SIMT fast path.
  EXPECT_FALSE(IndirectAtomicCostModel::cost(makeIndirectAtomic("add", "i8"),
                                             StageMode::SIMT, *params));
  EXPECT_FALSE(IndirectAtomicCostModel::cost(makeIndirectAtomic("cas", "i16"),
                                             StageMode::SIMT, *params));

  // 4. f16 / bf16 cas & exch are unsupported by SIMT fast path.
  EXPECT_FALSE(IndirectAtomicCostModel::cost(makeIndirectAtomic("cas", "f16"),
                                             StageMode::SIMT, *params));
  EXPECT_FALSE(IndirectAtomicCostModel::cost(makeIndirectAtomic("exch", "bf16"),
                                             StageMode::SIMT, *params));

  // 5. f16 / bf16 fadd work for both resultUsed == false and true (already
  //    lowered to 32-bit packed ATOM.G.CAS, so resultUsed adds zero delta).
  auto f16Unused = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("fadd", "f16", 1024.0, /*resultUsed=*/false),
      StageMode::SIMT, *params);
  auto f16Used = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("fadd", "f16", 1024.0, /*resultUsed=*/true),
      StageMode::SIMT, *params);
  EXPECT_TRUE(f16Unused.has_value());
  EXPECT_TRUE(f16Used.has_value());
  EXPECT_DOUBLE_EQ(f16Unused->atomicCycles, f16Used->atomicCycles);

  auto bf16Unused = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("fadd", "bf16", 1024.0, /*resultUsed=*/false),
      StageMode::SIMT, *params);
  auto bf16Used = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("fadd", "bf16", 1024.0, /*resultUsed=*/true),
      StageMode::SIMT, *params);
  EXPECT_TRUE(bf16Unused.has_value());
  EXPECT_TRUE(bf16Used.has_value());
  EXPECT_DOUBLE_EQ(bf16Unused->atomicCycles, bf16Used->atomicCycles);

  // 6. Trailing contiguous run >= 64 bytes skips SIMT template unless a
  //    discrete mask forces the compiler back to the indirect template.
  AtomicWorkload semi64 = makeIndirectAtomic("add", "i32", 1024.0, false, true,
                                             /*contiguousRunWidth=*/16.0);
  EXPECT_FALSE(IndirectAtomicCostModel::cost(semi64, StageMode::SIMT, *params));
  semi64.hasDiscreteMask = true;
  EXPECT_TRUE(IndirectAtomicCostModel::cost(semi64, StageMode::SIMT, *params));
  EXPECT_TRUE(IndirectAtomicCostModel::cost(
      makeIndirectAtomic("add", "i32", 1024.0, false, true,
                         /*contiguousRunWidth=*/8.0),
      StageMode::SIMT, *params));
}

TEST(IndirectAtomicCostModelTest, CollapsesOpsIntoThreePhysicalFamilies) {
  auto params = llvm::cantFail(
      IndirectAtomicParameters::load(getCanonicalAtomicIndirectProfilePath()));

  auto price = [&](llvm::StringRef op, llvm::StringRef dtype) {
    auto est = IndirectAtomicCostModel::cost(makeIndirectAtomic(op, dtype),
                                             StageMode::SIMT, *params);
    EXPECT_TRUE(est.has_value()) << op.str() << "." << dtype.str();
    return est ? est->atomicCycles : -1.0;
  };

  // hw_rmw family on i32 & f32
  const double hwI32 = price("add", "i32");
  EXPECT_DOUBLE_EQ(hwI32, price("max", "i32"));
  EXPECT_DOUBLE_EQ(hwI32, price("min", "i32"));
  EXPECT_DOUBLE_EQ(hwI32, price("umax", "i32"));
  EXPECT_DOUBLE_EQ(hwI32, price("umin", "i32"));

  const double hwF32 = price("add", "f32");
  EXPECT_DOUBLE_EQ(hwF32, price("fadd", "f32"));
  EXPECT_DOUBLE_EQ(hwF32, price("max", "f32"));
  EXPECT_DOUBLE_EQ(hwF32, price("min", "f32"));

  // sw_cas_xchg family on i32, f32, i64
  EXPECT_DOUBLE_EQ(price("cas", "i32"), price("exch", "i32"));
  EXPECT_DOUBLE_EQ(price("cas", "f32"), price("exch", "f32"));
  EXPECT_DOUBLE_EQ(price("cas", "i64"), price("exch", "i64"));

  // sw_bitwise family on i32, i64
  const double bwI32 = price("and", "i32");
  EXPECT_DOUBLE_EQ(bwI32, price("or", "i32"));
  EXPECT_DOUBLE_EQ(bwI32, price("xor", "i32"));

  const double bwI64 = price("and", "i64");
  EXPECT_DOUBLE_EQ(bwI64, price("or", "i64"));
  EXPECT_DOUBLE_EQ(bwI64, price("xor", "i64"));
}

TEST(IndirectAtomicCostModelTest, AppliesResultUsedDeltaOnlyToHardwareFamily) {
  auto params = llvm::cantFail(
      IndirectAtomicParameters::load(getCanonicalAtomicIndirectProfilePath()));

  auto price = [&](llvm::StringRef op, llvm::StringRef dtype, bool resultUsed) {
    auto est = IndirectAtomicCostModel::cost(
        makeIndirectAtomic(op, dtype, 1024.0, resultUsed), StageMode::SIMT,
        *params);
    EXPECT_TRUE(est.has_value()) << op.str() << "." << dtype.str();
    return est ? est->atomicCycles : -1.0;
  };

  // Hardware RMW family pays controlled read-back delta when resultUsed = true.
  EXPECT_GT(price("add", "i32", true), price("add", "i32", false));
  EXPECT_GT(price("fadd", "f32", true), price("fadd", "f32", false));
  EXPECT_GT(price("umax", "i32", true), price("umax", "i32", false));
  EXPECT_GT(price("umin", "i32", true), price("umin", "i32", false));

  // Software CAS/EXCH and bitwise families pay zero extra resultUsed delta.
  EXPECT_DOUBLE_EQ(price("cas", "i32", true), price("cas", "i32", false));
  EXPECT_DOUBLE_EQ(price("exch", "i32", true), price("exch", "i32", false));
  EXPECT_DOUBLE_EQ(price("and", "i32", true), price("and", "i32", false));
  EXPECT_DOUBLE_EQ(price("xor", "i32", true), price("xor", "i32", false));
}

TEST(IndirectAtomicCostModelTest, AppliesMaskDensityAndBodyExtrapolation) {
  auto params = llvm::cantFail(
      IndirectAtomicParameters::load(getCanonicalAtomicIndirectProfilePath()));

  // Half active mask density on 2048 elements prices identically to 1024 full.
  AtomicWorkload halfMasked = makeIndirectAtomic("add", "i32", 2048.0);
  halfMasked.activeElementRatio = 0.5;
  AtomicWorkload full1024 = makeIndirectAtomic("add", "i32", 1024.0);
  auto estHalf =
      IndirectAtomicCostModel::cost(halfMasked, StageMode::SIMT, *params);
  auto estFull =
      IndirectAtomicCostModel::cost(full1024, StageMode::SIMT, *params);
  ASSERT_TRUE(estHalf.has_value());
  ASSERT_TRUE(estFull.has_value());
  EXPECT_DOUBLE_EQ(estHalf->atomicCycles, estFull->atomicCycles);

  // Above max calibrated key (4096) extrapolates linearly using slot rate.
  auto est4096 = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("add", "i32", 4096.0), StageMode::SIMT, *params);
  auto est8192 = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("add", "i32", 8192.0), StageMode::SIMT, *params);
  ASSERT_TRUE(est4096.has_value());
  ASSERT_TRUE(est8192.has_value());
  EXPECT_GT(est8192->atomicCycles, est4096->atomicCycles);

  // Below min calibrated key on f32 (1024) uses linear rate instead of flat
  // clamp.
  auto estF32_512 = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("fadd", "f32", 512.0), StageMode::SIMT, *params);
  auto estF32_1024 = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("fadd", "f32", 1024.0), StageMode::SIMT, *params);
  ASSERT_TRUE(estF32_512.has_value());
  ASSERT_TRUE(estF32_1024.has_value());
  EXPECT_LT(estF32_512->atomicCycles, estF32_1024->atomicCycles);
}

TEST(IndirectAtomicCostModelTest,
     FoldsFloatMinMaxSplitPairsAndLegacySerialization) {
  auto params = llvm::cantFail(
      IndirectAtomicParameters::load(getCanonicalAtomicIndirectProfilePath()));
  StageModeProfile emptyModeProfile;

  // Triton lowers float atomic_max -> (max, umin) and atomic_min -> (min,
  // umax).
  AtomicWorkload maxSigned = makeIndirectAtomic("max", "i32", 1024.0);
  AtomicWorkload maxUnsigned = makeIndirectAtomic("umin", "i32", 1024.0);
  StageResourceCycles fusedMax;
  accumulateAtomicWorkloads(fusedMax, {maxSigned, maxUnsigned},
                            emptyModeProfile, StageMode::SIMT, params.get());
  auto singleF32Max = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("max", "f32", 1024.0), StageMode::SIMT, *params);
  ASSERT_TRUE(singleF32Max.has_value());
  EXPECT_DOUBLE_EQ(fusedMax.atomic, singleF32Max->atomicCycles);

  AtomicWorkload minSigned = makeIndirectAtomic("min", "i32", 1024.0);
  AtomicWorkload minUnsigned = makeIndirectAtomic("umax", "i32", 1024.0);
  StageResourceCycles fusedMin;
  accumulateAtomicWorkloads(fusedMin, {minSigned, minUnsigned},
                            emptyModeProfile, StageMode::SIMT, params.get());
  auto singleF32Min = IndirectAtomicCostModel::cost(
      makeIndirectAtomic("min", "f32", 1024.0), StageMode::SIMT, *params);
  ASSERT_TRUE(singleF32Min.has_value());
  EXPECT_DOUBLE_EQ(fusedMin.atomic, singleF32Min->atomicCycles);

  // Direct / fallback path applies cross-program serialization (P-1)*E_eff*S.
  StageModeProfile directProfile;
  StageAtomicRate rate;
  rate.operationStartupCycles = 100.0;
  rate.logicalElementsPerCycle = 1.0;
  rate.perPhysicalProgramElementCycles = 0.5;
  rate.unknownContentionMultiplier = 1.0;
  directProfile.atomicRates["add.i32.contiguous"] = rate;

  AtomicWorkload directP1 = makeIndirectAtomic("add", "i32", 1000.0, false,
                                               /*loadedIndex=*/false, 1000.0);
  directP1.physicalProgramCount = 1;
  directP1.activeElementRatio = 0.5; // E_eff = 500
  StageResourceCycles resP1;
  accumulateAtomicWorkloads(resP1, {directP1}, directProfile, StageMode::SIMD,
                            params.get());
  EXPECT_DOUBLE_EQ(resP1.atomic, 100.0 + 500.0);

  AtomicWorkload directP56 = directP1;
  directP56.physicalProgramCount = 56;
  StageResourceCycles resP56;
  accumulateAtomicWorkloads(resP56, {directP56}, directProfile, StageMode::SIMD,
                            params.get());
  EXPECT_DOUBLE_EQ(resP56.atomic, 100.0 + 500.0 + 55.0 * 500.0 * 0.5);
}

TEST(IndirectAtomicCostModelTest,
     PricesSingleProgramContiguousAndSegmentedAndUnknownAddress) {
  StageModeProfile simdProfile;
  StageAtomicRate contigBase;
  contigBase.logicalElementsPerCycle = 100.0;
  contigBase.operationStartupCycles = 0.0;
  simdProfile.atomicRates["fadd.f32.contiguous"] = contigBase;

  StageAtomicRate contigUsed;
  contigUsed.logicalElementsPerCycle = 0.63716;
  contigUsed.operationStartupCycles = 71125.0;
  contigUsed.singlePhysicalProgramLogicalElementsPerCycle = 100.0;
  contigUsed.singlePhysicalProgramOperationStartupCycles = 600.0;
  simdProfile.atomicRates["fadd.f32.contiguous.result_used"] = contigUsed;

  StageAtomicRate simdSegmented;
  simdSegmented.logicalElementsPerCycle = 0.006135;
  simdSegmented.operationStartupCycles = 460.0;
  simdProfile.atomicRates["segmented_loaded_index"] = simdSegmented;

  StageAtomicRate simdUnknown;
  simdUnknown.logicalElementsPerCycle = 0.28;
  simdUnknown.operationStartupCycles = 450.0;
  simdProfile.atomicRates["unknown_address"] = simdUnknown;

  StageModeProfile simtProfile;
  StageAtomicRate simtSegmented;
  simtSegmented.logicalElementsPerCycle = 1.08;
  simtSegmented.operationStartupCycles = 1200.0;
  simtProfile.atomicRates["segmented_loaded_index"] = simtSegmented;

  // 1. P=1 direct contiguous result_used pays single-core startup (~600 cyc)
  //    instead of 56-core software spinlock startup (~71125 cyc).
  AtomicWorkload contigRu =
      makeIndirectAtomic("fadd", "f32", 1024.0, /*resultUsed=*/true,
                         /*loadedIndex=*/false,
                         /*contiguousRunWidth=*/1024.0);
  StageResourceCycles resContig;
  ASSERT_TRUE(accumulateAtomicWorkload(resContig, contigRu, simdProfile,
                                       StageMode::SIMD, nullptr));
  EXPECT_TRUE(resContig.hasSinglePhysicalProgramAtomicRate);
  EXPECT_GT(resContig.atomic, 70000.0);
  EXPECT_LT(resContig.singlePhysicalProgramAtomic, 1000.0);

  // 2. D/S semi-structured (>=64B): SIMD prices by row count BM=E/BN and
  //    overtakes SIMT at large row width (BM=16, BN=128 -> E=2048).
  AtomicWorkload dsWide =
      makeIndirectAtomic("fadd", "f32", 2048.0, /*resultUsed=*/false,
                         /*loadedIndex=*/true,
                         /*contiguousRunWidth=*/128.0);
  StageResourceCycles resSimdDs, resSimtDs;
  ASSERT_TRUE(accumulateAtomicWorkload(resSimdDs, dsWide, simdProfile,
                                       StageMode::SIMD, nullptr));
  ASSERT_TRUE(accumulateAtomicWorkload(resSimtDs, dsWide, simtProfile,
                                       StageMode::SIMT, nullptr));
  EXPECT_NEAR(resSimdDs.atomic, 460.0 + 16.0 / 0.006135, 1e-3);
  EXPECT_NEAR(resSimtDs.atomic, 1200.0 + 2048.0 / 1.08, 1e-3);
  EXPECT_LT(resSimdDs.atomic, resSimtDs.atomic);

  // 3. 1D strided / 0D scalar routes to calibrated unknown_address slot.
  AtomicWorkload strided =
      makeIndirectAtomic("fadd", "f32", 1024.0, /*resultUsed=*/false,
                         /*loadedIndex=*/false,
                         /*contiguousRunWidth=*/1.0);
  StageResourceCycles resStrided;
  ASSERT_TRUE(accumulateAtomicWorkload(resStrided, strided, simdProfile,
                                       StageMode::SIMD, nullptr));
  EXPECT_NEAR(resStrided.atomic, 450.0 + 1024.0 / 0.28, 1e-3);
}

TEST(IndirectAtomicCostModelTest,
     RealProfileLocksAllCalibratedAtomicSlotsWithinFivePercent) {
  llvm::SmallString<256> profPath(getDefaultSimdSimtProfilePath());
  llvm::sys::path::remove_filename(profPath);
  llvm::sys::path::append(profPath, "ascend_950pr_simd_simt_v1.json");
  auto buffer = llvm::MemoryBuffer::getFile(profPath);
  ASSERT_TRUE(bool(buffer));
  auto parsed = llvm::json::parse(buffer.get()->getBuffer());
  ASSERT_TRUE(bool(parsed));
  const auto *root = parsed->getAsObject();
  ASSERT_NE(root, nullptr);

  auto loadModeAtomicProfile = [&](llvm::StringRef modeKey) {
    StageModeProfile modeProfile;
    const auto *modeObj = root->getObject(modeKey);
    EXPECT_NE(modeObj, nullptr);
    const auto *sr = modeObj->getObject("stage_resources");
    EXPECT_NE(sr, nullptr);
    const auto *am = sr->getObject("atomic_memory");
    EXPECT_NE(am, nullptr);
    const auto *ops = am->getObject("operations");
    EXPECT_NE(ops, nullptr);
    for (const auto &kv : *ops) {
      const auto *entry = kv.second.getAsObject();
      if (!entry)
        continue;
      StageAtomicRate r;
      if (auto v = entry->getNumber("logical_elements_per_system_cycle"))
        r.logicalElementsPerCycle = *v;
      if (auto v = entry->getNumber(
              "single_physical_program_logical_elements_per_system_cycle"))
        r.singlePhysicalProgramLogicalElementsPerCycle = *v;
      if (auto v = entry->getNumber("operation_startup_system_cycles"))
        r.operationStartupCycles = *v;
      if (auto v = entry->getNumber(
              "single_physical_program_operation_startup_system_cycles"))
        r.singlePhysicalProgramOperationStartupCycles = *v;
      if (auto v = entry->getNumber("result_dependency_system_cycles"))
        r.resultDependencyCycles = *v;
      if (auto v = entry->getNumber("unknown_contention_multiplier"))
        r.unknownContentionMultiplier = *v;
      if (const auto *curve =
              entry->getObject("body_system_cycles_by_logical_elements")) {
        for (const auto &ckv : *curve) {
          int64_t key = 0;
          if (llvm::StringRef(ckv.first).getAsInteger(10, key))
            continue;
          if (auto cv = ckv.second.getAsNumber())
            r.bodySystemCyclesByLogicalElements[key] = *cv;
        }
      }
      modeProfile.atomicRates[kv.first.str()] = std::move(r);
    }
    return modeProfile;
  };

  StageModeProfile simdProfile = loadModeAtomicProfile("simd");
  StageModeProfile simtProfile = loadModeAtomicProfile("simt");

  // 1. SIMD segmented_loaded_index software-lock slots (NPU 1: BM=16 ->
  // ~12.0ms)
  for (const auto &[op, dtype, measUs] :
       std::vector<std::tuple<const char *, const char *, double>>{
           {"cas", "i32", 11953.83},
           {"exch", "i32", 12031.32},
           {"and", "i32", 12176.52},
           {"add", "i64", 12162.81},
       }) {
    AtomicWorkload w = makeIndirectAtomic(op, dtype, 1024.0, false, true, 64.0);
    StageResourceCycles simdRes, simtRes;
    ASSERT_TRUE(accumulateAtomicWorkload(simdRes, w, simdProfile,
                                         StageMode::SIMD, nullptr));
    ASSERT_TRUE(accumulateAtomicWorkload(simtRes, w, simtProfile,
                                         StageMode::SIMT, nullptr));
    EXPECT_NEAR(simdRes.atomic / 1000.0, measUs, measUs * 0.05);
    EXPECT_LT(simtRes.atomic, simdRes.atomic);
  }

  // 2. SIMT segmented_loaded_index (>=64B) software-lock slots (<5% at
  // 1024/2048)
  for (const auto &[op, dtype, elems, measUs] :
       std::vector<std::tuple<const char *, const char *, double, double>>{
           {"cas", "i32", 1024.0, 48.03},
           {"exch", "i32", 2048.0, 95.78},
           {"add", "i64", 1024.0, 44.05},
           {"add", "i64", 2048.0, 90.54},
           {"and", "i32", 1024.0, 75.59},
           {"and", "i32", 2048.0, 161.38},
       }) {
    AtomicWorkload w =
        makeIndirectAtomic(op, dtype, elems, false, true, elems / 16.0);
    StageResourceCycles simtRes;
    ASSERT_TRUE(accumulateAtomicWorkload(simtRes, w, simtProfile,
                                         StageMode::SIMT, nullptr));
    EXPECT_NEAR(simtRes.atomic / 1000.0, measUs, measUs * 0.05);
  }

  // 3. SIMD loaded_index.result_used (NPU 1: B=512/1024/2048 -> 386/771/1560ms)
  for (const auto &[elems, measUs] : std::vector<std::pair<double, double>>{
           {512.0, 385996.33},
           {1024.0, 771424.30},
           {2048.0, 1560576.28},
       }) {
    AtomicWorkload w = makeIndirectAtomic("fadd", "f32", elems,
                                          /*resultUsed=*/true, true, 1.0);
    StageResourceCycles simdRes;
    ASSERT_TRUE(accumulateAtomicWorkload(simdRes, w, simdProfile,
                                         StageMode::SIMD, nullptr));
    EXPECT_NEAR(simdRes.atomic / 1000.0, measUs, measUs * 0.05);
  }
}
