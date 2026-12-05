#include "SpecializedMemoryMainCases.h"
#include "gtest/gtest.h"
TEST(SpecializedMemory, CompleteFragmentCompilerProof) {
  EXPECT_TRUE(mlir::ascend::specialized_test::compilerChecks());
}
