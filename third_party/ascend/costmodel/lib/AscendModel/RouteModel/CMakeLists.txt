# The source-tree profile is a fallback for native tests and standalone C++
# users. Python production wiring passes the packaged profile path explicitly.
add_compile_definitions(
  TRITON_ASCEND_SIMD_SIMT_PROFILE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../../profiles/simd_simt/ascend_950pr_simd_simt_v1.json"
)

add_mlir_library(AscendModelRouteModel
  ../Analysis/SimtAnchorAnalysis.cpp
  ../Analysis/StagePartitioner.cpp
  ../Analysis/StageMemoryPatternAnalysis.cpp
  ../Analysis/LoopWorkloadAnalysis.cpp
  ../Analysis/SimtRegisterPressureAnalysis.cpp
  Reduction/ReductionAnalysis.cpp
  Reduction/ReductionWorkload.cpp
  Reduction/ReductionProfile.cpp
  Reduction/ReductionCostModel.cpp
  Reduction/ReductionLayoutModel.cpp
  PrefixScan/PrefixScanFormulaModel.cpp
  StageCostModels.cpp
  SpecializedMemoryCostModel.cpp
  SpecializedMemoryMain.cpp
  Models/IndirectGatherMemoryCostModel.cpp
  Models/IndirectMemoryChainCostModel.cpp
  Models/StridedShortCostModel.cpp
  Models/StridedWideCostModel.cpp
  OrdinaryStoreRound4Main.cpp
  OrdinaryLoadMain.cpp
  StageRouteCostModel.cpp
  SimdSimtCostModel.cpp
  ../Transforms/SelectSimdSimtCostModel.cpp
  ../Transforms/MaterializeSimtScopes.cpp

  ADDITIONAL_HEADER_DIRS
  ${TRITON_ASCEND_COSTMODEL_SOURCE_DIR}/include/AscendModel/RouteModel

  DEPENDS
  AscendModelOpsIncGen
  AscendModelTransformsPassIncGen

  LINK_LIBS PUBLIC
  AscendModelProfile
  TritonOffsetAnalysis
  TritonIR
  MLIRArithDialect
  MLIRIR
  MLIRAnalysis
  MLIRPass
  MLIRSupport
  MLIRTransformUtils
  LLVMSupport
)

# The RouteModel object library reads HIVM public headers through OffsetAnalysis.
# Carry the dialect's compile definitions to the object compilation.
if(LLVM_MAJOR_VERSION_22_COMPATIBLE AND TARGET obj.AscendModelRouteModel
   AND TARGET BiShengIRHIVMDialect)
  target_compile_definitions(obj.AscendModelRouteModel PRIVATE
    $<TARGET_PROPERTY:BiShengIRHIVMDialect,INTERFACE_COMPILE_DEFINITIONS>
  )
endif()
