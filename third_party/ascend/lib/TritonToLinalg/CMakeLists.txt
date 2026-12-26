add_triton_library(TritonAdapterConversionPatterns
        BubbleUpOperation.cpp
        FunctionConverter.cpp
        ArgMinMaxConverter.cpp
        TritonOpConverter.cpp
        TritonAscendOpConverter.cpp
        MarkRedundantReduceIndexPass.cpp
        MarkTensorKindPass.cpp
        DevicePrintRewrite.cpp
        DeduplicateDebugNopsPass.cpp
        CanonicalizeDebugLocationsPass.cpp

  DEPENDS
  TritonToLinalgConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRControlFlowToSCF
  MLIRDialectUtils
  MLIRIR
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms
  MLIRSupport
  BiShengIRHIVMDialect
  BiShengIRScopeDialect
  TritonIR
  TritonTransforms
  TritonAnalysis
  TritonPtrAnalysis
  TritonMemoryAccessViews
  TritonMemoryAccessAnalysis
  TritonToGraph
  MLIRTritonNPUUtils
  MLIRSCFTransforms
  MLIRLinalgTransforms
)

add_triton_library(TritonToLinalg
  TritonToLinalgPass.cpp
  TLAToLinalgPass.cpp
  LegacyTLA/BlockPtrAnalysis.cpp
  LegacyTLA/MemoryConversion.cpp

  DEPENDS
  TritonToLinalgConversionPassIncGen

  LINK_LIBS PUBLIC
  TritonMemoryAccess
  TritonAdapterConversionPatterns
)
