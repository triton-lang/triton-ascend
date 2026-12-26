add_triton_library(TritonMemoryAccessCore
  Utils/OpFoldResultUtils.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDialectUtils
  MLIRIR
  MLIRSupport
)

add_triton_library(TritonMemoryAccessAnalysis
  Analysis/MaskAnalysis.cpp
  Analysis/AccessLayout.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDialectUtils
  MLIRIR
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRSupport
  MLIRTensorDialect
  MLIRTransforms
  TritonIR
  TritonMemoryAccessCore
  TritonPtrAnalysis
)

# Consumer-independent numerical analysis for all Triton pointer forms.
add_triton_library(TritonPtrAnalysis
  Analysis/PtrAnalysis.cpp
  Analysis/PtrAnalysisChanges.cpp
  Analysis/PtrAnalysisInfo.cpp
  Utils/PtrAnalysisUtils.cpp

  LINK_LIBS PUBLIC
  LLVMCore
  TritonAscendIR
  BiShengIRScopeDialect
  MLIRArithDialect
  MLIRIR
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRTensorDialect
  MLIRSupport
  TritonIR
  TritonMemoryAccessCore
)

# Shared by memory lowering, DevicePrint and legacy TLA.
add_triton_library(TritonMemoryAccessViews
  Utils/PointerAddress.cpp

  LINK_LIBS PUBLIC
  TritonPtrAnalysis
  MLIRTritonNPUUtils
  BiShengIRHACCUtils
  BiShengIRHIVMDialect
)

add_triton_library(TritonMemoryAccess
  TritonMemoryAccessPass.cpp
  Preparation/BlockPtrDecompose.cpp
  Preparation/CanonicalizeExpressions.cpp
  Preparation/ControlFlowAnalysis.cpp
  Preparation/ControlFlowRewrite.cpp
  Preparation/ExpandDescriptors.cpp
  Preparation/ImplicitPermute.cpp
  Preparation/MemoryPreparation.cpp
  Preparation/MemoryShape.cpp
  Preparation/NormalizeMemoryOps.cpp
  Preparation/SCFAddressRewrite.cpp
  Preparation/SimplifyTensorIterArgs.cpp
  Preparation/TensorPtrDecompose.cpp
  Conversion/AccessFacts.cpp
  Conversion/AccessLoops.cpp
  Conversion/AccessLowering.cpp
  Conversion/AscendMemoryOpConversion.cpp
  Conversion/AtomicLowering.cpp
  Conversion/IndirectAccess.cpp
  Conversion/LoadLowering.cpp
  Conversion/MemoryConversion.cpp
  Conversion/MemoryView.cpp
  Conversion/PointerConversion.cpp
  Conversion/StoreLowering.cpp
  Postprocessing/FinalizeMemoryViews.cpp
  Postprocessing/OptimizeMemoryCopies.cpp

  DEPENDS
  TritonMemoryAccessPassIncGen
  TritonToLinalgConversionPassIncGen

  LINK_LIBS PUBLIC
  TritonAdapterConversionPatterns
  TritonControlFlowOpt
  MLIRLinalgDialect
  BiShengIRScopeDialect
  TritonToGraph
  TritonMemoryAccessViews
  TritonPtrAnalysis
  TritonMemoryAccessAnalysis
  MLIRTritonNPUUtils
)
