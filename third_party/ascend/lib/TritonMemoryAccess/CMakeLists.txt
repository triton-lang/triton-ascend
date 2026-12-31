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
  Decomposition/BlockPtrDecompose.cpp
  Decomposition/ControlFlowAnalysis.cpp
  Decomposition/ControlFlowRewrite.cpp
  Decomposition/DecomposeLoopMasks.cpp
  Decomposition/DecomposePointers.cpp
  Decomposition/ExpandDescriptors.cpp
  Decomposition/SCFAddressRewrite.cpp
  Decomposition/SimplifyTensorIterArgs.cpp
  Decomposition/TensorPtrDecompose.cpp
  Optimization/CombineInterleavedAccesses.cpp
  Optimization/ImplicitPermute.cpp
  Optimization/MemoryShape.cpp
  Optimization/OptimizeMaskedLoads.cpp
  Optimization/OptimizeMemoryAccess.cpp
  Canonicalization/NormalizeMemoryOps.cpp
  Conversion/AccessLoops.cpp
  Conversion/AccessLowering.cpp
  Conversion/AscendMemoryOpConversion.cpp
  Conversion/AtomicLowering.cpp
  Conversion/LoadLowering.cpp
  Conversion/ConvertMemoryAccess.cpp
  Conversion/MemoryView.cpp
  Conversion/PointerConversion.cpp
  Conversion/StoreLowering.cpp
  Conversion/StrideTemplate.cpp
  Postprocessing/FinalizeMemoryViews.cpp
  Postprocessing/OptimizeMemoryCopies.cpp
  Utils/AddressExpressions.cpp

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
