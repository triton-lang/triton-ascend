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
  MLIRArithDialect
  MLIRIR
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRTensorDialect
  MLIRSupport
  TritonIR
  TritonMemoryAccessCore
)

# Address and view materialization is shared by memory lowering and the
# adapter's conversion patterns.
add_triton_library(TritonMemoryAccessViews
  Conversion/MemoryPointer.cpp

  LINK_LIBS PUBLIC
  TritonPtrAnalysis
  MLIRTritonNPUUtils
  BiShengIRHACCUtils
  BiShengIRHIVMDialect
)

add_triton_library(TritonMemoryAccess
  Conversion/AccessLowering.cpp
  Conversion/AscendMemoryOpConverter.cpp
  Conversion/MemoryLoadEmitter.cpp
  Conversion/MemoryOpConverter.cpp
  Conversion/OffsetLoopRewrite.cpp
  Conversion/PointerConverter.cpp
  Conversion/ReplaceArguments.cpp
  Conversion/TritonMemoryAccessPass.cpp
  Transforms/ExpandDescriptors.cpp
  Transforms/FinalizeMemory.cpp
  Transforms/ImplicitPermute.cpp
  Transforms/MemoryCanonicalize.cpp
  Transforms/MemoryOpCanonicalization.cpp
  Transforms/MemoryShape.cpp
  Transforms/SimplifyTensorIterArgs.cpp

  DEPENDS
  TritonMemoryAccessPassIncGen
  TritonToLinalgConversionPassIncGen

  LINK_LIBS PUBLIC
  TritonAdapterConversionPatterns
  MLIRLinalgDialect
  TritonControlFlowOpt
  TritonToGraph
  TritonMemoryAccessViews
  TritonPtrAnalysis
  TritonMemoryAccessAnalysis
  MLIRTritonNPUUtils
)
