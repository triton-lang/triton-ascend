add_triton_library(TritonMemoryAccessCore
  OpFoldResultUtils.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDialectUtils
  MLIRIR
  MLIRSupport
)

add_triton_library(TritonMemoryAccessAnalysis
  MaskAnalysis.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDataLayoutInterfaces
  MLIRDialectUtils
  MLIRIR
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRSupport
  MLIRTensorDialect
  MLIRTransforms
  TritonIR
  TritonMemoryAccessCore
)

# Consumer-independent numerical analysis for all Triton pointer forms.
add_triton_library(TritonPtrAnalysis
  PtrAnalysis.cpp
  PtrAnalysisInfo.cpp
  Utils.cpp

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
