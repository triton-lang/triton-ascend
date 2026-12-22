add_triton_library(TritonBufferOpt
        TritonBufferOptPass.cpp
        FoldIndexBroadcast.cpp
        GroupedRowCopy.cpp

  DEPENDS
  TritonBufferOptPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDataLayoutInterfaces
  MLIRDialectUtils
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRTensorDialect
)
