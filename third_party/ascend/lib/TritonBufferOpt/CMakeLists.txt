add_triton_library(TritonBufferOpt
        TritonBufferOptPass.cpp
        GroupedRowCopy.cpp

  DEPENDS
  TritonBufferOptConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDialectUtils
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSupport
  MLIRTensorDialect
)
