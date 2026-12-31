add_triton_library(TritonControlFlowOpt
        CFGStructuring.cpp
        TritonControlFlowOptPass.cpp

  DEPENDS
  TritonControlFlowOptPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRTritonNPUUtils
  TritonIR
)
