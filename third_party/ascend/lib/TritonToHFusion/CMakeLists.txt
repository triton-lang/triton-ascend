add_triton_library(TritonToHFusion
  TritonToHFusion.cpp

  DEPENDS
    TritonToHFusionConversionPassIncGen

  LINK_LIBS
    BiShengIRHFusionDialect
    MLIRBufferizationDialect
    MLIRControlFlowDialect
    MLIRLLVMDialect
    MLIRLinalgTransforms
    MLIRIR
    MLIRPass
    MLIRTransforms
    MLIRSupport
    TritonIR
)
