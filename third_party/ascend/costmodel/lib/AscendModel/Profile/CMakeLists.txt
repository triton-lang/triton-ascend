find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(measurements "${CMAKE_CURRENT_SOURCE_DIR}/../../../profiles/microbench/ascend_950pr_v1.json")
set(generator "${CMAKE_CURRENT_SOURCE_DIR}/generate_measurement_index.py")
set(index "${CMAKE_CURRENT_BINARY_DIR}/MeasurementIndex.inc")
add_custom_command(OUTPUT "${index}"
  COMMAND "${Python3_EXECUTABLE}" "${generator}" "${measurements}" "${index}"
  DEPENDS "${generator}" "${measurements}"
  VERBATIM)
add_custom_target(AscendMeasurementIndex DEPENDS "${index}")
include_directories("${CMAKE_CURRENT_BINARY_DIR}")

add_mlir_library(AscendModelProfile
  MicrobenchmarkProfile.cpp

  ADDITIONAL_HEADER_DIRS
  ${TRITON_ASCEND_COSTMODEL_SOURCE_DIR}/include/AscendModel/Profile

  DEPENDS
  AscendMeasurementIndex

  LINK_LIBS PUBLIC
  MLIRSupport
  LLVMSupport
)
