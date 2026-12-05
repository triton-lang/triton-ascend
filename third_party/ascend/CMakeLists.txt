include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/lib)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Triton Ascend is dependent on AscendNPU IR
set(ASCENDNPU_IR_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/AscendNPU-IR" CACHE PATH
    "Path to AscendNPU-IR source root")
set(ASCENDNPU_IR_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/AscendNPU-IR")

set(BISHENGIR_ENABLE_A5_UNPUBLISHED_FEATURES ON)
set(BISHENGIR_BUILD_STANDALONE_IR_ONLY ON)

set(TRITON_DISTRIBUTED_ASCEND_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Triton-distributed-ascend" CACHE PATH
    "Path to Triton-distributed-ascend source root")
set(TRITON_DISTRIBUTED_ASCEND_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/Triton-distributed-ascend")

# Temporarily save and clear the RULE_LAUNCH_* attributes in the current directory to ensure AscendNPU-IR is not affected.
get_property(_saved_launch_compile DIRECTORY PROPERTY RULE_LAUNCH_COMPILE)
get_property(_saved_launch_link DIRECTORY PROPERTY RULE_LAUNCH_LINK)
set_property(DIRECTORY PROPERTY RULE_LAUNCH_COMPILE "")
set_property(DIRECTORY PROPERTY RULE_LAUNCH_LINK "")

add_subdirectory(${ASCENDNPU_IR_SRC_DIR} ${ASCENDNPU_IR_BINARY_DIR})

# restore properties
set_property(DIRECTORY PROPERTY RULE_LAUNCH_COMPILE ${_saved_launch_compile})
set_property(DIRECTORY PROPERTY RULE_LAUNCH_LINK ${_saved_launch_link})

include_directories(${ASCENDNPU_IR_SRC_DIR}/bishengir/include)
include_directories(${ASCENDNPU_IR_BINARY_DIR}/bishengir/include) # Tablegen'd files
# RouteModel exposes a small header-only execution-selection contract used by
# backend lowerings. Make CostModel public headers visible before those targets
# are created by add_subdirectory(lib).
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/costmodel/include)

add_subdirectory(include)
add_subdirectory(lib)

# Propagate the selected NPUIR public-header ABI only through real targets.
# The NPUIR library objects already receive these definitions in their own
# directory; INTERFACE does not change those objects or unrelated backends.
if(LLVM_MAJOR_VERSION_22_COMPATIBLE)
  foreach(_npuir_public_target BiShengIRHIVMDialect BiShengIRHFusionDialect)
    target_compile_definitions(${_npuir_public_target} INTERFACE
      __LLVM_MAJOR_VERSION_21_COMPATIBLE__ __LLVM_MAJOR_VERSION_22_COMPATIBLE__)
  endforeach()
  # Both sources include HIVM public headers and require their target usage.
  target_link_libraries(TritonToUnstructure PUBLIC BiShengIRHIVMDialect)
  target_link_libraries(MLIRTritonNPUUtils PUBLIC BiShengIRHIVMDialect)
endif()

if(TRITON_BUILD_TD)
  if(NOT EXISTS "${TRITON_DISTRIBUTED_ASCEND_SRC_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Triton-Distributed submodule is not initialized: ${TRITON_DISTRIBUTED_ASCEND_SRC_DIR}")
  endif()

  set(TRITON_USE_ASCEND ON)
  add_compile_definitions(TRITON_USE_ASCEND=1)

  if(TRITON_BUILD_PYTHON_MODULE)
    # Python3::Module / pybind11::headers targets are created in the root
    # CMakeLists.txt *after* this directory is processed, so resolve them here
    # when the distributed plugin needs them.
    if(NOT Python3_FOUND OR NOT TARGET Python3::Module)
      find_package(Python3 REQUIRED COMPONENTS Development Interpreter)
    endif()
    if(NOT pybind11_FOUND)
      find_package(pybind11 CONFIG REQUIRED HINTS "${Python3_SITELIB}")
    endif()
    include_directories(${Python3_INCLUDE_DIRS})
    include_directories(${pybind11_INCLUDE_DIR})
  endif()

  include_directories(${TRITON_DISTRIBUTED_ASCEND_SRC_DIR}/include)
  include_directories(${TRITON_DISTRIBUTED_ASCEND_BINARY_DIR}/include)
  add_subdirectory(${TRITON_DISTRIBUTED_ASCEND_SRC_DIR}/include/TritonDistributed
                   ${TRITON_DISTRIBUTED_ASCEND_BINARY_DIR}/include/TritonDistributed)
  add_subdirectory(${TRITON_DISTRIBUTED_ASCEND_SRC_DIR}/lib
                   ${TRITON_DISTRIBUTED_ASCEND_BINARY_DIR}/lib)

  if(TRITON_BUILD_PYTHON_MODULE)
    set(PYTHON_DIST_SRC_PATH ${TRITON_DISTRIBUTED_ASCEND_SRC_DIR}/python/src)
    add_triton_plugin(TritonDistributed
      ${PYTHON_DIST_SRC_PATH}/triton_distributed.cc
      ${PYTHON_DIST_SRC_PATH}/ascend_passes.cc
      ${PYTHON_DIST_SRC_PATH}/ir.cc)
    target_link_libraries(TritonDistributed PRIVATE DistributedIR Python3::Module pybind11::headers)
  endif()
endif()

option(TRITON_ASCEND_ENABLE_COSTMODEL_INPROC "Enable in-process costmodel C++ bridge" ON)
if(TRITON_ASCEND_ENABLE_COSTMODEL_INPROC)
  set(TRITON_ASCEND_COSTMODEL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/costmodel" CACHE PATH "Path to vendored vTriton source root")
  set(_costmodel_include_dir "${TRITON_ASCEND_COSTMODEL_SOURCE_DIR}/include/AscendModel")
  set(_costmodel_lib_dir "${TRITON_ASCEND_COSTMODEL_SOURCE_DIR}/lib/AscendModel")

  if(EXISTS "${_costmodel_include_dir}/CMakeLists.txt" AND EXISTS "${_costmodel_lib_dir}/CMakeLists.txt")
    # Generate HardwareParams.h required by AscendModel analysis/transforms.
    set(ASCEND_CUBE_TFLOPS 320 CACHE STRING "Cube Core FP16 TFLOPS")
    set(ASCEND_CUBE_M 16 CACHE STRING "Cube Core M dimension")
    set(ASCEND_CUBE_N 16 CACHE STRING "Cube Core N dimension")
    set(ASCEND_CUBE_K 16 CACHE STRING "Cube Core K dimension")
    set(ASCEND_VECTOR_TFLOPS 10 CACHE STRING "Vector Core FP32 TFLOPS")
    set(ASCEND_VECTOR_WIDTH 256 CACHE STRING "Vector width in bits")
    set(ASCEND_HBM_BW 1555 CACHE STRING "HBM Bandwidth GB/s")
    set(ASCEND_L2_SIZE 192 CACHE STRING "L2 Cache Size MB")
    set(ASCEND_L1_SIZE 1024 CACHE STRING "L1 Buffer Size KB")
    set(_costmodel_gen_include "${CMAKE_BINARY_DIR}/third_party/ascend/costmodel_build/include")
    file(MAKE_DIRECTORY "${_costmodel_gen_include}/AscendModel")
    configure_file(
      "${_costmodel_include_dir}/HardwareParams.h.in"
      "${_costmodel_gen_include}/AscendModel/HardwareParams.h"
      @ONLY
    )
    include_directories("${_costmodel_gen_include}")
    # TableGen outputs (*.inc) from AscendModel/include land in this binary dir.
    include_directories("${CMAKE_BINARY_DIR}/third_party/ascend/costmodel_build/include_AscendModel")
    include_directories("${TRITON_ASCEND_COSTMODEL_SOURCE_DIR}/include")

    add_subdirectory(${_costmodel_include_dir} ${CMAKE_BINARY_DIR}/third_party/ascend/costmodel_build/include_AscendModel)
    add_subdirectory(${_costmodel_lib_dir} ${CMAKE_BINARY_DIR}/third_party/ascend/costmodel_build/lib_AscendModel)
    set(TRITON_ASCEND_HAS_INPROC_COSTMODEL 1)
  else()
    message(WARNING "Minimal costmodel sources not found under ${TRITON_ASCEND_COSTMODEL_SOURCE_DIR}; in-process costmodel bridge disabled")
    set(TRITON_ASCEND_HAS_INPROC_COSTMODEL 0)
  endif()
else()
  set(TRITON_ASCEND_HAS_INPROC_COSTMODEL 0)
endif()

if(TRITON_ASCEND_HAS_INPROC_COSTMODEL)
  target_include_directories(TritonToGraph PRIVATE
    "${_costmodel_gen_include}"
    "${CMAKE_BINARY_DIR}/third_party/ascend/costmodel_build/include_AscendModel"
    "${TRITON_ASCEND_COSTMODEL_SOURCE_DIR}/include"
  )
  target_compile_definitions(TritonToGraph PRIVATE TRITON_ASCEND_HAS_INPROC_COSTMODEL=1)
  target_link_libraries(TritonToGraph PUBLIC AscendModelAnalysis)
else()
  target_compile_definitions(TritonToGraph PRIVATE TRITON_ASCEND_HAS_INPROC_COSTMODEL=0)
endif()

add_triton_plugin(TritonAscend
  ${CMAKE_CURRENT_SOURCE_DIR}/triton_ascend.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/ascend_ir.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/language/tla/cpp/tla_builder.cc
  LINK_LIBS
  AutoBlockifyV1
  TTIRLayoutMerge
  TritonToGraph
  TritonToLinalg
  BiShengIRScopeDialect
  BiShengIRHIVMDialect
  MLIRAVEDialect
)

# The plugin object itself includes Python/pybind headers. Its final parent
# module's PRIVATE usage requirements do not propagate back to this object.
if(TRITON_BUILD_PYTHON_MODULE)
  target_link_libraries(TritonAscend PRIVATE Python3::Module pybind11::headers)
endif()

# Keep canonical Cost Model profiles under costmodel/profiles.  Python's
# community-owned setup.py builds the native extension before build_py, so an
# Ascend-owned CMake target can place the runtime copy next to that extension
# without teaching setup.py about backend-specific resources.
if(TRITON_BUILD_PYTHON_MODULE AND CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  set(_ascend_costmodel_profile_source
      "${CMAKE_CURRENT_SOURCE_DIR}/costmodel/profiles")
  set(_ascend_costmodel_profile_package
      "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/ascend/costmodel_profiles")
  add_custom_target(TritonAscendCostModelProfiles ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory
            "${_ascend_costmodel_profile_package}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${_ascend_costmodel_profile_source}"
            "${_ascend_costmodel_profile_package}"
    COMMENT "Copying Ascend Cost Model profiles beside the native extension"
    VERBATIM
  )
  add_dependencies(TritonAscend TritonAscendCostModelProfiles)
endif()

option(TRITON_ENABLE_COVERAGE_LLVM_COV "Enable code llvm-cov coverage tool for Ascend plugin " OFF)
if(TRITON_ENABLE_COVERAGE_LLVM_COV)
  message(STATUS "Enabling llvm-cov coverage tool flags for TritonAscend")
  target_compile_options(TritonAscend PRIVATE
    -fprofile-arcs
    -ftest-coverage
    -O0
    -fprofile-update=atomic
    --coverage
  )
  target_link_options(TritonAscend PRIVATE
    --coverage
    -lgcov
  )
  # branch coverage
  target_compile_definitions(TritonAscend PRIVATE
    COVERAGE_ENABLED=1
  )
endif()


# To enable hitest coverage tool
if(TRITON_ENABLE_COVERAGE_HITEST)
  set_target_properties(TritonAscend PROPERTIES
    RULE_LAUNCH_COMPILE "hitestwrapper"
    RULE_LAUNCH_LINK "hitestwrapper"
  )
endif()

if(TRITON_BUILD_UT)
  add_subdirectory(unittest)
endif()

if(TRITON_BUILD_TD)
  add_subdirectory(Triton-distributed-ascend/csrc)
endif()

if(TRITON_ASCEND_HAS_INPROC_COSTMODEL)
  target_compile_definitions(TritonAscend PRIVATE TRITON_ASCEND_HAS_INPROC_COSTMODEL=1)
  target_link_libraries(TritonAscend PRIVATE
    AscendModelIR
    AscendModelTransforms
    AscendModelAnalysis
    MLIROptLib
    MLIRIR
    MLIRParser
    MLIRPass
    MLIRSupport
    MLIRTransforms
    MLIRFuncDialect
    MLIRSCFDialect
    MLIRArithDialect
    MLIRMathDialect
    MLIRTensorDialect
    LLVMSupport
  )
else()
  target_compile_definitions(TritonAscend PRIVATE TRITON_ASCEND_HAS_INPROC_COSTMODEL=0)
endif()
