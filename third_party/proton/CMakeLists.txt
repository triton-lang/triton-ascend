project(Proton LANGUAGES CXX)

include(Backend.cmake)
include(CheckCXXSourceCompiles)

set(PROTON_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
set(PROTON_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/common")

# ============ Configure optional backends =============
# Community builds keep CUDA and HIP. Ascend turns both off and enables CANN/MSPTI.
option(PROTON_BUILD_CUDA "Build the CUPTI and CUDA instrumentation backends" ON)
option(PROTON_BUILD_HIP "Build the ROCProfiler/ROCtracer and HIP instrumentation backends" ON)
option(PROTON_BUILD_MSPTI "Build the MSPTI backend" OFF)
option(PROTON_BUILD_CANN "Build the CANN device and instrumentation runtime" OFF)

function(proton_require_header directory header backend)
  if(NOT DEFINED ${directory} OR "${${directory}}" STREQUAL "" OR NOT EXISTS "${${directory}}/${header}")
    message(FATAL_ERROR "${backend} is enabled but ${header} is missing from ${directory}. Set ${directory} or explicitly disable ${backend}.")
  endif()
endfunction()

if(PROTON_BUILD_CUDA)
  proton_require_header(CUPTI_INCLUDE_DIR cupti.h PROTON_BUILD_CUDA)
endif()
if(PROTON_BUILD_HIP)
  proton_require_header(ROCM_INCLUDE_DIR hip/hip_runtime_api.h PROTON_BUILD_HIP)
endif()
if(PROTON_BUILD_MSPTI)
  if(NOT PROTON_BUILD_CANN)
    message(FATAL_ERROR "PROTON_BUILD_MSPTI requires PROTON_BUILD_CANN")
  endif()
  proton_require_header(MSPTI_INCLUDE_DIR mspti.h PROTON_BUILD_MSPTI)
endif()
if(PROTON_BUILD_CANN)
  proton_require_header(CANN_INCLUDE_DIR acl/acl.h PROTON_BUILD_CANN)
endif()
message(STATUS "Proton backends: CUDA=${PROTON_BUILD_CUDA}; HIP=${PROTON_BUILD_HIP}; MSPTI=${PROTON_BUILD_MSPTI}; CANN=${PROTON_BUILD_CANN}")

# ============ Check for includes =============
if(NOT JSON_INCLUDE_DIR)
  message(FATAL_ERROR "JSON include directory not defined")
endif()
if(PROTON_BUILD_HIP)
if(NOT ROCPROFILER_SDK_INCLUDE_DIR)
  set(ROCPROFILER_SDK_INCLUDE_DIR "${ROCM_INCLUDE_DIR}")
endif()

unset(PROTON_ROCPROFILER_SDK_HAS_HIP_GRAPH CACHE)
set(_proton_saved_cmake_required_includes "${CMAKE_REQUIRED_INCLUDES}")
set(CMAKE_REQUIRED_INCLUDES "${ROCPROFILER_SDK_INCLUDE_DIR};${ROCM_INCLUDE_DIR}")
check_cxx_source_compiles([=[
  #include <rocprofiler-sdk/fwd.h>
  int main() {
    auto op = ROCPROFILER_HIP_GRAPH_OPERATION_EXEC_LAUNCH;
    return static_cast<int>(op);
  }
]=] PROTON_ROCPROFILER_SDK_HAS_HIP_GRAPH)
set(CMAKE_REQUIRED_INCLUDES "${_proton_saved_cmake_required_includes}")

if(PROTON_ROCPROFILER_SDK_HAS_HIP_GRAPH)
  message(STATUS "Proton ROCProfiler-SDK HIP graph tracing: enabled")
else()
  message(STATUS "Proton ROCProfiler-SDK HIP graph tracing: disabled")
endif()

unset(PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING CACHE)
set(PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING OFF)
if(EXISTS "${ROCPROFILER_SDK_INCLUDE_DIR}/rocprofiler-sdk/pc_sampling.h")
  set(PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING ON)
endif()

if(PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING)
  message(STATUS "Proton ROCProfiler-SDK PC sampling: enabled")
else()
  message(STATUS "Proton ROCProfiler-SDK PC sampling: disabled")
endif()

get_filename_component(_PROTON_ROCM_ROOT "${ROCM_INCLUDE_DIR}" DIRECTORY)

find_library(PROTON_AMD_COMGR_LIBRARY
  NAMES amd_comgr
  HINTS "${_PROTON_ROCM_ROOT}/lib"
  NO_DEFAULT_PATH)
find_library(PROTON_DW_LIBRARY
  NAMES dw
  HINTS "${_PROTON_ROCM_ROOT}/lib/rocm_sysdeps/lib")
find_path(PROTON_DWARF_INCLUDE_DIR
  NAMES dwarf.h
  HINTS "${_PROTON_ROCM_ROOT}/lib/rocm_sysdeps/include")

unset(PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE CACHE)
set(PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE OFF)
if(PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING AND
   EXISTS
     "${ROCPROFILER_SDK_INCLUDE_DIR}/rocprofiler-sdk/cxx/codeobj/code_printing.hpp"
   AND
   PROTON_AMD_COMGR_LIBRARY AND PROTON_DW_LIBRARY AND
   PROTON_DWARF_INCLUDE_DIR)
  set(PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE ON)
endif()

if(PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE)
  message(STATUS "Proton ROCProfiler-SDK code object source locations: enabled")
else()
  message(STATUS "Proton ROCProfiler-SDK code object source locations: disabled")
endif()
else()
  set(PROTON_ROCPROFILER_SDK_HAS_HIP_GRAPH OFF)
  set(PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING OFF)
  set(PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE OFF)
endif() # PROTON_BUILD_HIP

# ============ Dependencies =============
find_package(Python3 REQUIRED Interpreter Development.Module)
if(NOT TARGET nanobind-static)
  if(NOT TARGET Python::Module)
    add_library(Python::Module ALIAS Python3::Module)
    set(Python_EXECUTABLE "${Python3_EXECUTABLE}")
    set(Python_INCLUDE_DIRS "${Python3_INCLUDE_DIRS}")
    set(Python_SOABI "${Python3_SOABI}")
    set(Python_VERSION "${Python3_VERSION}")
    set(Python_INTERPRETER_ID "${Python3_INTERPRETER_ID}")
  endif()

  find_package(nanobind CONFIG REQUIRED HINTS "${Python3_SITELIB}")
  nanobind_build_library(nanobind-static)
  target_link_libraries(nanobind-static PRIVATE Python3::Module)
endif()

# ============ Define a GLOBAL property to store object-libraries ============
set_property(GLOBAL PROPERTY PROTON_LIBS "")

# ============ Define a function to create object libraries ============
function(add_proton_library name)
  add_library(${name} OBJECT ${ARGN})

  target_link_libraries(${name} PRIVATE Python3::Module nanobind-static)

  target_include_directories(${name}
    PRIVATE
      "${JSON_INCLUDE_DIR}"
      "${PROTON_COMMON_DIR}/include"
      "${PROTON_SRC_DIR}/include"
  )

  if(PROTON_BUILD_CUDA)
    target_include_directories(${name} PRIVATE "${CUPTI_INCLUDE_DIR}")
    target_compile_definitions(${name} PRIVATE PROTON_BUILD_CUDA)
  endif()
  if(PROTON_BUILD_HIP)
    # Use system to skip warnings caused by legacy clang compilers
    target_include_directories(${name}
      SYSTEM PRIVATE
        ${ROCPROFILER_SDK_INCLUDE_DIR}
        "${ROCM_INCLUDE_DIR}"
    )
    target_compile_definitions(${name} PRIVATE PROTON_BUILD_HIP)
  endif()
  if(PROTON_BUILD_MSPTI)
    target_include_directories(${name} PRIVATE "${MSPTI_INCLUDE_DIR}")
    target_compile_definitions(${name} PRIVATE PROTON_BUILD_MSPTI)
    if(DEFINED MSPTI_LIB_DIR AND NOT "${MSPTI_LIB_DIR}" STREQUAL "")
      target_compile_definitions(${name} PRIVATE MSPTI_LIB_DIR=${MSPTI_LIB_DIR})
    endif()
  endif()
  if(PROTON_BUILD_CANN)
    target_include_directories(${name} PRIVATE "${CANN_INCLUDE_DIR}")
    target_compile_definitions(${name} PRIVATE PROTON_BUILD_CANN)
  endif()
  if(PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE)
    target_include_directories(${name} SYSTEM PRIVATE
      "${PROTON_DWARF_INCLUDE_DIR}")
  endif()

  if(PROTON_BUILD_HIP)
  # If HIP is AMD-based
  target_compile_definitions(${name} PRIVATE __HIP_PLATFORM_AMD__)
  endif() # PROTON_BUILD_HIP
  if(PROTON_ROCPROFILER_SDK_HAS_HIP_GRAPH)
    target_compile_definitions(${name} PRIVATE
      PROTON_ROCPROFILER_SDK_HAS_HIP_GRAPH=1)
  else()
    target_compile_definitions(${name} PRIVATE
      PROTON_ROCPROFILER_SDK_HAS_HIP_GRAPH=0)
  endif()
  if(PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING)
    target_compile_definitions(${name} PRIVATE
      PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING=1)
  else()
    target_compile_definitions(${name} PRIVATE
      PROTON_ROCPROFILER_SDK_HAS_PC_SAMPLING=0)
  endif()
  if(PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE)
    target_compile_definitions(${name} PRIVATE
      PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE=1)
  else()
    target_compile_definitions(${name} PRIVATE
      PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE=0)
  endif()

  # Append this library name to the GLOBAL property "PROTON_LIBS"
  set_property(GLOBAL APPEND PROPERTY PROTON_LIBS ${name})
endfunction()

# ============ Add subdirectory with actual code that calls add_proton_library ============
add_subdirectory("${PROTON_COMMON_DIR}")
add_subdirectory("${PROTON_SRC_DIR}")

# ============ Add subdirectory with proton tests ============
add_subdirectory(test)

# ============ Discover any Triton backends registering Proton backends ============
discover_proton_backends()

# ============ Codegen the templates allowing for Proton backend registration ============
if(PROTON_BUILD_CANN)
  add_proton_device_type(NPU)
endif()
codegen_proton_backend_templates()

# ============ Possibly handle macOS specifics ============
if(APPLE)
  set(CMAKE_SHARED_LIBRARY_SUFFIX ".so")
  # Other platforms build with -flto, but we found that this adds significant overhead to our macos CI without providing a major benefit.
  set(PROTON_PYTHON_LDFLAGS "-undefined dynamic_lookup")
endif()

# ============ Collect all object libraries from property and build final shared lib ============
get_property(_proton_obj_libs GLOBAL PROPERTY PROTON_LIBS)

if(NOT _proton_obj_libs)
  message(WARNING "No object libraries were defined in 'PROTON_LIBS'!")
endif()

set(_proton_obj_sources "")
foreach(_lib IN LISTS _proton_obj_libs)
  list(APPEND _proton_obj_sources $<TARGET_OBJECTS:${_lib}>)
  message(STATUS "Collecting object files from ${_lib}")
endforeach()

add_library(proton SHARED ${_proton_obj_sources})

target_link_libraries(proton PRIVATE Python3::Module nanobind-static)
if(PROTON_BUILD_CANN)
  target_link_libraries(proton PRIVATE ${CMAKE_DL_LIBS})
endif()
if(PROTON_BUILD_HIP AND PROTON_ROCPROFILER_SDK_HAS_CODEOBJ_ADDRESS_TRANSLATE)
  target_link_libraries(proton PRIVATE
    "${PROTON_AMD_COMGR_LIBRARY}"
    "${PROTON_DW_LIBRARY}")
endif()
# Apply any macOS linker flags or extra link options
if(PROTON_PYTHON_LDFLAGS)
  target_link_options(proton PRIVATE ${PROTON_PYTHON_LDFLAGS})
endif()

# ============ Link any external libs required by Proton backends ============
link_proton_backend_external_libs()
