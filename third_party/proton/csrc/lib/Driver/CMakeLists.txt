set(_proton_driver_sources Device.cpp)
if(PROTON_BUILD_CUDA)
  list(APPEND _proton_driver_sources
    GPU/CudaApi.cpp
    GPU/CuptiApi.cpp
    GPU/NvtxApi.cpp)
endif()
if(PROTON_BUILD_HIP)
  list(APPEND _proton_driver_sources
    GPU/HipApi.cpp
    GPU/HsaApi.cpp
    GPU/RoctracerApi.cpp
    GPU/RocprofApi.cpp)
endif()
if(PROTON_BUILD_CANN)
  list(APPEND _proton_driver_sources GPU/CannApi.cpp)
endif()
if(PROTON_BUILD_MSPTI)
  list(APPEND _proton_driver_sources GPU/MsptiApi.cpp)
endif()
add_proton_library(ProtonDriver ${_proton_driver_sources})
