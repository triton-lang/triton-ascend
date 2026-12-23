set(_proton_profiler_sources
  Profiler.cpp
  GPUProfiler.cpp
  Graph.cpp
  Instrumentation/InstrumentationProfiler.cpp
  Instrumentation/Metadata.cpp
)
if(PROTON_BUILD_CUDA)
  list(APPEND _proton_profiler_sources
    Cupti/CuptiPCSampling.cpp
    Cupti/CuptiProfiler.cpp)
endif()
if(PROTON_BUILD_HIP)
  list(APPEND _proton_profiler_sources
    RocprofSDK/RocprofSDKPCSampling.cpp
    RocprofSDK/RocprofSDKPCSamplingSourceLocations.cpp
    RocTracer/RoctracerProfiler.cpp
    RocprofSDK/RocprofSDKProfiler.cpp)
endif()
if(PROTON_BUILD_MSPTI)
  list(APPEND _proton_profiler_sources Mspti/MsptiProfiler.cpp)
endif()
if(PROTON_BUILD_CANN)
  list(APPEND _proton_profiler_sources Instrumentation/AscendRuntime.cpp)
endif()
add_proton_library(ProtonProfiler ${_proton_profiler_sources})
