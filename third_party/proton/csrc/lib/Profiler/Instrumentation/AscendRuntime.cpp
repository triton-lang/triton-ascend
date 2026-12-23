#include "Profiler/Instrumentation/AscendRuntime.h"
#include "Driver/Dispatch.h"

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace proton {

namespace {
struct ExternLibAcl : public ExternLibBase {
  using RetType = aclError;
  static constexpr const char *name = "libascendcl.so";
  static constexpr RetType success = ACL_ERROR_NONE;
  static inline void *lib = nullptr;
};
} // namespace

void AscendRuntime::unsupported(const char *what) {
  throw std::runtime_error(std::string("AscendRuntime does not implement ") +
                           what);
}

void AscendRuntime::launchKernel(void *, unsigned int, unsigned int,
                                 unsigned int, unsigned int, unsigned int,
                                 unsigned int, unsigned int, void *, void **,
                                 void **) {
  unsupported("launchKernel");
}

void AscendRuntime::memset(void *, uint32_t, size_t, void *) {
  unsupported("memset");
}

void AscendRuntime::allocateHostBuffer(uint8_t **buffer, size_t size, bool) {
  static decltype(&aclrtMallocHost) mallocHost = nullptr;
  aclError ret = Dispatch<ExternLibAcl>::exec<false>(
      mallocHost, "aclrtMallocHost", reinterpret_cast<void **>(buffer), size);
  if (ret != ACL_ERROR_NONE) {
    throw std::runtime_error("Failed to allocate host buffer: " +
                             std::to_string(ret));
  }
}

void AscendRuntime::getHostDevicePointer(uint8_t *, uint8_t **) {
  unsupported("getHostDevicePointer");
}

void AscendRuntime::freeHostBuffer(uint8_t *buffer) {
  static decltype(&aclrtFreeHost) freeHost = nullptr;
  aclError ret =
      Dispatch<ExternLibAcl>::exec<false>(freeHost, "aclrtFreeHost", buffer);
  if (ret != ACL_ERROR_NONE) {
    throw std::runtime_error("Failed to free host buffer: " +
                             std::to_string(ret));
  }
}

void AscendRuntime::allocateDeviceBuffer(uint8_t **, size_t) {
  unsupported("allocateDeviceBuffer");
}

void AscendRuntime::freeDeviceBuffer(uint8_t *) {
  unsupported("freeDeviceBuffer");
}

void AscendRuntime::copyDeviceToHostAsync(void *, const void *, size_t,
                                          void *) {
  unsupported("copyDeviceToHostAsync");
}

void *AscendRuntime::getDevice() {
  static decltype(&aclrtGetDevice) getDeviceFn = nullptr;
  int32_t deviceId = 0;
  aclError ret = Dispatch<ExternLibAcl>::exec<false>(getDeviceFn,
                                                     "aclrtGetDevice",
                                                     &deviceId);
  if (ret != ACL_ERROR_NONE) {
    throw std::runtime_error("Failed to get device: " + std::to_string(ret));
  }
  return reinterpret_cast<void *>(static_cast<uintptr_t>(deviceId));
}

void *AscendRuntime::getPriorityStream() {
  static decltype(&aclrtCreateStreamWithConfig) createStream = nullptr;
  aclrtStream stream = nullptr;
  aclError ret = Dispatch<ExternLibAcl>::exec<false>(
      createStream, "aclrtCreateStreamWithConfig", &stream, 0,
      ACL_STREAM_FAST_LAUNCH);
  if (ret != ACL_ERROR_NONE) {
    throw std::runtime_error("Failed to create stream: " + std::to_string(ret));
  }
  return reinterpret_cast<void *>(stream);
}

void AscendRuntime::destroyStream(void *stream) {
  static decltype(&aclrtDestroyStream) destroyStreamFn = nullptr;
  aclError ret = Dispatch<ExternLibAcl>::exec<false>(
      destroyStreamFn, "aclrtDestroyStream",
      reinterpret_cast<aclrtStream>(stream));
  if (ret != ACL_ERROR_NONE) {
    throw std::runtime_error("Failed to destroy stream: " +
                             std::to_string(ret));
  }
}

void AscendRuntime::synchronizeStream(void *stream) {
  static decltype(&aclrtSynchronizeStream) synchronizeStreamFn = nullptr;
  aclError ret = Dispatch<ExternLibAcl>::exec<false>(
      synchronizeStreamFn, "aclrtSynchronizeStream",
      reinterpret_cast<aclrtStream>(stream));
  if (ret != ACL_ERROR_NONE) {
    throw std::runtime_error("Failed to synchronize stream: " +
                             std::to_string(ret));
  }
}

void AscendRuntime::synchronizeDevice() {
  static decltype(&aclrtSynchronizeDevice) synchronizeDeviceFn = nullptr;
  aclError ret = Dispatch<ExternLibAcl>::exec<false>(
      synchronizeDeviceFn, "aclrtSynchronizeDevice");
  if (ret != ACL_ERROR_NONE) {
    throw std::runtime_error("Failed to synchronize device: " +
                             std::to_string(ret));
  }
}

std::optional<int64_t> AscendRuntime::getTimeShiftCost() const {
  // Uncalibrated subtraction can invert short and nested scope intervals.
  // Keep raw timestamps until a device-specific calibration is validated.
  return 0;
}

void AscendRuntime::processHostBuffer(
    uint8_t *hostBuffer, size_t hostBufferSize, uint8_t *deviceBuffer,
    size_t deviceBufferSize, void *stream,
    std::function<void(uint8_t *, size_t)> callback) {
  static decltype(&aclrtMemcpyAsync) memcpyAsync = nullptr;
  static decltype(&aclrtSynchronizeStream) synchronizeStreamFn = nullptr;
  int64_t chunkSize = std::min(hostBufferSize, deviceBufferSize);
  int64_t sizeLeftOnDevice = deviceBufferSize;

  while (chunkSize > 0) {
    aclError ret = Dispatch<ExternLibAcl>::exec<false>(
        memcpyAsync, "aclrtMemcpyAsync", reinterpret_cast<void *>(hostBuffer),
        chunkSize, reinterpret_cast<void *>(deviceBuffer), chunkSize,
        ACL_MEMCPY_DEVICE_TO_HOST, reinterpret_cast<aclrtStream>(stream));
    if (ret != ACL_ERROR_NONE) {
      throw std::runtime_error("Failed to copy memory from device to host: " +
                               std::to_string(ret));
    }
    ret = Dispatch<ExternLibAcl>::exec<false>(
        synchronizeStreamFn, "aclrtSynchronizeStream",
        reinterpret_cast<aclrtStream>(stream));
    if (ret != ACL_ERROR_NONE) {
      throw std::runtime_error(
          "Failed to synchronize stream during buffer processing: " +
          std::to_string(ret));
    }
    callback(hostBuffer, chunkSize);
    sizeLeftOnDevice -= chunkSize;
    deviceBuffer += chunkSize;
    chunkSize =
        std::min(static_cast<int64_t>(hostBufferSize), sizeLeftOnDevice);
  }
}

} // namespace proton
