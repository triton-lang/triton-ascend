#ifndef PROTON_PROFILER_INSTRUMENTATION_ASCEND_RUNTIME_H_
#define PROTON_PROFILER_INSTRUMENTATION_ASCEND_RUNTIME_H_

#include "Runtime/Runtime.h"
#include "TraceDataIO/Parser.h"
#include "Utility/Singleton.h"

#include <optional>

namespace proton {

class AscendRuntime : public Singleton<AscendRuntime>, public Runtime {
public:
  AscendRuntime() : Runtime(DeviceType::NPU) {}
  ~AscendRuntime() override = default;

  void launchKernel(void *kernel, unsigned int gridDimX, unsigned int gridDimY,
                    unsigned int gridDimZ, unsigned int blockDimX,
                    unsigned int blockDimY, unsigned int blockDimZ,
                    unsigned int sharedMemBytes, void *stream,
                    void **kernelParams, void **extra) override;
  void memset(void *devicePtr, uint32_t value, size_t size,
              void *stream) override;
  void allocateHostBuffer(uint8_t **buffer, size_t size, bool mapped) override;
  void getHostDevicePointer(uint8_t *hostPtr, uint8_t **devicePtr) override;
  void freeHostBuffer(uint8_t *buffer) override;
  void allocateDeviceBuffer(uint8_t **buffer, size_t size) override;
  void freeDeviceBuffer(uint8_t *buffer) override;
  void copyDeviceToHostAsync(void *dst, const void *src, size_t size,
                             void *stream) override;
  void *getDevice() override;
  void *getPriorityStream() override;
  void destroyStream(void *stream) override;
  void synchronizeStream(void *stream) override;
  void synchronizeDevice() override;
  void
  processHostBuffer(uint8_t *hostBuffer, size_t hostBufferSize,
                    uint8_t *deviceBuffer, size_t deviceBufferSize,
                    void *stream,
                    std::function<void(uint8_t *, size_t)> callback) override;

  ParserConfig::ErrorPolicy getParserErrorPolicy() const override {
    return ParserConfig::ErrorPolicy::BestEffort;
  }
  bool allowRepeatedFunctionMetadata() const override { return true; }
  double getCycleCounterFreqMhz() const override { return 50.0; }
  std::optional<int64_t> getTimeShiftCost() const override;

private:
  [[noreturn]] static void unsupported(const char *what);
};

} // namespace proton

#endif // PROTON_PROFILER_INSTRUMENTATION_ASCEND_RUNTIME_H_
