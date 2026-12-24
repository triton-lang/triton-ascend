#include "Profiler/Instrumentation/InstrumentationProfiler.h"
#include "Backend/Backend.h"
#include "Device.h"
#include "Runtime/Runtime.h"
#include "TraceDataIO/CircularLayoutParser.h"

#include "Runtime/CudaRuntime.h"
#include "Runtime/HipRuntime.h"
#include "Utility/Errors.h"
#include "Utility/Numeric.h"
#include "Utility/String.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace proton {

constexpr size_t DEFAULT_HOST_BUFFER_SIZE = 64 * 1024 * 1024;           // 64MB
constexpr size_t MAX_HOST_BUFFER_SIZE = 4LL * 1024LL * 1024LL * 1024LL; // 4GB

InstrumentationProfiler::~InstrumentationProfiler() {}

void InstrumentationProfiler::recordInstrumentationEvents(
    uint64_t functionId, const std::vector<std::array<uint64_t, 6>> &records) {
#ifndef PROTON_BUILD_CANN
  (void)functionId;
  (void)records;
  throw makeInvalidArgument("NPU instrumentation support is not built");
#else
  if (!runtime || runtime->getDeviceType() != DeviceType::NPU) {
    throw makeInvalidArgument(
        "Instrumentation events require an active NPU instrumentation session");
  }
  auto &contexts = functionScopeIdContexts.at(functionId);
  for (const auto &record : records) {
    if (record[0] < 11 || record[0] > 28 || record[1] > 10 ||
        record[4] < record[3] || !contexts.contains(record[2])) {
      throw makeInvalidArgument("Invalid instrumentation scope event");
    }
  }
  const auto &name = functionNames.at(functionId);
  std::optional<Scope> scope;
  if (!isOpInProgress())
    enterOp(scope.emplace(name));
  void *device = runtime->getDevice();
  for (const auto &record : records) {
    auto duration = record[4] - record[3];
    for (const auto &[data, baseEntry] : dataToEntryMap) {
      auto kernelId = baseEntry.id;
      auto entry =
          data->addOp(baseEntry.phase, kernelId, contexts.at(record[2]));
      entry.upsertMetric(std::make_unique<CycleMetric>(
          record[3], record[4], duration, static_cast<double>(duration),
          kernelId,
          name + " [instrumentation capture " + std::to_string(kernelId) + "]",
          record[0], (record[0] - 11) / 3, record[1],
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device)),
          static_cast<uint64_t>(runtime->getDeviceType()), 0, 0, 0, 0,
          /*isAsync=*/false, /*endUnitId=*/0, static_cast<double>(record[5]),
          /*channelTrace=*/true));
    }
  }
  if (scope)
    exitOp(*scope);
#endif
}

void InstrumentationProfiler::doStart() {
  // Start the instrumentation profiler.
}

void InstrumentationProfiler::doFlush() {
  // Flush the instrumentation profiler.
}

void InstrumentationProfiler::doStop() {
  // Stop the instrumentation profiler.
  // FIXME: Also we should ensure the context is valid before releasing the
  // memory
  if (hostBuffer != nullptr) {
    runtime->freeHostBuffer(hostBuffer);
    hostBuffer = nullptr;
  }
  for (auto &[device, deviceStream] : deviceStreams) {
    runtime->destroyStream(deviceStream);
  }
  deviceStreams.clear();
  // Reset mode options
  modeOptions.clear();
  // Note that we don't clear function metadata and names here, as they may be
  // reused when the profiler is started again.
}

void InstrumentationProfiler::doSetMode(
    const std::vector<std::string> &modeAndOptions) {
  if (modeAndOptions.empty()) {
    throw makeInvalidArgument("Mode cannot be empty");
  }

  const auto requestedDeviceName = proton::toLower(modeAndOptions[0]);
  const auto runtimes = getRuntimeRegistrations();
  auto runtimeIt =
      std::find_if(runtimes.begin(), runtimes.end(),
                   [&](const RuntimeRegistration &registration) {
                     return requestedDeviceName ==
                            proton::toLower(registration.getDeviceName());
                   });
  if (runtimeIt == runtimes.end()) {
    throw makeInvalidArgument(
        "Unknown or unsupported device type for instrumentation backend: " +
        modeAndOptions[0]);
  }
  runtime = runtimeIt->getInstance()();

  for (size_t i = 1; i < modeAndOptions.size(); ++i) {
    auto delimiterPos = modeAndOptions[i].find('=');
    if (delimiterPos != std::string::npos) {
      std::string key = modeAndOptions[i].substr(0, delimiterPos);
      std::string value = modeAndOptions[i].substr(delimiterPos + 1);
      modeOptions[key] = value;
    } else {
      modeOptions[modeAndOptions[i]] = "";
    }
  }
}
namespace {

std::vector<uint32_t>
getUnitIdVector(const std::map<std::string, std::string> &modeOptions,
                size_t totalUnits) {
  std::vector<uint32_t> unitIdVector;
  if (modeOptions.contains("sampling_options")) {
    auto &samplingOption = modeOptions.at("sampling_options");
    auto unitIds = proton::split(samplingOption, ",");
    for (auto uintId : unitIds) {
      if (proton::trim(uintId).empty()) {
        continue;
      }
      uint32_t id = std::stoi(uintId);
      unitIdVector.push_back(id);
    }
  }
  if (unitIdVector.empty()) {
    unitIdVector.resize(totalUnits);
    std::iota(unitIdVector.begin(), unitIdVector.end(), 0);
  }
  return unitIdVector;
}

} // namespace

std::shared_ptr<ParserConfig>
InstrumentationProfiler::getParserConfig(uint64_t functionId,
                                         size_t bufferSize) const {
  // Only support circular layout parser for now, but we will extend the support
  // to other parsers in the future
  auto config = std::make_shared<CircularLayoutParserConfig>();
  config->errorPolicy = runtime->getParserErrorPolicy();
  config->scratchMemSize =
      functionMetadata.at(functionId).getScratchMemorySize();
  if (modeOptions.contains("granularity") &&
      modeOptions.at("granularity") != "GRANULARITY.WARP") {
    throw makeInvalidArgument("Only warp granularity is supported for now");
  }
  config->totalUnits = functionMetadata.at(functionId).getNumUnits();
  config->numBlocks = bufferSize / config->scratchMemSize;
  config->uidVec = getUnitIdVector(modeOptions, config->totalUnits);

  // Check if the uidVec is valid
  for (auto uid : config->uidVec)
    if (uid >= config->totalUnits) {
      throw makeOutOfRange(
          "Invalid sampling warp id: " + std::to_string(uid) + ". We have " +
          std::to_string(config->totalUnits) +
          " warps in total. Please check the proton sampling options.");
    }

  config->device = Device();
  config->device.type = runtime->getDeviceType();

  return config;
}

void InstrumentationProfiler::initFunctionMetadata(
    uint64_t functionId, const std::string &functionName,
    const std::vector<std::pair<size_t, std::string>> &scopeIdPairs,
    const std::vector<std::pair<size_t, size_t>> &scopeIdParentPairs,
    const std::string &metadataPath) {
  if (functionScopeIdNames.contains(functionId)) {
    if (runtime->allowRepeatedFunctionMetadata() &&
        functionNames.at(functionId) == functionName &&
        scopeIdPairs.size() == functionScopeIdNames.at(functionId).size() &&
        functionScopeIdNames.at(functionId) ==
            std::map<size_t, std::string>(scopeIdPairs.begin(),
                                          scopeIdPairs.end()) &&
        functionScopeIdParents.at(functionId) ==
            std::map<size_t, size_t>(scopeIdParentPairs.begin(),
                                     scopeIdParentPairs.end()) &&
        functionMetadata.at(functionId) ==
            InstrumentationMetadata(metadataPath))
      return;
    throw makeInvalidArgument(
        "Duplicate function id: " + std::to_string(functionId) +
        " for function " + functionName);
  }
  functionNames[functionId] = functionName;
  for (auto &pair : scopeIdPairs) {
    auto scopeId = pair.first;
    auto scopeName = pair.second;
    if (functionScopeIdNames[functionId].contains(scopeId)) {
      throw makeInvalidArgument(
          "Duplicate scope id: " + std::to_string(scopeId) + " for function " +
          functionName);
    }
    functionScopeIdNames[functionId][scopeId] = scopeName;
  }
  // Synthesize the calling contexts
  std::map<size_t, size_t> scopeIdParentMap;
  for (auto &pair : scopeIdParentPairs) {
    auto scopeId = pair.first;
    auto parentId = pair.second;
    scopeIdParentMap[scopeId] = parentId;
  }
  functionScopeIdParents[functionId] = scopeIdParentMap;
  for (auto &[scopeId, name] : functionScopeIdNames[functionId]) {
    std::vector<Context> reversedContexts;
    reversedContexts.emplace_back(name);
    auto currentId = scopeId;
    while (scopeIdParentMap.contains(currentId)) {
      auto parentId = scopeIdParentMap[currentId];
      auto parentName = functionScopeIdNames[functionId].at(parentId);
      reversedContexts.emplace_back(parentName);
      currentId = parentId;
    }
    std::vector<Context> contexts;
    contexts.reserve(reversedContexts.size());
    for (auto iter = reversedContexts.rbegin(); iter != reversedContexts.rend();
         ++iter) {
      contexts.push_back(*iter);
    }
    functionScopeIdContexts[functionId].emplace(scopeId, std::move(contexts));
  }
  functionMetadata.emplace(functionId, InstrumentationMetadata(metadataPath));
}

void InstrumentationProfiler::destroyFunctionMetadata(uint64_t functionId) {
  functionScopeIdNames.erase(functionId);
  functionScopeIdParents.erase(functionId);
  functionScopeIdContexts.erase(functionId);
  functionNames.erase(functionId);
  functionMetadata.erase(functionId);
}

void InstrumentationProfiler::enterInstrumentedOp(uint64_t streamId,
                                                  uint64_t functionId,
                                                  uint8_t *buffer,
                                                  size_t size) {
  if (!buffer || !size)
    return;
  if (!hostBuffer) {
    runtime->allocateHostBuffer(&hostBuffer, DEFAULT_HOST_BUFFER_SIZE);
  }
}

void InstrumentationProfiler::exitInstrumentedOp(uint64_t streamId,
                                                 uint64_t functionId,
                                                 uint8_t *buffer, size_t size) {
  if (!buffer || !size || !hostBuffer)
    return;

  void *device = runtime->getDevice();
  void *&priorityStream = deviceStreams[device];
  if (!priorityStream) {
    priorityStream = runtime->getPriorityStream();
  }

  if (size > MAX_HOST_BUFFER_SIZE) {
    throw makeLengthError(
        "Buffer size " + std::to_string(size) + " exceeds the limit " +
        std::to_string(MAX_HOST_BUFFER_SIZE) + ", not supported yet in proton");
  } else if (size > DEFAULT_HOST_BUFFER_SIZE) {
    runtime->freeHostBuffer(hostBuffer);
    auto newSize = nextPowerOfTwo(size);
    runtime->allocateHostBuffer(&hostBuffer, newSize);
  }

  const auto &functionName = functionNames[functionId];
  std::optional<Scope> scope;
  if (!isOpInProgress())
    enterOp(scope.emplace(functionName));

  auto config = getParserConfig(functionId, size);
  auto circularLayoutConfig =
      std::dynamic_pointer_cast<CircularLayoutParserConfig>(config);
  if (!circularLayoutConfig) {
    throw makeLogicError("Only circular layout parser is supported for now");
  }

  int64_t timeShiftCost = 0;
  if (auto runtimeCost = runtime->getTimeShiftCost()) {
    timeShiftCost = *runtimeCost;
  } else if (modeOptions.contains("optimizations")) {
    auto optimizations = proton::split(modeOptions.at("optimizations"), ",");
    if (std::find(optimizations.begin(), optimizations.end(), "time_shift") !=
        optimizations.end())
      timeShiftCost = getTimeShiftCost(*circularLayoutConfig);
  }
  auto &scopeIdContexts = functionScopeIdContexts[functionId];

  runtime->synchronizeStream(reinterpret_cast<void *>(streamId));
  runtime->processHostBuffer(
      hostBuffer, size, buffer, size, priorityStream,
      [&](uint8_t *bufferPtr, size_t size) {
        ByteSpan byteSpan(bufferPtr, size);
        CircularLayoutParser parser(byteSpan, *circularLayoutConfig);
        parser.parse();
        for (auto &blockTrace : parser.getResult()->blockTraces) {
          for (auto &trace : blockTrace.traces) {
            for (auto &event : trace.profileEvents) {
              auto &contexts = scopeIdContexts[event.first->scopeId];
              auto duration = event.second->cycle - event.first->cycle;
              auto normalizedDuration = static_cast<double>(duration) /
                                        (circularLayoutConfig->totalUnits *
                                         circularLayoutConfig->numBlocks);
              for (const auto &[data, baseEntry] : dataToEntryMap) {
                auto kernelId = baseEntry.id;
                auto entry = data->addOp(baseEntry.phase, kernelId, contexts);
                entry.upsertMetric(std::make_unique<CycleMetric>(
                    event.first->cycle, event.second->cycle, duration,
                    normalizedDuration, kernelId, functionName,
                    blockTrace.blockId, blockTrace.procId, trace.uid,
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device)),
                    static_cast<uint64_t>(runtime->getDeviceType()),
                    timeShiftCost, blockTrace.initTime, blockTrace.preFinalTime,
                    blockTrace.postFinalTime, /*isAsync=*/false,
                    /*endUnitId=*/0, runtime->getCycleCounterFreqMhz()));
              }
            }
          }
          for (auto &link : blockTrace.asyncLinks) {
            auto &start = link.first;
            auto &end = link.second;
            auto &contexts = scopeIdContexts[start.entry->scopeId];
            auto duration = end.entry->cycle - start.entry->cycle;
            auto normalizedDuration = static_cast<double>(duration) /
                                      (circularLayoutConfig->totalUnits *
                                       circularLayoutConfig->numBlocks);
            for (const auto &[data, baseEntry] : dataToEntryMap) {
              auto kernelId = baseEntry.id;
              auto entry = data->addOp(baseEntry.phase, kernelId, contexts);
              entry.upsertMetric(std::make_unique<CycleMetric>(
                  start.entry->cycle, end.entry->cycle, duration,
                  normalizedDuration, kernelId, functionName,
                  blockTrace.blockId, blockTrace.procId, start.uid,
                  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device)),
                  static_cast<uint64_t>(runtime->getDeviceType()),
                  timeShiftCost, blockTrace.initTime, blockTrace.preFinalTime,
                  blockTrace.postFinalTime, /*isAsync=*/true, end.uid,
                  runtime->getCycleCounterFreqMhz()));
            }
          }
        }
      });

  if (scope)
    exitOp(*scope);
}

void InstrumentationProfiler::addMetrics(
    size_t scopeId, const std::map<std::string, MetricValueType> &scalarMetrics,
    const std::map<std::string, TensorMetric> &tensorMetrics) {
  if (dataToEntryMap.empty()) {
    for (auto *data : dataSet) {
      data->addMetrics(scopeId, scalarMetrics);
    }
  } else {
    for (const auto &entryIt : dataToEntryMap) {
      const auto &entry = entryIt.second;
      entry.upsertFlexibleMetrics(scalarMetrics);
    }
  }
  // TODO(Keren): handle tensor metrics by making metricBuffer a member of the
  // parent Profiler
}

} // namespace proton
