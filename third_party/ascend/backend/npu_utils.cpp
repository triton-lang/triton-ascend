/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef TRITON_CANN_910
#include <acl/acl.h>
#else
#include "runtime/runtime/rt.h"
#endif

#ifdef USE_TORCH_NPU
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <functional>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <variant>
#endif

// Compatibility shim for CANN runtime API transition (rt -> aclrt in 9.1.0).
#ifdef TRITON_CANN_910
using cann_error = aclError;
using cann_stream = aclrtStream;
static constexpr int CANN_MEMCPY_HOST_TO_DEVICE = ACL_MEMCPY_HOST_TO_DEVICE;
static constexpr int CANN_MEMCPY_DEVICE_TO_HOST = ACL_MEMCPY_DEVICE_TO_HOST;
static constexpr cann_error CANN_SUCCESS = ACL_SUCCESS;

static inline cann_error cann_set_device(int32_t device) {
  return aclrtSetDevice(device);
}
static inline cann_error cann_create_stream(cann_stream *stream) {
  return aclrtCreateStream(stream);
}
static inline cann_error cann_destroy_stream(cann_stream stream) {
  return aclrtDestroyStream(stream);
}
static inline cann_error cann_malloc_host(void **ptr, size_t size) {
  return aclrtMallocHost(ptr, size);
}
static inline cann_error cann_free_host(void *ptr) {
  return aclrtFreeHost(ptr);
}
static inline cann_error cann_malloc(void **ptr, size_t size) {
  aclrtMemMallocPolicy policy = static_cast<aclrtMemMallocPolicy>(
      ACL_MEM_MALLOC_HUGE_FIRST | ACL_MEM_TYPE_HIGH_BAND_WIDTH);
  return aclrtMalloc(ptr, size, policy);
}
static inline cann_error cann_free(void *ptr) { return aclrtFree(ptr); }
static inline cann_error cann_memcpy(void *dst, size_t destMax, const void *src,
                                     size_t count, int kind) {
  return aclrtMemcpy(dst, destMax, src, count,
                     static_cast<aclrtMemcpyKind>(kind));
}
static inline const char *cann_get_soc_name() { return aclrtGetSocName(); }
static inline std::tuple<void *, void *>
cann_register_kernel(const char *name, const void *data, size_t data_size,
                     const char *kernel_mode_str) {
  uint32_t magic;
  const std::string kernel_mode{kernel_mode_str};
  if (kernel_mode == "aiv")
    magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
  else
    magic = ACL_RT_BINARY_MAGIC_ELF_AICORE;

  aclrtBinaryLoadOption optArr[] = {
      {.type = ACL_RT_BINARY_LOAD_OPT_LAZY_LOAD, .value = {.isLazyLoad = 0}},
      {.type = ACL_RT_BINARY_LOAD_OPT_MAGIC, .value = {.magic = magic}}};
  aclrtBinaryLoadOptions loadOptions = {.options = optArr, .numOpt = 2};
  aclrtBinHandle binHandle = nullptr;
  aclError aclRet =
      aclrtBinaryLoadFromData(data, data_size, &loadOptions, &binHandle);
  if (aclRet != ACL_SUCCESS) {
    printf("aclrtBinaryLoadFromData failed, 0x%x\n", aclRet);
    return {nullptr, nullptr};
  }
  aclrtFuncHandle funcHandle = nullptr;
  aclRet = aclrtBinaryGetFunction(binHandle, name, &funcHandle);
  if (aclRet != ACL_SUCCESS) {
    printf("aclrtBinaryGetFunction failed(name = %s), 0x%x\n", name, aclRet);
    return {nullptr, nullptr};
  }
  return std::make_tuple(binHandle, funcHandle);
}
#else
using cann_error = rtError_t;
using cann_stream = rtStream_t;
static constexpr int CANN_MEMCPY_HOST_TO_DEVICE = RT_MEMCPY_HOST_TO_DEVICE;
static constexpr int CANN_MEMCPY_DEVICE_TO_HOST = RT_MEMCPY_DEVICE_TO_HOST;
static constexpr cann_error CANN_SUCCESS = RT_ERROR_NONE;

static inline cann_error cann_set_device(int32_t device) {
  return rtSetDevice(device);
}
static inline cann_error cann_create_stream(cann_stream *stream) {
  return rtStreamCreate(stream, 0);
}
static inline cann_error cann_destroy_stream(cann_stream stream) {
  return rtStreamDestroy(stream);
}
static inline cann_error cann_malloc_host(void **ptr, size_t size) {
  return rtMallocHost(ptr, size, RT_MEMORY_HOST);
}
static inline cann_error cann_free_host(void *ptr) { return rtFreeHost(ptr); }
static inline cann_error cann_malloc(void **ptr, size_t size) {
  return rtMalloc(ptr, size, RT_MEMORY_HBM, 0);
}
static inline cann_error cann_free(void *ptr) { return rtFree(ptr); }
static inline cann_error cann_memcpy(void *dst, size_t destMax, const void *src,
                                     size_t count, int kind) {
  return rtMemcpy(dst, destMax, src, count, static_cast<rtMemcpyKind_t>(kind));
}
static inline const char *cann_get_soc_name() {
  static thread_local char name[64] = {};
  if (rtGetSocVersion(name, sizeof(name)) != RT_ERROR_NONE)
    return nullptr;
  return name;
}
// Use map to differentiate same name functions from different binary
static std::unordered_map<std::string, size_t> registered_names;
static std::unordered_map<std::string, std::unique_ptr<size_t>> func_stubs;
static inline std::tuple<void *, void *>
cann_register_kernel(const char *name, const void *data, size_t data_size,
                     const char *kernel_mode_str) {
  rtError_t rtRet;

  rtDevBinary_t devbin;
  devbin.data = data;
  devbin.length = data_size;
  const std::string kernel_mode{kernel_mode_str};
  if (kernel_mode == "aiv")
    devbin.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
  else
    devbin.magic = RT_DEV_BINARY_MAGIC_ELF;
  devbin.version = 0;

  void *devbinHandle = nullptr;
  rtRet = rtDevBinaryRegister(&devbin, &devbinHandle);
  if (rtRet != RT_ERROR_NONE) {
    printf("rtDevBinaryRegister failed, 0x%x\n", rtRet);
    return {nullptr, nullptr};
  }

  std::string stubName = name;
  stubName += "_" + std::to_string(registered_names[name]);
  registered_names[name]++;
  auto registered = func_stubs.emplace(stubName, std::make_unique<size_t>(0));
  void *func_stub_handle = registered.first->second.get();
  rtRet = rtFunctionRegister(devbinHandle, func_stub_handle, stubName.c_str(),
                             (void *)name, 0);
  if (rtRet != RT_ERROR_NONE) {
    printf("rtFunctionRegister failed(stubName = %s), 0x%x\n", stubName.c_str(),
           rtRet);
    return {nullptr, nullptr};
  }

  return std::make_tuple(devbinHandle, func_stub_handle);
}
#endif

static PyObject *unavailableClockRate(const char *kind, int device,
                                      const std::string &reason) {
  std::string message = std::string(kind) +
                        " clock rate is unavailable for NPU " +
                        std::to_string(device) + ": " + reason +
                        "; returning 0 (unknown), in kHz.";
  if (PyErr_WarnEx(PyExc_RuntimeWarning, message.c_str(), 1) < 0)
    return nullptr;
  return PyLong_FromLong(0);
}

static void *getHalLibrary() {
  // DSMI depends on symbols exported by the HAL library.
  static void *library = dlopen("libascend_hal.so", RTLD_GLOBAL | RTLD_LAZY);
  return library;
}

static PyObject *getVectorClockRate(PyObject *self, PyObject *args) {
  int device;
  if (!PyArg_ParseTuple(args, "i", &device))
    return nullptr;
  if (device < 0) {
    PyErr_SetString(PyExc_ValueError, "Device ID must be non-negative");
    return nullptr;
  }
  using GetDeviceInfo = int (*)(uint32_t, int32_t, int32_t, int64_t *);
  void *library = getHalLibrary();
  auto query =
      library
          ? reinterpret_cast<GetDeviceInfo>(dlsym(library, "halGetDeviceInfo"))
          : nullptr;
  if (!query)
    return unavailableClockRate("Vector core", device,
                                "halGetDeviceInfo is unavailable");
  constexpr int32_t vector_core = 7;
  constexpr int32_t frequency = 4;
  int64_t mhz = 0;
  int result = query(device, vector_core, frequency, &mhz);
  if (result != 0 || mhz <= 0 || static_cast<uint64_t>(mhz) > UINT64_MAX / 1000)
    return unavailableClockRate(
        "Vector core", device,
        "halGetDeviceInfo failed or returned an invalid frequency (error " +
            std::to_string(result) + ")");
  return PyLong_FromUnsignedLongLong(static_cast<uint64_t>(mhz) * 1000);
}

static PyObject *getHbmClockRate(PyObject *self, PyObject *args) {
  int device;
  if (!PyArg_ParseTuple(args, "i", &device))
    return nullptr;
  if (device < 0) {
    PyErr_SetString(PyExc_ValueError, "Device ID must be non-negative");
    return nullptr;
  }
  (void)getHalLibrary();
  static void *library = dlopen("libdrvdsmi_host.so", RTLD_LOCAL | RTLD_LAZY);
  using GetFrequency = int (*)(int, int, unsigned int *);
  auto query = library ? reinterpret_cast<GetFrequency>(
                             dlsym(library, "dsmi_get_device_frequency"))
                       : nullptr;
  if (!query)
    return unavailableClockRate("HBM", device,
                                "dsmi_get_device_frequency is unavailable");
  // DSMI frequency selector 6 is HBM; selector 2 is the control CPU.
  constexpr int hbm_frequency = 6;
  unsigned int mhz = 0;
  int result = query(device, hbm_frequency, &mhz);
  if (result != 0 || mhz == 0)
    return unavailableClockRate("HBM", device,
                                "dsmi_get_device_frequency failed or returned "
                                "an invalid frequency (error " +
                                    std::to_string(result) + ")");
  return PyLong_FromUnsignedLongLong(static_cast<uint64_t>(mhz) * 1000);
}

static std::tuple<void *, void *> registerKernel(const char *name,
                                                 const void *data,
                                                 size_t data_size, int device,
                                                 const char *kernel_mode_str) {
  cann_error rtRet = cann_set_device(device);
  if (rtRet != CANN_SUCCESS) {
    printf("cann_set_device failed, 0x%x\n", rtRet);
    return {nullptr, nullptr};
  }
  return cann_register_kernel(name, data, data_size, kernel_mode_str);
}

static PyObject *loadKernelBinary(PyObject *self, PyObject *args) {
  const char *name;        // kernel name
  const char *data;        // binary pointer
  Py_ssize_t data_size;    // binary size
  int shared;              // shared_memory(meaningless now)
  int device;              // device ID
  const char *kernel_mode; // kernel mode
  int32_t n_max_threads = 0;

  if (!PyArg_ParseTuple(args, "ss#iis", &name, &data, &data_size, &shared,
                        &device, &kernel_mode)) {
    return nullptr;
  }
  auto [module_handle, func_handle] =
      registerKernel(name, data, data_size, device, kernel_mode);
  uint64_t mod = reinterpret_cast<uint64_t>(module_handle);
  uint64_t func = reinterpret_cast<uint64_t>(func_handle);
  if (PyErr_Occurred()) {
    return nullptr;
  }

  return Py_BuildValue("(KKiii)", mod, func, 0, 0, n_max_threads);
}

static PyObject *getArch(PyObject *self, PyObject *args) {
  const char *socName = cann_get_soc_name();

  if (socName == nullptr) {
    printf("cann_get_soc_name failed.");
    return nullptr;
  }
  if (PyErr_Occurred()) {
    return nullptr;
  }
  return Py_BuildValue("s", socName);
}

static PyObject *createStream(PyObject *self, PyObject *args) {
  cann_stream stream;
  cann_error rtRet = cann_create_stream(&stream);
  if (rtRet != CANN_SUCCESS) {
    printf("cann_create_stream failed, 0x%x", rtRet);
    return nullptr;
  }
  if (PyErr_Occurred()) {
    return nullptr;
  }
  uint64_t stream_uint64 = reinterpret_cast<uint64_t>(stream);
  PyObject *result = Py_BuildValue("K", stream_uint64);

  if (result == nullptr) {
    cann_destroy_stream(stream);
  }

  return result;
}

/**
 * Read binary data from a file into a vector.
 *
 * @param filename Path to the binary file
 * @return Vector of floats read from the file
 * @throws std::runtime_error if file cannot be opened or read
 */
std::vector<char> readDataFromBinaryFile(const std::string &filename) {
  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file: " + filename);
  }

  file.seekg(0, std::ios::end);
  const size_t fileSize = file.tellg();
  file.seekg(0, std::ios::beg);

  // Read the data into a vector
  std::vector<char> data(fileSize);
  file.read(data.data(), fileSize);

  // Check if the read was successful
  if (!file) {
    throw std::runtime_error("Failed to read entire file");
  }

  return data;
}

static PyObject *readDataFromBinaryFileWrapper(PyObject *self, PyObject *args) {
  const char *filename;
  uint64_t arr_ptr;
  if (!PyArg_ParseTuple(args, "sK", &filename, &arr_ptr)) {
    return nullptr;
  }

  try {
    std::vector<char> data = readDataFromBinaryFile(filename);
    char *arr = reinterpret_cast<char *>(arr_ptr);
    std::copy(data.begin(), data.end(), arr);
    return Py_None;
  } catch (const std::exception &e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

void writeDataToBinaryFile(const std::string &filename, const char *data,
                           size_t num_bytes) {
  std::ofstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file: " + filename);
  }
  file.write(data, num_bytes);
  if (!file) {
    throw std::runtime_error("Failed to write to file");
  }
}

static PyObject *writeDataToBinaryFileWrapper(PyObject *self, PyObject *args) {
  const char *filename;
  uint64_t arr_ptr;
  size_t num_bytes;

  if (!PyArg_ParseTuple(args, "sKn", &filename, &arr_ptr, &num_bytes)) {
    return nullptr;
  }

  try {
    const char *data = reinterpret_cast<const char *>(arr_ptr);
    writeDataToBinaryFile(filename, data, num_bytes);
    return Py_None;
  } catch (const std::exception &e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyObject *allocateHostMemory(PyObject *self, PyObject *args) {
  uint64_t num_bytes;
  if (!PyArg_ParseTuple(args, "K", &num_bytes)) {
    return nullptr;
  }

  void *host_ptr = nullptr;
  cann_error error = cann_malloc_host(&host_ptr, num_bytes);
  if (error != CANN_SUCCESS) {
    PyErr_Format(PyExc_RuntimeError,
                 "cann_malloc_host failed with error code: 0x%x", error);
    return nullptr;
  }

  PyObject *result = Py_BuildValue("K", (uint64_t)host_ptr);
  if (result == nullptr) {
    cann_free_host(host_ptr);
  }
  return result;
}

static PyObject *allocateDeviceMemory(PyObject *self, PyObject *args) {
  uint64_t num_bytes;
  if (!PyArg_ParseTuple(args, "K", &num_bytes)) {
    return nullptr;
  }

  void *device_ptr = nullptr;
  cann_error error = cann_malloc(&device_ptr, num_bytes);
  if (error != CANN_SUCCESS) {
    PyErr_Format(PyExc_RuntimeError, "cann_malloc failed with error code: 0x%x",
                 error);
    return nullptr;
  }

  PyObject *result = Py_BuildValue("K", (uint64_t)device_ptr);
  if (result == nullptr) {
    cann_free(device_ptr);
  }
  return result;
}

static PyObject *copyMemory(PyObject *self, PyObject *args) {
  uint64_t dst_ptr;
  uint64_t src_ptr;
  size_t count;
  const char *direction_str;
  int copy_direction;

  if (!PyArg_ParseTuple(args, "KKns", &dst_ptr, &src_ptr, &count,
                        &direction_str)) {
    return nullptr;
  }
  if (strcmp(direction_str, "H2D") == 0) {
    copy_direction = CANN_MEMCPY_HOST_TO_DEVICE;
  } else if (strcmp(direction_str, "D2H") == 0) {
    copy_direction = CANN_MEMCPY_DEVICE_TO_HOST;
  } else {
    PyErr_SetString(PyExc_ValueError,
                    "Invalid copy direction. Must be 'H2D' or 'D2H'.");
    return nullptr;
  }

  void *dst = (void *)dst_ptr;
  void *src = (void *)src_ptr;
  cann_error error = cann_memcpy(dst, count, src, count, copy_direction);
  if (error != CANN_SUCCESS) {
    PyErr_Format(PyExc_RuntimeError, "cann_memcpy failed with error code: 0x%x",
                 error);
    return nullptr;
  }
  Py_INCREF(Py_None);
  return Py_None;
}

#ifdef USE_TORCH_NPU
extern "C" void triton_release_workspace(void *data);

// Both legacy allocation entry points return an opaque handle consumed by
// triton_release_retained_tensor.
using StreamWorkspace =
    std::unique_ptr<void, decltype(&triton_release_workspace)>;
using RetainedAllocation = std::variant<at::Tensor, StreamWorkspace>;

extern "C" void *triton_allocate_workspace(uint64_t size, void **handle) {
  if (handle == nullptr) {
    return nullptr;
  }
  *handle = nullptr;
  auto tensor = at::empty(
      size, at::TensorOptions().device(at::kPrivateUse1).dtype(at::kByte));
  void *data = tensor.data_ptr();
  *handle = new RetainedAllocation(std::move(tensor));
  return data;
}

namespace {
std::mutex g_raw_workspace_mutex;
std::unordered_set<void *> g_raw_workspaces;
} // namespace

extern "C" void *triton_allocate_workspace_on_stream(uint64_t size,
                                                     void *stream) {
  // The caching allocator only reuses a freed block on its allocation stream.
  // Use the launch stream explicitly: it can differ from the submitting
  // thread's current stream, and the owner is released before device
  // completion.
  if (c10_npu::NPUCachingAllocator::get()->initialized()) {
    return c10_npu::NPUCachingAllocator::raw_alloc_with_stream(
        size, reinterpret_cast<aclrtStream>(stream));
  }
  // The AOT C launcher loads npu_utils into a plain C process where the
  // torch_npu caching allocator was never initialized. Fall back to raw
  // CANN allocation; the registry lets release pair the matching free.
  void *data = nullptr;
  aclError ret = aclrtMalloc(&data, size, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_SUCCESS || data == nullptr) {
    return nullptr;
  }
  std::unique_ptr<void, decltype(&aclrtFree)> allocation(data, aclrtFree);
  std::lock_guard<std::mutex> lock(g_raw_workspace_mutex);
  g_raw_workspaces.insert(data);
  return allocation.release();
}

extern "C" void triton_release_workspace(void *data) {
  if (data == nullptr) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(g_raw_workspace_mutex);
    auto it = g_raw_workspaces.find(data);
    if (it != g_raw_workspaces.end()) {
      g_raw_workspaces.erase(it);
      aclrtFree(data);
      return;
    }
  }
  c10_npu::NPUCachingAllocator::raw_delete(data);
}

extern "C" void *triton_allocate_sync_block_lock(uint64_t size, void *stream,
                                                 void **handle) {
  if (handle == nullptr) {
    return nullptr;
  }
  *handle = nullptr;
  StreamWorkspace lock(triton_allocate_workspace_on_stream(size, stream),
                       triton_release_workspace);
  void *data = lock.get();
  if (data)
    *handle = new RetainedAllocation(std::move(lock));
  return data;
}

extern "C" void triton_release_retained_tensor(void *handle) {
  delete static_cast<RetainedAllocation *>(handle);
}

extern "C" void triton_async_launch(void *func_obj, const char *name) {
  auto &func = *static_cast<std::function<cann_error()> *>(func_obj);
  at_npu::native::OpCommand cmd;
  cmd.Name(name).SetCustomHandler(func).Run();
}
#endif

namespace {

// The immutable descriptor contains primitive values and tensor specialization
// results. The kernel cache owns the handle and the caller owns every tensor.
enum BindingField {
  Positional,
  KeywordNames,
  Keywords,
  Defaults,
  ParameterNames,
  MemoryKey,
  Specialize,
  Backend,
  Policy,
  OptionType,
  DefaultMode,
  Warned,
  Utils
};

int matchesArgument(PyObject *binding, PyObject *value, PyObject *expected) {
  if (PyTuple_CheckExact(expected)) {
    if (Py_TYPE(value) !=
        reinterpret_cast<PyTypeObject *>(PyTuple_GET_ITEM(expected, 0)))
      return 0;
    if (value == PyTuple_GET_ITEM(expected, 1))
      return 1;
    PyObject *call[] = {PyTuple_GET_ITEM(binding, Backend), value,
                        PyTuple_GET_ITEM(expected, 2),
                        PyTuple_GET_ITEM(expected, 3),
                        PyTuple_GET_ITEM(expected, 4)};
    Py_INCREF(value);
    PyObject *current = PyObject_Vectorcall(
        PyTuple_GET_ITEM(binding, Specialize), call, 5, nullptr);
    Py_DECREF(value);
    if (!current)
      return -1;
    int equal =
        PyObject_RichCompareBool(current, PyTuple_GET_ITEM(expected, 5), Py_EQ);
    Py_DECREF(current);
    return equal;
  }
  if (value == expected)
    return 1;
  if (Py_TYPE(value) != Py_TYPE(expected))
    return 0;
  if (PyFloat_CheckExact(value)) {
    double a = PyFloat_AS_DOUBLE(value), b = PyFloat_AS_DOUBLE(expected);
    return std::memcmp(&a, &b, sizeof(a)) == 0;
  }
  return PyObject_RichCompareBool(value, expected, Py_EQ);
}

PyObject *lookupWarmBinding(PyObject *binding, PyObject *const *input,
                            Py_ssize_t n) {
  if (n != 3 || !PyTuple_CheckExact(input[0]) || !PyDict_CheckExact(input[1]) ||
      !PyDict_CheckExact(input[2]))
    Py_RETURN_NONE;
  auto field = [binding](BindingField i) {
    return PyTuple_GET_ITEM(binding, i);
  };
  PyObject *args = input[0], *kwargs = input[1];
  const auto nargs = PyTuple_GET_SIZE(args);
  if (nargs != PyTuple_GET_SIZE(field(Positional)) ||
      PyDict_Size(kwargs) != PyTuple_GET_SIZE(field(KeywordNames)))
    Py_RETURN_NONE;
  auto currentPolicy =
      PyObject_GetAttrString(field(Backend), "use_alignment_specialization");
  auto currentMode = PyObject_GetAttrString(field(OptionType), "compile_mode");
  bool current =
      currentPolicy == field(Policy) && currentMode == field(DefaultMode);
  Py_XDECREF(currentPolicy);
  Py_XDECREF(currentMode);
  if (PyErr_Occurred())
    return nullptr;
  if (!current)
    Py_RETURN_NONE;
  if (PySet_Size(field(Warned)) > 0) {
    auto *warnings =
        PyObject_GetAttrString(field(Utils), "_WARNED_DEPRECATED_NPU_OPTIONS");
    if (!warnings)
      return nullptr;
    int recognized = PyObject_RichCompareBool(field(Warned), warnings, Py_LE);
    Py_DECREF(warnings);
    if (recognized < 0)
      return nullptr;
    if (!recognized)
      Py_RETURN_NONE;
  }
  for (Py_ssize_t i = 0; i < nargs; ++i) {
    int match = matchesArgument(binding, PyTuple_GET_ITEM(args, i),
                                PyTuple_GET_ITEM(field(Positional), i));
    if (match < 0)
      return nullptr;
    if (!match)
      Py_RETURN_NONE;
  }
  Py_ssize_t pos = 0, i = 0;
  PyObject *name, *value;
  while (PyDict_Next(kwargs, &pos, &name, &value)) {
    if (i >= PyTuple_GET_SIZE(field(Keywords)) ||
        name != PyTuple_GET_ITEM(field(KeywordNames), i))
      Py_RETURN_NONE;
    int match =
        matchesArgument(binding, value, PyTuple_GET_ITEM(field(Keywords), i++));
    if (match < 0)
      return nullptr;
    if (!match)
      Py_RETURN_NONE;
  }
  if (i != PyTuple_GET_SIZE(field(Keywords)))
    Py_RETURN_NONE;
  // Look up after specialization, which may execute Python. A cleared or
  // evicted handle must always return to the ordinary compilation path.
  PyObject *kernel = PyDict_GetItemWithError(input[2], field(MemoryKey));
  if (!kernel || kernel == Py_None) {
    if (PyErr_Occurred())
      return nullptr;
    Py_RETURN_NONE;
  }
  Py_INCREF(kernel);
  PyObject *bound = PyDict_Copy(field(Defaults));
  if (bound) {
    for (Py_ssize_t j = 0; j < nargs; ++j) {
      if (PyDict_SetItem(bound, PyTuple_GET_ITEM(field(ParameterNames), j),
                         PyTuple_GET_ITEM(args, j)) < 0)
        break;
    }
    pos = 0;
    while (!PyErr_Occurred() && PyDict_Next(kwargs, &pos, &name, &value)) {
      if (PyDict_GetItemWithError(bound, name) &&
          PyDict_SetItem(bound, name, value) < 0)
        break;
    }
  }
  PyObject *result =
      bound && !PyErr_Occurred() ? PyTuple_Pack(2, bound, kernel) : nullptr;
  Py_XDECREF(bound);
  Py_DECREF(kernel);
  return result;
}

PyObject *makeWarmRebinder(PyObject *, PyObject *fields) {
  PyObject *pos, *keys, *kw, *defaults, *names, *key, *specialize, *backend,
      *policy, *optionType, *mode, *warned, *utils;
  if (!PyArg_ParseTuple(fields, "O!O!O!O!O!O!OOOOOO!O:_make_warm_rebinder",
                        &PyTuple_Type, &pos, &PyTuple_Type, &keys,
                        &PyTuple_Type, &kw, &PyDict_Type, &defaults,
                        &PyTuple_Type, &names, &PyUnicode_Type, &key,
                        &specialize, &backend, &policy, &optionType, &mode,
                        &PyFrozenSet_Type, &warned, &utils))
    return nullptr;
  bool valid = PyTuple_GET_SIZE(keys) == PyTuple_GET_SIZE(kw) &&
               PyTuple_GET_SIZE(pos) <= PyTuple_GET_SIZE(names) &&
               PyCallable_Check(specialize);
  for (auto *descriptors : {pos, kw}) {
    for (Py_ssize_t i = 0; valid && i < PyTuple_GET_SIZE(descriptors); ++i) {
      auto *item = PyTuple_GET_ITEM(descriptors, i);
      valid = item == Py_None || PyBool_Check(item) ||
              PyLong_CheckExact(item) || PyFloat_CheckExact(item) ||
              PyUnicode_CheckExact(item) ||
              (PyTuple_CheckExact(item) && PyTuple_GET_SIZE(item) == 6 &&
               PyType_Check(PyTuple_GET_ITEM(item, 0)));
    }
  }
  if (!valid) {
    PyErr_SetString(PyExc_ValueError,
                    "invalid warm argument binding descriptor");
    return nullptr;
  }
  static PyMethodDef method = {"_lookup_warm_binding",
                               reinterpret_cast<PyCFunction>(lookupWarmBinding),
                               METH_FASTCALL, nullptr};
  return PyCFunction_New(&method, fields);
}
} // namespace

static PyMethodDef NpuUtilsMethods[] = {
    {"_make_warm_rebinder", makeWarmRebinder, METH_VARARGS, nullptr},
    {"load_kernel_binary", loadKernelBinary, METH_VARARGS,
     "Load NPU kernel binary into NPU driver"},
    {"get_arch", getArch, METH_VARARGS, "Get soc version of NPU"},
    {"get_vector_clock_rate", getVectorClockRate, METH_VARARGS,
     "Get vector-core clock rate in kHz for a logical device ID, or warn and "
     "return zero if "
     "unavailable"},
    {"get_hbm_clock_rate", getHbmClockRate, METH_VARARGS,
     "Get HBM clock rate in kHz for a logical device ID, or warn and return "
     "zero if unavailable"},
    {"create_stream", createStream, METH_VARARGS, "Create a stream"},
    {"read_data_from_file", readDataFromBinaryFileWrapper, METH_VARARGS,
     "Read binary file into the array already allocated"},
    {"write_data_to_file", writeDataToBinaryFileWrapper, METH_VARARGS,
     "Write an array to a binary file"},
    {"allocate_device_memory", allocateDeviceMemory, METH_VARARGS,
     "Allocate device memory"},
    {"allocate_host_memory", allocateHostMemory, METH_VARARGS,
     "Allocate host memory"},
    {"copy_memory", copyMemory, METH_VARARGS,
     "Copy data between host and device"},
    {nullptr, nullptr, 0, nullptr}};

static PyModuleDef ModuleDef = {
    PyModuleDef_HEAD_INIT, "npu_utils",
    "Utilities for fetching NPU device info and preparing kernel binary", -1,
    NpuUtilsMethods};

PyMODINIT_FUNC PyInit_npu_utils(void) {
  PyObject *m = PyModule_Create(&ModuleDef);
  if (m == nullptr) {
    return nullptr;
  }

  PyModule_AddFunctions(m, NpuUtilsMethods);
  return m;
}
