/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
#include "launcher_abi.h"
#include "launcher_cache.h"
#include "launcher_export_config.h"
#include <Python.h>
#include <cstdio>
#ifdef TRITON_L1_GUARDED_EXPORT
#include "launcher_l1.h"
#endif

namespace {
struct Adapter {
  decltype(&triton_npu_launch_v1) launch;
  decltype(&triton_npu_destroy_plan_v1) destroy;
  PyObject *(*python_launcher)(const TritonNpuLaunchPlan *);
  TritonNpuLaunchPlan *plan;
  Adapter() {
    void *runtime = triton::ascend::openRuntime(TRITON_EXPORT_RUNTIME_PATH);
#ifdef TRITON_L1_GUARDED_EXPORT
    constexpr auto createName = "triton_npu_create_guarded_l1_plan";
#else
    constexpr auto createName = "triton_npu_create_plan_v1";
#endif
    auto create = triton::ascend::resolve<decltype(&triton_npu_create_plan_v1)>(
        runtime, createName);
    launch = triton::ascend::resolve<decltype(launch)>(runtime,
                                                       "triton_npu_launch_v1");
    destroy = triton::ascend::resolve<decltype(destroy)>(
        runtime, "triton_npu_destroy_plan_v1");
    python_launcher = triton::ascend::resolve<decltype(python_launcher)>(
        runtime, "triton_npu_python_launcher_v1");
    char error[512];
    plan = create(&spec, types, numTypes, error, sizeof(error));
    if (!plan)
      throw std::runtime_error(error);
  }
  ~Adapter() { destroy(plan); }
};
Adapter &getAdapter() {
  static Adapter adapter;
  return adapter;
}

extern "C" void triton_launch_kernel(const char *name, void *function,
                                     void *stream, int gridX, int gridY,
                                     int gridZ, const int64_t *shapes,
                                     const int *ranks, int num_tensors,
                                     const int *kinds, const void *const *args,
                                     const size_t *sizes, int num_args) {
  try {
#ifdef TRITON_L1_GUARDED_EXPORT
    if (!split_c(gridX, gridY, gridZ, args, sizes, num_args))
      return;
#endif
    auto &adapter = getAdapter();
    if (num_args < 0)
      throw std::invalid_argument("negative kernel argument count");
    TritonNpuLaunchRequestV1 request = {
        1,      sizeof(TritonNpuLaunchRequestV1),
        name,   function,
        stream, {gridX, gridY, gridZ},
        shapes, ranks,
        kinds,  num_tensors,
        nullptr};
    char error[512];
    int ret = adapter.launch(adapter.plan, &request, args, sizes, num_args,
                             error, sizeof(error));
    if (ret)
      std::fprintf(stderr, "Triton C launcher failed (%d): %s\n", ret, error);
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Triton C launcher: %s\n", error.what());
  } catch (...) {
    std::fprintf(stderr, "Triton C launcher: unknown native error\n");
  }
}

PyMODINIT_FUNC PyInit___triton_launcher() {
  try {
    auto &adapter = getAdapter();
    PyObject *native = adapter.python_launcher(adapter.plan);
    if (!native)
      return nullptr;
    static PyModuleDef definition = {PyModuleDef_HEAD_INIT, "__triton_launcher",
                                     nullptr, -1, nullptr};
    PyObject *module = PyModule_Create(&definition);
    if (!module) {
      Py_DECREF(native);
      return nullptr;
    }
#ifdef TRITON_L1_GUARDED_EXPORT
    static PyMethodDef entries[] = {
        {"launch", reinterpret_cast<PyCFunction>(split_python<true, true>),
         METH_FASTCALL, nullptr},
        {"validate_launch",
         reinterpret_cast<PyCFunction>(split_python<false, false>),
         METH_FASTCALL, nullptr},
        {"validate_submission",
         reinterpret_cast<PyCFunction>(split_python<false, true>),
         METH_FASTCALL, nullptr},
    };
    for (auto &entry : entries) {
      PyObject *method = PyCFunction_New(&entry, native);
      if (!method || PyModule_AddObject(module, entry.ml_name, method) < 0) {
        Py_XDECREF(method);
        Py_DECREF(native);
        Py_DECREF(module);
        return nullptr;
      }
    }
    Py_DECREF(native);
#else
    if (PyModule_AddObject(module, "launch", native) < 0) {
      Py_DECREF(native);
      Py_DECREF(module);
      return nullptr;
    }
#endif
    return module;
  } catch (const std::exception &error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError,
                    "unknown exported launcher initialization error");
    return nullptr;
  }
}

// Runtime entry points shared by the generic AOT C exports below.
struct SharedRuntime {
  decltype(&triton_npu_create_plan_v1) create;
  decltype(&triton_npu_launch_v1) launch;
  SharedRuntime() {
    void *runtime = triton::ascend::openRuntime(TRITON_EXPORT_RUNTIME_PATH);
    create = triton::ascend::resolve<decltype(create)>(
        runtime, "triton_npu_create_plan_v1");
    launch = triton::ascend::resolve<decltype(launch)>(runtime,
                                                       "triton_npu_launch_v1");
  }
};
SharedRuntime &getSharedRuntime() {
  static SharedRuntime runtime;
  return runtime;
}
} // namespace

// Create a launch plan from the per-kernel spec/types embedded in one
// generated AOT stub, so one launcher_export.so serves every kernel in the
// directory. The stub caches the returned handle and reuses it for every
// launch; returns nullptr on failure.
extern "C" void *triton_launch_kernel_create(const TritonNpuLaunchSpecV1 *spec,
                                             const TritonNpuArgTypeV1 *types,
                                             size_t numTypes) {
  try {
    char error[512];
    TritonNpuLaunchPlan *plan =
        getSharedRuntime().create(spec, types, numTypes, error, sizeof(error));
    if (plan == nullptr)
      std::fprintf(stderr, "Triton C launcher: %s\n", error);
    return plan;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Triton C launcher: %s\n", error.what());
  } catch (...) {
    std::fprintf(stderr, "Triton C launcher: unknown native error\n");
  }
  return nullptr;
}

// Launch a kernel through a plan from triton_launch_kernel_create. name and
// function identify the registered kernel; the plan supplies its launch
// policy. Returns 0 on success, otherwise the launcher error code (-1 for
// invalid arguments or an exception).
extern "C" int triton_launch_kernel_run(void *handle, const char *name,
                                        void *function, void *stream, int gridX,
                                        int gridY, int gridZ, void *const *args,
                                        const size_t *sizes, int num_args) {
  try {
    auto *plan = static_cast<TritonNpuLaunchPlan *>(handle);
    if (plan == nullptr)
      throw std::invalid_argument("missing launcher plan");
    if (num_args < 0)
      throw std::invalid_argument("negative kernel argument count");
    TritonNpuLaunchRequestV1 request = {
        1,       sizeof(TritonNpuLaunchRequestV1),
        name,    function,
        stream,  {gridX, gridY, gridZ},
        nullptr, nullptr,
        nullptr, 0,
        nullptr};
    char error[512];
    int ret = getSharedRuntime().launch(plan, &request, args, sizes,
                                        static_cast<size_t>(num_args), error,
                                        sizeof(error));
    if (ret)
      std::fprintf(stderr, "Triton C launcher failed (%d): %s\n", ret, error);
    return ret;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Triton C launcher: %s\n", error.what());
  } catch (...) {
    std::fprintf(stderr, "Triton C launcher: unknown native error\n");
  }
  return -1;
}
