#pragma once
#include "api.hpp"
#include <cuda.h>
#include <dlfcn.h>
#include <memory>

namespace photon {
// Resolve the versioned names selected by cuda.h. The library can still be
// loaded by FFI when only the toolkit is installed.
class Driver final {
  struct Close {
    void operator()(void *library) const { dlclose(library); }
  };
  std::unique_ptr<void, Close> library{
      dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)};

  template <class T> T resolve(const char *name) const {
    if (!library)
      throw Error(PHOTON_DRIVER_UNAVAILABLE,
                  "CUDA driver unavailable: libcuda.so.1");
    auto address = dlsym(library.get(), name);
    if (!address)
      throw Error(PHOTON_DRIVER_ERROR,
                  std::string("Incompatible CUDA driver: missing ") + name);
    return reinterpret_cast<T>(address);
  }

public:
#define PHOTON_STRING(x) #x
#define PHOTON_LOAD(field, api)                                                \
  decltype(&api) field = resolve<decltype(&api)>(PHOTON_STRING(api))
  PHOTON_LOAD(init, cuInit);
  PHOTON_LOAD(error_name, cuGetErrorName);
  PHOTON_LOAD(version, cuDriverGetVersion);
  PHOTON_LOAD(device_count, cuDeviceGetCount);
  PHOTON_LOAD(device_get, cuDeviceGet);
  PHOTON_LOAD(device_name, cuDeviceGetName);
  PHOTON_LOAD(device_memory, cuDeviceTotalMem);
  PHOTON_LOAD(attribute, cuDeviceGetAttribute);
  PHOTON_LOAD(create, cuCtxCreate);
  PHOTON_LOAD(destroy, cuCtxDestroy);
  PHOTON_LOAD(push, cuCtxPushCurrent);
  PHOTON_LOAD(pop, cuCtxPopCurrent);
  PHOTON_LOAD(sync, cuCtxSynchronize);
  PHOTON_LOAD(memory_info, cuMemGetInfo);
  PHOTON_LOAD(allocate, cuMemAlloc);
  PHOTON_LOAD(release, cuMemFree);
  PHOTON_LOAD(clear, cuMemsetD32);
  PHOTON_LOAD(clear_bytes, cuMemsetD8);
  PHOTON_LOAD(upload, cuMemcpyHtoD);
  PHOTON_LOAD(download, cuMemcpyDtoH);
  PHOTON_LOAD(load, cuModuleLoadDataEx);
  PHOTON_LOAD(unload, cuModuleUnload);
  PHOTON_LOAD(function, cuModuleGetFunction);
  PHOTON_LOAD(function_attribute, cuFuncGetAttribute);
  PHOTON_LOAD(parameter, cuFuncGetParamInfo);
  PHOTON_LOAD(launch, cuLaunchKernel);
  PHOTON_LOAD(event_create, cuEventCreate);
  PHOTON_LOAD(event_destroy, cuEventDestroy);
  PHOTON_LOAD(record, cuEventRecord);
  PHOTON_LOAD(elapsed, cuEventElapsedTime);
  // CUDA 13.2 added a direct count query. Older drivers only expose per-slot
  // metadata.
  using Count = CUresult(CUDAAPI *)(CUfunction, size_t *);
  Count parameter_count =
      reinterpret_cast<Count>(dlsym(library.get(), "cuFuncGetParamCount"));
#undef PHOTON_LOAD
#undef PHOTON_STRING
};

const Driver &driver();
void check(CUresult status);
CUdevice describe(int ordinal, photon_device &info);

class Current final {
public:
  explicit Current(CUcontext handle) { check(driver().push(handle)); }
  Current(const Current &) = delete;
  ~Current() {
    CUcontext popped;
    driver().pop(&popped);
  }
};
} // namespace photon
