#include "compiler.hpp"
extern "C" {
#include "photon.h"
}
#include <cstdio>
#include <cuda.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
thread_local char error[16384];
template <class F> int guarded(F action) noexcept {
  error[0] = 0;
  try {
    action();
    return 0;
  } catch (const std::exception &e) {
    std::snprintf(error, sizeof error, "%s", e.what());
  } catch (...) {
    std::snprintf(error, sizeof error, "Unknown native failure");
  }
  return 1;
}
void require(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(message);
}
void check(CUresult status) {
  if (status == CUDA_SUCCESS)
    return;
  const char *name = nullptr;
  cuGetErrorName(status, &name);
  throw std::runtime_error(name ? name : "CUDA driver failure");
}

struct Current {
  explicit Current(CUcontext ctx) { check(cuCtxPushCurrent(ctx)); }
  ~Current() {
    CUcontext old;
    cuCtxPopCurrent(&old);
  }
};
struct Module {
  CUmodule handle = nullptr;
  ~Module() {
    if (handle)
      cuModuleUnload(handle);
  }
};
struct Buffer {
  CUdeviceptr ptr = 0;
  photon_id count;
  explicit Buffer(photon_id n) : count(n) {
    require(n <= std::numeric_limits<size_t>::max() / sizeof(double),
            "Buffer size overflow");
    if (n)
      check(cuMemAlloc(&ptr, bytes()));
  }
  size_t bytes() const { return count * sizeof(double); }
  ~Buffer() {
    if (ptr)
      cuMemFree(ptr);
  }
  Buffer(const Buffer &) = delete;
};
constexpr unsigned threads = 256;
thread_local photon_id next_id = 1;
} // namespace

struct photon_context {
  CUcontext handle = nullptr;
  int major = 0, minor = 0, max_grid = 0;
  std::unordered_map<photon_id, std::unique_ptr<Buffer>> buffers;
  void initialize() {
    check(cuInit(0));
    CUdevice device;
    check(cuDeviceGet(&device, 0));
    check(cuDeviceGetAttribute(
        &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    check(cuDeviceGetAttribute(
        &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    check(cuDeviceGetAttribute(&max_grid, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                               device));
#if CUDA_VERSION >= 13000
    check(cuCtxCreate(&handle, nullptr, 0, device));
#else
    check(cuCtxCreate(&handle, 0, device));
#endif
    CUcontext old;
    check(cuCtxPopCurrent(&old));
  }
  Buffer &get(photon_id id) {
    auto it = buffers.find(id);
    require(it != buffers.end(), "Invalid buffer or owner");
    return *it->second;
  }
  photon_id store(std::unique_ptr<Buffer> buffer) {
    require(next_id != 0, "Buffer handles exhausted");
    auto id = next_id++;
    buffers.emplace(id, std::move(buffer));
    return id;
  }
  ~photon_context() {
    if (handle) {
      cuCtxPushCurrent(handle);
      buffers.clear();
      cuCtxDestroy(handle);
    }
  }
};

int photon_abi_version() { return 2; }
const char *photon_last_error() { return error; }
int photon_context_create(photon_context **out) {
  return guarded([&] {
    require(out, "Missing context output");
    *out = nullptr;
    auto ctx = std::make_unique<photon_context>();
    ctx->initialize();
    *out = ctx.release();
  });
}
int photon_context_destroy(photon_context *ctx) {
  return guarded([&] { delete ctx; });
}
int photon_upload(photon_context *ctx, const char *bytes, photon_id count,
                  photon_id *out) {
  return guarded([&] {
    require(ctx && out && (bytes || !count), "Invalid upload");
    Current active(ctx->handle);
    auto buffer = std::make_unique<Buffer>(count);
    if (count)
      check(cuMemcpyHtoD(buffer->ptr, bytes, buffer->bytes()));
    *out = ctx->store(std::move(buffer));
  });
}
int photon_download(photon_context *ctx, photon_id id, char *bytes,
                    photon_id count) {
  return guarded([&] {
    require(ctx && (bytes || !count), "Invalid download");
    Current active(ctx->handle);
    auto &buffer = ctx->get(id);
    require(count == buffer.count, "Invalid download length");
    if (count)
      check(cuMemcpyDtoH(bytes, buffer.ptr, buffer.bytes()));
  });
}
int photon_release(photon_context *ctx, photon_id id) {
  return guarded([&] {
    require(ctx, "Missing context");
    Current active(ctx->handle);
    auto &buffer = ctx->get(id);
    if (buffer.ptr)
      check(cuMemFree(buffer.ptr));
    buffer.ptr = 0;
    ctx->buffers.erase(id);
  });
}
int photon_map(photon_context *ctx, const char *source, const photon_id *inputs,
               unsigned int arity, photon_id *out) {
  return guarded([&] {
    require(ctx && source && inputs && out, "Invalid map arguments");
    require(arity > 0 && arity <= 509, "Invalid CUDA input count");
    Current active(ctx->handle);
    auto n = ctx->get(inputs[0]).count;
    std::vector<void *> args;
    args.reserve(arity + 3);
    for (unsigned int i = 0; i < arity; ++i) {
      auto &input = ctx->get(inputs[i]);
      require(n == input.count, "Input lengths differ");
      args.push_back(&input.ptr);
    }
    auto blocks = (n + threads - 1) / threads;
    require(blocks <= static_cast<unsigned>(ctx->max_grid), "Grid too large");
    auto result = std::make_unique<Buffer>(n);
    if (n) {
      auto ptx = compile_ptx(source, ctx->major, ctx->minor);
      Module module;
      check(
          cuModuleLoadDataEx(&module.handle, ptx.data(), 0, nullptr, nullptr));
      CUfunction kernel;
      check(cuModuleGetFunction(&kernel, module.handle, "photon_map"));
      Buffer status(1);
      check(cuMemsetD32(status.ptr, 0, 1));
      args.push_back(&result->ptr);
      args.push_back(&n);
      args.push_back(&status.ptr);
      check(cuLaunchKernel(kernel, static_cast<unsigned>(blocks), 1, 1, threads,
                           1, 1, 0, nullptr, args.data(), nullptr));
      check(cuCtxSynchronize());
      int failure = 0;
      check(cuMemcpyDtoH(&failure, status.ptr, sizeof failure));
      if (failure)
        throw std::runtime_error("Division by zero in CUDA kernel");
    }
    *out = ctx->store(std::move(result));
  });
}
