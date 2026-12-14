#include "context.hpp"
#include "compiler.hpp"
#include <limits>

namespace photon {
Context::Context(int ordinal, unsigned width) : width(width) {
  require(width == 4 || width == 8, "Invalid floating-point width");
  auto selected = describe(ordinal, device);
  const auto &api = driver();
#if CUDA_VERSION >= 13000
  check(api.create(&handle, nullptr, 0, selected));
#else
  check(api.create(&handle, 0, selected));
#endif
  CUcontext previous;
  auto status = api.pop(&previous);
  if (status != CUDA_SUCCESS) {
    api.destroy(handle);
    check(status);
  }
}

void Context::close() {
  if (!handle)
    return;
  {
    Current current(handle);
    modules.clear();
    buffers.clear();
    programs.clear();
    scratch.reset();
  }
  check(driver().destroy(handle));
  handle = nullptr;
}

Context::~Context() {
  try {
    close();
  } catch (...) {
    // A lost context may no longer be pushable. Its allocations belong
    // exclusively to it, so never issue individual frees on another context.
    modules.disown();
    buffers.disown();
    if (scratch)
      scratch->disown();
    driver().destroy(handle);
  }
}

CUdeviceptr Context::workspace(photon_id count) {
  if (!scratch || scratch->count < count) {
    scratch.reset();
    scratch = std::make_unique<Buffer>(count, sizeof(photon_id));
  }
  return scratch->ptr;
}

std::string Context::compile(const char *source) const {
  require(source && *source, "Missing CUDA source");
  return compile_ptx(source, device.major, device.minor);
}

Buffer::Buffer(photon_id n, unsigned width)
    : count(n), width(width), initialized(n == 0) {
  require(n <= std::numeric_limits<size_t>::max() / width,
          "Buffer size overflow");
  if (n)
    check(driver().allocate(&ptr, bytes()));
}

void Buffer::upload(const char *data, photon_id length) {
  require(length == count && (data || !count), "Invalid buffer upload");
  initialized = false;
  if (count)
    check(driver().upload(ptr, data, bytes()));
  initialized = true;
}

void Buffer::download(char *data, photon_id length) const {
  require(initialized, "Uninitialized input buffer");
  require(length == count && (data || !count), "Invalid buffer download");
  if (count)
    check(driver().download(data, ptr, bytes()));
}

void Buffer::release() {
  if (ptr)
    check(driver().release(ptr));
  ptr = 0;
}

Buffer::~Buffer() {
  if (ptr)
    driver().release(ptr);
}
} // namespace photon
