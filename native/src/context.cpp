#include "context.hpp"
#include "compiler.hpp"
#include <limits>

namespace photon {
Context::Context(int ordinal, unsigned width) : width(width) {
  require(width == 1 || width == 4 || width == 8, "Invalid element width");
  auto selected = describe(ordinal, device);
  pool.limit = device.memory_bytes / 4;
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
    pool.trim();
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
    pool.disown();
    driver().destroy(handle);
  }
}

CUdeviceptr Context::workspace(photon_id count) {
  if (!scratch || scratch->count < count) {
    scratch.reset();
    scratch = std::make_unique<Buffer>(count, sizeof(photon_id), &pool);
  }
  return scratch->ptr;
}

std::string Context::compile(const char *source) const {
  require(source && *source, "Missing CUDA source");
  return compile_ptx(source, device.major, device.minor);
}

Buffer::Buffer(photon_id n, unsigned width, Pool *pool)
    : pool(pool), count(n), width(width), initialized(n == 0) {
  require(n <= std::numeric_limits<size_t>::max() / width,
          "Buffer size overflow");
  if (!n)
    return;
  if (pool)
    ptr = pool->take(bytes());
  else
    check(driver().allocate(&ptr, bytes()));
}

CUdeviceptr Pool::take(size_t bytes) {
  for (auto it = blocks.begin(); it != blocks.end(); ++it) {
    if (it->first == bytes) {
      auto ptr = it->second;
      retained -= bytes;
      blocks.erase(it);
      return ptr;
    }
  }
  CUdeviceptr ptr = 0;
  auto status = driver().allocate(&ptr, bytes);
  if (status == CUDA_ERROR_OUT_OF_MEMORY && !blocks.empty()) {
    trim();
    status = driver().allocate(&ptr, bytes);
  }
  check(status);
  return ptr;
}

void Pool::give(CUdeviceptr ptr, size_t bytes) noexcept {
  if (bytes > limit) {
    driver().release(ptr);
    return;
  }
  try {
    blocks.emplace_front(bytes, ptr);
  } catch (...) {
    driver().release(ptr);
    return;
  }
  retained += bytes;
  while (retained > limit || blocks.size() > max_blocks) {
    driver().release(blocks.back().second);
    retained -= blocks.back().first;
    blocks.pop_back();
  }
}

void Pool::trim() noexcept {
  for (auto &block : blocks)
    driver().release(block.second);
  blocks.clear();
  retained = 0;
}

void Pool::disown() noexcept {
  blocks.clear();
  retained = 0;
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
  if (ptr && pool)
    pool->give(ptr, bytes());
  else if (ptr)
    check(driver().release(ptr));
  ptr = 0;
}

Buffer::~Buffer() {
  if (ptr && pool)
    pool->give(ptr, bytes());
  else if (ptr)
    driver().release(ptr);
}
} // namespace photon
