#pragma once
#include "driver.hpp"
#include "handles.hpp"

namespace photon {
constexpr unsigned max_inputs = 509;

class Buffer final {
public:
  CUdeviceptr ptr = 0;
  const photon_id count;
  bool initialized = false;

  explicit Buffer(photon_id n);
  Buffer(const Buffer &) = delete;
  ~Buffer();
  size_t bytes() const { return count * sizeof(double); }
  void upload(const char *data, photon_id length);
  void download(char *data, photon_id length) const;
  void release();
  void disown() { ptr = 0; }
};

class Module final {
  CUmodule handle = nullptr;

public:
  CUfunction kernel = nullptr;
  unsigned arity = 0;
  unsigned threads = 0;
  Module(const std::string &ptx, const photon_device &device);
  Module(const Module &) = delete;
  ~Module();
  void unload();
  void disown() { handle = nullptr; }
};

class Context final {
public:
  photon_device device{};
  CUcontext handle = nullptr;
  Handles<Buffer> buffers;
  Handles<Module> modules;
  Handles<std::string> programs;

  explicit Context(int ordinal);
  Context(const Context &) = delete;
  ~Context();
  void close();
  std::string compile(const char *source) const;
};
} // namespace photon
