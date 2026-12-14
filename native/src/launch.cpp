#include "launch.hpp"
#include <algorithm>
#include <optional>

namespace photon {
namespace {
struct Event final {
  CUevent handle{};
  Event() { check(driver().event_create(&handle, CU_EVENT_DEFAULT)); }
  Event(const Event &) = delete;
  ~Event() { driver().event_destroy(handle); }
  void record() const { check(driver().record(handle, nullptr)); }
};

struct Timer {
  Event start, stop;
};

// All generated parameters occupy one 64-bit slot. Query the actual
// function before passing an argument array to the driver.
unsigned input_count(CUfunction kernel) {
  const auto &api = driver();
  size_t slots = max_inputs + 4;
  if (api.parameter_count) {
    check(api.parameter_count(kernel, &slots));
    require(slots >= 4 && slots <= max_inputs + 3,
            "Invalid photon_map signature");
  }
  for (unsigned i = 0; i < slots; ++i) {
    size_t offset, size;
    auto result = api.parameter(kernel, i, &offset, &size);
    if (!api.parameter_count && result == CUDA_ERROR_INVALID_VALUE) {
      require(i >= 4, "Incomplete photon_map signature");
      return i - 3;
    }
    check(result);
    require(size == sizeof(photon_id) && offset == i * sizeof(photon_id),
            "Incompatible photon_map parameter layout");
  }
  require(slots <= max_inputs + 3, "Too many kernel parameters");
  return static_cast<unsigned>(slots - 3);
}
} // namespace

Module::Module(const std::string &ptx, const photon_device &device,
               const char *entry, const std::string &layout)
    : layout(layout) {
  const auto &api = driver();
  check(api.load(&handle, ptx.data(), 0, nullptr, nullptr));
  try {
    check(api.function(&kernel, handle, entry));
    arity = input_count(kernel);
    require(layout.empty() || layout.size() == arity, "Kernel layout mismatch");
    int limit;
    check(api.function_attribute(
        &limit, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, kernel));
    require(limit > 0 && device.max_threads_per_block > 0,
            "Invalid block size");
    threads = std::min({256, limit, device.max_threads_per_block});
  } catch (...) {
    api.unload(handle);
    throw;
  }
}

void Module::unload() {
  check(driver().unload(handle));
  handle = nullptr;
}

Module::~Module() {
  if (handle)
    driver().unload(handle);
}

Invocation::Invocation(Context &context, const photon_id *ids, unsigned arity,
                       const std::string &layout)
    : context(context), count(0) {
  require(ids && arity && arity <= max_inputs, "Invalid CUDA input count");
  require(layout.empty() || layout.size() == arity, "Argument layout mismatch");
  bool found = false;
  inputs.reserve(arity);
  for (unsigned i = 0; i < arity; ++i) {
    if (!layout.empty() && layout[i] == 's') {
      // cuLaunchKernel reads each argument synchronously through a void*.
      inputs.push_back(const_cast<photon_id *>(&ids[i]));
      continue;
    }
    auto &input = context.buffers.get(ids[i]);
    if (!found) {
      count = input.count;
      found = true;
    }
    require(input.initialized, "Uninitialized input buffer");
    require(input.count == count, "Input lengths differ");
    inputs.push_back(&input.ptr);
  }
  require(found, "Missing input buffer");
}

photon_id Invocation::map(const char *source) const {
  require(source && *source, "Missing CUDA source");
  if (!count)
    return context.buffers.store(std::make_unique<Buffer>(0, context.width));
  Module module(context.compile(source), context.device, context.entry());
  return run(module);
}

photon_id Invocation::run(const Module &module, float *milliseconds) const {
  require(inputs.size() == module.arity, "Kernel input count mismatch");
  auto blocks = (count + module.threads - 1) / module.threads;
  require(blocks <= static_cast<unsigned>(context.device.max_grid_x),
          "Grid too large");
  auto result = std::make_unique<Buffer>(count, context.width);
  if (count) {
    const auto &api = driver();
    Buffer status(1, sizeof(int));
    check(api.clear(status.ptr, 0, 1));
    auto length = count;
    auto args = inputs;
    args.insert(args.end(), {&result->ptr, &length, &status.ptr});
    std::optional<Timer> timer;
    if (milliseconds)
      timer.emplace().start.record();
    check(api.launch(module.kernel, static_cast<unsigned>(blocks), 1, 1,
                     module.threads, 1, 1, 0, nullptr, args.data(), nullptr));
    if (timer)
      timer->stop.record();
    check(api.sync());
    if (timer)
      check(api.elapsed(milliseconds, timer->start.handle, timer->stop.handle));
    int failure = 0;
    check(api.download(&failure, status.ptr, sizeof failure));
    if (failure)
      throw Error(PHOTON_EXECUTION_ERROR, "Division by zero in CUDA kernel");
    result->initialized = true;
  }
  return context.buffers.store(std::move(result));
}
} // namespace photon
