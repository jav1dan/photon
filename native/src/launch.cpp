#include "launch.hpp"
#include <algorithm>
#include <optional>
#include <vector>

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
unsigned input_count(CUfunction kernel, unsigned trailing) {
  const auto &api = driver();
  size_t slots = max_inputs + 4;
  if (api.parameter_count) {
    check(api.parameter_count(kernel, &slots));
    require(slots > trailing && slots <= max_inputs + 3,
            "Invalid kernel signature");
  }
  for (unsigned i = 0; i < slots; ++i) {
    size_t offset, size;
    auto result = api.parameter(kernel, i, &offset, &size);
    if (!api.parameter_count && result == CUDA_ERROR_INVALID_VALUE) {
      require(i > trailing, "Incomplete kernel signature");
      return i - trailing;
    }
    check(result);
    require(size == sizeof(photon_id) && offset == i * sizeof(photon_id),
            "Incompatible kernel parameter layout");
  }
  require(slots <= max_inputs + 3, "Too many kernel parameters");
  return static_cast<unsigned>(slots - trailing);
}
} // namespace

Module::Module(const std::string &ptx, const photon_device &device,
               const char *entry, const std::string &layout, bool reduction)
    : layout(layout), reduction(reduction) {
  const auto &api = driver();
  check(api.load(&handle, ptx.data(), 0, nullptr, nullptr));
  try {
    check(api.function(&kernel, handle, entry));
    arity = input_count(kernel, reduction ? 2 : 3);
    require(layout.empty() || layout.size() == arity, "Kernel layout mismatch");
    int limit;
    check(api.function_attribute(
        &limit, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, kernel));
    require(limit > 0 && device.max_threads_per_block > 0,
            "Invalid block size");
    threads = std::min({256, limit, device.max_threads_per_block});
    if (reduction)
      require(threads == 256 && arity == 1, "Invalid reduction configuration");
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
  require(!module.reduction, "Expected map module");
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

// The first pass covers the input with a fixed grid, so the combination
// order depends only on the length. A second single-block pass folds the
// partial results. Small inputs need one pass.
constexpr photon_id reduction_blocks = 1024;
constexpr photon_id single_block_items = 8;

photon_id reduce(Context &context, const Module &module, Buffer &input) {
  require(module.reduction, "Expected reduction module");
  require(input.initialized && input.count,
          "Expected initialized nonempty input");
  std::vector<std::unique_ptr<Buffer>> passes;
  auto count = input.count;
  auto source = input.ptr;
  do {
    auto blocks = count <= module.threads * single_block_items
                      ? photon_id{1}
                      : std::min((count + module.threads - 1) / module.threads,
                                 reduction_blocks);
    require(blocks <= static_cast<unsigned>(context.device.max_grid_x),
            "Reduction grid too large");
    auto &result = passes.emplace_back(
        std::make_unique<Buffer>(blocks, context.width));
    void *args[] = {&source, &result->ptr, &count};
    check(driver().launch(module.kernel, static_cast<unsigned>(blocks), 1, 1,
                          module.threads, 1, 1, 0, nullptr, args, nullptr));
    source = result->ptr;
    count = blocks;
  } while (count > 1);
  check(driver().sync());
  passes.back()->initialized = true;
  return context.buffers.store(std::move(passes.back()));
}
} // namespace photon
