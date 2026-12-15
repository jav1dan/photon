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
               const char *entry, const std::string &layout, Kind kind)
    : layout(layout), kind(kind) {
  const auto &api = driver();
  check(api.load(&handle, ptx.data(), 0, nullptr, nullptr));
  try {
    check(api.function(&kernel, handle, entry));
    arity = input_count(kernel, kind == Kind::Reduction ? 2 : 3);
    require(layout.empty() || layout.size() == arity, "Kernel layout mismatch");
    int limit;
    check(api.function_attribute(
        &limit, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, kernel));
    require(limit > 0 && device.max_threads_per_block > 0,
            "Invalid block size");
    threads = std::min({256, limit, device.max_threads_per_block});
    if (kind != Kind::Map)
      require(threads == 256, "Expected 256-thread blocks");
    if (kind == Kind::Reduction)
      require(arity == 1, "Invalid reduction signature");
    if (kind == Kind::Compaction) {
      std::string name(entry);
      check(api.function(&scan, handle, (name + "_scan").c_str()));
      check(api.function(&scatter, handle, (name + "_scatter").c_str()));
      for (auto function : {scan, scatter}) {
        check(api.function_attribute(
            &limit, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function));
        require(limit >= 256, "Invalid compaction block size");
      }
    }
    if (kind == Kind::MapReduction) {
      check(api.function(&fold, handle, (std::string(entry) + "_fold").c_str()));
      check(api.function_attribute(
          &limit, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fold));
      require(limit >= 256, "Invalid reduction block size");
    }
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
    if (!layout.empty() && layout[i] == 't') {
      // Every index reads the whole table, so its length is free.
      require(input.initialized, "Uninitialized table buffer");
      inputs.push_back(&input.ptr);
      continue;
    }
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
    return context.buffers.store(std::make_unique<Buffer>(0, context.width, &context.pool));
  Module module(context.compile(source), context.device, context.entry());
  return run(module);
}

// Kernels report the first error class they hit through the status word.
static const char *failure_message(int failure) {
  switch (failure) {
  case 2:
    return "Modulo by zero in CUDA kernel";
  case 3:
    return "Bit shift by negative number in CUDA kernel";
  case 4:
    return "Division of PHP_INT_MIN by -1 is not an integer in CUDA kernel";
  case 5:
    return "Kernel argument outside its declared range in CUDA kernel";
  case 6:
    return "Table index outside the table in CUDA kernel";
  default:
    return "Division by zero in CUDA kernel";
  }
}

photon_id Invocation::run(const Module &module, float *milliseconds) const {
  require(module.kind == Module::Kind::Map, "Expected map module");
  require(inputs.size() == module.arity, "Kernel input count mismatch");
  auto blocks = (count + module.threads - 1) / module.threads;
  require(blocks <= static_cast<unsigned>(context.device.max_grid_x),
          "Grid too large");
  auto result = std::make_unique<Buffer>(
      count, module.output_width(context.width), &context.pool);
  if (count) {
    const auto &api = driver();
    // The status word lives in the context workspace: a fresh small
    // allocation after freeing a large buffer can cost a millisecond.
    auto status = context.workspace(1);
    check(api.clear(status, 0, 1));
    auto length = count;
    auto args = inputs;
    args.insert(args.end(), {&result->ptr, &length, &status});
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
    check(api.download(&failure, status, sizeof failure));
    if (failure)
      throw Error(PHOTON_EXECUTION_ERROR, failure_message(failure));
    result->initialized = true;
  }
  return context.buffers.store(std::move(result));
}

// The first pass covers the input with a fixed grid, so the combination
// order depends only on the length. A second single-block pass folds the
// partial results. Small inputs need one pass.
constexpr photon_id reduction_blocks = 1024;
constexpr photon_id single_block_items = 8;

namespace {
photon_id reduction_grid(const Context &context, photon_id count,
                         unsigned threads) {
  auto blocks = count <= threads * single_block_items
                    ? photon_id{1}
                    : std::min((count + threads - 1) / threads,
                               reduction_blocks);
  require(blocks <= static_cast<unsigned>(context.device.max_grid_x),
          "Reduction grid too large");
  return blocks;
}

using Passes = std::vector<std::unique_ptr<Buffer>>;

// Adds a pass buffer. Earlier passes stay allocated until the caller has
// synchronized, so the pool cannot hand them out while a kernel reads them.
CUdeviceptr pass(Context &context, Passes &passes, photon_id blocks,
                 unsigned width) {
  return passes
      .emplace_back(std::make_unique<Buffer>(blocks, width, &context.pool))
      ->ptr;
}

// Folds partial results with a plain reduction kernel until one remains.
void fold(Context &context, CUfunction kernel, unsigned threads,
          unsigned width, Passes &passes, CUdeviceptr source,
          photon_id count) {
  while (count > 1) {
    auto blocks = reduction_grid(context, count, threads);
    auto result = pass(context, passes, blocks, width);
    void *args[] = {&source, &result, &count};
    check(driver().launch(kernel, static_cast<unsigned>(blocks), 1, 1, threads,
                          1, 1, 0, nullptr, args, nullptr));
    source = result;
    count = blocks;
  }
}
} // namespace

photon_id reduce(Context &context, const Module &module, Buffer &input) {
  require(module.kind == Module::Kind::Reduction, "Expected reduction module");
  require(input.initialized && input.count,
          "Expected initialized nonempty input");
  Passes passes;
  auto count = input.count;
  auto source = input.ptr;
  auto width = module.output_width(context.width);
  auto blocks = reduction_grid(context, count, module.threads);
  auto result = pass(context, passes, blocks, width);
  void *args[] = {&source, &result, &count};
  check(driver().launch(module.kernel, static_cast<unsigned>(blocks), 1, 1,
                        module.threads, 1, 1, 0, nullptr, args, nullptr));
  fold(context, module.kernel, module.threads, width, passes, result, blocks);
  check(driver().sync());
  passes.back()->initialized = true;
  return context.buffers.store(std::move(passes.back()));
}

// The first pass uses the same grid as reduce, so a fused map-reduction
// combines values in the same order as reducing the map result.
photon_id Invocation::reduce(const Module &module) const {
  require(module.kind == Module::Kind::MapReduction,
          "Expected map-reduction module");
  require(inputs.size() == module.arity, "Kernel input count mismatch");
  require(count, "Expected nonempty input");
  const auto &api = driver();
  auto status = context.workspace(1);
  check(api.clear(status, 0, 1));
  Passes passes;
  auto width = module.output_width(context.width);
  auto blocks = reduction_grid(context, count, module.threads);
  auto result = pass(context, passes, blocks, width);
  auto length = count;
  auto args = inputs;
  args.insert(args.end(), {&result, &length, &status});
  check(api.launch(module.kernel, static_cast<unsigned>(blocks), 1, 1,
                   module.threads, 1, 1, 0, nullptr, args.data(), nullptr));
  fold(context, module.fold, module.threads, width, passes, result, blocks);
  check(api.sync());
  int failure = 0;
  check(api.download(&failure, status, sizeof failure));
  if (failure)
    throw Error(PHOTON_EXECUTION_ERROR, failure_message(failure));
  passes.back()->initialized = true;
  return context.buffers.store(std::move(passes.back()));
}

// Stable stream compaction. Each block owns a tile of 2,048 elements. The
// first kernel counts kept elements per tile and a single block turns the
// counts into exclusive offsets plus a total. The host reads the total and
// the status word to size the output exactly, then the scatter kernel writes
// kept elements in input order. Builtin compaction passes (values, mask).
// A fused filter passes the predicate inputs and may report a division by
// zero through the status word.
constexpr photon_id compaction_tile = 2048;

photon_id Invocation::compact(const Module &module) const {
  require(module.kind == Module::Kind::Compaction,
          "Expected compaction module");
  require(inputs.size() == module.arity, "Kernel input count mismatch");
  auto width = module.output_width(context.width);
  if (!count)
    return context.buffers.store(
        std::make_unique<Buffer>(0, width, &context.pool));
  auto blocks = (count + compaction_tile - 1) / compaction_tile;
  require(blocks <= static_cast<unsigned>(context.device.max_grid_x),
          "Compaction grid too large");
  // Offsets for each tile, then the total, then the status word.
  auto offsets = context.workspace(blocks + 2);
  auto status = offsets + (blocks + 1) * sizeof(photon_id);
  const auto &api = driver();
  check(api.clear(status, 0, sizeof(photon_id) / sizeof(unsigned int)));
  auto length = count;
  {
    auto args = inputs;
    args.insert(args.end(), {&offsets, &length, &status});
    check(api.launch(module.kernel, static_cast<unsigned>(blocks), 1, 1,
                     module.threads, 1, 1, 0, nullptr, args.data(), nullptr));
  }
  {
    void *args[] = {&offsets, &blocks};
    check(api.launch(module.scan, 1, 1, 1, module.threads, 1, 1, 0, nullptr,
                     args, nullptr));
  }
  photon_id tail[2] = {};
  check(api.download(tail, offsets + blocks * sizeof(photon_id), sizeof tail));
  if (static_cast<int>(tail[1]))
    throw Error(PHOTON_EXECUTION_ERROR,
                failure_message(static_cast<int>(tail[1])));
  auto total = tail[0];
  require(total <= count, "Invalid compaction count");
  auto result = std::make_unique<Buffer>(total, width, &context.pool);
  if (total) {
    auto args = inputs;
    args.insert(args.end(), {&offsets, &result->ptr, &length, &status});
    check(api.launch(module.scatter, static_cast<unsigned>(blocks), 1, 1,
                     module.threads, 1, 1, 0, nullptr, args.data(), nullptr));
    check(api.sync());
  }
  result->initialized = true;
  return context.buffers.store(std::move(result));
}
} // namespace photon
