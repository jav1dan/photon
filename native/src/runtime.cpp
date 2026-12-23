#include <vector>
#include "compiler.hpp"
#include "launch.hpp"
#include <cstdint>
#include <nvrtc.h>

namespace {
using namespace photon;
thread_local std::string error;
thread_local const char *fallback = nullptr;
thread_local Handles<Context> contexts;

// Context tokens preserve the original opaque pointer ABI. A token is
// only a registry key. Never dereference memory supplied by a caller.
static_assert(sizeof(uintptr_t) == sizeof(photon_id));
photon_id key(photon_context *ctx) { return reinterpret_cast<uintptr_t>(ctx); }

int fail(photon_status status, const char *message) noexcept {
  try {
    error = message;
  } catch (...) {
    fallback = "Failed to allocate diagnostic";
  }
  return status;
}

template <class F> int guarded(F action) noexcept {
  fallback = nullptr;
  error.clear();
  try {
    action();
    return PHOTON_OK;
  } catch (const Error &e) {
    return fail(e.status, e.what());
  } catch (const std::bad_alloc &) {
    return fail(PHOTON_OUT_OF_MEMORY, "Host allocation failed");
  } catch (const std::exception &e) {
    return fail(PHOTON_INTERNAL_ERROR, e.what());
  } catch (...) {
    return fail(PHOTON_INTERNAL_ERROR, "Unknown native failure");
  }
}

template <class F> int active(photon_context *token, F action) noexcept {
  return guarded([&] {
    auto &ctx = contexts.get(key(token));
    Current current(ctx.handle);
    action(ctx);
  });
}

void output(photon_id *out) {
  require(out, "Missing output handle");
  *out = 0;
}
} // namespace

int photon_abi_version() { return 5; }
const char *photon_last_error() { return fallback ? fallback : error.c_str(); }

int photon_device_count(int *out) {
  return guarded([&] {
    require(out, "Missing device count");
    *out = 0;
    auto status = driver().init(0);
    if (status == CUDA_ERROR_NO_DEVICE)
      return;
    check(status);
    check(driver().device_count(out));
  });
}

int photon_device_info(int ordinal, photon_device *out) {
  return guarded([&] {
    require(out, "Missing device information");
    photon_device info{};
    describe(ordinal, info);
    *out = info;
  });
}

int photon_context_create(photon_context **out) {
  return photon_context_create_on(0, out);
}

int photon_context_create_on(int ordinal, photon_context **out) {
  return photon_context_create_typed(ordinal, 8, out);
}

int photon_context_create_typed(int ordinal, unsigned width,
                                photon_context **out) {
  return guarded([&] {
    require(out, "Missing context output");
    *out = nullptr;
    auto id = contexts.store(std::make_unique<Context>(ordinal, width));
    *out = reinterpret_cast<photon_context *>(static_cast<uintptr_t>(id));
  });
}

int photon_context_destroy(photon_context *ctx) {
  return guarded([&] { contexts.take(key(ctx))->close(); });
}

int photon_free_memory(photon_context *token, photon_id *bytes) {
  return active(token, [&](Context &ctx) {
    output(bytes);
    size_t available, total;
    check(driver().memory_info(&available, &total));
    // Pooled blocks belong to this context and are reusable on demand.
    *bytes = available + ctx.pool.bytes();
  });
}

int photon_trim(photon_context *token) {
  return active(token, [](Context &ctx) { ctx.pool.trim(); });
}

int photon_synchronize(photon_context *ctx) {
  return active(ctx, [](Context &context) { context.settle(); });
}

int photon_defer(photon_context *ctx, int enabled) {
  return active(ctx, [&](Context &context) {
    if (enabled) {
      context.deferred = true;
      return;
    }
    // Leaving deferred mode reports what the queue failed on.
    context.deferred = false;
    context.settle();
  });
}

int photon_nvrtc_version(int *major, int *minor) {
  return guarded([&] {
    require(major && minor, "Missing NVRTC version outputs");
    auto status = nvrtcVersion(major, minor);
    if (status != NVRTC_SUCCESS)
      throw Error(PHOTON_COMPILATION_ERROR, nvrtcGetErrorString(status));
  });
}

const char *photon_compile_target(const char *source, int major, int minor) {
  static thread_local std::string text;
  auto status = guarded([&] {
    require(source && *source, "Missing CUDA source");
    require(major > 0 && minor >= 0 && minor <= 9,
            "Invalid compute capability");
    text = compile_ptx(source, major, minor);
  });
  return status == PHOTON_OK ? text.c_str() : nullptr;
}

int photon_reduction_load(photon_context *token, const char *ptx,
                          photon_id *module) {
  return active(token, [&](Context &ctx) {
    output(module);
    require(ptx && *ptx, "Missing reduction PTX");
    auto entry = ctx.width == 4 ? "photon_reduce_f32" : "photon_reduce";
    std::string text(ptx);
    require(text.find(".version ") != std::string::npos &&
                text.find(std::string(".entry ") + entry + "(") !=
                    std::string::npos,
            "Expected reduction PTX");
    *module = ctx.modules.store(
        std::make_unique<Module>(text, ctx.device, entry, "",
                                 Module::Kind::Reduction));
  });
}

int photon_reduce(photon_context *token, photon_id module, photon_id input,
                  photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = reduce(ctx, ctx.modules.get(module), ctx.buffers.get(input));
  });
}

int photon_scan(photon_context *token, photon_id module, photon_id input,
                photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = scan(ctx, ctx.modules.get(module), ctx.buffers.get(input));
  });
}

int photon_histogram(photon_context *token, photon_id module, photon_id input,
                     photon_id bins, photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = histogram(ctx, ctx.modules.get(module), ctx.buffers.get(input),
                     bins);
  });
}

int photon_sort(photon_context *token, photon_id module, photon_id input,
                photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = sort(ctx, ctx.modules.get(module), ctx.buffers.get(input));
  });
}

int photon_argsort(photon_context *token, photon_id module, photon_id input,
                   photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = argsort(ctx, ctx.modules.get(module), ctx.buffers.get(input));
  });
}

int photon_matmul(photon_context *token, photon_id module, photon_id a,
                  photon_id b, photon_id m, photon_id n, photon_id k,
                  photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = matmul(ctx, ctx.modules.get(module), ctx.buffers.get(a),
                  ctx.buffers.get(b), m, n, k);
  });
}

int photon_transpose(photon_context *token, photon_id module, photon_id input,
                     photon_id rows, photon_id columns, photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = transpose(ctx, ctx.modules.get(module), ctx.buffers.get(input),
                     rows, columns);
  });
}

namespace {
// Builtin compaction has an empty layout. Fused filters use the same
// argument layout rules as maps, with photon_filter entry names. A table
// slot 't' passes a buffer address and the next slot its length.
void check_layout(const std::string &kinds) {
  bool tables = true;
  for (size_t i = 0; i < kinds.size(); ++i)
    if (kinds[i] == 't' && (i + 1 == kinds.size() || kinds[i + 1] != 's'))
      tables = false;
  require(kinds.empty() ||
              (kinds.size() <= max_inputs && tables &&
               kinds.find_first_not_of("bst") == std::string::npos &&
               kinds.find('b') != std::string::npos &&
               kinds.find('s') != std::string::npos),
          "Invalid argument layout");
}

photon_id load_compaction(Context &ctx, const char *ptx, std::string entry,
                          const std::string &kinds) {
  require(ptx && *ptx, "Missing compaction PTX");
  std::string text(ptx);
  for (auto name : {entry, entry + "_scan", entry + "_scatter"})
    require(text.find(".entry " + name + "(") != std::string::npos,
            "Expected compaction PTX");
  require(text.find(".version ") != std::string::npos,
          "Expected compaction PTX");
  return ctx.modules.store(std::make_unique<Module>(
      text, ctx.device, entry.c_str(), kinds, Module::Kind::Compaction));
}

photon_id compacted(Context &ctx, photon_id module, const photon_id *ids,
                    unsigned arity, photon_id *count) {
  auto &kernel = ctx.modules.get(module);
  auto out = Invocation(ctx, ids, arity, kernel.layout).compact(kernel);
  *count = ctx.buffers.get(out).count;
  return out;
}
} // namespace

int photon_compaction_load(photon_context *token, const char *ptx,
                           photon_id *module) {
  return active(token, [&](Context &ctx) {
    output(module);
    *module = load_compaction(
        ctx, ptx, ctx.width == 4 ? "photon_compact_f32" : "photon_compact", "");
  });
}

int photon_compact(photon_context *token, photon_id module, photon_id values,
                   photon_id mask, photon_id *out, photon_id *count) {
  return active(token, [&](Context &ctx) {
    output(out);
    output(count);
    const photon_id ids[] = {values, mask};
    *out = compacted(ctx, module, ids, 2, count);
  });
}

int photon_filter_load(photon_context *token, const char *ptx,
                       const char *layout, photon_id *module) {
  return active(token, [&](Context &ctx) {
    output(module);
    require(layout, "Missing argument layout");
    std::string kinds(layout);
    check_layout(kinds);
    require(kinds.empty() || kinds[0] == 'b', "Expected a value buffer first");
    std::string entry = ctx.width == 4 ? "photon_filter_f32" : "photon_filter";
    if (!kinds.empty())
      entry += "_" + kinds;
    *module = load_compaction(ctx, ptx, entry, kinds);
  });
}

int photon_filter(photon_context *token, photon_id module,
                  const photon_id *inputs, unsigned arity, photon_id *out,
                  photon_id *count) {
  return active(token, [&](Context &ctx) {
    output(out);
    output(count);
    require(inputs && arity && arity <= max_inputs, "Invalid CUDA input count");
    *out = compacted(ctx, module, inputs, arity, count);
  });
}

int photon_map_reduce_load(photon_context *token, const char *ptx,
                           const char *layout, photon_id *module) {
  return active(token, [&](Context &ctx) {
    output(module);
    require(ptx && *ptx, "Missing map-reduction PTX");
    require(layout, "Missing argument layout");
    std::string kinds(layout);
    check_layout(kinds);
    std::string entry =
        ctx.width == 4 ? "photon_map_reduce_f32" : "photon_map_reduce";
    if (!kinds.empty())
      entry += "_" + kinds;
    std::string text(ptx);
    for (auto name : {entry, entry + "_fold"})
      require(text.find(".entry " + name + "(") != std::string::npos,
              "Expected map-reduction PTX");
    require(text.find(".version ") != std::string::npos,
            "Expected map-reduction PTX");
    *module = ctx.modules.store(std::make_unique<Module>(
        text, ctx.device, entry.c_str(), kinds, Module::Kind::MapReduction));
  });
}

int photon_map_reduce(photon_context *token, photon_id module,
                      const photon_id *inputs, unsigned arity, photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    require(inputs && arity && arity <= max_inputs, "Invalid CUDA input count");
    auto &kernel = ctx.modules.get(module);
    *out = Invocation(ctx, inputs, arity, kernel.layout).reduce(kernel);
  });
}

int photon_module_load_ptx(photon_context *token, const char *ptx,
                           photon_id *module) {
  return photon_module_load_layout(token, ptx, "", module);
}

namespace {
photon_id load_map(Context &ctx, const char *ptx, const char *layout,
                   unsigned width) {
  require(ptx && *ptx, "Missing PTX");
  require(layout, "Missing argument layout");
  require(width == 1 || width == 4 || width == 8, "Invalid element width");
  std::string kinds(layout);
  check_layout(kinds);
  std::string entry(Context::entry(width));
  if (!kinds.empty())
    entry += "_" + kinds;
  std::string text(ptx);
  require(text.find(".version ") != std::string::npos &&
              text.find(std::string(".entry ") + entry + "(") !=
                  std::string::npos,
          "Expected PHoton PTX text");
  auto module =
      std::make_unique<Module>(text, ctx.device, entry.c_str(), kinds);
  module->width = width;
  return ctx.modules.store(std::move(module));
}
} // namespace

int photon_module_load_entry(photon_context *token, const char *ptx,
                             const char *entry, const char *layout, int kind,
                             unsigned width, photon_id *module) {
  return active(token, [&](Context &ctx) {
    output(module);
    require(ptx && *ptx, "Missing PTX");
    require(entry && *entry, "Missing entry name");
    require(layout, "Missing argument layout");
    require(width == 1 || width == 4 || width == 8, "Invalid element width");
    require(kind >= PHOTON_MODULE_MAP && kind <= PHOTON_MODULE_ARGSORT,
            "Invalid module kind");
    std::string kinds(layout);
    check_layout(kinds);
    require((kind != PHOTON_MODULE_REDUCTION && kind < PHOTON_MODULE_SCAN) ||
                kinds.empty(),
            "Reductions and block operations take no argument layout");
    std::string name(entry);
    std::vector<std::string> names{name};
    if (kind == PHOTON_MODULE_COMPACTION)
      names.insert(names.end(), {name + "_scan", name + "_scatter"});
    if (kind == PHOTON_MODULE_MAP_REDUCTION)
      names.push_back(name + "_fold");
    if (kind == PHOTON_MODULE_SCAN)
      names.insert(names.end(), {name + "_acc", name + "_add"});
    if (kind == PHOTON_MODULE_SORT || kind == PHOTON_MODULE_ARGSORT)
      names.insert(names.end(), {name + "_scatter", name + "_counts_acc",
                                 name + "_counts_add"});
    std::string text(ptx);
    require(text.find(".version ") != std::string::npos, "Expected PTX text");
    for (const auto &each : names)
      require(text.find(".entry " + each + "(") != std::string::npos,
              "Missing PTX entry");
    static const Module::Kind modules[] = {
        Module::Kind::Map,          Module::Kind::Reduction,
        Module::Kind::Compaction,   Module::Kind::MapReduction,
        Module::Kind::Scan,         Module::Kind::Histogram,
        Module::Kind::Sort,         Module::Kind::Matmul,
        Module::Kind::Transpose,    Module::Kind::ArgSort};
    auto loaded = std::make_unique<Module>(text, ctx.device, name.c_str(),
                                           kinds, modules[kind]);
    loaded->width = width;
    *module = ctx.modules.store(std::move(loaded));
  });
}

int photon_module_load_layout(photon_context *token, const char *ptx,
                              const char *layout, photon_id *module) {
  return active(token, [&](Context &ctx) {
    output(module);
    *module = load_map(ctx, ptx, layout, ctx.width);
  });
}

int photon_map_load(photon_context *token, const char *ptx, const char *layout,
                    unsigned width, photon_id *module) {
  return active(token, [&](Context &ctx) {
    output(module);
    *module = load_map(ctx, ptx, layout, width);
  });
}

int photon_compile(photon_context *token, const char *source, photon_id *code) {
  return guarded([&] {
    output(code);
    auto &ctx = contexts.get(key(token));
    *code =
        ctx.programs.store(std::make_unique<std::string>(ctx.compile(source)));
  });
}

int photon_compiled_code_free(photon_context *token, photon_id code) {
  return guarded([&] { contexts.get(key(token)).programs.erase(code); });
}

int photon_module_load(photon_context *token, photon_id code,
                       photon_id *module) {
  return active(token, [&](Context &ctx) {
    output(module);
    *module = ctx.modules.store(std::make_unique<Module>(
        ctx.programs.get(code), ctx.device, ctx.entry()));
  });
}

int photon_module_unload(photon_context *token, photon_id module) {
  return active(token, [&](Context &ctx) {
    ctx.modules.get(module).unload();
    ctx.modules.erase(module);
  });
}

int photon_buffer_alloc(photon_context *token, photon_id count,
                        photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = ctx.buffers.store(std::make_unique<Buffer>(count, ctx.width, &ctx.pool));
  });
}

int photon_buffer_zeros(photon_context *token, photon_id count,
                        photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    auto buffer = std::make_unique<Buffer>(count, ctx.width, &ctx.pool);
    if (count)
      check(driver().clear_bytes(buffer->ptr, 0, buffer->bytes()));
    buffer->initialized = true;
    *out = ctx.buffers.store(std::move(buffer));
  });
}

int photon_buffer_zeros_typed(photon_context *token, photon_id count,
                              unsigned width, photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    require(width == 1 || width == 4 || width == 8, "Invalid element width");
    auto buffer = std::make_unique<Buffer>(count, width, &ctx.pool);
    if (count)
      check(driver().clear_bytes(buffer->ptr, 0, buffer->bytes()));
    buffer->initialized = true;
    *out = ctx.buffers.store(std::move(buffer));
  });
}

int photon_upload_typed(photon_context *token, const char *bytes,
                        photon_id count, unsigned width, photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    require(width == 1 || width == 4 || width == 8, "Invalid element width");
    require(bytes || !count, "Missing input data");
    auto buffer = std::make_unique<Buffer>(count, width, &ctx.pool);
    buffer->upload(bytes, count);
    *out = ctx.buffers.store(std::move(buffer));
  });
}

int photon_buffer_upload(photon_context *token, photon_id buffer,
                         const char *bytes, photon_id count) {
  return active(token, [&](Context &ctx) {
    ctx.buffers.get(buffer).upload(bytes, count);
  });
}

int photon_buffer_download(photon_context *token, photon_id buffer, char *bytes,
                           photon_id count) {
  return active(token, [&](Context &ctx) {
    ctx.buffers.get(buffer).download(bytes, count);
    // The copy waited for the queue; report a failure it holds.
    if (ctx.deferred)
      ctx.settle();
  });
}

int photon_buffer_free(photon_context *token, photon_id buffer) {
  return active(token, [&](Context &ctx) {
    ctx.buffers.get(buffer).release();
    ctx.buffers.erase(buffer);
  });
}

int photon_upload(photon_context *token, const char *bytes, photon_id count,
                  photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    require(bytes || !count, "Missing input data");
    auto buffer = std::make_unique<Buffer>(count, ctx.width, &ctx.pool);
    buffer->upload(bytes, count);
    *out = ctx.buffers.store(std::move(buffer));
  });
}

int photon_download(photon_context *ctx, photon_id id, char *bytes,
                    photon_id count) {
  return photon_buffer_download(ctx, id, bytes, count);
}

int photon_release(photon_context *ctx, photon_id id) {
  return photon_buffer_free(ctx, id);
}

int photon_kernel_launch(photon_context *token, photon_id module,
                         const photon_id *inputs, unsigned arity,
                         photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    auto &kernel = ctx.modules.get(module);
    *out = Invocation(ctx, inputs, arity, kernel.layout).run(kernel);
  });
}

int photon_kernel_profile(photon_context *token, photon_id module,
                          const photon_id *inputs, unsigned arity,
                          photon_id *out, float *milliseconds) {
  return active(token, [&](Context &ctx) {
    output(out);
    require(milliseconds, "Missing timing output");
    *milliseconds = 0;
    auto &kernel = ctx.modules.get(module);
    *out =
        Invocation(ctx, inputs, arity, kernel.layout).run(kernel, milliseconds);
  });
}

int photon_map(photon_context *token, const char *source,
               const photon_id *inputs, unsigned arity, photon_id *out) {
  return active(token, [&](Context &ctx) {
    output(out);
    *out = Invocation(ctx, inputs, arity).map(source);
  });
}
