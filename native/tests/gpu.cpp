#include "check.hpp"
#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>

namespace {
int info_major = 0, info_minor = 0;
using Owner =
    std::unique_ptr<photon_context, decltype(&photon_context_destroy)>;

Owner create() {
  photon_context *ctx = nullptr;
  CHECK(photon_context_create_on(0, &ctx) == PHOTON_OK);
  CHECK(ctx && !*photon_last_error());
  return Owner(ctx, photon_context_destroy);
}

using Values = std::array<double, 3>;
void upload(photon_context *ctx, photon_id id, const Values &data) {
  CHECK(photon_buffer_upload(ctx, id,
                             reinterpret_cast<const char *>(data.data()),
                             data.size()) == PHOTON_OK);
}

void exercise(const std::string &source) {
  auto owner = create();
  auto other = create();
  auto ctx = owner.get();
  photon_id code = 0, module = 0, result = 0;
  for (const char *layout : {"ss", "bb", "bx", "bt", "tbs", "tsts", "btt"}) {
    CHECK(photon_module_load_layout(ctx, ".version 8.0\n.entry photon_map(",
                                    layout,
                                    &module) == PHOTON_INVALID_ARGUMENT);
    CHECK(!module);
  }
  CHECK(photon_compile(ctx, "invalid CUDA", &code) == PHOTON_COMPILATION_ERROR);
  CHECK(!code && std::string(photon_last_error()).find("kernel.cu") !=
                     std::string::npos);
  const char *wrong_shape =
      R"(extern "C" __global__ void photon_map(double *p) { p[0] = 1.0; })";
  CHECK(photon_compile(ctx, wrong_shape, &code) == PHOTON_OK);
  CHECK(photon_module_load(ctx, code, &module) == PHOTON_INVALID_ARGUMENT);
  CHECK(module == 0);
  CHECK(photon_compiled_code_free(ctx, code) == PHOTON_OK);
  CHECK(photon_compile(ctx, source.c_str(), &code) == PHOTON_OK);
  CHECK(photon_module_load(other.get(), code, &module) ==
        PHOTON_INVALID_HANDLE);
  CHECK(photon_module_load(ctx, code, &module) == PHOTON_OK);
  CHECK(photon_compiled_code_free(ctx, code) == PHOTON_OK);
  CHECK(photon_compiled_code_free(ctx, code) == PHOTON_INVALID_HANDLE);
  CHECK(photon_module_unload(other.get(), module) == PHOTON_INVALID_HANDLE);

  photon_id inputs[2]{};
  CHECK(photon_buffer_alloc(ctx, std::numeric_limits<photon_id>::max(),
                            &result) == PHOTON_INVALID_ARGUMENT);
  for (auto &input : inputs)
    CHECK(photon_buffer_alloc(ctx, 3, &input) == PHOTON_OK);
  Values output{1, 2, 3};
  auto bytes = reinterpret_cast<char *>(output.data());
  CHECK(photon_buffer_zeros(ctx, 3, &result) == PHOTON_OK);
  CHECK(photon_buffer_download(ctx, result, bytes, 3) == PHOTON_OK);
  CHECK(output == Values{});
  CHECK(photon_buffer_free(ctx, result) == PHOTON_OK);
  CHECK(photon_buffer_download(ctx, inputs[0], bytes, 3) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_kernel_launch(ctx, module, inputs, 2, &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_buffer_upload(ctx, inputs[0], bytes, 2) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_buffer_free(other.get(), inputs[0]) == PHOTON_INVALID_HANDLE);
  CHECK(photon_trim(ctx) == PHOTON_OK);
  CHECK(photon_trim(nullptr) == PHOTON_INVALID_HANDLE);
  CHECK(photon_buffer_free(ctx, module) == PHOTON_INVALID_HANDLE);
  upload(ctx, inputs[0], {3, 5, 8});
  upload(ctx, inputs[1], {4, 12, 15});
  CHECK(photon_kernel_launch(ctx, module, inputs, 1, &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_kernel_launch(ctx, module, inputs, 510, &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(!result);

  CHECK(photon_reduce(ctx, module, inputs[0], &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(!result);
  photon_id kept = 7;
  CHECK(photon_compact(ctx, module, inputs[0], inputs[1], &result, &kept) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(!result && !kept);
  kept = 7;
  CHECK(photon_filter(ctx, module, inputs, 2, &result, &kept) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(!result && !kept);
  CHECK(photon_filter_load(ctx, "not ptx", "sb", &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(!result);
  CHECK(photon_map_reduce(ctx, module, inputs, 2, &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_map_reduce(ctx, module, nullptr, 2, &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(!result);
  CHECK(photon_map_reduce_load(ctx, "not ptx", "", &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_map_reduce_load(ctx, "not ptx", "ss", &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_map_reduce_load(ctx, nullptr, "", &result) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(!result);
  const Values expected{5, 13, 17};
  for (int i = 0; i < 2; ++i) {
    float milliseconds = -1;
    CHECK(photon_kernel_profile(ctx, module, inputs, 2, &result,
                                &milliseconds) == PHOTON_OK);
    CHECK(milliseconds >= 0);
    CHECK(photon_synchronize(ctx) == PHOTON_OK);
    CHECK(photon_buffer_download(ctx, result, bytes, 3) == PHOTON_OK);
    CHECK(output == expected);
    CHECK(photon_buffer_free(ctx, result) == PHOTON_OK);
    CHECK(photon_buffer_free(ctx, result) == PHOTON_INVALID_HANDLE);
    std::swap(inputs[0], inputs[1]);
  }
  photon_id empty = 0;
  CHECK(photon_buffer_alloc(ctx, 0, &empty) == PHOTON_OK);
  photon_id pair[] = {empty, inputs[0]};
  CHECK(photon_kernel_launch(ctx, module, pair, 2, &result) ==
        PHOTON_INVALID_ARGUMENT);
  pair[1] = empty;
  CHECK(photon_kernel_launch(ctx, module, pair, 2, &result) == PHOTON_OK);
  CHECK(photon_buffer_download(ctx, result, nullptr, 0) == PHOTON_OK);
  CHECK(photon_module_unload(ctx, module) == PHOTON_OK);
  CHECK(photon_kernel_launch(ctx, module, inputs, 2, &result) ==
        PHOTON_INVALID_HANDLE);
  CHECK(photon_module_unload(ctx, module) == PHOTON_INVALID_HANDLE);

  photon_device device{};
  CHECK(photon_device_info(0, &device) == PHOTON_OK);
  const auto *ptx =
      photon_compile_target(source.c_str(), device.major, device.minor);
  CHECK(ptx);
  CHECK(photon_module_load_ptx(ctx, ptx, &module) == PHOTON_OK);
  CHECK(photon_kernel_launch(ctx, module, inputs, 2, &result) == PHOTON_OK);
  CHECK(photon_buffer_download(ctx, result, bytes, 3) == PHOTON_OK);
  CHECK(output == expected);
  CHECK(photon_module_unload(ctx, module) == PHOTON_OK);

  // Leave a program, a module and buffers for deterministic teardown.
  CHECK(photon_compile(ctx, source.c_str(), &code) == PHOTON_OK);
  CHECK(photon_module_load(ctx, code, &module) == PHOTON_OK);
  CHECK(photon_context_destroy(owner.release()) == PHOTON_OK);
  auto replacement = create();
  CHECK(photon_context_destroy(ctx) == PHOTON_INVALID_HANDLE);
  CHECK(photon_synchronize(ctx) == PHOTON_INVALID_HANDLE);
  CHECK(photon_synchronize(replacement.get()) == PHOTON_OK);
}

// Buffers carry their own element width, independent of the context width.
void widths(const std::string &source) {
  auto owner = create();
  auto ctx = owner.get();
  const unsigned char bytes[3] = {1, 2, 255};
  photon_id narrow = 0, zeros = 0, module = 0;
  CHECK(photon_upload_typed(ctx, reinterpret_cast<const char *>(bytes), 3, 1,
                            &narrow) == PHOTON_OK);
  unsigned char back[3] = {};
  CHECK(photon_buffer_download(ctx, narrow, reinterpret_cast<char *>(back),
                               3) == PHOTON_OK);
  CHECK(back[0] == 1 && back[1] == 2 && back[2] == 255);
  CHECK(photon_buffer_zeros_typed(ctx, 3, 2, &zeros) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_buffer_zeros_typed(ctx, 3, 4, &zeros) == PHOTON_OK);
  unsigned int words[3] = {7, 7, 7};
  CHECK(photon_buffer_download(ctx, zeros, reinterpret_cast<char *>(words),
                               3) == PHOTON_OK);
  CHECK(!words[0] && !words[1] && !words[2]);
  auto ptx = photon_compile_target(source.c_str(), info_major, info_minor);
  CHECK(ptx);
  std::string text(ptx);
  CHECK(photon_map_load(ctx, text.c_str(), "", 2, &module) ==
        PHOTON_INVALID_ARGUMENT);
  // The fixture's entry is photon_map, so only width 8 finds it.
  CHECK(photon_map_load(ctx, text.c_str(), "", 4, &module) ==
        PHOTON_INVALID_ARGUMENT);
  CHECK(photon_map_load(ctx, text.c_str(), "", 8, &module) == PHOTON_OK);
  CHECK(photon_release(ctx, narrow) == PHOTON_OK);
  CHECK(photon_release(ctx, zeros) == PHOTON_OK);
}
} // namespace

int main(int argc, char **argv) try {
  CHECK(argc == 2);
  std::ifstream file(argv[1]);
  CHECK(file.good());
  std::string source(std::istreambuf_iterator<char>(file), {});
  int count = 0;
  int status = photon_device_count(&count);
  if ((status == PHOTON_OK && count == 0) ||
      status == PHOTON_DRIVER_UNAVAILABLE) {
    std::cerr << "CUDA device unavailable: " << photon_last_error() << '\n';
    return 77;
  }
  CHECK(status == PHOTON_OK && count > 0);
  photon_device info{};
  CHECK(photon_device_info(0, &info) == PHOTON_OK);
  CHECK(info.name[0] && info.memory_bytes && info.major > 0 &&
        info.max_grid_x > 0);
  std::cout << info.name << " compute_" << info.major << info.minor << '\n';
  info_major = info.major;
  info_minor = info.minor;
  exercise(source);
  widths(source);
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
