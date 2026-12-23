#include "../src/api.hpp"
#include "../src/compiler.hpp"
#include "../src/handles.hpp"
#include "check.hpp"
#include <iostream>
#include <iterator>

namespace {
void test_abi() {
  CHECK(photon_abi_version() == 5);
  int major, minor;
  CHECK(photon_nvrtc_version(&major, &minor) == PHOTON_OK);
  CHECK(major > 0 && minor >= 0);
  CHECK(!photon_compile_target(nullptr, 8, 6));
  CHECK(!photon_compile_target("invalid CUDA", 8, 6));
  CHECK(std::string(photon_last_error()).find("kernel.cu") !=
        std::string::npos);
  photon_context *invalid = nullptr;
  CHECK(photon_context_create_typed(0, 3, &invalid) == PHOTON_INVALID_ARGUMENT);
  CHECK(!invalid);
  CHECK(photon_context_create(nullptr) == PHOTON_INVALID_ARGUMENT);
  CHECK(*photon_last_error());
  CHECK(photon_device_count(nullptr) == PHOTON_INVALID_ARGUMENT);
  photon_device device{};
  CHECK(photon_device_info(-1, &device) == PHOTON_INVALID_ARGUMENT);
  CHECK(photon_device_info(0, nullptr) == PHOTON_INVALID_ARGUMENT);
  photon_context *ctx = nullptr;
  CHECK(photon_context_create_on(-1, &ctx) == PHOTON_INVALID_ARGUMENT);
  CHECK(!ctx);
  CHECK(photon_context_destroy(ctx) == PHOTON_INVALID_HANDLE);
  CHECK(photon_synchronize(ctx) == PHOTON_INVALID_HANDLE);
  photon_id id = 0;
  CHECK(photon_compile(ctx, "invalid", &id) == PHOTON_INVALID_HANDLE);
  CHECK(photon_compiled_code_free(ctx, id) == PHOTON_INVALID_HANDLE);
  CHECK(photon_module_load(ctx, id, &id) == PHOTON_INVALID_HANDLE);
  CHECK(photon_module_unload(ctx, id) == PHOTON_INVALID_HANDLE);
  CHECK(photon_kernel_launch(ctx, id, &id, 1, &id) == PHOTON_INVALID_HANDLE);
  CHECK(photon_buffer_zeros(ctx, 1, &id) == PHOTON_INVALID_HANDLE);
  CHECK(photon_buffer_alloc(ctx, 1, &id) == PHOTON_INVALID_HANDLE);
  CHECK(photon_buffer_upload(ctx, id, nullptr, 1) == PHOTON_INVALID_HANDLE);
  CHECK(photon_buffer_download(ctx, id, nullptr, 1) == PHOTON_INVALID_HANDLE);
  CHECK(photon_buffer_free(ctx, id) == PHOTON_INVALID_HANDLE);
  CHECK(photon_map(ctx, nullptr, nullptr, 0, nullptr) == PHOTON_INVALID_HANDLE);
  CHECK(photon_release(ctx, id) == PHOTON_INVALID_HANDLE);
  CHECK(*photon_last_error());
}

void test_handles() {
  photon::Handles<std::string> first, second;
  const auto id = first.store(std::make_unique<std::string>("ptx"));
  const auto other = second.store(std::make_unique<std::string>("other"));
  CHECK(other != id);
  CHECK(first.get(id) == "ptx");
  first.erase(id);
  for (auto invalid : {id, other, photon_id{0}}) {
    try {
      first.get(invalid);
      CHECK(false);
    } catch (const photon::Error &error) {
      CHECK(error.status == PHOTON_INVALID_HANDLE);
    }
  }
}

void test_nvrtc_log() {
  try {
    compile_ptx("invalid CUDA", 8, 6);
    CHECK(false);
  } catch (const photon::Error &error) {
    CHECK(error.status == PHOTON_COMPILATION_ERROR);
    CHECK(std::string(error.what()).find("kernel.cu") != std::string::npos);
  }
}
} // namespace

int main(int argc, char **argv) try {
  if (argc == 1) {
    test_abi();
    test_handles();
    test_nvrtc_log();
  } else {
    std::string source(std::istreambuf_iterator<char>(std::cin), {});
    auto data = photon_compile_target(source.c_str(), 8, 6);
    CHECK(data);
    std::string ptx(data);
    CHECK(ptx.find(".entry photon_map") != std::string::npos);
    CHECK(argc < 3 || ptx.find(argv[2]) != std::string::npos);
    std::cout << ptx.c_str();
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
