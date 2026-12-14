#include "compiler.hpp"
#include "api.hpp"
#include <nvrtc.h>
#include <stdexcept>

namespace {
void check(nvrtcResult result) {
  if (result != NVRTC_SUCCESS)
    throw photon::Error(PHOTON_COMPILATION_ERROR, nvrtcGetErrorString(result));
}
struct Program {
  nvrtcProgram handle = nullptr;
  ~Program() {
    if (handle)
      nvrtcDestroyProgram(&handle);
  }
};
} // namespace

std::string compile_ptx(const char *source, int major, int minor) {
  Program program;
  check(nvrtcCreateProgram(&program.handle, source, "kernel.cu", 0, nullptr,
                           nullptr));
  auto arch = "--gpu-architecture=compute_" + std::to_string(major) +
              std::to_string(minor);
  // PHoton owns the PTX cache. NVRTC's own cache can initialize the CUDA
  // driver even when compiling for an explicit target without a device.
  int nvrtc_major, nvrtc_minor;
  check(nvrtcVersion(&nvrtc_major, &nvrtc_minor));
  const bool supports_no_cache =
      nvrtc_major > 12 || (nvrtc_major == 12 && nvrtc_minor >= 9);
  const char *options[] = {arch.c_str(), "--fmad=false", "--no-cache"};
  auto status =
      nvrtcCompileProgram(program.handle, supports_no_cache ? 3 : 2, options);
  size_t size = 0;
  if (status != NVRTC_SUCCESS) {
    check(nvrtcGetProgramLogSize(program.handle, &size));
    std::string log(size, '\0');
    check(nvrtcGetProgramLog(program.handle, log.data()));
    throw photon::Error(PHOTON_COMPILATION_ERROR,
                        std::string(nvrtcGetErrorString(status)) + " " + log);
  }
  check(nvrtcGetPTXSize(program.handle, &size));
  std::string ptx(size, '\0');
  check(nvrtcGetPTX(program.handle, ptx.data()));
  return ptx;
}
