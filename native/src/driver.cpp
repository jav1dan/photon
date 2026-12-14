#include "driver.hpp"

namespace photon {
const Driver &driver() {
  static const Driver api;
  return api;
}

void check(CUresult status) {
  if (status == CUDA_SUCCESS)
    return;
  const char *name = nullptr;
  driver().error_name(status, &name);
  throw Error(status == CUDA_ERROR_OUT_OF_MEMORY ? PHOTON_OUT_OF_MEMORY
                                                 : PHOTON_DRIVER_ERROR,
              name ? name : "CUDA driver failure");
}

CUdevice describe(int ordinal, photon_device &info) {
  require(ordinal >= 0, "Invalid device ordinal");
  const auto &api = driver();
  check(api.init(0));
  CUdevice device;
  check(api.device_get(&device, ordinal));
  size_t bytes;
  check(api.device_memory(&bytes, device));
  info.memory_bytes = bytes;
  check(api.device_name(info.name, sizeof info.name, device));
  check(api.version(&info.driver_version));
  check(api.attribute(&info.major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                      device));
  check(api.attribute(&info.minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                      device));
  check(api.attribute(&info.max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                      device));
  check(api.attribute(&info.max_threads_per_block,
                      CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device));
  return device;
}
} // namespace photon
