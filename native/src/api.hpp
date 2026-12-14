#pragma once
#include "photon.hpp"

#include <stdexcept>
#include <string>

namespace photon {
struct Error final : std::runtime_error {
  photon_status status;
  Error(photon_status status, const std::string &message)
      : std::runtime_error(message), status(status) {}
};

inline void require(bool valid, const char *message) {
  if (!valid)
    throw Error(PHOTON_INVALID_ARGUMENT, message);
}
} // namespace photon
