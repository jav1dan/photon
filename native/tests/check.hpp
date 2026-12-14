#pragma once

#include "photon.hpp"
#include <stdexcept>
#include <string>

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(#condition) + ": " +                \
                               photon_last_error());                           \
  } while (false)
