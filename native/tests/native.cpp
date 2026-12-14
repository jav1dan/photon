#include "../src/compiler.hpp"
extern "C" {
#include "photon.h"
}
#include <iostream>
#include <iterator>
#include <stdexcept>

int main(int argc, char **argv) {
  if (photon_abi_version() != 2 || !photon_context_create(nullptr) ||
      !photon_map(nullptr, nullptr, nullptr, 0, nullptr) ||
      !photon_release(nullptr, 1) || !*photon_last_error())
    return 1;
  try {
    compile_ptx("invalid CUDA", 8, 6);
    return 1;
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()).find("kernel.cu") == std::string::npos)
      return 1;
  }
  if (argc > 1) {
    std::string source(std::istreambuf_iterator<char>(std::cin), {});
    auto ptx = compile_ptx(source.c_str(), 8, 6);
    if (ptx.find(".entry photon_map") == std::string::npos ||
        (argc > 2 && ptx.find(argv[2]) == std::string::npos))
      return 1;
    std::cout << ptx.c_str();
  }
}
