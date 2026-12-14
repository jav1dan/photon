#pragma once
#include "context.hpp"
#include <vector>

namespace photon {
// Input addresses remain valid while the context owns the underlying buffers.
class Invocation final {
  Context &context;
  std::vector<void *> inputs;
  photon_id count;

public:
  Invocation(Context &context, const photon_id *ids, unsigned arity,
             const std::string &layout = "");
  photon_id run(const Module &module, float *milliseconds = nullptr) const;
  photon_id map(const char *source) const;
};
photon_id reduce(Context &context, const Module &module, Buffer &input);
photon_id compact(Context &context, const Module &module, Buffer &values,
                  Buffer &mask);
} // namespace photon
