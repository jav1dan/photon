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
  photon_id compact(const Module &module) const;
  photon_id reduce(const Module &module) const;
};
photon_id reduce(Context &context, const Module &module, Buffer &input);
photon_id scan(Context &context, const Module &module, Buffer &input);
photon_id histogram(Context &context, const Module &module, Buffer &input,
                    photon_id bins);
photon_id sort(Context &context, const Module &module, Buffer &input);
photon_id argsort(Context &context, const Module &module, Buffer &input);
photon_id matmul(Context &context, const Module &module, Buffer &a, Buffer &b,
                 photon_id m, photon_id n, photon_id k);
photon_id transpose(Context &context, const Module &module, Buffer &input,
                    photon_id rows, photon_id columns);
} // namespace photon
