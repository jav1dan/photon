#pragma once
#include "driver.hpp"
#include "handles.hpp"
#include <list>

namespace photon {
constexpr unsigned max_inputs = 509;

// Device allocations freed by a context's buffers, kept for reuse by later
// buffers of exactly the same size. cuMemAlloc and cuMemFree of large
// buffers cost milliseconds, and repeated maps allocate the same sizes.
// The pool retains at most `limit` bytes and 64 blocks, evicting the oldest
// first. An out-of-memory allocation empties the pool and retries.
class Pool final {
  std::list<std::pair<size_t, CUdeviceptr>> blocks; // newest first
  size_t retained = 0;

public:
  size_t limit = 0;
  static constexpr size_t max_blocks = 64;

  Pool() = default;
  Pool(const Pool &) = delete;
  ~Pool() { trim(); }
  CUdeviceptr take(size_t bytes);
  void give(CUdeviceptr ptr, size_t bytes) noexcept;
  void trim() noexcept;
  void disown() noexcept;
  size_t bytes() const { return retained; }
};

class Buffer final {
  Pool *pool;


public:
  CUdeviceptr ptr = 0;
  const photon_id count;
  const unsigned width;
  bool initialized = false;

  Buffer(photon_id n, unsigned width, Pool *pool = nullptr);
  Buffer(const Buffer &) = delete;
  ~Buffer();
  size_t bytes() const { return count * width; }
  void upload(const char *data, photon_id length);
  void download(char *data, photon_id length) const;
  void release();
  void disown() { ptr = 0; }
};

class Module final {
  CUmodule handle = nullptr;

public:
  // Maps launch one generated entry. Reductions, compactions and fused
  // map-reductions run generated kernels that require 256-thread blocks.
  enum class Kind {
    Map,
    Reduction,
    Compaction,
    MapReduction,
    Scan,
    Histogram,
    Sort,
    Matmul,
    Transpose,
    ArgSort
  };
  CUfunction kernel = nullptr;
  // Compaction only: block offset scan and stable scatter entries. Sorts
  // use scatter for their stable scatter entry.
  CUfunction scan = nullptr;
  CUfunction scatter = nullptr;
  // Fused map-reduction: plain reduction of the partial results. Scans
  // and sorts: the accumulator scan level.
  CUfunction fold = nullptr;
  // Scans and sorts: combine later tiles with the totals before them.
  CUfunction add = nullptr;
  const std::string layout;
  const Kind kind;
  unsigned arity = 0;
  unsigned threads = 0;
  // Element width of outputs and reduction passes; zero selects the
  // context width.
  unsigned width = 0;
  unsigned output_width(unsigned fallback) const {
    return width ? width : fallback;
  }
  Module(const std::string &ptx, const photon_device &device, const char *entry,
         const std::string &layout = "", Kind kind = Kind::Map);
  Module(const Module &) = delete;
  ~Module();
  void unload();
  void disown() { handle = nullptr; }
};

const char *failure_message(int failure);

class Context final {
public:
  photon_device device{};
  CUcontext handle = nullptr;
  // Declared before the handle tables so buffers return to it first.
  Pool pool;
  Handles<Buffer> buffers;
  Handles<Module> modules;
  Handles<std::string> programs;
  // Grow-only device workspace for map status and compaction offsets.
  // Allocating a small buffer right after freeing a large one can cost a
  // millisecond.
  std::unique_ptr<Buffer> scratch;
  CUdeviceptr workspace(photon_id count);

  // Deferred mode queues launches without waiting for them. Every
  // operation runs on the legacy default stream, so launches, copies and
  // reused pool blocks stay in issue order. Kernels report failures into
  // one sticky status word that settle() reads at downloads and
  // synchronization, instead of a word cleared and read per launch.
  bool deferred = false;
  std::unique_ptr<Buffer> sticky;
  // The status word for the next launch, cleared unless deferred.
  CUdeviceptr status();
  // Wait for the queue unless deferred, then raise a failure it reported.
  void finish(CUdeviceptr status);
  // Wait for the queue and raise the first failure the sticky word holds.
  void settle();

  const unsigned width;
  // The name encodes the output width: integer kernels share it.
  static const char *entry(unsigned width) {
    return width == 1 ? "photon_map_u8"
           : width == 4 ? "photon_map_f32"
                        : "photon_map";
  }
  const char *entry() const { return entry(width); }
  Context(int ordinal, unsigned width);
  Context(const Context &) = delete;
  ~Context();
  void close();
  std::string compile(const char *source) const;
};
} // namespace photon
