# Limitations

- Target Linux x86-64 and single-threaded PHP CLI. Use trusted unchanged
  source files. This compiler provides no sandbox for untrusted PHP.
- Each map returns one value per index from equal-length input buffers.
  CUDA accepts at most 509 inputs. Maps cannot read other indices.
  Reductions support floating-point sum, minimum and maximum on CUDA and
  the CPU. The CPU backend evaluates map-reduce through a temporary map
  result.
  Filter and compaction keep values in input order. CUDA filters evaluate
  the predicate twice per element. Backends without a fused filter, such
  as the CPU, build a temporary mask.
  Loops are bounded at compile time to 10,000 iterations.
- CUDA launches wait for their kernels outside `Runtime::batch()`. One
  stream per context orders all work; there are no user-visible streams
  or events. The CPU backend requires explicit
  selection. Hardware availability, driver compatibility and a secure
  writable cache path are required for CUDA execution.
- A context keeps loaded modules until teardown. Long-running processes
  compiling many distinct functions should plan for retained memory.
- A CUDA context pools released device buffers for reuse by buffers of the
  same byte size. It retains up to a quarter of device memory and 64
  blocks, oldest evicted first. A failed allocation empties the pool and
  retries. `freeMemory()` counts pooled bytes as free. Other processes do
  not see them as free until `CudaBackend::trim()` or teardown.
- Transfer and conversion costs can dominate small kernels. Benchmark
  representative sizes before choosing a backend. Keep intermediate
  results on the device where possible.
