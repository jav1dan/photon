# Limitations

- Target Linux x86-64 and single-threaded PHP CLI. Use trusted unchanged
  source files. This compiler provides no sandbox for untrusted PHP.
- Each map returns one value per index from equal-length input buffers.
  CUDA accepts at most 509 argument slots; a lookup table takes two. A
  kernel reads other indices only through `#[Table]` parameters, which are
  read-only, and writes only its own result.
- Loops have literal bounds, at most 10,000 iterations each and 1,000,000
  for the innermost body of nested loops. Kernels cannot use while loops,
  recursion, objects, references or arrays other than tables.
- Int `+`, `-` and `*` compile only when the range analysis proves that
  they stay within 64 bits. Use the wrapping functions otherwise; see
  [integer kernels](011-integers.md).
- Float reductions and scans support sum, minimum and maximum and need
  buffers of the backend precision. Integer ones add the bitwise
  operations, and their sums wrap modulo 2^64. The CPU backend evaluates
  map-reduce through a temporary map result.
- Filter and compaction keep values in input order. CUDA filters evaluate
  the predicate twice per element. Backends without a fused filter, such
  as the CPU, build a temporary mask.
- Sorts are ascending and return the sorted values, without the permutation
  that would reorder other buffers. Scans are inclusive.
- `matmul()` takes two float matrices of one type. It uses no fused
  multiply-add, which halves the peak rate of the GPU. There are no
  reductions by row or column.
- `BigIntegers` widths are multiples of 64 bits up to 4096, and moduli are
  odd.
- CUDA and the CPU backend can differ by a few units in the last place in
  transcendental functions. For NaN and signed zeros, two-argument `min()`
  and `max()` depend on whether Xdebug is active, as in PHP itself; see
  [ADR 004](004-cuda.md).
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
