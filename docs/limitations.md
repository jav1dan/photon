# Limitations

- Target Linux x86-64 and single-threaded PHP CLI. Use trusted unchanged
  source files. This compiler provides no sandbox for untrusted PHP.
- Each map returns one Float64 per index from equal-length input buffers.
  CUDA accepts at most 509 inputs. There are no reductions or cross-index
  reads. Loops are bounded at compile time to 10,000 iterations.
- CUDA execution is synchronous. The CPU backend requires explicit
  selection. Hardware availability, driver compatibility and a secure
  writable cache path are required for CUDA execution.
- A context keeps loaded modules until teardown. Long-running processes
  compiling many distinct functions should plan for retained memory.
- Transfer and conversion costs can dominate small kernels. Benchmark
  representative sizes before choosing a backend. Keep intermediate
  results on the device where possible.
