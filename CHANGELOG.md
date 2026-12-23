# Changelog

## Unreleased

### Added

- `Runtime::argsort()` returns the UInt32 input positions of the elements in
  sorted order, and `Runtime::gather()` reads a buffer at integer indexes, so
  one buffer can order others. Both run on CUDA and the CPU backend. The
  native library gains `photon_argsort` and the module kind
  `PHOTON_MODULE_ARGSORT`. The native ABI is version 5: rebuild
  `libphoton.so`.
- `photon build` compiles `libphoton.so` with CMake, and the environment
  variable `PHOTON_LIBRARY` loads it from another path than the package's
  `build/` directory. `photon doctor` prints the path, and errors about a
  missing or outdated library name the command.

### Compatibility

- `BlockBackend` implementations need `argsort()` and `gather()`.

## [0.4.0](https://github.com/jav1dan/photon/releases/tag/v0.4.0)

PHoton 0.4.0 adds matrices, batches, early returns, the ternary operator,
casts and calls of user functions in kernels. The native ABI is version 4:
rebuild `libphoton.so` from this checkout, because PHP refuses a version 3
library. Cache entries of 0.3.0 are not reused; `bin/photon cache:clear`
removes them.

### Added

- `Runtime::batch()` queues CUDA launches without waiting for each
  kernel, so chains of operations run back to back and PHP code overlaps
  with the GPU. Kernel failures surface at the next download,
  `synchronize()` or the end of the batch. Backends opt in with
  `DeferredBackend`; the native library gains `photon_defer`, and
  `photon_synchronize` reports deferred failures. Rebuild `libphoton.so`.
- `Photon\Memory\Matrix`, `Runtime::matrix()`, `matmul()` and
  `transpose()`. Products of Float32 or Float64 matrices run a tiled
  shared-memory kernel compiled by NVRTC and match the CPU backend bit for
  bit. The native library gains `photon_matmul`, `photon_transpose` and
  the module kinds `PHOTON_MODULE_MATMUL` and `PHOTON_MODULE_TRANSPOSE`.
- `Runtime::mapMatrix()` and the `#[Row]` and `#[Column]` parameter
  attributes. Index parameters receive the row and column of the element
  instead of an argument; in `map()`, `filter()` and `mapReduce()` the
  row is 0 and the column is the element index.
- Early returns. A kernel may return from branches and loops as long as
  every path ends with a return, so guard clauses such as
  `if ($x < 0.0) { return 0.0; }` compile. On CUDA a map stores its result
  and the thread exits.
- The ternary operator `$condition ? $a : $b` with a bool condition and
  operands of one type. Only the selected operand is evaluated, as in PHP.
  Constant-time kernels reject secret conditions.
- Kernels call user functions with float or int parameters, including
  other kernels and functions in other loaded files. CUDA emits them as
  inline device functions, and the range analysis and constant-time checks
  examine each call with the ranges and secrecy of its arguments.
  Recursion is rejected with PHT1012.
- The casts `(float)`, `(int)` and `(bool)` with PHP's results, including
  `(int)` of NaN, infinities and floats outside the int range.
- Nested for loops, with at most 1,000,000 iterations of the innermost body.
- The range analysis follows loops iteration by iteration within a budget
  of 20,000 body evaluations, so int counters and sums with a known bound
  compile instead of widening to the full int range.
- The range analysis narrows int variables by the comparisons in `if`,
  `elseif` and `?:` conditions, so a guard clause can prove that later
  arithmetic stays within 64 bits.

### Changed

- `Runtime::map()`, `mapReduce()` and `filter()` compile a kernel name once
  per runtime. Before, every call parsed and analyzed the source again,
  about 6 ms; a repeated map of 1,000 elements by name now takes 21 µs on
  an RTX 3060. `compile()` still returns a new kernel that the caller owns.

### Fixed

- Cache keys include the hash of the generated CUDA code, so a changed code
  generator no longer reuses PTX from an older version. Existing cache
  entries are not reused.
- An outdated `libphoton.so` now reports that it must be rebuilt. The native
  ABI is version 4, and PHP checks it before it binds the other functions.
- Two-argument `min()` and `max()` on CUDA and the Float32 CPU backend match
  PHP for NaN and signed zeros on PHP 8.5. PHoton chose the operand order by
  PHP version, but it depends on whether the process uses frameless calls,
  which Xdebug disables. Cache keys record the order, so affected kernels
  compile again.

### Compatibility

- The constructor of `Photon\Codegen\Cuda\Generator` takes `?bool $frameless`
  instead of `int $php`. Null, the default, follows the current process.
- Composer and source archives no longer contain the tests, the README images
  and the development configuration. Clone the repository to run the tests.

## [0.3.0](https://github.com/jav1dan/photon/releases/tag/v0.3.0)

PHoton 0.3.0 adds integer kernels, mixed element types, constant-time
checks, lookup tables, block algorithms and big integers. The native ABI is
version 3: rebuild `libphoton.so` from this checkout, because PHP refuses a
version 2 library. The compiler version in cache keys changed, so 0.2.0
cache entries are not reused.

### Added

- Kernels can call expm1, log1p, asin, acos, atan, atan2, sinh, cosh, tanh,
  asinh, acosh, atanh, round, fmod, fdiv, hypot, deg2rad, rad2deg, pi, min,
  max, is_nan, is_finite and is_infinite. On the RTX 3060, rounding, fmod,
  fdiv, the angle conversions, min, max and the predicates match PHP bit for
  bit. The other functions stay within a few units in the last place.
- `Runtime::mapReduce()` reduces kernel results. On CUDA, the first reduction
  pass evaluates the kernel, so no map result is stored, and the result is
  bit-identical to reducing the map output. On the RTX 3060 a Float64 dot
  product of 50 million elements takes 2.4 ms instead of 5.4 ms. A Float32
  `norm` takes 1.3 ms instead of 2.5 ms. Kernels that are bound by FP64
  arithmetic gain less: Float64 `norm` drops from 9.1 to 7.6 ms. The native
  library gains `photon_map_reduce_load` and `photon_map_reduce`. Rebuild
  `libphoton.so`.
- The CPU backend supports `reduce()` and `mapReduce()`. It adds in the order
  of the CUDA reduction, so Float64 sums match CUDA bit for bit and the CPU
  can serve as a reference.
- `BigIntegers`: fixed-width unsigned integers up to 4096 bits with
  wrapping `add`, `sub` and `mul`, and `modAdd`, `modSub`, `modMul` and
  `modPow` with an odd `Modulus`. CUDA kernels use Montgomery
  multiplication and a Montgomery ladder without data-dependent branches.
- `Runtime::scan()`, `histogram()` and `sort()`: inclusive scans with every
  reduction operation, integer histograms and a stable radix sort of every
  element type, as shared-memory block algorithms on CUDA and in the same
  order on the CPU backend. Backends opt in with `BlockBackend`.
- Lookup tables: an `array` parameter with `#[Table(type)]` is read as
  `$table[$index]` from a whole buffer of that element type and any length,
  with bounds checks on CUDA and the CPU backend. Constant-time kernels
  reject secret indexes. The native layout gains the `t` slot.
- `CpuBackend` accepts `FloatType::Float32`. It interprets kernels with
  single-precision rounding and matches CUDA Float32 results apart from
  NaN payloads and transcendental functions.
- Integer reductions, filters and compaction on every backend. `Reduction`
  gains `BitAnd`, `BitOr` and `BitXor`; integer sums wrap modulo 2^64 and
  reduce into a 64-bit buffer, and Min and Max order UInt64 unsigned.
  `compact()` and `filter()` keep values of any element type, with masks of
  any type. `photon_module_load_entry` loads any generated module with an
  explicit entry, kind and output width.
- Mixed element types. `upload()`, `uploadBinary()` and `allocate()` take an
  optional `FloatType` or `IntegerType`, so one map can read buffers of
  different types, and kernels may mix `int` and `float` parameters. Int
  results on float backends are Int64 and float results on integer
  backends Float64. CUDA compiles one module per combination of element
  types and matches the CPU backend bit for bit. `#[Output(Type::Case)]`
  chooses the element type of map results. Ints and floats compare with
  `==`, `!=`, `<`, `>`, `<=` and `>=` as in PHP. ABI 3 adds
  `photon_upload_typed`, `photon_buffer_zeros_typed` and `photon_map_load`.
  Rebuild `libphoton.so`.
- UInt8, UInt32 and UInt64 CUDA storage and transfers. UInt64 keeps the
  64-bit pattern of PHP ints, as `pack('P')` does.
  `photon_context_create_typed` accepts a width of 1.
- Integer kernels on integer backends, including the CPU backend through
  `new CpuBackend(IntegerType::UInt64)`. Kernels take int parameters and
  return int or bool, keep int locals, and use `&`, `|`, `^`, `~`, `<<`,
  `>>`, `%` and `intdiv()` with PHP semantics. A range analysis accepts
  int `+`, `-`, `*` and negation when they provably stay within 64 bits.
  `#[UInt8]`, `#[UInt16]`, `#[UInt32]`, `#[Int32]` and `#[Range(min, max)]`
  declare parameter ranges, which both backends check at run time. Wrapping functions in
  `Photon\u8`, `Photon\u32` and `Photon\u64` add, subtract, multiply,
  take high products, rotate and shift without overflowing to float.
  `Photon\mod` adds, subtracts, multiplies and exponentiates modulo any
  nonzero UInt64. CUDA results match the CPU backend bit for bit. Map
  arguments may be ints. CUDA status words report modulo by zero, negative
  shifts and `intdiv(PHP_INT_MIN, -1)` as well as division by zero.
- Constant-time kernels, marked by `#[Secret]` parameters or by
  `#[ConstantTime]` with `#[NotSecret]` parameters. The frontend rejects branches, short-circuit
  operators, division, float math functions, shift amounts and moduli that
  depend on secret parameters, and a taint analysis of the PTX rejects
  branches, memory accesses and divisions on secret data.
  `Photon\ct\select()` replaces branches. The guarantee covers the
  generated code, not the hardware, and the CPU backend makes none.
- `examples/crypto.php` computes modular exponentiations in a constant-time
  kernel and SplitMix64 random numbers, and checks them against the CPU.
- `examples/mandelbrot.php` renders the Mandelbrot set to a PNG file and
  estimates its area with a fused `mapReduce()`.

### Changed

- `IntegerType` is no longer a backed enum, because widths repeat across
  signed and unsigned cases. Use `IntegerType::width()` instead of `->value`.
  `FloatType::width()` returns the same width as `FloatType->value`.
- The native ABI is version 3. PHP refuses a version 2 library.
- `Reduction` has six cases. Code that iterates `Reduction::cases()` also
  sees `BitAnd`, `BitOr` and `BitXor`, which reject float buffers.
- `Backend` implementations take an optional element type in `upload()`,
  `uploadBinary()` and `allocate()`. Integer backends no longer reject
  float kernels: their float parameters read Float64 buffers by default.

## [0.2.0](https://github.com/jav1dan/photon/releases/tag/v0.2.0)

PHoton 0.2.0 adds single precision, scalar arguments, integer storage,
reductions and filters. The native ABI stays at version 2 and only gains
symbols. Rebuild `libphoton.so` from this checkout after upgrading. The
compiler version in cache keys changed, so 0.1.0 cache entries are not reused.

### Added

- Opt-in Float32 buffers and arithmetic for CUDA, and `benchmark --compare-precision`
  to compare Float32 with Float64.
- Scalar map arguments broadcast to every index on CUDA and the CPU backend.
- Signed Int32 and Int64 CUDA storage and transfers.
- `Runtime::reduce()` with Sum, Min and Max for Float32 and Float64 CUDA buffers.
- Kernels that return `bool`. Maps store their results as 1.0 or 0.0.
- `Runtime::filter()` with bool kernels and `Runtime::compact()` with masks,
  stable in input order, on CUDA and the CPU backend. CUDA fuses the
  predicate into compaction without building a mask.
- `CudaBackend::trim()` frees pooled device memory.

### Performance

- Released CUDA buffers stay in a per-context pool for reuse by buffers of
  the same size, up to a quarter of device memory.
- The map status word and compaction offsets live in a reused context
  workspace instead of fresh allocations.
- Downloads copy straight into the returned PHP string without a staging buffer.
- On the RTX 3060, one million Float64 `norm` pairs take 3.8 ms end to end,
  down from 6.8 ms in 0.1.0. See the README for the full sweep.

## [0.1.0](https://github.com/jav1dan/photon/releases/tag/v0.1.0)

PHoton compiles named PHP functions marked with `#[Kernel]` to CUDA C++
and PTX. Each GPU thread evaluates one element of a Float64 map.

- Inspect AST, typed IR, CUDA and PTX from the CLI without executing the file.
- Compile for the detected GPU or pass an explicit architecture to NVRTC.
- Upload binary vectors, reuse compiled kernels and keep intermediate
  results on the device across maps.
- Choose the CPU backend explicitly for validation on machines without CUDA.
- Compare six numerical workloads across PHP, JIT, scalar C++, OpenMP,
  handwritten CUDA and PHoton. The [benchmark protocol](docs/benchmark-methodology.md)
  defines each timing boundary.

The first target is Linux x86-64 with PHP CLI 8.4.1+, CUDA Toolkit 12.4+
and a compatible NVIDIA driver. Build the shared library from this checkout.
There is no prebuilt native binary. Read the [installation guide](docs/installation.md)
and [limitations](docs/limitations.md) before running kernels.
