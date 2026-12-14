# PHoton

[![CI](https://github.com/jav1dan/photon/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jav1dan/photon/actions/workflows/ci.yml)
[MIT license](LICENSE) · [Installation](docs/installation.md) · [Supported PHP](docs/supported-php.md) · [Benchmarks](#benchmarks)

PHoton compiles a typed PHP function into a CUDA kernel and runs it on an
NVIDIA GPU. Write the calculation for one element, then use `map()` to apply
it to every index of one or more equal-length buffers. Float64 is the default.

**[v0.1.0](https://github.com/jav1dan/photon/releases/tag/v0.1.0)** is available from source. The CUDA backend targets Linux x86-64. You can inspect generated
code and run the explicit CPU backend without a GPU.

## Quick start

### Inspect a kernel without CUDA

Start with PHP CLI 8.4.1+ and Composer 2.

```sh
git clone https://github.com/jav1dan/photon.git
cd photon
composer install
php examples/cpu.php
bin/photon inspect examples/norm.php calculate --cuda
```

The [CPU example](examples/cpu.php) prints two arrays containing 5, 13 and 17.
The inspector reads the PHP file without executing it. You can also request
`--ast` or `--ir` to see how the compiler represents the function.

### Run on an NVIDIA GPU

Install a compatible NVIDIA driver, CUDA Toolkit 12.4+ with NVRTC, CMake
3.19+, a C++17 compiler and the PHP FFI and POSIX extensions. Run these
commands from the checkout.

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
php -d ffi.enable=1 bin/photon doctor
php -d ffi.enable=1 examples/norm.php
```

If CMake cannot locate the toolkit, add `-DCUDAToolkit_ROOT=/opt/cuda` or
your installation path to the configure command. If FFI is installed as an
unloaded module, add `-d extension=ffi` before `-d ffi.enable=1`.

`doctor` checks the native library, NVRTC and driver, then runs an addition
on device 0 and verifies the result. The norm example should return
`[5.0, 13.0, 17.0]`. See [installation](docs/installation.md) for using
PHoton as a dependency in another application.

## From PHP to CUDA

[examples/norm.php](examples/norm.php) calculates the length of each pair
of coordinates. Keep the function in a file so the compiler can read it.

```php
<?php

declare(strict_types=1);

use Photon\Attributes\Kernel;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

#[Kernel]
function calculate(float $x, float $y): float
{
    return sqrt($x * $x + $y * $y);
}

$runtime = new Runtime(new CudaBackend());
$x = $runtime->upload([3.0, 5.0, 8.0]);
$y = $runtime->upload([4.0, 12.0, 15.0]);
print_r($runtime->map('calculate', $x, $y)->toArray());
```

The compiler parses the function, checks types and control flow, then
lowers it to [typed IR](docs/ir.md). The [generated CUDA](tests/Fixtures/norm.cu)
assigns one index to each thread and guards the last partial block.

```cpp
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v0 = input0[i];
    double v1 = input1[i];
    out[i] = sqrt(((v0 * v0) + (v1 * v1)));
```

NVRTC compiles the CUDA source to PTX. The driver loads the module into
the selected context. PHoton reports CUDA errors to the caller and never
switches to CPU execution automatically.

### Reuse kernels and buffers

For repeated calls, compile once and pass the resulting handle to `map()`.
An output buffer can feed another kernel on the same backend. In this
example only the final result returns to PHP.

```php
$kernel = $runtime->compile('calculate');
$xy = $runtime->map($kernel, $x, $y);
$z = $runtime->upload([12.0, 0.0, 0.0]);
$xyz = $runtime->map($kernel, $xy, $z);
print_r($xyz->toArray()); // [13.0, 13.0, 17.0]
$kernel->release();
```

Use `uploadBinary()` and `toBinary()` for packed little-endian data.
Call `release()` to free a buffer early. The [runtime guide](docs/006-php-runtime.md)
explains handle ownership and cleanup. Unreleased: CUDA keeps released
buffers in a per-context pool, so a loop of same-size maps skips
`cuMemAlloc`. Call `CudaBackend::trim()` to return pooled memory to the
driver. See [limitations](docs/limitations.md).

### Scalar broadcasting (unreleased)

Rebuild the native library before running [scale.php](examples/scale.php).
A scalar can appear at any input position. Each thread receives the same
value. At least one buffer must supply the length and all buffers must
have equal lengths. An empty buffer produces an empty result.

```php
#[Kernel]
function scale(float $x, float $factor): float
{
    return $x * $factor;
}

$x = $runtime->upload([1.0, 2.0, 3.0]);
$result = $runtime->map('scale', $x, 2.5);
print_r($result->toArray()); // [2.5, 5.0, 7.5]
```

Changing the factor reuses the same CUDA specialization. Moving a scalar
to a different argument position selects a different specialization.

### Float32 on CUDA (unreleased)

Rebuild the native library from the current checkout. With the same
PHP function shown above, select precision once per backend.

```php
$single = new Runtime(new CudaBackend(type: \Photon\Memory\FloatType::Float32));
$x = $single->upload([3.0, 5.0]);
$y = $single->uploadBinary(pack('g*', 4.0, 12.0));
$out = $single->map('calculate', $x, $y);
print_r($out->toArray()); // [5.0, 13.0]
echo $out->sizeInBytes(); // 8
```

Float32 uses four bytes per element and rounds inputs and arithmetic to
single precision. Use format `g*` for Float32 and `e*` for Float64.
Raw bytes carry no type tag. Keep all inputs and compiled kernels on
the same backend. CLI inspection and default benchmarks use Float64.

### CUDA reductions (unreleased)

Rebuild the native library and run [reduce.php](examples/reduce.php).
Use `Reduction::Sum`, `Reduction::Min` or `Reduction::Max` with Float32 or
Float64. The single result stays on the GPU until you download it.

```php
$values = $runtime->upload([3.0, -2.0, 7.0, 4.0]);
$total = $runtime->reduce(\Photon\Runtime\Reduction::Sum, $values);
echo $total->toArray()[0]; // 12
```

An empty sum returns zero. Minimum and maximum require a nonempty input.
See [reduction semantics](docs/009-reduce.md) for rounding and NaN behavior.

### Filter and compaction (unreleased)

Rebuild the native library and run [filter.php](examples/filter.php).
A kernel that returns `bool` is a predicate. `filter()` passes each value
first, followed by any scalars or equal-length buffers. It keeps the
values for which the predicate returns true, in input order.

```php
#[Kernel]
function between(float $x, float $low, float $high): bool
{
    return $x >= $low && $x <= $high;
}

$values = $runtime->upload([3.0, -2.0, 7.0, 4.0]);
print_r($runtime->filter('between', $values, 0.0, 5.0)->toArray()); // [3.0, 4.0]
```

`map()` on a predicate returns 1.0 or 0.0 per index. `compact($values, $mask)`
keeps values whose mask element is nonzero, and NaN counts as nonzero.
Both run on CUDA in either precision and on the CPU backend. On CUDA,
`filter()` evaluates the predicate inside the compaction kernels and
writes no mask. The result length is known only after the GPU counts the
kept elements. See [compaction](docs/010-filter.md).

### Signed integer buffers (unreleased)

Use a dedicated CUDA backend to store and transfer signed integers.

```php
$ints = new Runtime(new CudaBackend(type: \Photon\Memory\IntegerType::Int32));
$buffer = $ints->upload([-2147483648, 0, 2147483647]);
echo $buffer->sizeInBytes(); // 12
$copy = $ints->uploadBinary($buffer->toBinary());
print_r($copy->toArray());
```

Select `IntegerType::Int64` for the full 64-bit PHP integer range.
Both formats support zero allocation, upload, download and release.
Integer backends reject kernel compilation and mapping. See the
[storage contract](docs/type-system.md#signed-integer-storage).

### Language and execution limits

- Use trusted, unchanged source files in a single-threaded CLI process.
  Mark a named function with `#[Kernel]` and use required `float` parameters
  and one final `float` or `bool` return.
- Kernels support arithmetic, [eleven math functions](docs/002-frontend.md#checked-subset),
  local variables, branches and non-nested `for` loops of up to 10,000 iterations.
- Each map produces one result per index. CUDA supports up to 509 inputs.
  Cross-index reads inside a map are outside the [supported subset](docs/limitations.md).

## CLI and cache

Use `bin/photon` in the checkout or `vendor/bin/photon` in a consuming project.

```sh
php -d ffi.enable=1 bin/photon devices
php -d ffi.enable=1 bin/photon compile examples/norm.php calculate
php -d ffi.enable=1 bin/photon inspect examples/norm.php calculate --ptx --arch=compute_86
bin/photon cache:clear
```

Compilation defaults to the architecture of device 0. Pass an explicit
target such as `--arch=compute_86` to compile or inspect PTX with NVRTC
without a GPU. Neither command launches the kernel.

PHoton caches CUDA and PTX in `~/.cache/photon`. To override it, set
`PHOTON_CACHE_DIR` to a trusted absolute directory without symlinks.
Clearing the [disk cache](docs/007-cache-cli.md) leaves loaded modules
in running processes intact.

## Benchmarks

For **one million coordinate pairs**, the median time for `norm` was
**6.788 ms with PHoton** and **62.208 ms with plain PHP**. At 1,000 pairs,
plain PHP was faster. Transfer costs matter most for small, simple maps.

The next two tables come from the same 20-repetition sweep on an Intel Core
i7-13700 and GeForce RTX 3060 (12 GB, compute 8.6), Linux x86-64, PHP
8.5.13 and NVRTC 13.5. GPU totals include both transfers and exclude
compilation. PHP includes binary unpacking and packing. C++ uses
preallocated double vectors.

### Speedup over plain PHP

Each value divides median PHP time by median PHoton time. Values below
1× favor PHP. The highest ratio in this sweep, **58.18×**, was for 32 iterative
square-root updates on 100,000 elements.

| Workload | 1,000 | 10,000 | 100,000 | 1,000,000 | 10,000,000 |
|---|---:|---:|---:|---:|---:|
| add | 0.58× | 4.55× | 15.65× | 7.92× | 7.67× |
| multiply | 0.61× | 4.82× | 17.30× | 6.31× | 8.46× |
| norm | 0.62× | 5.27× | 17.71× | 9.16× | 9.06× |
| polynomial | 1.29× | 5.39× | 17.85× | 8.36× | 10.02× |
| trig | 0.80× | 5.99× | 17.85× | 10.36× | 9.58× |
| iterate | 4.25× | 27.43× | 58.18× | 42.32× | 41.01× |

### Median time for one million elements (ms)

| Workload | PHP | PHP JIT | C++ | OpenMP (4) | Handwritten CUDA | PHoton |
|---|---:|---:|---:|---:|---:|---:|
| add | 53.119 | 41.715 | 1.237 | 0.547 | 1.723 | 6.705 |
| multiply | 59.193 | 48.674 | 1.335 | 1.157 | 2.265 | 9.385 |
| norm | 62.208 | 44.694 | 1.435 | 0.885 | 1.840 | 6.788 |
| polynomial | 63.552 | 46.601 | 1.480 | 0.607 | 2.040 | 7.598 |
| trig | 73.190 | 58.513 | 8.128 | 4.131 | 2.392 | 7.064 |
| iterate | 445.622 | 340.807 | 87.315 | 22.560 | 5.665 | 10.530 |

### Float32 and Float64 on the RTX 3060 (unreleased)

A separate run with reusable download buffers measured one million elements
per workload over 20 repetitions. Median times include upload and download.
Float32 transfers 12 MB per workload and Float64 transfers 24 MB. The PHP
baseline uses double precision. Use Float32 only where its rounding and
range are acceptable.

| Workload | Float64 (ms) | Float32 (ms) | Float32 vs Float64 | Float32 vs PHP |
|---|---:|---:|---:|---:|
| add | 4.183 | 2.076 | 2.01× | 24.90× |
| multiply | 4.278 | 2.076 | 2.06× | 25.96× |
| norm | 4.302 | 1.995 | 2.16× | 29.75× |
| polynomial | 4.204 | 2.094 | 2.01× | 28.27× |
| trig | 4.616 | 2.091 | 2.21× | 33.14× |
| iterate | 8.381 | 2.155 | 3.89× | 196.72× |

### Reproduce the sweep

Add `--compare-precision` to include a CUDA `photon_f32` row alongside
the default Float64 `photon` row. See the [comparison protocol](docs/benchmark-methodology.md#precision-comparison).

Enable OpenMP and the optional benchmark executable. PHP JIT requires
OPcache with JIT support.

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DPHOTON_BENCHMARKS=ON
cmake --build build -j4
OMP_NUM_THREADS=4 XDEBUG_MODE=off php -d ffi.enable=1 -d memory_limit=1G \
    bin/photon benchmark --repeat=20 > benchmark.json
```

For a short run, replace `--repeat=20` with `--case=norm --size=10000 --repeat=3`.
Use `--cpu` for the four CPU baselines. The CLI writes JSON when the run
finishes. See the [measurement protocol](docs/benchmark-methodology.md)
for p95, CUDA Events, cold and warm compilation, and the optional 100M run.

## Verification

[GitHub Actions](https://github.com/jav1dan/photon/actions/runs/49251310225)
verified Composer installation, CPU tests, static analysis and coding
standards on Ubuntu with PHP 8.4 and 8.5. GPU checks run separately on a
trusted NVIDIA runner. The [RTX 3060 validation](docs/007-cache-cli.md#offline-compilation-and-the-nvrtc-cache)
passed 18 CTest cases and 143 PHPUnit tests with 560 assertions.

```sh
# PHP checks without CUDA
composer test
composer analyse
composer style

# Full checks after building with PHOTON_BENCHMARKS=ON
ctest --test-dir build --output-on-failure
php -d ffi.enable=1 vendor/bin/phpunit --display-skipped --fail-on-skipped
```

For toolkit-only checks use `ctest --test-dir build -LE gpu`. See
[native verification](docs/native-runtime.md) for sanitizer commands.

## Roadmap and contributing

The v0.2 roadmap includes integer buffers, scalar broadcasting,
reductions, filtering and more math functions. See the
[changelog](CHANGELOG.md) for the release scope.

[Architecture](docs/architecture.md) · [Type system](docs/type-system.md) ·
[Backend development](docs/backend-development.md) · [Contributing](CONTRIBUTING.md)
