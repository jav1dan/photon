# PHoton

[![CI](https://github.com/jav1dan/photon/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jav1dan/photon/actions/workflows/ci.yml)
[MIT license](LICENSE) · [Installation](docs/installation.md) · [Supported PHP](docs/supported-php.md) · [Benchmarks](#benchmarks)

PHoton compiles a typed PHP function into a CUDA kernel and runs it on an
NVIDIA GPU. Write the calculation for one element, then use `map()` to apply
it to every index of one or more equal-length buffers. Float64 is the default.

**[v0.4.0](https://github.com/jav1dan/photon/releases/tag/v0.4.0)** is available from source. It adds matrices,
batches, argsort and gather, early returns, the ternary operator, casts and
calls of your own functions in kernels. The CUDA backend targets Linux x86-64. You can inspect
generated code and run the explicit CPU backend without a GPU.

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
bin/photon build
php -d ffi.enable=1 bin/photon doctor
php -d ffi.enable=1 examples/norm.php
```

`build` compiles `build/libphoton.so` with CMake. If CMake cannot locate
the toolkit, add `--cuda=/opt/cuda` or your installation path. If FFI is installed as an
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

A runtime compiles a kernel name on its first use and reuses the result,
so repeated `map('name', ...)` calls cost about 20 µs on CUDA. `compile()`
returns a handle of your own, which you may release.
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

Wrap a chain of operations in `$runtime->batch(fn (Runtime $r) => ...)`
to queue the launches without waiting for each kernel. Kernel failures
then surface at the next download or when the batch ends; see
[batches](docs/006-php-runtime.md#batches).

Use `uploadBinary()` and `toBinary()` for packed little-endian data.
Call `release()` to free a buffer early. The [runtime guide](docs/006-php-runtime.md)
explains handle ownership and cleanup. CUDA keeps released
buffers in a per-context pool, so a loop of same-size maps skips
`cuMemAlloc`. Call `CudaBackend::trim()` to return pooled memory to the
driver. See [limitations](docs/limitations.md).

Large downloads spend most of their time on page faults in PHP's
allocator, not on the GPU copy. Run PHP with `USE_ZEND_ALLOC_HUGE_PAGES=1`
to use transparent huge pages for big strings. On the RTX 3060 this cut
a one-million-element Float64 download from about 2.6 ms to 1.4 ms. The
setting applies to the whole process. See [synchronous downloads](docs/006-php-runtime.md#synchronous-downloads).

### Scalar broadcasting

Run [scale.php](examples/scale.php). A scalar can appear at any input
position. Each thread receives the same value. At least one buffer must supply the length and all buffers must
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

### Float32 on CUDA

With the same PHP function shown above, select precision once per backend.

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

`new CpuBackend(FloatType::Float32)` computes the same results without a
GPU. It interprets the kernel and rounds every float value and operation
to single precision, and adds Float32 sums in the CUDA order. Arithmetic,
sqrt, conversions, comparisons, rounding functions, min, max and
reductions match CUDA bit for bit apart from NaN payloads. Transcendental
functions such as sin, exp and pow may differ by a few units in the last
place, because CUDA's single-precision versions are not correctly rounded.
The interpreter runs about ten times slower than the Float64 CPU backend.

### Reductions

Run [reduce.php](examples/reduce.php).
Use `Reduction::Sum`, `Reduction::Min` or `Reduction::Max` with Float32 or
Float64 on CUDA, or with the CPU backend. On CUDA the single result stays on
the GPU until you download it. The CPU backend adds in the CUDA order, so
Float64 results match CUDA bit for bit.

```php
$values = $runtime->upload([3.0, -2.0, 7.0, 4.0]);
$total = $runtime->reduce(\Photon\Runtime\Reduction::Sum, $values);
echo $total->toArray()[0]; // 12
```

`mapReduce()` reduces the results of a kernel without storing them, as in
this dot product. A bool kernel contributes 1.0 or 0.0, so `Sum` counts
matches.

```php
#[Kernel]
function product(float $x, float $y): float
{
    return $x * $y;
}

$dot = $runtime->mapReduce(\Photon\Runtime\Reduction::Sum, 'product', $x, $y);
```

An empty sum returns zero. Minimum and maximum require a nonempty input.
See [reduction semantics](docs/009-reduce.md) for rounding and NaN behavior.

Integer buffers of any type reduce too, on every backend, with
`Reduction::BitAnd`, `BitOr` and `BitXor` in addition. Sums wrap modulo
2^64, Min and Max follow the element type, so UInt64 orders unsigned, and
the result is a 64-bit buffer: Int64 for Int32 and Int64 inputs, UInt64
otherwise. A kernel with an int result reduces its map output the same way.
On the RTX 3060 a UInt32 sum of 50 million elements takes 0.67 ms.

### Filter and compaction

Run [filter.php](examples/filter.php).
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

`map()` on a predicate returns 1 or 0 per index in the output type.
`compact($values, $mask)` keeps values whose mask element is nonzero, and
NaN counts as nonzero. Values and masks may have any element types, and
the result keeps the value type. Both run on CUDA and on the CPU backend. On CUDA,
`filter()` evaluates the predicate inside the compaction kernels and
writes no mask. The result length is known only after the GPU counts the
kept elements. See [compaction](docs/010-filter.md).

### Scans, histograms and sorts

```php
use Photon\Runtime\Reduction;

$running = $runtime->scan(Reduction::Sum, $values);   // inclusive prefix sums
$counts = $runtime->histogram($bytes, 256);           // Int64 count per value
$sorted = $runtime->sort($values);                    // ascending, stable
$order = $runtime->argsort($prices);                  // UInt32 positions in sorted order
$byPrice = $runtime->gather($quantities, $order);     // quantities ordered by price
```

`scan()` takes the operations and buffers that `reduce()` takes: element k
combines elements 0 to k, integers as 64-bit values with wrapping sums.
`histogram()` counts the values of an integer buffer into one Int64
counter per value from 0 to `$bins - 1` and rejects other values.
`sort()` sorts every element type ascending, keeps equal elements in
input order and orders floats -NaN < -INF < -0.0 < +0.0 < INF < NaN.
`argsort()` returns the positions of that order, and `gather()` reads any
buffer at integer positions. On CUDA they run block algorithms in shared memory, and the CPU backend
repeats the CUDA order, so float scans match bit for bit. On an RTX 3060,
50 million elements take 7.9 ms to scan and 27 ms to sort as UInt32, 61 ms
to sort as Float64, and 0.9 ms to count into 256 bins. See
[block algorithms](docs/013-blocks.md).

### Matrices

```php
$a = $runtime->matrix([[1.0, 2.0], [3.0, 4.0]]);
$product = $runtime->matmul($a, $a);      // [[7.0, 10.0], [15.0, 22.0]]
$flipped = $runtime->transpose($product);
```

A `Matrix` is a row-major buffer with its dimensions. `matmul()` multiplies
float matrices with a tiled shared-memory kernel, without cuBLAS: each
element adds its products in order with separately rounded steps, so the
CPU backend returns the same bits. On an RTX 3060 two 4096 x 4096 Float32
matrices multiply in 50 ms (2.8 TFLOP/s). `mapMatrix()` applies a kernel
to each element, and int parameters marked `#[Row]` or `#[Column]` receive
the position of the element instead of an argument; in `map()` the column
is the element index. See [matrices](docs/015-matrices.md).

### Big integers

`BigIntegers` computes with unsigned integers of a fixed width, a multiple
of 64 bits up to 4096, for RSA, Diffie-Hellman and elliptic-curve fields.

```php
use Photon\Runtime\BigIntegers;

$big = new BigIntegers($runtime, 2048);
$n = $big->modulus($publicModulus);                // odd, prepared once
$signatures = $big->upload($hexOrDecimalStrings);  // one integer each
$messages = $big->modPow($signatures, $big->upload([65537]), $n);
print_r($big->toHex($messages));
```

Operations run element by element; an operand with one integer applies to
every element. `add`, `sub` and `mul` wrap modulo 2^bits. `modAdd`,
`modSub`, `modMul` and `modPow` require operands below the modulus, except
the exponent, and return reduced results. On CUDA each thread owns one
integer: Montgomery multiplication with masked corrections, and `modPow`
runs a Montgomery ladder over every exponent bit, so neither branches nor
memory addresses depend on the values. An RTX 3060 computes about 11,000
2048-bit `modPow` with full-length exponents per second. See
[big integers](docs/014-big-integers.md).

### Lookup tables

An `array` parameter with `#[Table]` is a read-only lookup table: every
index reads the whole buffer passed for it, so the table may have any
length. The attribute names the element type of that buffer. The index is
an int, and an index outside the table stops the kernel, where PHP would
warn about an undefined array key.

```php
use Photon\Attributes\{Kernel, Output, Table, UInt8};
use Photon\Memory\IntegerType;

#[Kernel, Output(IntegerType::UInt8)]
function substitute(#[UInt8] int $x, #[Table(IntegerType::UInt8)] array $sbox): int
{
    return $sbox[$x];
}

$sbox = $runtime->upload($permutation, IntegerType::UInt8);
$out = $runtime->map('substitute', $runtime->upload($bytes, IntegerType::UInt8), $sbox);
```

Int tables read ints within the range of their element type, which the
overflow analysis uses, and float tables read floats at the kernel
precision. Tables work in maps, filters and fused map-reduce, on CUDA and
the CPU backend. Constant-time kernels reject secret indexes, because the
address of a read reaches the cache; a secret table read at public indexes
is allowed.

### Integer buffers

Use a dedicated CUDA backend to store and transfer integers.

```php
$ints = new Runtime(new CudaBackend(type: \Photon\Memory\IntegerType::Int32));
$buffer = $ints->upload([-2147483648, 0, 2147483647]);
echo $buffer->sizeInBytes(); // 12
$copy = $ints->uploadBinary($buffer->toBinary());
print_r($copy->toArray());
```

Select `IntegerType::Int64` for the full 64-bit PHP integer range, or
`UInt8`, `UInt32` and `UInt64` for unsigned data. UInt64 stores the
two's complement bit pattern of a PHP int, so values from 2^63 upward
appear as negative ints, as with `pack('P')`. Every format supports zero
allocation, upload, download and release.
See the [storage contract](docs/type-system.md#integer-storage).

### Mixed element types

Each buffer has its own element type. The backend type is only the default
for `upload()`, `uploadBinary()` and `allocate()`, so one map can read 8-bit
samples, Float32 gains and Int32 offsets:

```php
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

#[Kernel]
function scale(int $sample, float $gain): float
{
    return $sample * $gain - 0.5;
}

$runtime = new Runtime(new CudaBackend());
$samples = $runtime->upload([0, 7, 255], IntegerType::UInt8);
$gains = $runtime->upload([1.5, -0.25, 2.0], FloatType::Float32);
$out = $runtime->map('scale', $samples, $gains); // Float64: [-0.5, -2.25, 509.5]
```

`int` parameters take integer buffers and `float` parameters take
floating-point buffers. The result has the backend type when the result
kind matches it, otherwise Float64 for `float` and Int64 for `int`; bool
results take the backend type. `#[Output(IntegerType::UInt8)]` on the
kernel chooses another type, for example bytes from a float computation. Kernels compute floats in the precision of
the backend. CUDA compiles one variant per combination of element types.
See [mixed element types](docs/type-system.md#mixed-element-types).

### Integer kernels

Kernels with `int` parameters read integer buffers. Bitwise operators,
shifts, `%` and `intdiv()` follow PHP, and the functions in `Photon\u8`,
`Photon\u32`, `Photon\u64` and `Photon\mod` wrap modulo 2^n instead of
overflowing to float. CUDA and the CPU backend agree bit for bit.

```php
use Photon\Attributes\UInt32;

#[Kernel]
function quarter(#[UInt32] int $a, #[UInt32] int $b): int
{
    // One ChaCha quarter-round step on 32-bit words.
    $a = ($a + $b) & 0xFFFFFFFF;
    $d = $a ^ $b;
    return (($d << 16) | ($d >> 16)) & 0xFFFFFFFF;
}

$words = new Runtime(new CudaBackend(type: \Photon\Memory\IntegerType::UInt32));
$out = $words->map('quarter', $words->upload([1, 2]), 0x61707865);
```

PHP turns an int `+`, `-` or `*` that overflows into a float, so the
compiler accepts them only when it can prove that they stay within 64 bits.
Range attributes such as `#[UInt8]`, `#[UInt32]`, `#[Int32]` and
`#[Range(min, max)]` give it the parameter ranges, and masks, shifts and
`%` narrow them. Both backends reject an argument outside its declared
range. Where a proof is impossible, the wrapping functions such as
`u64\mul()` compute modulo 2^n. See [integer kernels](docs/011-integers.md)
for the operator rules, the range analysis, the wrapping, rotation and
modular functions, and the limits.

Mark parameters that hold secrets with `#[Secret]`, or the whole kernel
with `#[ConstantTime]` and the public parameters with `#[NotSecret]`. The
compiler then rejects branches, short-circuit operators, division and shift
amounts that depend on secrets, and checks the generated PTX for branches
and memory accesses on secret data. Use `Photon\ct\select()` instead of `if`.
The guarantee covers the generated code, not the GPU hardware, and the CPU
backend makes none. See [constant-time kernels](docs/012-constant-time.md).

`examples/crypto.php` computes Diffie-Hellman style public keys `7^x mod p`
for secret exponents over the prime 2^64 − 2^32 + 1 in a constant-time
kernel, and SplitMix64 random numbers. On the RTX 3060 it computes about
15 million modular exponentiations per second and checks a sample against
the CPU backend.

### Language and execution limits

- Use trusted, unchanged source files in a single-threaded CLI process.
  Mark a named function with `#[Kernel]` and use required `float` or `int`
  parameters and a `float`, `int` or `bool` return on every path.
- Kernels support arithmetic, [35 math functions](docs/002-frontend.md#checked-subset),
  local variables, branches, early returns, `?:`, scalar casts, calls of your
  own functions and nested `for` loops of up to 10,000 iterations each.
- Each map produces one result per index. CUDA supports up to 509 inputs.
  A kernel reads other indexes only through lookup tables. See all
  [limitations](docs/limitations.md).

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

## Demo: the Mandelbrot set

[mandelbrot.php](examples/mandelbrot.php) renders the Mandelbrot set to a PNG
file. One `#[Kernel]` function computes a smooth escape time for each pixel,
with up to 1,000 iterations. A fused `mapReduce()` then counts the pixels
inside the set to estimate its area. The count never leaves the GPU until
the final number is read.

```sh
php -d ffi.enable=1 examples/mandelbrot.php
php -d ffi.enable=1 examples/mandelbrot.php --float32 \
    --center=-0.7436447860,0.1318252536 --scale=0.00003 --out=valley.png
```

<img src="docs/images/mandelbrot.png" alt="Seahorse valley of the Mandelbrot set, rendered by examples/mandelbrot.php" width="760">

On the RTX 3060, the 1600×1000 default view computes in about 90 ms in
Float64 and 9 ms in Float32. The CPU backend needs about 4.3 s for 320×200.
The Float64 run estimates the area as 1.5104. The accepted value is about
1.5066, and a higher iteration limit moves the estimate closer. Without a
CUDA device, or with `--cpu`, the demo uses the CPU backend at 320×200.

## Benchmarks

For **one million coordinate pairs**, the median time for `norm` was
**3.221 ms with PHoton** and **52.552 ms with plain PHP**. PHoton was faster
for every workload from 1,000 elements. Transfer costs still dominate
small, simple maps.

These tables come from one 20-repetition sweep on an Intel Core
i7-13700 and GeForce RTX 3060 (12 GB, compute 8.6), Linux x86-64, PHP
8.5.13 and NVRTC 13.5. GPU totals include both transfers and exclude
compilation. PHP includes binary unpacking and packing. C++ uses
preallocated double vectors.

### Speedup over plain PHP

Each value divides median PHP time by median PHoton time. Values below
1× favor PHP. The highest ratio in this sweep, **55.47×**, was for 32 iterative
square-root updates on one million elements.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-speedup-dark.svg">
  <img src="docs/images/benchmark-speedup-light.svg" alt="Line chart: PHoton speedup over plain PHP from 1,000 to 10 million elements. Five workloads reach 18 to 22 times at 100,000 elements; iterate reaches 55 times at one million." width="760">
</picture>

| Workload | 1,000 | 10,000 | 100,000 | 1,000,000 | 10,000,000 |
|---|---:|---:|---:|---:|---:|
| add | 1.61× | 9.91× | 18.48× | 14.42× | 12.97× |
| multiply | 1.75× | 10.43× | 20.02× | 15.28× | 13.31× |
| norm | 1.82× | 11.49× | 22.32× | 16.32× | 14.91× |
| polynomial | 1.89× | 11.54× | 20.66× | 17.24× | 15.05× |
| trig | 4.14× | 12.20× | 21.67× | 17.48× | 15.69× |
| iterate | 7.24× | 40.86× | 50.85× | 55.47× | 53.99× |

### Median time for one million elements (ms)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-million-dark.svg">
  <img src="docs/images/benchmark-million-light.svg" alt="Dot plots on a log scale: median time for one million elements for PHP, PHP JIT, C++, OpenMP, handwritten CUDA and PHoton, one panel per workload." width="760">
</picture>

| Workload | PHP | PHP JIT | C++ | OpenMP (4) | Handwritten CUDA | PHoton |
|---|---:|---:|---:|---:|---:|---:|
| add | 45.059 | 35.217 | 1.006 | 0.271 | 1.381 | 3.124 |
| multiply | 47.033 | 37.311 | 1.006 | 0.326 | 1.469 | 3.079 |
| norm | 52.552 | 38.413 | 1.196 | 0.790 | 1.525 | 3.221 |
| polynomial | 52.964 | 38.199 | 1.197 | 0.462 | 1.390 | 3.072 |
| trig | 60.879 | 47.788 | 6.682 | 3.351 | 1.868 | 3.482 |
| iterate | 392.271 | 302.778 | 75.894 | 19.310 | 5.288 | 7.072 |

### Float32 and Float64 on the RTX 3060

The same sweep ran with `--compare-precision` and measured one million
elements per workload. Median times include upload and download.
Float32 transfers 12 MB per workload and Float64 transfers 24 MB. The PHP
baseline uses double precision. Use Float32 only where its rounding and
range are acceptable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-precision-dark.svg">
  <img src="docs/images/benchmark-precision-light.svg" alt="Grouped bars: PHoton Float64 and Float32 times for one million elements; Float32 is 1.9 to 4.2 times faster." width="760">
</picture>

| Workload | Float64 (ms) | Float32 (ms) | Float32 vs Float64 | Float32 vs PHP |
|---|---:|---:|---:|---:|
| add | 3.124 | 1.478 | 2.11× | 30.48× |
| multiply | 3.079 | 1.499 | 2.05× | 31.38× |
| norm | 3.221 | 1.497 | 2.15× | 35.10× |
| polynomial | 3.072 | 1.614 | 1.90× | 32.82× |
| trig | 3.482 | 1.513 | 2.30× | 40.24× |
| iterate | 7.072 | 1.679 | 4.21× | 233.58× |

### RTX 3080 Laptop under WSL2

[@andreicotaga-ebank](https://github.com/andreicotaga-ebank) ran the same
precision comparison of v0.4.0 with 20 repetitions on an Intel Core
i9-12900H and GeForce RTX 3080 Laptop (8 GB, compute 8.6), WSL2, PHP 8.5.14
and NVRTC 12.6. Times are medians in milliseconds, and speedups use the
plain PHP time of the same machine.

**RTX 3080 Laptop GPU under WSL2, 1M elements. Not comparable with a desktop RTX 3080.**

| Workload | PHP | Handwritten CUDA | PHoton Float64 | PHoton Float32 | Float64 vs PHP | Float32 vs PHP |
|---|---:|---:|---:|---:|---:|---:|
| add | 49.596 | 2.446 | 3.486 | 1.947 | 14.23× | 25.47× |
| multiply | 52.701 | 2.953 | 3.909 | 1.822 | 13.48× | 28.93× |
| norm | 58.789 | 2.586 | 3.658 | 1.915 | 16.07× | 30.69× |
| polynomial | 58.065 | 2.595 | 3.475 | 1.949 | 16.71× | 29.80× |
| trig | 72.659 | 3.101 | 3.942 | 2.239 | 18.43× | 32.45× |
| iterate | 478.676 | 5.649 | 6.414 | 2.152 | 74.63× | 222.42× |

Float64 kernels ran 1.2 to 1.5 times faster than on the RTX 3060, but uploads
took about twice as long, so only `iterate` finished sooner in total. PHP was
also slower here, which raises the speedups. See the
[full results](docs/benchmarks/rtx3080-laptop-wsl2-0.4.0.json).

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

The charts come from the [RTX 3060 sweep data](docs/benchmarks/rtx3060-0.4.0.json).
Redraw them from a new run with
`php benchmarks/charts.php benchmark.json docs/images`.

## Verification

[GitHub Actions](https://github.com/jav1dan/photon/actions) verifies
Composer installation, CPU tests, static analysis and coding standards on
Ubuntu with PHP 8.4 and 8.5 for every push. GPU checks run locally with
[tests/release.sh](tests/release.sh) before a release. On an RTX 3060 with
driver API 13.5, the v0.4.0 candidate passed 18 CTest cases and 459 PHPUnit
tests with 506,407 assertions and no skips. Compute Sanitizer memcheck
reported no errors or leaks, and racecheck and synccheck found no hazards in
the block, matrix and big integer kernels. See the [earlier RTX 3060 validation](docs/007-cache-cli.md#offline-compilation-and-the-nvrtc-cache)
for the NVRTC cache checks.

```sh
# PHP checks without CUDA
composer test
composer analyse
composer style

# Every check, including the build, sanitizers and a run with Xdebug
tests/release.sh

# Single GPU checks after building with PHOTON_BENCHMARKS=ON
ctest --test-dir build --output-on-failure
php -d ffi.enable=1 vendor/bin/phpunit --display-skipped --fail-on-skipped
```

For toolkit-only checks use `ctest --test-dir build -LE gpu`. See
[native verification](docs/native-runtime.md) for sanitizer commands.

## Roadmap and contributing

v0.2.0 delivered Float32, signed integer storage, scalar broadcasting,
reductions and filters. v0.3.0 adds 24 math functions, integer kernels and
storage types, mixed element types, constant-time kernels, lookup tables,
block algorithms and big integers. v0.4.0 adds matrices, batches, argsort
and gather, early returns, the ternary operator, casts and user function
calls. See the
[changelog](CHANGELOG.md) for each release.

[Architecture](docs/architecture.md) · [Type system](docs/type-system.md) ·
[Backend development](docs/backend-development.md) · [Contributing](CONTRIBUTING.md)
