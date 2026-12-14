# PHoton

PHoton compiles a small PHP kernel to CUDA C++ and uses NVRTC to produce PTX.
The [CUDA generator](docs/004-cuda.md) accepts a named, file-backed
function with a single `#[Kernel]` attribute, one or more plain `float`
parameters and a final float return. Map applies it element by element to
equal-length buffers. It supports arithmetic, eleven math functions, local
variables, branches and bounded loops.

## PHP frontend

The [frontend](docs/002-frontend.md) also checks arithmetic, math calls,
local variables, branches and bounded loops. It runs without FFI or CUDA.
For example, after installing Composer dependencies, inspect a declaration
without executing its file.

```php
require 'vendor/autoload.php';

$frontend = new Photon\Compiler\Frontend();
$source = $frontend->analyzeFile('tests/Fixtures/functions.php', 'Second\norm');
echo $source->function->namespacedName;
```

## Typed intermediate representation

Compile the same declaration into an immutable [IR tree](docs/003-ir.md)
and print it without a CUDA installation.

```php
require 'vendor/autoload.php';

$compiler = new Photon\Compiler\Lowering\Compiler();
$kernel = $compiler->compileFile('tests/Fixtures/functions.php', 'Second\norm');
echo (new Photon\Compiler\IR\Printer())->print($kernel);
```

Use `$compiler->compile($name)` for an already loaded function. Both paths
validate the source first. Pass the result to
`(new Photon\Codegen\Cuda\Generator())->generate($kernel)` to inspect CUDA
source without running it.

## PHP runtime

Choose a backend explicitly. The [CPU example](examples/cpu.php) runs the
validated PHP function without FFI, a CUDA toolkit or GPU. Use PHP CLI
8.4.1+ and Composer 2.

```sh
composer install
php examples/cpu.php
```

With a loaded kernel such as `calculate` below, reuse it across calls.

```php
$runtime = new Photon\Runtime\Runtime(new Photon\Backend\Cuda\CudaBackend(device: 0));
$kernel = $runtime->compile('calculate');
$x = $runtime->uploadBinary(pack('e*', 3.0, 5.0, 8.0));
$y = $runtime->upload([4.0, 12.0, 15.0]);
$result = $runtime->map($kernel, $x, $y);
print_r($result->toArray());
$kernel->release();
```

For a single call use `$runtime->map('calculate', $x, $y)`. See the
[PHP runtime guide](docs/006-php-runtime.md) for ownership, binary transfers
and error handling.

## CUDA quick start

Use Linux x86-64, PHP CLI 8.4.1+ with FFI and POSIX enabled, Composer 2, CMake 3.19+,
a C++17 compiler and CUDA Toolkit 12.4+ with NVRTC. Execution requires a
supported NVIDIA GPU and compatible driver. Run from the project root.
Milestone 7 adds NVRTC target compilation and PTX loading to ABI 2. Rebuild the native
library before using the updated FFI header, even if your previous library
reports ABI 2.

```sh
composer install
cmake -S native -B build
cmake --build build
php -d ffi.enable=1 examples/norm.php
```

If CMake cannot find CUDA, pass `-DCUDAToolkit_ROOT=/opt/cuda` or your
toolkit path when configuring. Enable the FFI extension in PHP first if
`php -m` does not list it.

[The norm example](examples/norm.php) compiles this function.

```php
#[Kernel]
function calculate(float $x, float $y): float
{
    return sqrt($x * $x + $y * $y);
}
```

After a bounds check and two input loads, the [generated CUDA](tests/Fixtures/norm.cu)
writes `out[i] = sqrt(((v0 * v0) + (v1 * v1)));`. The expected output for
the three pairs in the example is `[5.0, 13.0, 17.0]`.
Call `toArray()` or `toBinary()` to copy results back to PHP. Buffers can feed another map
on the same backend or be freed with `release()`.

## CLI and cache

Use `bin/photon` in this checkout or `vendor/bin/photon` when installed as a
Composer dependency. Inspection parses the file without executing it.
AST, IR and CUDA source inspection work without FFI.

```sh
bin/photon inspect examples/norm.php calculate --ast
bin/photon inspect examples/norm.php calculate --ir
bin/photon inspect examples/norm.php calculate --cuda
php -d ffi.enable=1 bin/photon devices
php -d ffi.enable=1 bin/photon doctor
php -d ffi.enable=1 bin/photon compile examples/norm.php calculate
php -d ffi.enable=1 bin/photon inspect examples/norm.php calculate --ptx --arch=compute_86
bin/photon cache:clear
```

`doctor` runs a CUDA addition on device 0 and exits with an error if it
cannot verify the result. Both `compile` and PTX inspection default to the
architecture of device 0. Pass `--arch=compute_86` to compile with NVRTC
without a device. Compilation alone never launches a kernel.

The [compilation cache](docs/007-cache-cli.md) defaults to `~/.cache/photon`.
Set `PHOTON_CACHE_DIR` to an absolute private directory to override it.
Only use trusted paths without symlinks. Clearing the disk cache leaves
modules in running processes intact.

## Verification

```sh
composer test
composer analyse
composer style
ctest --test-dir build --output-on-failure
php tests/emit.php norm | build/native_test --ptx
php -d ffi.enable=1 vendor/bin/phpunit --testsuite native,gpu --display-skipped --fail-on-skipped
```

The first three checks need no CUDA installation. CTest checks ABI errors,
NVRTC diagnostics and generated PTX for compute capability 8.6. The pipeline
prints that PTX for inspection. CTest also runs a native GPU test, marked
skipped if the device or driver is absent. Use `ctest --test-dir build -LE gpu`
to run only offline tests. The last command checks offline NVRTC compilation and GPU execution from PHP.

The [native runtime guide](docs/005-native-runtime.md) covers the C ABI,
module reuse, ownership and sanitizer commands. The manual CUDA workflow
requires a trusted NVIDIA runner with Compute Sanitizer and runs from the
default branch.

## Hardware verification

On 2026-12-14, the ABI 2 build at commit `ef940c2` ran on a GeForce
RTX 3060 (12 GB) with NVIDIA driver 620.85.02, CUDA UMD 13.5 and PHP
8.5.13. The norm example returned `[5, 13, 17]`.

All 93 PHPUnit tests passed with 308 assertions and no skips. Xdebug
reported 96.51% PHP line coverage (636 of 659 lines). A separate Compute
Sanitizer memcheck run passed all 10 GPU tests with 16 assertions, zero
reported errors and zero leaked bytes. Those tests cover one to three
inputs, math functions, short-circuit division guards, recovery after
division by zero, a descending loop, and buffer lifetime and ownership.

The Milestone 5 build at `f2f65df` passed all 10 CTest cases on the same
RTX 3060 (compute capability 8.6), including `native_gpu`. Compute Sanitizer
reported zero errors and zero leaked bytes for that native test. It exercised
module reuse after PTX release, context isolation and resource cleanup.
All 93 PHPUnit tests passed again with 308 assertions and 96.51% line coverage.

## Limits

Use trusted, unchanged PHP source files in a single-threaded CLI process.
CUDA selects device 0 by default and supports at most 509 input buffers.
There is no automatic CPU fallback or benchmark suite.

See [ADR 001](docs/001-addition.md) for the compiler and resource model.
The package name is provisional. MIT licensed.
