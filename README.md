# PHoton

PHoton compiles a small PHP kernel to CUDA C++ and uses NVRTC to produce PTX.
The CUDA prototype executes a named, file-backed function with a single
`#[Kernel]` attribute, two plain `float` parameters, and one return statement
adding those parameters in either order. Each input is a list of PHP floats.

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
validate the source first. CUDA execution still requires the two-input
addition form described above.

## Quick start

Use Linux x86-64, PHP CLI 8.4.1+ with FFI enabled, Composer 2, CMake 3.19+,
a C++17 compiler, and a CUDA Toolkit with NVRTC and the CUDA Driver library.
Execution requires a supported NVIDIA GPU and compatible driver.
Run from the project root.

```sh
composer install
cmake -S native -B build
cmake --build build
php -d ffi.enable=1 examples/add.php
```

If CMake cannot find CUDA, pass `-DCUDAToolkit_ROOT=/opt/cuda` or your
toolkit path when configuring. Enable the FFI extension in PHP first if
`php -m` does not list it.

[The example](examples/add.php) compiles this function.

```php
#[Kernel]
function add(float $a, float $b): float
{
    return $a + $b;
}
```

The generated kernel writes `out[i] = a[i] + b[i];` after checking bounds.
The expected result for 1.5 and 2.25 is a one-element array containing 3.75.
Only `toArray()` copies output back to PHP. Buffers can feed another map
on the same backend or be freed with `release()`.

## Verification

```sh
composer test
composer analyse
composer style
ctest --test-dir build --output-on-failure
php tests/emit.php | build/native_test --ptx
php -d ffi.enable=1 vendor/bin/phpunit --testsuite gpu --display-skipped --fail-on-skipped
```

The first three checks need no CUDA installation. CTest checks ABI errors,
NVRTC diagnostics and the generated PTX for compute capability 8.6 without
launching a kernel. The pipeline prints that PTX for inspection. Only the
last command tests hardware execution. The manual CUDA workflow runs on a
trusted NVIDIA runner from the default branch. Provision the runner with
the dependencies above.

## Hardware verification

On 2026-12-14, a local run on a GeForce RTX 3060 (12 GB) with NVIDIA
driver 620.85.02, CUDA UMD 13.5 and PHP 8.5.13 returned `[3.75]` for
`examples/add.php`. All four GPU tests passed with nine assertions and
no skips. They cover addition, device buffer reuse, empty inputs, release,
context isolation and input validation. This run did not measure performance
or check for memory leaks.

## Limits

Use trusted, unchanged PHP source files in a single-threaded CLI process.
Device 0 only. No CPU fallback, cache, general expression code generation, or
benchmarks.

See [ADR 001](docs/001-addition.md) for the compiler and resource model.
The package name is provisional. MIT licensed.
