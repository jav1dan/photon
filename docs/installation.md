# Installation

## Source checkout

Use Linux x86-64, Composer 2 and PHP CLI 8.4.1 or later in the PHP 8 series.
The frontend and explicit CPU backend work without CUDA.

```sh
git clone https://github.com/jav1dan/photon.git
cd photon
composer install
composer check-platform-reqs
php examples/cpu.php
bin/photon inspect examples/norm.php calculate --ir
```

The CPU example prints two arrays containing 5, 13 and 17. The inspector
prints the typed function without executing the example.

## CUDA

Install a C++17 toolchain, CMake 3.19+, CUDA Toolkit 12.4+ including
NVRTC, a compatible NVIDIA driver and PHP extensions FFI and POSIX.
The optional benchmark target requires OpenMP. Set the toolkit path if
CMake cannot locate it. Rebuild after changing the checkout.

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DPHOTON_BENCHMARKS=ON
cmake --build build -j4
php -d ffi.enable=1 bin/photon doctor
php -d ffi.enable=1 examples/norm.php
```

If FFI is installed as an unloaded module, add `-d extension=ffi` before
`-d ffi.enable=1`. Keep FFI limited to trusted CLI applications. For
toolkit-only verification use `inspect examples/norm.php calculate --ptx
--arch=compute_86` in place of `doctor`. Only doctor launches a probe.
See [cache permissions](007-cache-cli.md) if a directory is rejected.

## Application dependency before publication

Use a local path repository with an absolute path to your checkout.
From an application with its own composer.json run the following commands,
replacing the example path.

```sh
composer config repositories.photon path /absolute/path/to/photon
composer require jav1dan/photon:dev-main
pkg=vendor/jav1dan/photon
cmake -S "$pkg/native" -B "$pkg/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$pkg/build" -j4
php -d ffi.enable=1 vendor/bin/photon doctor
```

Load your application's vendor/autoload.php before calling Runtime.
Composer can replace the package directory during updates. Repeat the
native build after an update. The package name awaits registry confirmation.
