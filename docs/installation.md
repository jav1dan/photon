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
Set the toolkit path if CMake cannot locate it. Rebuild after changing the
checkout.

```sh
bin/photon build                  # add --cuda=/opt/cuda to set the toolkit path
php -d ffi.enable=1 bin/photon doctor
php -d ffi.enable=1 examples/norm.php
```

`photon build` configures a release build in `build/` and compiles
`libphoton.so`, which needs neither FFI nor a GPU. The native tests and the
optional benchmark target, which requires OpenMP, need CMake itself:

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DPHOTON_BENCHMARKS=ON
cmake --build build -j4
```

If FFI is installed as an unloaded module, add `-d extension=ffi` before
`-d ffi.enable=1`. Keep FFI limited to trusted CLI applications. For
toolkit-only verification use `inspect examples/norm.php calculate --ptx
--arch=compute_86` in place of `doctor`. Only doctor launches a probe.
See [cache permissions](007-cache-cli.md) if a directory is rejected.

## Application dependency

Install the [Packagist package](https://packagist.org/packages/jav1dan/photon)
in your application. The CPU backend needs no build.

```sh
composer require jav1dan/photon:^0.4
vendor/bin/photon build
php -d ffi.enable=1 vendor/bin/photon doctor
```

Load your application's vendor/autoload.php before calling Runtime.
Composer can replace the package directory during updates. Repeat the
native build after an update.

To keep the library outside `vendor/`, build it in another directory and
set `PHOTON_LIBRARY` to its absolute path:

```sh
vendor/bin/photon build --directory=/opt/photon
export PHOTON_LIBRARY=/opt/photon/libphoton.so
php -d ffi.enable=1 vendor/bin/photon doctor
```

PHP loads and runs this file, so keep it writable only by trusted users.
`doctor` prints the path it loaded. After an update that changes the native
ABI, PHoton refuses the old library and asks for a rebuild.

To use a local checkout instead of a release, add it as a path repository
before you require the package:

```sh
composer config repositories.photon path /absolute/path/to/photon
composer require jav1dan/photon:dev-main
```
