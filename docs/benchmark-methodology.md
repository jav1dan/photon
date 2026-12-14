# Benchmark methodology

Build in the checkout with C++17, OpenMP, PHP CLI with OPcache JIT,
POSIX, FFI, proc_open and a CUDA toolkit. Run from the repository root.

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DPHOTON_BENCHMARKS=ON
cmake --build build -j4
export OMP_NUM_THREADS=4
XDEBUG_MODE=off php -d ffi.enable=1 -d memory_limit=1G bin/photon benchmark --repeat=20 > results.json
```

For a smoke test add `--case=norm --size=1000 --repeat=3` in place of
`--repeat=20`. Use `--cpu` for the four CPU baselines alone. The full
suite requires CUDA device 0. A failed process, unavailable JIT, invalid
result or CUDA error invalidates the run. Check the exit status before
using the JSON. Run without coverage or a debugger on an idle machine.
Record the commit, compiler version, build type and power settings alongside
the report. Keep the thread count fixed.

## Workloads and memory

The default sizes are 1,000 through 10,000,000 in powers of ten.
Use `--size=100000000` with `-d memory_limit=6G` for a separate large run.
The CLI checks PHP memory limits and, at 100M, Linux available RAM,
the visible cgroup v2 limit and free CUDA memory. The checks are estimates
and cannot reserve memory against competing processes.

By default each workload takes two contiguous little-endian Float64 vectors and produces
one. For element i, j is i modulo 250, x is (j − 125) / 64 and y is
(j + 1) / 128. The repeated pattern bounds validation memory. The data is
deterministic and excludes exceptional inputs, which have separate tests.

| Case | Function |
|---|---|
| add | x + y |
| multiply | x × y |
| norm | sqrt(x² + y²) |
| polynomial | ((x + 2)x − 3)x + y |
| trig | sin(x) + cos(y) |
| iterate | 32 updates of x to sqrt(x² + y) |

Every measured output is checked outside the timer. PHP validates a complete
period against scalar PHP and checks all remaining bytes against it.
Native workers check every value against scalar C++ and send the first
period back for comparison against PHP. The finite tolerance is
`1e-9 + 1e-9 * abs(reference)`. GPU integration tests also check NaN,
signed infinity, overflow, domain boundaries and division by zero.

## Measurement boundaries

Discard one warm-up per mode and size. Collect 3–100 samples (default 10).
Each metric reports the median and nearest-rank p95 in milliseconds unless
the key names bytes or threads. With fewer than 20 samples p95 is the
maximum. Reported rates divide the element count by median total seconds.
Speedup divides median PHP time by median total time for the selected mode.
The first faster size is the smallest sampled size where PHoton beat PHP.
An absent entry means no win was observed in that sweep. A single size
cannot establish a general crossover.

- PHP and tracing JIT run in separate PHP processes with verified JIT
  state. Timing includes chunked binary unpacking, calls to the same PHP
  functions, and packing the output. Worker startup is excluded.
- C++ and OpenMP use preallocated double vectors, a scalar function pointer
  and optional static scheduling. Thread team overhead is included. These
  rows measure a native loop with directly addressable inputs and output.
- Handwritten CUDA uses a fixed device function per workload compiled by
  NVRTC and launched through the same C ABI as generated code. C++ receives
  the result in a preallocated output vector. PHoton uses the PHP binary
  runtime and includes FFI and output string creation.
- GPU total spans both uploads, a synchronous map and download. Upload
  includes input allocation. Resident measures the map with inputs on the
  device, including output allocation, dispatch, synchronization and error
  checks. Kernel time comes from CUDA Events on a separate execution with
  those same inputs. It is never added to total. Host timing uses hrtime
  or steady_clock. Generation of inputs, validation and final buffer release
  are outside the interval.
- Compilation runs separately once per workload for each repetition.
  Cold starts with an empty private PHoton cache and a fresh context.
  Warm repeats the named lookup in that context. Disk loads the cached
  program in another context. All exclude context creation. The driver
  cache and OS page cache remain intact. Phase measurements cover source
  resolution and parsing, semantic and type analysis, IR, CUDA generation,
  NVRTC and module loading. Totals also include hashing and cache operations.
- Payload bytes count the three vectors. PHP peak bytes measure Zend allocator
  usage. Native peak RSS measures process high-water memory on Linux.
  These have different scopes. Neither measures complete driver VRAM usage.

The RTX 3060 has limited FP64 throughput. Workload arithmetic, host-side
conversion and transfers all affect the end-to-end result. Report the
measured device, size and timing boundary with any comparison.

## RTX 3060 norm measurement

One run on 2026-12-14 used an Intel Core i7-13700, RTX 3060 (compute 8.6),
CUDA driver API 13050, NVRTC 13.5 and PHP 8.5.13 on Linux. Reproduce with
the command above and add `--case=norm --size=1000000`. The table records
20 repetitions on the Milestone 8 build before the FFI lifetime change.

| Mode | Total median (ms) | Total p95 (ms) | Kernel median (ms) |
|---|---:|---:|---:|
| PHP | 64.464 | 67.921 | |
| PHP JIT | 47.412 | 52.746 | |
| C++ | 1.473 | 1.503 | |
| OpenMP (4) | 0.922 | 0.982 | |
| Handwritten CUDA | 1.953 | 2.101 | 0.130048 |
| PHoton CUDA | 7.058 | 7.366 | 0.129744 |

PHoton took 1.328 ms to upload, 0.285 ms for the resident map and
5.427 ms to download at the median. The download interval includes
allocating a host buffer and copying into a PHP string. Individual medians
need not sum to the median total. The observed 9.13× speedup over PHP
excludes compilation. Cold compilation took 8.334 ms at the median, disk
reuse 0.784 ms and in-process reuse 0.570 ms. This run sampled only one size.

## Precision comparison

Run from the benchmark-enabled build with a CUDA device.

```sh
OMP_NUM_THREADS=4 XDEBUG_MODE=off php -d ffi.enable=1 -d memory_limit=1G \
    bin/photon benchmark --compare-precision --case=norm --size=1000000 --repeat=20
```

The extra `photon_f32` row uses single precision for transfers and arithmetic.
Both input sequences are exactly representable in either format. Packing
happens before timing. Each precision has its own warmup and compiled kernel.
The validator uses the same PHP reference with a tolerance of
`1e-5 + 1e-5 * abs(reference)` for Float32 to allow rounding across the
32 iterative updates. The two inputs and output total 12 bytes per index
for Float32 and 24 for Float64.

Divide the `photon` median by the `photon_f32` median for the same metric.
Use `total` for end-to-end speedup and `kernel` for device execution.
All reference modes, compilation statistics and `first_faster_size` retain
their Float64 definitions. Both speedup_vs_php fields use plain PHP.
