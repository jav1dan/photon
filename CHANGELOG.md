# Changelog

## Unreleased

- Pool released CUDA buffers per context for reuse by later buffers of the same size. Add `CudaBackend::trim()`.
- Keep the CUDA map status word in a reused context workspace instead of a fresh allocation per launch.
- Compile kernels that return `bool`. Maps store them as 1.0 or 0.0.
- Filter buffers with `bool` kernels and compact them with masks on CUDA and CPU.
- Fuse CUDA filter predicates into compaction instead of building a mask.
- Reduce Float32 and Float64 CUDA buffers with Sum, Min and Max.
- Broadcast scalar map arguments on CUDA and the explicit CPU backend.

- Support signed Int32 and Int64 CUDA storage and transfers.
- Compare Float32 and Float64 execution with `benchmark --compare-precision`.

- Add opt-in Float32 buffers and arithmetic for CUDA. Rebuild libphoton.

- Download CUDA results straight into the returned PHP string without a staging copy.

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
