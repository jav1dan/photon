# ADR 005 — Separate compilation, module lifetime and launch in the C ABI

Accepted for Milestone 5. The [C declarations](../native/include/photon.h)
also serve as the PHP FFI header. C++ callers use
[photon.hpp](../native/include/photon.hpp) for C linkage. A Linux linker
export map limits the shared library to the C entry points.

## Compatibility and device selection

These are additive operations in ABI 2. The original PHP calls
`photon_upload`, `photon_map`, `photon_download` and `photon_release` remain
available. [Milestone 6](006-php-runtime.md) uses the staged operations.
Rebuild after updating the header because PHP FFI resolves every declaration
when it loads the library. A previous ABI 2 build lacks the new symbols.

NVRTC is a linked dependency. The driver is loaded on the first device
operation. The build requires CUDA Toolkit 12.4 or newer for
`cuFuncGetParamInfo`. The driver must expose the symbols selected by the
toolkit headers and accept the PTX produced by its NVRTC version.
`photon_device_count` reports zero for CUDA_ERROR_NO_DEVICE. A missing
driver, incompatible driver or other initialization failure returns an error.
`photon_device_info` reports the name, total device memory in bytes, compute
capability, launch limits and driver version for a device ordinal.
`photon_context_create` selects device zero. Use `photon_context_create_on`
to select another ordinal from C.

## Ownership and execution

Use a single CLI thread. Do not share handles across threads or fork.
The context pointer is an opaque token. Never dereference it. Each live
context owns separate registries for programs, modules and buffers. Tokens
increase monotonically across resource kinds on that thread. Lookup checks
both kind and owner before accessing an object. Context destruction retires
the token and releases any remaining resources. CUDA work pushes the
owning context and restores the previous context on scope exit.

1. Call `photon_compile` with trusted generated source. NVRTC targets the
   selected device and produces an opaque PTX handle.
2. Call `photon_module_load` to load that PTX and resolve `photon_map`.
   The module is independent of the PTX handle after loading. Release the
   latter with `photon_compiled_code_free`.
3. Use `photon_buffer_alloc` followed by `photon_buffer_upload` or combine
   the two with `photon_upload`. Counts refer to Float64 elements. Nonempty
   allocations cannot be read or used as inputs before upload.
4. Pass ordered buffer IDs to `photon_kernel_launch`. The launch checks
   the module signature, owner, lengths and launch limits. It synchronizes
   before publishing a new result ID. Empty inputs produce an empty buffer.
   The same module can run repeatedly. Explicit `photon_synchronize` is
   available for a context barrier.
5. Use `photon_buffer_download` for a full copy. Free each buffer with
   `photon_buffer_free`, unload the module with `photon_module_unload`
   and call `photon_context_destroy` once. A stale native handle is an error.
   The PHP buffer still provides idempotent release.

The combined map validates buffers before compilation and skips compilation
on empty inputs. Otherwise it loads a temporary module and uses the same
launch implementation. There is no automatic module cache yet.

## Failures and verification

Status zero means success. Only consume outputs after success. Read
`photon_last_error()` immediately on failure, before the next operation on
the thread. The library owns the string. NVRTC failures include the program
log. Exceptions are translated to the status codes in the header.

The [native GPU test](../native/tests/gpu.cpp) exercises the staged API with
the generated norm fixture, including module reuse after releasing PTX,
invalid handles, uninitialized buffers and cleanup of live resources.
CTest marks exit code 77 as skipped when no device or driver is available.
The dedicated GPU job invokes the executable directly so a skip cannot
pass that job.

```sh
ctest --test-dir build -LE gpu --output-on-failure
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  build/native_gpu_test tests/Fixtures/norm.cu
```

For host-side checks use a separate build on a host that allows LeakSanitizer.

```sh
cmake -S native -B build/asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build/asan
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build/asan -LE gpu --output-on-failure
```
