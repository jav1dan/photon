# ADR 006 — Backend-scoped PHP resources and explicit execution

Accepted for Milestone 6. This extends [the native API](005-native-runtime.md)
with `photon_buffer_zeros`. Rebuild the shared library from the same checkout
as the FFI header. The ABI version remains 2.

## Selection and validation

Runtime requires an explicit Backend. Choose `new CpuBackend()` for PHP or
`new CudaBackend(device: 0)` for CUDA. Each CUDA backend has one context.
`CudaBackend::isAvailable(device: 0)` probes context creation and immediately
releases the probe. It does not compile a kernel. Use `getDeviceInfo()` on
the runtime for the actual selection. CUDA errors never change the backend.

Both backends take a KernelDefinition built by the same frontend and
lowering passes. Validation happens even for an empty map. The CPU backend
binds the validated original function to a PHP callable and invokes it once
per element. Source files must remain unchanged. The CUDA backend passes
the IR to the generator. Only NativeBridge deals with FFI, native status
codes and context pointers.

## Compiled lifetime

A named map checks inputs and prepares a temporary kernel for a nonempty
launch. It releases the kernel in a finally block, including on arithmetic
errors. `Runtime::compile()` instead gives the caller a CompiledKernel for
explicit reuse. On CUDA, compilation creates PTX for the selected device,
loads a module and releases PTX immediately. Each subsequent map with that
handle launches the same module. Milestone 7 changes this lifetime as described in [ADR 007](007-cache-cli.md).

Each backend instance owns weak indexes for buffers and compiled kernels.
Only handles in those indexes can be used together, even if two backends
select the same device. The indexes hold PHP strings and callables for CPU,
or opaque numeric IDs for CUDA. Live handles retain their cleanup callbacks
and the underlying storage or CUDA context. Dropping the runtime does not
invalidate a result buffer. Calling `release()` removes the binding, frees
the resource and drops the callbacks. A second release is harmless.
Destruction provides cleanup if the caller omitted explicit release.

## Transfers and errors

`allocate(n)` creates n positive Float64 zeros. CUDA clears the memory on
the device. `uploadBinary()` and `toBinary()` use IEEE 754 Float64
little-endian bytes, with no PHP array of elements. Lengths must be multiples
of eight. `upload()` accepts a list of PHP floats and `toArray()` decodes a
fresh copy. An empty map checks ownership, arity and length, then returns
an empty buffer without launching a kernel.

`map()` waits for its kernel by default. CUDA results stay on the device
until an explicit download or release. `synchronize()` also exposes the
native barrier and returns immediately on CPU.

## Batches

`Runtime::batch()` runs a callback with deferred launches. Inside it,
`map()`, `reduce()`, `mapReduce()`, `scan()`, `histogram()`, `sort()`,
`argsort()`, `gather()` and the `BigIntegers` operations queue their kernels and return at once, so
consecutive launches run back to back and PHP code between them overlaps
with the GPU. `filter()` and `compact()` still wait for their element
counts. The callback's return value is returned.

```php
$result = $runtime->batch(function (Runtime $runtime) use ($kernel, $x): array {
    $y = $runtime->map($kernel, $x, 0.5);
    $z = $runtime->map($kernel, $y, 0.25);
    $y->release();
    prepareNextInput();         // runs while the GPU computes
    return $z->toArray();       // waits for the queue
});
```

All work of a context runs on the CUDA legacy default stream, so
operations keep their order. A buffer released inside a batch returns to
the pool and can back a later buffer at once: kernels queued earlier
finish before any later operation touches the memory.

Kernels report failures, such as a division by zero, through one sticky
status word while a batch runs. The failure surfaces as the usual
KernelExecutionException at the next download, `synchronize()` or when
`batch()` returns, not from the call that queued the kernel. Once
reported, the word is clear. If the callback throws, its exception wins
and a queued failure is dropped. Batches may nest; the outermost one
waits. The CPU backend runs a batch as ordinary calls.

On an RTX 3060 a chain of 100 maps of a compiled kernel over 1,000 Float64
elements takes 2.1 ms with immediate launches and 1.2 ms in a batch, 21
and 12 µs per map. Over 10 million elements, where the GPU dominates, a
batch saves the 30 ms that 20 ms of PHP work and the download overlap
with the 100 kernels. Division by zero raises KernelExecutionException
on either backend. Invalid buffers raise BufferException. CUDA failures
are translated into PHP exceptions, including native compiler logs and
out-of-memory diagnostics.

## Verification

`composer test` runs the unit and CPU integration suites without FFI.
The GPU suite also runs differential tests against a separately selected
CPU backend. Finite results use an absolute tolerance of 1e-9 plus a
relative tolerance of 1e-9. Tests check NaN and the sign of infinity
separately. Run with `--fail-on-skipped` on hardware.

## FFI declaration lifetime

All NativeBridge instances in a CLI request reuse one validated FFI binding.
The binding owns the C type descriptions used by PHP when accessing CData
fields. Keep those descriptions alive across bridge destruction and repeated
reads at the same PHP call site. Each bridge still creates its own context
pointer and retains its own module IDs. Rebuilding the library requires
starting a new PHP process.

This addresses a suspected descriptor lifetime issue observed during the
Milestone 8 coverage run on PHP 8.5.13. The crash dump placed the fault
in ffi.so while reading photon_device.memory_bytes before a kernel launch.
The dump identifies the failing access but does not establish the cause.

After the binding change in `4c7ad02`, three consecutive full runs on the
RTX 3060 with PHP 8.5.13 and Xdebug 3.5.3 coverage completed without a
crash or skipped tests. Each run passed 142 tests with 557 assertions
and covered 1,142 of 1,218 lines (93.76%).

## Synchronous downloads

The bridge allocates the result string first and lets the driver copy
into it directly. PHP FFI passes a string argument for a `char *`
parameter as a pointer to the string's own bytes. The string is created
locally with `str_repeat` and is not shared with any other variable
until the bridge returns it, so the in-place write cannot change another
value. There is no staging buffer and no second copy. The native copy
completes synchronously and checks the element count. Asynchronous
transfers would require separate storage for each outstanding copy.

On the RTX 3060 the driver copies into already touched pageable memory
at about 15 GB/s. Most of the remaining time goes to page faults on the
freshly mapped PHP string. Zend MM maps every allocation above 2 MiB
anew. Running PHP with `USE_ZEND_ALLOC_HUGE_PAGES=1` lets those mappings
use transparent huge pages when the kernel allows `madvise`. That cut a
one-million-element Float64 download from about 2.6 ms to about 1.4 ms
and a ten-million-element download from about 30 ms to about 12 ms.
The setting affects the whole process, so PHoton leaves it to the user.
