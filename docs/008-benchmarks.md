# ADR 008 — Separate baseline processes and device timing

Accepted for Milestone 8. See the [measurement protocol](benchmark-methodology.md).

Run plain PHP and JIT in isolated CLI processes because JIT configuration
and debugging extensions are process-wide. Invoke workers with argument
arrays and fixed workloads. A separate optional C++ executable owns OpenMP
and handwritten kernels. This keeps OpenMP and reference code out of the
runtime library. NVRTC receives fixed trusted source through the C API.

Keep device event instrumentation opt-in. A profiled launch uses the same
argument checks, ownership, error handling and synchronization as a map.
RAII destroys both CUDA events on success or exception. Profiling uses an
additional launch so event overhead stays outside the end-to-end samples.
Compiler timing uses a per-run collector. Ordinary compilation does not
read a clock. A private temporary cache isolates cold and disk measurements
without clearing user data.

Run the [native sanitizer checks](005-native-runtime.md) and the GPU suite
on the target driver before reporting GPU results. Compare like-for-like
timing boundaries and retain the original JSON with the machine details.
