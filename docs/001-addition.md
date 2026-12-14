# ADR 001 — Compile one Float64 addition through the real CUDA stack

Accepted for the proof of concept.

## Context

The first hardware check needs to distinguish a compiler failure from a
driver failure. A machine with NVRTC can compile even when no device is visible.

## Decision

Reflection locates an already loaded function. PHP-Parser parses its whole
source file without executing it. Namespace resolution and source position
identify the declaration. Semantic and type checks reject extra statements,
other expressions, and incompatible signatures before lowering.

One immutable IR value represents the entire supported grammar. Its type
fixes both inputs and the result to Float64. It records operand order and
source location. The generator uses fixed argument names and a single
entry point in an isolated module per map. PHP identifiers never enter CUDA
source. This avoids building a general expression tree before the first
hardware check.

Runtime depends on a backend contract. Only the CUDA backend binds the
versioned C API through FFI. The public PHP map accepts a function name.
The native source argument is an internal trust boundary. The C header is
also the FFI declaration, so C++ callers include it inside an extern "C" block.

Each backend owns a device context. PHP tracks buffer identity by weak keys.
Buffers keep their owner alive and expose no device addresses. Native IDs
are unique within the CLI thread and resolved against the active context.
The C caller must use a live context and destroy it once. Each operation
pushes that context and restores the previous one. Explicit release is
idempotent in PHP. Context teardown reclaims any remaining allocations.

The native map checks sizes and grid limits, compiles for the selected
device with FMA contraction disabled, loads PTX, launches, and synchronizes
before publishing a separate device allocation. Empty inputs bypass compilation
and launch. RAII owns temporary allocations, programs and modules. Native
exceptions become status codes with a thread-local error message.

## Consequences

Repeated nonempty maps recompile. The combined map ABI keeps temporary
resources local to C++ until caching requires a longer module lifetime.
Host transfers use little-endian Float64 and temporary host storage.
Offline tests check generated PTX. Only physical GPU tests can establish
correct transfers, computation, context isolation and buffer reuse.
