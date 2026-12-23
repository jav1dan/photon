# ADR 004 — Emit CUDA from typed IR and launch variable-arity maps

Accepted for Milestone 4. This replaces the addition-only generation
restriction in ADR 003. The native bridge changes only the map contract
and its ABI version.

## Generation

Each map compiles an isolated module with one entry point, `photon_map`.
A fresh symbol table assigns numeric names by parameter order and then by
first use. It keys locals by source name and scalar type. All declarations
appear in the kernel scope so a value initialized on both branches remains
visible at the join. The frontend verifies definite assignment. Parameter
writes affect thread-local copies. No source identifiers enter generated
code. Calls use an explicit device-function allowlist: fabs for abs, isnan,
isfinite and isinf for the PHP predicates, and the `f` variants such as
`atan2f` in Float32 kernels. pi, deg2rad and rad2deg expand to the same
operations as PHP, with the exact bits of `M_PI`. fdiv uses plain IEEE
division without the status flag that `/` sets.

min and max fold their operands from left to right through small device
helpers. NaN and signed zeros make the comparison order observable.
With three or more operands PHP selects the next operand only when it
compares smaller (min) or greater (max) than the running result. It compiles
two-argument calls to frameless functions with a different order, unless an
extension such as Xdebug disables them. The generator checks which order the
current process uses, and the cache key records it. CUDA results then match
the CPU backend in the same process bit for bit, but a kernel that passes NaN
or signed zeros to a two-argument min or max can return different results
with and without Xdebug, as the PHP function does.

Expressions retain their tree structure with parentheses. Strict comparisons
use ordinary CUDA equality after the frontend checks type identity. Logical
operators use CUDA short-circuit evaluation, so guarded divisions remain
inside the guarded expression. Double literals use their IEEE 754 bit
patterns. NVRTC runs with FMA contraction disabled and without fast math.

Loops initialize the PHP counter before the loop, then use a separate trip
counter and a signed unit update. This preserves the final counter even
for a zero-trip loop. The frontend limits the trip count to 10,000.

## ABI 5

The PHP backend checks the ABI before it binds the other functions, so a
library of another version asks for a rebuild instead of failing on a
missing symbol. ABI 5 adds `photon_argsort`. ABI 4 added `photon_defer`, `photon_matmul` and
`photon_transpose`. ABI 3 added
`photon_upload_typed`, `photon_buffer_zeros_typed` and `photon_map_load`
for buffers and map outputs whose element width differs from the context
width; ABI 2 calls keep their meaning. Rebuild
`libphoton.so` with the matching header. The FFI call passes an array of
opaque buffer IDs and its length. C++ resolves those IDs inside the owning
context. The launch arguments are device pointers in declaration order,
the output pointer, a 64-bit element count and a device status pointer.
The 509-input ceiling reserves three slots in a conservative 4096-byte
argument budget on Linux x86-64. Empty maps skip compilation and launch.

The division helper atomically sets a shared error flag on either signed
zero and returns a placeholder for that thread. After synchronization the
driver reads four status bytes. A set flag discards the entire temporary
result through RAII and reports an exception. No output buffer is published
on failure. The status allocation and readback currently apply to every
nonempty map, trading a small transfer for a uniform launch signature.

## Validation

Source snapshots cover norm, control flow and guarded division. CTest
compiles generated source to PTX without a GPU. For physical verification,
run the GPU suite after rebuilding, then run the same suite under memcheck.

```sh
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  php -d ffi.enable=1 vendor/bin/phpunit --testsuite gpu --fail-on-skipped
```

The GPU tests exercise the unchanged addition case, one and three inputs,
a partial final block, an input-dependent branch, signed zero, error
recovery, math functions and a descending loop with a post-loop counter read.

## Scalar broadcasting

The frontend still validates one scalar function. CUDA specializes its
input layout when mapping. The empty layout preserves the original
all-buffer entry point. Mixed layouts append an underscore and one
`b` (buffer) or `s` (scalar) per parameter. The cache key includes this
layout and precision, excluding runtime values. Explicit compilation
loads the all-buffer module. The first map for each mixed layout loads
its own module, which subsequent calls can reuse.

The additive ABI 2 function `photon_module_load_layout` binds the layout to
the matching entry point and checks arity. Rebuild libphoton before use.
Each parameter retains an eight-byte slot. PHP packs scalar IEEE bits
directly into the launch array, zero-padding the high word for Float32.
The native launcher resolves only buffer slots to device pointers and
passes scalar slots by value. ABI 3 adds the layout letter `t` for a
lookup table: the slot resolves to a device pointer like `b`, but the
buffer does not take part in the length check, and the next `s` slot
carries its length. The kernel reinterprets these bits at the
selected precision. This avoids a repeated host vector and a device
allocation per scalar. The first buffer determines the grid size.
