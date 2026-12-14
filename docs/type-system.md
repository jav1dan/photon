# Type system

The frontend uses Float64 for PHP floats. Boolean locals and conditions stay boolean.
Int64 supports integer literals and loop counters. An integer operand in
floating arithmetic is converted explicitly in IR. Use 2.0 instead of 2
when a floating result is required. Integer-only arithmetic and implicit
truthiness are rejected.

A local must have the same type at every assignment. After an if statement
it must be defined on every path before it can be read. In guardedRatio
in the [language guide](supported-php.md), initializing result before the
branch establishes a value even when the denominator is zero.

The [frontend decision](002-frontend.md) details name and flow checks.
GPU and CPU implementations of transcendental functions can differ in
rounding. The [validation protocol](benchmark-methodology.md) specifies
the tolerance for finite results.

## CUDA precision

The CUDA backend specializes the validated IR at code generation time.
Float32 lowers floating variables, casts, literals, division and math calls
to single precision. Loop counters and predicates keep their original types.
Rounding can change branches, overflow to infinity or turn a small divisor
into zero. The explicit PHP CPU backend retains double precision.

A context owns one element width so allocation, transfers and output
buffers agree even for empty maps. The additive ABI 2 constructor
`photon_context_create_typed` accepts 4 or 8 bytes. Legacy constructors
select 8. Rebuild older libraries to expose the new symbol. Precision is
part of the cache key. The loader requests `photon_map_f32` for four-byte
contexts and `photon_map` otherwise because CUDA pointer sizes alone
cannot distinguish the two layouts.
