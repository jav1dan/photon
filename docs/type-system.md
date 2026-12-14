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

## Signed integer storage

A CUDA backend configured with `IntegerType::Int32` or `IntegerType::Int64`
owns buffers of that type. Array uploads require lists of PHP integers.
Int32 rejects values outside −2147483648 through 2147483647 before packing.
Int64 uses the full signed range of the supported 64-bit PHP runtime.

Binary transfers use little-endian two's complement, four or eight bytes per
element. The caller supplies the type through the backend. Raw data carries
no type metadata. Incomplete elements are rejected before transfer.

The existing native transfer API uses element width and copies bytes
unchanged. Signed decoding happens at the PHP boundary. The compiler still
accepts only floating-point kernel signatures. Integer contexts reject
compilation before cache lookup and execution before the empty-map shortcut.
