# Type system

The frontend uses Float64 for PHP floats. Boolean locals and conditions stay boolean.
Int64 covers integer literals, loop counters, int parameters and int locals.
An integer operand in floating arithmetic is converted explicitly in IR.
Use 2.0 instead of 2 when a floating result is required. Integer `+`, `-`,
`*` and negation compile only when a [range analysis](011-integers.md#range-analysis)
proves that PHP would not overflow them to float. Integer `/` is rejected;
use `intdiv()`. Bitwise operators, shifts, `%`, `intdiv()` and the wrapping
functions stay integer. Implicit truthiness is rejected.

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
`photon_context_create_typed` accepts 1, 4 or 8 bytes. Legacy constructors
select 8. Rebuild older libraries to expose the new symbol. Precision is
part of the cache key. The loader requests `photon_map_f32` for four-byte
contexts and `photon_map` otherwise because CUDA pointer sizes alone
cannot distinguish the two layouts.

## Integer storage

A CUDA backend configured with an `IntegerType` owns buffers of that type.
Array uploads require lists of PHP integers in the range of the type:

| Type | Bytes | Accepted values |
| --- | --- | --- |
| `UInt8` | 1 | 0 through 255 |
| `Int32` | 4 | −2147483648 through 2147483647 |
| `UInt32` | 4 | 0 through 4294967295 |
| `Int64` | 8 | every PHP int |
| `UInt64` | 8 | every PHP int, read as its 64-bit pattern |

PHP has no unsigned 64-bit integer. A UInt64 element from 2^63 upward
downloads as the negative int with the same bits, as `unpack('P')` returns
it. Values that differ only in that reading are the same element.

Binary transfers use little-endian two's complement, one, four or eight
bytes per element. The caller supplies the type through the backend. Raw data carries
no type metadata. Incomplete elements are rejected before transfer.

The existing native transfer API uses element width and copies bytes
unchanged. `photon_context_create_typed` accepts a width of 1 for UInt8. Signed decoding happens at the PHP boundary. Integer contexts compile
kernels with int parameters and reject float kernels before cache lookup
and execution before the empty-map shortcut. Kernels load elements as
64-bit ints and store the low bits of the result.
