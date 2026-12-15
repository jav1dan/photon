# Type system

The frontend uses Float64 for PHP floats. Boolean locals and conditions stay boolean.
Int64 covers integer literals, loop counters, int parameters and int locals.
An integer operand in floating arithmetic is converted explicitly in IR.
Use 2.0 instead of 2 when a floating result is required. Integer `+`, `-`,
`*` and negation compile only when a [range analysis](011-integers.md#range-analysis)
proves that PHP would not overflow them to float. Integer `/` is rejected;
use `intdiv()`. Bitwise operators, shifts, `%`, `intdiv()` and the wrapping
functions stay integer. Implicit truthiness is rejected.

`==`, `!=`, `<`, `>`, `<=` and `>=` between an int and a float convert the
int to a float and compare the floats, as PHP does: `2 ** 53 + 1 == 2.0 ** 53`
holds, and every comparison with NaN except `!=` is false. `===` and `!==`
between an int and a float are rejected, because PHP never considers them
identical.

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
into zero. The CPU backend computes in double precision by default; with
`FloatType::Float32` it interprets the IR and rounds every float to single
precision, as CUDA does. Double rounding of `+ - * /` and sqrt through a
double gives the correctly rounded float result, and int-to-float
conversions round once, so only transcendental functions can differ.

A context has a default element width, which `photon_context_create_typed`
selects from 1, 4 or 8 bytes. Legacy constructors select 8. Buffers created
with `photon_upload_typed` and `photon_buffer_zeros_typed` have their own
width, and `photon_map_load` gives a map module its output width. The
loader requests `photon_map_u8`, `photon_map_f32` or `photon_map` by output
width because CUDA pointer sizes alone cannot distinguish the layouts.
Precision, element types and layout are part of the cache key.

## Mixed element types

Every buffer has an element type, a `FloatType` or `IntegerType`. The
backend type is the default for uploads and allocations and selects the
float precision of kernels: Float32 backends compute in single precision,
all others in double precision.

| Value | Element type |
| --- | --- |
| `int` parameter | any `IntegerType` buffer, or an int scalar |
| `float` parameter | any `FloatType` buffer, or a float or int scalar |
| `int` result | the backend type if it is an `IntegerType`, otherwise Int64 |
| `float` result | the backend type if it is a `FloatType`, otherwise Float64 |
| `bool` result | the backend type, storing 1 and 0 |
| `#[Output(Type::Case)]` | that type for map results, of the result's kind or any for bool |

Elements of integer buffers reach the kernel as PHP ints, and elements of
float buffers convert to the kernel precision: Float32 widens exactly in
double kernels, and Float64 rounds to nearest in Float32 kernels. Results
convert to the output type as integer and float stores do: integer outputs
keep the low bits, and Float32 outputs round to nearest. `#[Output]` takes a
`FloatType` or `IntegerType` case constant and applies to maps only;
filters, reductions and fused map-reduce keep their own output types. A buffer of the
wrong kind throws BufferException "Argument N requires …".

CUDA compiles one module per combination of layout and element types on
first use; `compile()` loads the default combination. A range attribute
such as `#[UInt8]` is not checked at run time for buffers whose type
implies it. Fused filters keep values of the backend type, and reductions,
compaction and fused map-reduce produce it; their other inputs may mix
types. The CPU backend follows the same rules, computing in double
precision.

## Integer storage

A CUDA backend configured with an `IntegerType` uses it as the default
buffer type. Array uploads require lists of PHP integers in the range of
the type:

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
bytes per element. The caller supplies the type, or the backend supplies
its own. Raw data carries no type metadata. Incomplete elements are rejected before transfer.

The existing native transfer API uses element width and copies bytes
unchanged. `photon_context_create_typed` accepts a width of 1 for UInt8. Signed decoding happens at the PHP boundary. Kernels load integer elements as
64-bit ints and store the low bits of the result.

## Lookup tables

`#[Table(IntegerType::X)]` or `#[Table(FloatType::X)]` on an `array`
parameter declares a read-only table. The parameter may only appear as
`$table[$index]` with an int index; reading it whole, assigning to it or
writing an element is PHT1004, and a float index is PHT2003. Int tables
read ints, whose range is the range of the element type for the overflow
analysis: UInt8, Int32 and UInt32 elements are bounded, Int64 and UInt64
elements are not. Float tables read floats, rounded to the kernel
precision.

The runtime requires a buffer of exactly the declared element type for a
table and never compares its length with the element buffers. A map still
needs one element buffer. An index outside the table raises
KernelExecutionException: CUDA reports "Table index outside the table in
CUDA kernel" and the CPU backend adds PHP's "Undefined array key" message.

On CUDA a table takes two argument slots: the buffer address, with layout
letter `t`, and its length as a scalar `s` slot. Each read compares the
index with the length before it loads the element. Constant-time kernels
reject indexes that depend on secrets with PHT5004.
