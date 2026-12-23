# Block algorithms

`Runtime::scan()`, `histogram()`, `sort()`, `argsort()` and `gather()` run
on backends that implement `BlockBackend`: CUDA and the CPU backend. Each returns a new
buffer and leaves its input unchanged. Every CUDA kernel runs 256-thread
blocks that cooperate through shared memory.

## Scan

`scan($operation, $input)` is inclusive: element k combines elements 0 to
k. It accepts what `reduce()` accepts. Integer buffers of every type scan
as 64-bit values, so sums wrap modulo 2^64, Min and Max order UInt64
unsigned, and the result is Int64 for Int32 and Int64 inputs and UInt64
otherwise. Float buffers need the backend precision and keep their type.
Bitwise operations reject floats.

A tile holds 2,048 elements. Each thread combines eight contiguous
elements in order, the block scans the 256 thread totals with a
Hillis-Steele scan in shared memory, and each element combines the
inclusive total of the threads before it with its running value. The
first level writes each tile's total; the totals are scanned the same way,
in place and level by level, and a last kernel combines every later tile
with the inclusive total of the tiles before it. The CPU backend performs
the same additions in the same order, rounding each Float32 sum, so float
sums match CUDA bit for bit. Min and Max do not depend on the order, and
NaN propagates.

## Histogram

`histogram($values, $bins)` counts an integer buffer into `$bins` Int64
counters, from 1 to 2^32 bins. A value outside `[0, $bins)` raises
KernelExecutionException. Up to 1,024 blocks stride over the input. When
the bins fit in 48 KiB of 32-bit counters, each block counts with shared
memory atomics and adds its counts to the output once; larger histograms
add to the 64-bit output counters directly. Counts are integers, so the
result does not depend on the order.

## Sort

`sort($values)` returns the elements in ascending order and keeps equal
elements in input order. It is a least-significant-digit radix sort with
one pass per key byte: one pass for UInt8, four for 32-bit and eight for
64-bit types. Keys map elements to unsigned integers in ascending order:
signed integers flip the sign bit, and floats flip the sign bit of
positive values and every bit of negative values, which orders
-NaN < -INF < -0.0 < +0.0 < INF < NaN and keeps the exact bits of every
element.

Each pass counts the digits of every 2,048-element tile in shared memory
and stores the counts digit-major, so one scan of the counts gives each
tile's output offset for each digit. The scatter kernel processes a tile
in eight rounds of 256 elements. Eight warp ballots find the lanes with
the same digit, per-warp counts in shared memory rank them across warps,
and the round order keeps equal digits in input order. Passes alternate
between the result and a temporary buffer so that the last pass writes
the result. The CPU backend sorts by the same keys.

## Argsort and gather

`argsort($values)` returns the input positions of the elements in the order
of `sort()`, as a UInt32 buffer. `gather($values, $indexes)` returns a
buffer of the type of `$values` whose element k is the element at
`$indexes[k]`. Together they order buffers by a key:

```php
$order = $runtime->argsort($prices);
$cheapest = $runtime->gather($names, $order);
```

Argsort takes every element type and at most 2^32 elements. Each radix pass
moves the position with its key. The first pass takes the positions from the
element index, and the last one writes no keys. Besides the result it needs
two temporary copies of the keys and one of the positions, or none of them
for UInt8. Equal keys keep their input order, so sorting by several keys
means gathering and sorting from the least significant key to the most
significant one.

Indexes may have any integer type, any length and repeated values. An index
outside the values raises KernelExecutionException. Elements move as raw
bits. On CUDA a gather is a map over the indexes that reads the values as a
[lookup table](type-system.md#lookup-tables).

## Performance

On an RTX 3060 with 50 million elements, a UInt32 scan takes 7.9 ms and
a Float64 or Int64 scan 9 ms. A UInt32 sort takes 27 ms and a Float64 or
Int64 sort 61 ms. A 256-bin histogram takes 0.9 ms.

The time of a sort depends on the distribution of the digits. Medians for
50 million elements of random bits, with random positions for the gather:

| Type | sort | argsort | gather |
|---|---:|---:|---:|
| UInt8 | 10 ms | 12 ms | 6.5 ms |
| UInt32 | 41 ms | 76 ms | 16 ms |
| Float64 | 106 ms | 207 ms | 17 ms |

## Native interface

ABI 3 adds the module kinds `PHOTON_MODULE_SCAN`, `PHOTON_MODULE_HISTOGRAM`
and `PHOTON_MODULE_SORT` to `photon_module_load_entry`, and
`photon_scan`, `photon_histogram` and `photon_sort` to launch them. A scan
module defines `entry`, `entry_acc` and `entry_add`; a sort module
defines `entry`, `entry_scatter`, `entry_counts_acc` and
`entry_counts_add`. Error status 7 reports a histogram value outside the
bins.

ABI 5 adds `PHOTON_MODULE_ARGSORT`, whose modules define the entries of a
sort module, and `photon_argsort`. Error status 9 reports a gather index
outside the values.
