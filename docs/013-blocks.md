# Block algorithms

`Runtime::scan()`, `histogram()` and `sort()` run on backends that
implement `BlockBackend`: CUDA and the CPU backend. Each returns a new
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

## Performance

On an RTX 3060 with 50 million elements, a UInt32 scan takes 7.9 ms and
a Float64 or Int64 scan 9 ms. A UInt32 sort takes 27 ms and a Float64 or
Int64 sort 61 ms. A 256-bin histogram takes 0.9 ms.

## Native interface

ABI 3 adds the module kinds `PHOTON_MODULE_SCAN`, `PHOTON_MODULE_HISTOGRAM`
and `PHOTON_MODULE_SORT` to `photon_module_load_entry`, and
`photon_scan`, `photon_histogram` and `photon_sort` to launch them. A scan
module defines `entry`, `entry_acc` and `entry_add`; a sort module
defines `entry`, `entry_scatter`, `entry_counts_acc` and
`entry_counts_add`. Error status 7 reports a histogram value outside the
bins.
