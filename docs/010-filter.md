# Filter and compaction

`Runtime::compact($values, $mask)` keeps each value whose mask element is
nonzero. Both signed zeros drop the element. NaN compares unequal to zero,
so it keeps the element. The inputs need the same backend and length. The
output is a new buffer of the same type with the kept values in input
order. It can be empty. The inputs stay unchanged.

`Runtime::filter($predicate, $values, ...$arguments)` requires a kernel
that returns `bool`. Compiled kernels carry this in `CompiledKernel::$predicate`.
The predicate receives each value first, followed by scalars or buffers of
the same length. Backends implement `CompactionBackend`. A backend that
also implements `FilterBackend` evaluates the predicate inside compaction.
CUDA does this. Other backends such as the CPU map the predicate into a
temporary 1.0/0.0 mask, compact with it and release the mask. Values and
masks may have any element type.

## CUDA algorithm

Compaction is stable and runs in three generated kernels over tiles of
2,048 elements. Each tile is 256 threads times eight rounds of 256
contiguous elements.

1. Count. Each block counts kept elements per round with
   `__syncthreads_count` and stores the tile total.
2. Scan. One block turns the tile totals into exclusive offsets and
   writes the grand total after the last tile.
3. Scatter. Each warp ranks its kept elements with a ballot and a
   population count. The block adds the warp totals in order and writes
   each element to its tile offset plus its rank.

Count and scatter share their leading parameters. The first one supplies
the kept values. Builtin compaction passes the values and the mask. Its
keep test reads the mask bits, which keeps FP64 units out of the loop.

## Fused filter

A fused filter turns the predicate into a `photon_predicate` device
function and calls it from count and scatter instead of reading a mask.
The entries are named `photon_filter` or `photon_filter_f32`. A layout
suffix follows for scalar arguments, as with maps, and the first argument
must be a buffer. Each layout of a compiled kernel loads its filter
module on first use. The filter variant has its own cache key, separate
from the map of the same kernel. The predicate is evaluated twice per
element, once while counting and once while scattering. This costs
arithmetic but avoids writing a mask and reading it twice.

A division by zero in the predicate sets a status word during the count.
The host reads it together with the total and raises
KernelExecutionException before allocating the output.

## Host side

The host reads the total and status between the scan and the scatter.
It then allocates the output with that exact length, so the native ABI
returns the length with the handle. An all-false result skips the
scatter.

Tile offsets, the total and the status live in a grow-only workspace
owned by the context. It needs eight bytes per 2,048 elements and is
freed with the context. Allocating this small buffer right after a large
free cost about a millisecond on the RTX 3060.

## Measurements

These are RTX 3060 medians for 50 million elements with half of them
kept. Each time includes the output allocation. The mask filter is the
earlier map-then-compact path, which the CPU backend still uses.

| Precision | compact | mask filter | fused filter |
|---|---|---|---|
| Float32 | 2.8 ms | 6.4 ms | 2.1 ms |
| Float64 | 5.4 ms | 12.7 ms | 4.2 ms |

The count kernel reads near 290 GB/s and the scatter near 320 GB/s.
