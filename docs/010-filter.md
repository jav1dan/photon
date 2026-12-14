# Filter and compaction

`Runtime::compact($values, $mask)` keeps each value whose mask element is
nonzero. Both signed zeros drop the element. NaN compares unequal to zero,
so it keeps the element. The inputs need the same backend and length. The
output is a new buffer of the same type with the kept values in input
order. It can be empty. The inputs stay unchanged.

`Runtime::filter($predicate, $values, ...$arguments)` requires a kernel
that returns `bool`. Compiled kernels carry this in `CompiledKernel::$predicate`.
The predicate receives each value first, followed by scalars or buffers of
the same length. Filter maps the predicate into a temporary 1.0/0.0 mask,
compacts the values with it and releases the mask. Backends implement
`CompactionBackend`. The CUDA and CPU backends both support it. Integer
storage is rejected.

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

The host reads the eight-byte total between the scan and the scatter.
It then allocates the output with that exact length, so the native ABI
returns the length with the handle. An all-false mask skips the scatter.
The mask test uses the integer bit pattern and stays off the FP64 units.

Tile offsets live in a grow-only workspace owned by the context. It needs
eight bytes per 2,048 elements and is freed with the context. Allocating
this small buffer right after a large free cost about a millisecond on
the RTX 3060.

## Measurements

These are RTX 3060 medians for compacting 50 million elements with half
of them kept. Each time includes the output allocation.

| Precision | compact | map of predicate | filter |
|---|---|---|---|
| Float32 | 2.8 ms | 2.4 ms | 6.4 ms |
| Float64 | 5.9 ms | 5.3 ms | 12.7 ms |

The count kernel reads near 290 GB/s and the scatter near 320 GB/s. The
mask is written once and read twice. A fused filter that evaluates the
predicate inside the count and scatter kernels would avoid both. This is
a possible future change.
