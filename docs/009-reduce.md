# CUDA reductions

Runtime delegates reductions to backends implementing `ReductionBackend`.
The CUDA backend supports Sum, Min and Max on one Float32 or Float64 buffer.
The result is a new one-element device buffer of the same type. Input
ownership and contents remain unchanged. Empty sums allocate one zero on
the device. Empty extrema raise BufferException. NaN propagates through
all three operations. Parallel addition may round differently from a PHP
loop, especially when positive and negative terms nearly cancel.

The operation enum and precision select generated source and separate cache
keys. Each reduction entry takes three 64-bit slots for input, output and
length. The loader checks the entry name, signature and 256-thread block
support. Map and reduction launch paths reject each other's modules.

Inputs of up to 2,048 elements run one single-block pass. Larger inputs
run a first pass over a fixed grid of up to 1,024 blocks. Each thread
combines a grid-stride sequence of elements in a register. A second
single-block pass then folds the partial results. The grid does not
depend on the device, so a given length always combines elements in the
same order.

Within a block, each thread stores its partial value in shared memory.
The block then halves the active lanes at each step. Every thread reaches
every barrier, including lanes beyond the input. The bounds check skips
partners that loaded no element, so partial blocks need no numeric padding.

Min and Max test for NaN on the integer bit pattern in the per-element
loop. They record NaN in a flag and write a quiet NaN at the end of the
thread. This keeps the loop off the FP64 units, which run at a small
fraction of FP32 speed on consumer GPUs. On an RTX 3060 every operation
reaches about 310 GB/s on Float64 and 285 GB/s on Float32 for 50 million
elements. Before this change the throughput was 85 to 120 GB/s.

The native runtime enqueues both passes and synchronizes once. It keeps
every intermediate buffer alive until synchronization. RAII frees
temporaries on both success and failure. Only the final buffer enters the
context's handle table. A singleton still runs one pass to preserve
independent ownership. No partial result crosses the host boundary.
