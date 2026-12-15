# Reductions

Runtime delegates reductions to backends implementing `ReductionBackend`.
Float reductions support Sum, Min and Max on buffers of the backend
precision: Float32 on Float32 backends and Float64 otherwise, which
includes integer backends and the CPU backend. A float result is a new
one-element buffer of the same type. Integer buffers are described below. Input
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

## CPU reference

The CPU backend reproduces the CUDA combination order in PHP. Each pass
uses the same grid of 256-lane blocks, then grid-stride lane sums and the
halving tree inside each block. Passes repeat until one value remains. Its
Float64 sums therefore match CUDA bit for bit and can serve as a reference.
A sequential loop would round differently. Min and Max propagate NaN and
order -0.0 below +0.0, as CUDA fmin and fmax do, so their results do not
depend on the order. On the CPU backend, a sum of one million values takes
about 170 ms.

## Fused map-reduce

`Runtime::mapReduce()` reduces the results of a kernel. Backends
implementing `MapReductionBackend` fuse the kernel into the reduction.
Other reduction backends store the map result in a temporary buffer,
reduce it and release it. Bool kernels contribute 1.0 or 0.0, as maps store
them, so a Sum counts the indices where the predicate holds.

On CUDA the generator emits the kernel body as a `photon_value` device
function that returns the value for one index. The first reduction pass
calls it in place of the input load, and no map result is stored. The
module also holds a `_fold` entry with the plain reduction, which folds the
partial results. Each reduction operation, precision and argument layout
gets its own module and cache key. Kernels load these modules lazily, on
first use.

The first pass uses the same grid as `reduce()`. It therefore combines the
values in the same order, so the result is bit-identical to reducing the
map output. A division by zero sets the context status word, as in maps.
The launch synchronizes once, then raises KernelExecutionException. Empty
inputs follow `reduce()`: an empty sum is zero and empty extrema raise
BufferException. Scalar arguments and input validation follow `map()`.

On the RTX 3060, a Float64 dot product of 50 million elements takes
2.4 ms fused instead of 5.4 ms for map plus reduce. That is about 330 GB/s
of input reads. A Float32 `norm` takes 1.3 ms instead of 2.5 ms.
Kernels limited by FP64 arithmetic gain less: Float64 `norm` drops from
9.1 to 7.6 ms.

## Integer reductions

Every backend reduces buffers of every integer type with Sum, Min, Max,
BitAnd, BitOr and BitXor. Elements widen to 64 bits as kernels read them:
Int32 sign-extends and the unsigned types zero-extend. Sums wrap modulo
2^64, like `u64\add()`, instead of overflowing to float. Min and Max order
signed values numerically and UInt64 values unsigned. The result is a
one-element Int64 buffer for Int32 and Int64 inputs and UInt64 otherwise.
Empty sums, ORs and XORs return 0 and an empty AND returns all ones.

Integer operations are associative and commutative, so the CPU backend
combines in input order and still matches CUDA bit for bit. CUDA runs them
as two-pass map-reductions over 64-bit partial results. On an RTX 3060 a
sum of 50 million UInt32 elements takes 0.67 ms and of Int64 elements
1.24 ms.

`mapReduce()` reduces what `map()` would store: a kernel with an int or
bool result reduces its output type as above, so `#[Output(UInt8)]` keeps
the low byte of each value first. A float output must have the backend
precision. Bitwise reductions reject float buffers.
