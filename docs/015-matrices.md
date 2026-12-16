# Matrices

`Photon\Memory\Matrix` describes a dense row-major matrix: element
(r, c) lives at `r * columns + c` of its buffer. It holds a buffer and
its dimensions and shares the buffer: releasing either one releases both.

```php
use Photon\Memory\Matrix;

$a = $runtime->matrix([[1.0, 2.0], [3.0, 4.0]]);     // list of rows
$b = new Matrix($runtime->upload($values), 2, 500);   // an existing buffer
$c = $runtime->matmul($a, $b);                        // 2 x 500
$t = $runtime->transpose($c);                         // 500 x 2
print_r($t->toArray());                               // one list per row
```

`matrix()` takes a list of rows of equal length and the element type of
`upload()`. A matrix with no columns needs the constructor, as in
`new Matrix($runtime->upload([]), 3, 0)`. The buffer of a matrix works with
every other runtime operation, so `map()` applies a kernel to each element
and `reduce()` folds all of them.

## Row and column indexes

`mapMatrix()` applies a kernel to each element of matrices of one shape,
and to scalars, and returns a matrix of that shape. An int parameter
marked `#[Photon\Attributes\Row]` or `#[Photon\Attributes\Column]`
takes no argument: it receives the row or column of the element, counted
from 0.

```php
use Photon\Attributes\{Column, Kernel, Row};

#[Kernel]
function lower(float $x, #[Row] int $row, #[Column] int $column): float
{
    if ($column > $row) {
        return 0.0;
    }
    return $x;
}

$triangle = $runtime->mapMatrix('lower', $a);
```

`map()`, `filter()` and `mapReduce()` treat their buffers as one row: the
row is 0 and the column is the element index. In `filter()`, the first
parameter still receives the values, so it cannot be an index.

The runtime passes the row length in the argument slot of an index
parameter, and the kernel divides the element index by it, so indexes
cost no memory traffic. An index lies in [0, 2^32 - 1] for range
analysis, and a larger one stops the kernel with the range error; this
bounds 1-D calls with index parameters to 2^32 elements. Index parameters
take no other attributes, are public in constant-time kernels, and a
kernel needs at least one other parameter. A call needs at least one
matrix or buffer, which sets the number of elements.

## Products

`matmul($a, $b)` multiplies an m x k and a k x n matrix of one float type
into an m x n matrix. Integer products are rejected: PHP turns an
overflowing int product into a float, which a fixed-width result cannot
hold.

Every element of the result adds its k products in order, starting from
zero, with a separately rounded multiplication and addition:

```php
$sum = 0.0;
for ($q = 0; $q < $k; ++$q) {
    $sum = $sum + $a[$i][$q] * $b[$q][$j];
}
```

NVRTC compiles without fused multiply-add, so the CUDA result has the
bits of this loop, and the CPU backend runs it, rounding each Float32 step.
Only the bit patterns of NaN results may differ between backends. A
blocked or fused library GEMM would round differently.

The CUDA kernel computes a 64 x 64 tile of the result per block of 256
threads. It walks k in steps of 16 through shared memory and keeps a 4 x 4
grid of accumulators per thread, rows `ty + 16 i` and columns `tx + 16 j`,
so shared reads are broadcasts or consecutive and global stores coalesce.
Tiles past the edges load zeros only where both inputs lie beyond k,
which adds `0 * 0` and changes no sum.

## Transposes

`transpose()` accepts every element type and copies through padded 32 x 32
shared tiles, so both the reads and the writes coalesce.

## Performance

On an RTX 3060, best of three, square matrices:

| n | Float32 matmul | Float64 matmul | Float32 transpose |
|---:|---:|---:|---:|
| 512 | 0.16 ms, 1.7 TFLOP/s | 3.9 ms, 68 GFLOP/s | 0.02 ms |
| 1024 | 0.88 ms, 2.4 TFLOP/s | 26 ms, 83 GFLOP/s | 0.04 ms |
| 2048 | 8.1 ms, 2.1 TFLOP/s | 200 ms, 86 GFLOP/s | 0.12 ms |
| 4096 | 50 ms, 2.8 TFLOP/s | 1.75 s, 79 GFLOP/s | 0.46 ms, 294 GB/s |

Without fused multiply-add each product and sum is a separate
instruction, which halves the peak rate; Float64 runs close to that
limit of the card. The CPU backend multiplies two 256 x 256 Float64
matrices in 0.56 s.

## Native interface

`photon_module_load_entry` accepts `PHOTON_MODULE_MATMUL` with an entry of
six parameters `(a, b, c, m, n, k)` and `PHOTON_MODULE_TRANSPOSE` with an
entry of four parameters `(input, output, rows, columns)`. `photon_matmul`
and `photon_transpose` check the buffer sizes against the dimensions and
return a new buffer. Neither kernel can fail, so neither uses a status
word. Rebuild `libphoton.so` to use them.
