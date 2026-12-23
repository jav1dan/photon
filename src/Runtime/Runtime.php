<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Backend\Contracts\Backend;
use Photon\Compiler\Lowering\Compiler;
use Photon\Backend\Contracts\BlockBackend;
use Photon\Backend\Contracts\CompactionBackend;
use Photon\Backend\Contracts\FilterBackend;
use Photon\Backend\Contracts\MapReductionBackend;
use Photon\Backend\Contracts\MultiwordBackend;
use Photon\Backend\Contracts\DeferredBackend;
use Photon\Backend\Contracts\MatrixBackend;
use Photon\Exception\BufferException;
use Photon\Memory\Matrix;
use Photon\Backend\Contracts\ReductionBackend;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\Buffer;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

final readonly class Runtime
{
    /**
     * Kernels compiled for names passed to map(), mapReduce() and filter().
     * PHP cannot redefine a loaded function, so a name keeps its meaning for
     * the life of the process.
     */
    private KernelRegistry $kernels;

    public function __construct(private Backend $backend, private Compiler $compiler = new Compiler())
    {
        $this->kernels = new KernelRegistry();
    }

    /** The compiled kernel for a function name, compiled on first use. */
    private function kernel(string $function): CompiledKernel
    {
        return $this->kernels->get($function, fn (): CompiledKernel => $this->backend->compile(new KernelDefinition($function, $this->compiler)));
    }

    public function getDeviceInfo(): DeviceInfo
    {
        return $this->backend->getDeviceInfo();
    }

    /**
     * Without a type, buffers have the backend's element type. Kernels take
     * integer buffers for int parameters and floating-point buffers for
     * float parameters, so one call may mix element types.
     *
     * @param list<float>|list<int> $values
     */
    public function upload(array $values, FloatType|IntegerType|null $type = null): Buffer
    {
        return $this->backend->upload($values, $type);
    }

    public function uploadBinary(string $bytes, FloatType|IntegerType|null $type = null): Buffer
    {
        return $this->backend->uploadBinary($bytes, $type);
    }

    public function allocate(int $length, FloatType|IntegerType|null $type = null): Buffer
    {
        return $this->backend->allocate($length, $type);
    }

    public function compile(string $function): CompiledKernel
    {
        // The caller owns, and may release, the kernel it receives.
        return $this->backend->compile(new KernelDefinition($function, $this->compiler));
    }

    /**
     * Apply a kernel to each element. #[Row] and #[Column] parameters take
     * no argument: the buffers form one row, so the row is 0 and the column
     * is the element index.
     */
    public function map(string|CompiledKernel $function, Buffer|float|int ...$inputs): Buffer
    {
        $kernel = is_string($function) ? $this->kernel($function) : $function;
        return $this->backend->execute($kernel, ...self::arguments($kernel, $inputs, PHP_INT_MAX));
    }

    /**
     * Apply a kernel to each element of matrices of one shape, and of
     * scalars, into a matrix of that shape. #[Row] and #[Column] parameters
     * take no argument and receive the row and column of the element.
     */
    public function mapMatrix(string|CompiledKernel $function, Matrix|float|int ...$inputs): Matrix
    {
        $kernel = is_string($function) ? $this->kernel($function) : $function;
        $shape = null;
        $arguments = [];
        foreach (array_values($inputs) as $input) {
            if ($input instanceof Matrix) {
                $shape ??= [$input->rows, $input->columns];
                if ([$input->rows, $input->columns] !== $shape) {
                    throw new BufferException("Matrix shapes differ: {$shape[0]} x {$shape[1]} and {$input->rows} x {$input->columns}");
                }
                $arguments[] = $input->buffer;
            } else {
                $arguments[] = $input;
            }
        }
        if ($shape === null) {
            throw new BufferException('At least one input matrix is required');
        }
        $result = $this->backend->execute($kernel, ...self::arguments($kernel, $arguments, max($shape[1], 1)));
        return new Matrix($result, $shape[0], $shape[1]);
    }

    /**
     * The arguments with the row length in place of each #[Row] and
     * #[Column] parameter.
     *
     * @param array<Buffer|float|int> $inputs
     * @return list<Buffer|float|int>
     */
    private static function arguments(CompiledKernel $kernel, array $inputs, int $columns): array
    {
        $inputs = array_values($inputs);
        if (array_filter($kernel->indexes) === []) {
            return $inputs;
        }
        $expected = $kernel->arity - count(array_filter($kernel->indexes));
        if (count($inputs) !== $expected) {
            throw new BufferException("Expected $expected arguments besides #[Row] and #[Column] parameters");
        }
        $arguments = [];
        foreach ($kernel->indexes as $index) {
            $arguments[] = $index === null ? array_shift($inputs) : $columns;
        }
        /** @var list<Buffer|float|int> $arguments */
        return $arguments;
    }

    public function reduce(Reduction $operation, Buffer $input): Buffer
    {
        if (!$this->backend instanceof ReductionBackend) {
            throw new KernelExecutionException('Backend does not support reductions');
        }
        return $this->backend->reduce($operation, $input);
    }

    /**
     * Reduce the results of a kernel into a one-element buffer. Backends that
     * fuse the kernel into the reduction store no intermediate map result.
     * Bool kernels contribute 1.0 or 0.0, so Sum counts matching elements.
     */
    public function mapReduce(Reduction $operation, string|CompiledKernel $function, Buffer|float|int ...$inputs): Buffer
    {
        $kernel = is_string($function) ? $this->kernel($function) : $function;
        $inputs = self::arguments($kernel, $inputs, PHP_INT_MAX);
        if ($this->backend instanceof MapReductionBackend) {
            return $this->backend->mapReduce($operation, $kernel, ...$inputs);
        }
        if (!$this->backend instanceof ReductionBackend) {
            throw new KernelExecutionException('Backend does not support reductions');
        }
        $values = $this->backend->execute($kernel, ...$inputs);
        try {
            return $this->backend->reduce($operation, $values);
        } finally {
            $values->release();
        }
    }

    /**
     * Inclusive scan: element k of the result combines elements 0 to k with
     * the operation. Integer buffers scan as 64-bit values whose sums wrap,
     * as reduce() does, and float buffers need the backend precision.
     */
    public function scan(Reduction $operation, Buffer $input): Buffer
    {
        return $this->blocks()->scan($operation, $input);
    }

    /**
     * Count the values of an integer buffer into $bins Int64 counters, one
     * per value from 0 to $bins - 1. Other values raise an error.
     */
    public function histogram(Buffer $values, int $bins): Buffer
    {
        return $this->blocks()->histogram($values, $bins);
    }

    /**
     * Sort ascending into a new buffer of the same type. Equal elements keep
     * their input order. Floats order -NaN < -INF < -0.0 < +0.0 < INF < NaN.
     */
    public function sort(Buffer $values): Buffer
    {
        return $this->blocks()->sort($values);
    }

    /**
     * The UInt32 input positions of the elements in the order of sort():
     * gather($values, argsort($values)) equals sort($values), and gathering
     * other buffers with the same positions reorders them alongside.
     */
    public function argsort(Buffer $values): Buffer
    {
        return $this->blocks()->argsort($values);
    }

    /**
     * Element k of the result is the element of $values at $indexes[k]. The
     * indexes are an integer buffer of any length and may repeat. An index
     * outside the values raises an error.
     */
    public function gather(Buffer $values, Buffer $indexes): Buffer
    {
        return $this->blocks()->gather($values, $indexes);
    }

    /**
     * Upload a matrix given as a list of rows of equal length. Without a
     * type, the matrix has the backend's element type.
     *
     * @param array<mixed> $rows A list of lists of float or int values.
     */
    public function matrix(array $rows, FloatType|IntegerType|null $type = null): Matrix
    {
        if (!array_is_list($rows)) {
            throw new BufferException('Expected a list of rows');
        }
        $columns = is_array($rows[0] ?? null) ? count($rows[0]) : 0;
        $values = [];
        foreach ($rows as $row) {
            if (!is_array($row)) {
                throw new BufferException('Expected a list of rows, each a list of values');
            }
            if (count($row) !== $columns || !array_is_list($row)) {
                throw new BufferException("Expected rows that are lists of $columns values");
            }
            array_push($values, ...$row);
        }
        // The element type checks each value.
        /** @var list<float|int> $values */
        return new Matrix($this->backend->upload($values, $type), count($rows), $columns);
    }

    /**
     * The product A B of an m x k and a k x n matrix of one float type, as
     * an m x n matrix. CUDA computes 64 x 64 tiles of the result through
     * shared memory. Every element adds its k products in order, starting
     * from zero, with separately rounded multiplication and addition, so
     * the CPU backend returns the same bits.
     */
    public function matmul(Matrix $a, Matrix $b): Matrix
    {
        if ($a->columns !== $b->rows) {
            throw new BufferException("Cannot multiply a {$a->rows} x {$a->columns} matrix by a {$b->rows} x {$b->columns} matrix");
        }
        return new Matrix(
            $this->matrices()->matmul($a->buffer, $b->buffer, $a->rows, $b->columns, $a->columns),
            $a->rows,
            $b->columns,
        );
    }

    /** The transpose of a matrix of any element type. */
    public function transpose(Matrix $matrix): Matrix
    {
        return new Matrix(
            $this->matrices()->transpose($matrix->buffer, $matrix->rows, $matrix->columns),
            $matrix->columns,
            $matrix->rows,
        );
    }

    private function matrices(): MatrixBackend
    {
        return $this->backend instanceof MatrixBackend
            ? $this->backend
            : throw new KernelExecutionException('Backend does not support matrices');
    }

    /** @internal Used by BigIntegers. */
    public function multiword(string $operation, int $limbs, int $count, Buffer ...$operands): Buffer
    {
        if (!$this->backend instanceof MultiwordBackend) {
            throw new KernelExecutionException('Backend does not support big integers');
        }
        return $this->backend->multiword($operation, $limbs, $count, ...$operands);
    }

    private function blocks(): BlockBackend
    {
        if (!$this->backend instanceof BlockBackend) {
            throw new KernelExecutionException('Backend does not support scans, histograms, sorts and gathers');
        }
        return $this->backend;
    }

    /** Keep values whose mask element is nonzero or NaN, in input order. */
    public function compact(Buffer $values, Buffer $mask): Buffer
    {
        if (!$this->backend instanceof CompactionBackend) {
            throw new KernelExecutionException('Backend does not support compaction');
        }
        return $this->backend->compact($values, $mask);
    }

    /**
     * Keep the elements of $values for which a bool kernel returns true. The
     * kernel receives each value first, followed by the remaining arguments.
     */
    public function filter(string|CompiledKernel $predicate, Buffer $values, Buffer|float|int ...$arguments): Buffer
    {
        $kernel = is_string($predicate) ? $this->kernel($predicate) : $predicate;
        if (!$kernel->predicate) {
            throw new KernelExecutionException('Filter requires a kernel that returns bool');
        }
        if (($kernel->indexes[0] ?? null) !== null) {
            throw new KernelExecutionException('The first filter parameter receives the values, not an index');
        }
        $arguments = array_slice(self::arguments($kernel, [$values, ...array_values($arguments)], PHP_INT_MAX), 1);
        if ($this->backend instanceof FilterBackend) {
            return $this->backend->filter($kernel, $values, ...$arguments);
        }
        if (!$this->backend instanceof CompactionBackend) {
            throw new KernelExecutionException('Backend does not support compaction');
        }
        // Without a fused filter, evaluate the predicate into a temporary mask.
        $mask = $this->backend->execute($kernel, $values, ...$arguments);
        try {
            return $this->backend->compact($values, $mask);
        } finally {
            $mask->release();
        }
    }

    /**
     * Wait for queued work. Inside batch(), this also reports a kernel
     * failure that the queue collected.
     */
    public function synchronize(): void
    {
        $this->backend->synchronize();
    }

    /**
     * Run $work with deferred launches: map(), reduce(), mapReduce(),
     * scan(), histogram(), sort(), argsort(), gather() and the BigIntegers
     * operations return their buffers without waiting for the GPU, so consecutive operations
     * queue back to back and PHP code between them overlaps with the GPU.
     * Operations keep their order, and buffers may be passed on, released
     * or downloaded at any time. A download waits for the queue.
     *
     * A kernel failure, such as a division by zero, surfaces at the next
     * download, synchronize() or when batch() returns, as the same
     * KernelExecutionException, rather than from the call that queued the
     * kernel. filter() and compact() wait for their counts. Backends
     * without deferred mode run the work as usual. Batches may nest.
     *
     * @template T
     * @param callable(self): T $work
     * @return T
     */
    public function batch(callable $work): mixed
    {
        if (!$this->backend instanceof DeferredBackend || $this->backend->defer(true)) {
            // Run as usual, or inside an enclosing batch.
            return $work($this);
        }
        try {
            $result = $work($this);
        } catch (\Throwable $error) {
            try {
                $this->backend->defer(false);
            } catch (\Throwable) {
                // The work's own exception explains the batch better.
            }
            throw $error;
        }
        $this->backend->defer(false);
        return $result;
    }
}
