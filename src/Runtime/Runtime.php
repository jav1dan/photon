<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Backend\Contracts\Backend;
use Photon\Compiler\Lowering\Compiler;
use Photon\Backend\Contracts\CompactionBackend;
use Photon\Backend\Contracts\FilterBackend;
use Photon\Backend\Contracts\MapReductionBackend;
use Photon\Backend\Contracts\ReductionBackend;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\Buffer;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

final readonly class Runtime
{
    public function __construct(private Backend $backend, private Compiler $compiler = new Compiler())
    {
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
        return $this->backend->compile(new KernelDefinition($function, $this->compiler));
    }

    public function map(string|CompiledKernel $function, Buffer|float|int ...$inputs): Buffer
    {
        $kernel = is_string($function) ? new KernelDefinition($function, $this->compiler) : $function;
        return $this->backend->execute($kernel, ...array_values($inputs));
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
        $kernel = is_string($function) ? new KernelDefinition($function, $this->compiler) : $function;
        if ($this->backend instanceof MapReductionBackend) {
            return $this->backend->mapReduce($operation, $kernel, ...array_values($inputs));
        }
        if (!$this->backend instanceof ReductionBackend) {
            throw new KernelExecutionException('Backend does not support reductions');
        }
        $values = $this->backend->execute($kernel, ...array_values($inputs));
        try {
            return $this->backend->reduce($operation, $values);
        } finally {
            $values->release();
        }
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
        $kernel = is_string($predicate) ? new KernelDefinition($predicate, $this->compiler) : $predicate;
        $boolean = $kernel instanceof CompiledKernel
            ? $kernel->predicate
            : $kernel->ir->returnType === ScalarType::Boolean;
        if (!$boolean) {
            throw new KernelExecutionException('Filter requires a kernel that returns bool');
        }
        if ($this->backend instanceof FilterBackend) {
            return $this->backend->filter($kernel, $values, ...array_values($arguments));
        }
        if (!$this->backend instanceof CompactionBackend) {
            throw new KernelExecutionException('Backend does not support compaction');
        }
        // Without a fused filter, evaluate the predicate into a temporary mask.
        $mask = $this->backend->execute($kernel, $values, ...array_values($arguments));
        try {
            return $this->backend->compact($values, $mask);
        } finally {
            $mask->release();
        }
    }

    public function synchronize(): void
    {
        $this->backend->synchronize();
    }
}
