<?php

declare(strict_types=1);

namespace Photon\Backend;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Backend\Contracts\Backend;
use Photon\Exception\BufferException;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\Buffer;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\KernelDefinition;

/**
 * Non-owning indexes scoped to one backend. Handles retain their release
 * callbacks until released, while weak keys allow automatic reclamation.
 *
 * @internal
 * @template B of int|string
 * @template K of int|\Closure
 */
final class Resources
{
    /** @var \WeakMap<Buffer, B> */
    private readonly \WeakMap $buffers;
    /** @var \WeakMap<CompiledKernel, K> */
    private readonly \WeakMap $kernels;

    public function __construct(private readonly FloatType|IntegerType $type = FloatType::Float64)
    {
        $this->buffers = new \WeakMap();
        $this->kernels = new \WeakMap();
    }

    /**
     * @param B $data
     * @param \Closure(B, int): string $read
     * @param (\Closure(B): void)|null $free
     */
    public function buffer(int $length, int|string $data, \Closure $read, ?\Closure $free = null): Buffer
    {
        $buffer = new Buffer(
            $length,
            fn (Buffer $key): string => $read($this->buffers[$key], $length),
            function (Buffer $key) use ($free): void {
                if ($free !== null) {
                    $free($this->buffers[$key]);
                }
                unset($this->buffers[$key]);
            },
            $this->type,
        );
        $this->buffers[$buffer] = $data;
        return $buffer;
    }

    /**
     * @param K $data
     * @param (\Closure(K): void)|null $free
     */
    public function kernel(int $arity, int|\Closure $data, ?\Closure $free = null, bool $predicate = false): CompiledKernel
    {
        $kernel = new CompiledKernel($arity, function (CompiledKernel $key) use ($free): void {
            if ($free !== null) {
                $free($this->kernels[$key]);
            }
            unset($this->kernels[$key]);
        }, $predicate);
        $this->kernels[$kernel] = $data;
        return $kernel;
    }

    /** @return B */
    public function data(Buffer $input): int|string
    {
        $input->count();
        return $this->buffers[$input] ?? throw new BufferException('Incompatible input buffers');
    }

    /**
     * Validate two equal-length inputs owned by this backend.
     *
     * @return array{B, B}
     */
    public function pair(Buffer $values, Buffer $mask): array
    {
        $data = [$this->data($values), $this->data($mask)];
        if ($values->count() !== $mask->count()) {
            throw new BufferException('Input lengths differ');
        }
        return $data;
    }

    /** @return K */
    private function resolve(CompiledKernel $kernel): int|\Closure
    {
        return $this->kernels[$kernel] ?? throw new KernelExecutionException('Foreign or released kernel');
    }

    /**
     * @param array<Buffer|float> $inputs
     * @param \Closure(K, list<B|float>, int): Buffer $launch
     */
    public function execute(
        Backend $owner,
        KernelDefinition|CompiledKernel $kernel,
        array $inputs,
        \Closure $launch,
    ): Buffer {
        if ($this->type instanceof IntegerType) {
            throw new BufferException('Integer buffers cannot run floating-point kernels');
        }
        if (!$inputs || count($inputs) !== $kernel->arity) {
            throw new BufferException("Expected $kernel->arity input buffers");
        }
        $length = null;
        $data = [];
        foreach ($inputs as $input) {
            if (is_float($input)) {
                $data[] = $input;
                continue;
            }
            $length ??= $input->count();
            if ($input->count() !== $length) {
                throw new BufferException('Input lengths differ');
            }
            $data[] = $this->data($input);
        }
        if ($length === null) {
            throw new BufferException('At least one input buffer is required');
        }
        if ($kernel instanceof CompiledKernel) {
            $compiled = $this->resolve($kernel);
            return $length === 0 ? $owner->allocate(0) : $launch($compiled, $data, $length);
        }
        if ($length === 0) {
            return $owner->allocate(0);
        }
        $temporary = $owner->compile($kernel);
        try {
            return $launch($this->resolve($temporary), $data, $length);
        } finally {
            $temporary->release();
        }
    }
}
