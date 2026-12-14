<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Backend\Contracts\Backend;
use Photon\Compiler\Lowering\Compiler;
use Photon\Backend\Contracts\ReductionBackend;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\Buffer;

final readonly class Runtime
{
    public function __construct(private Backend $backend, private Compiler $compiler = new Compiler())
    {
    }

    public function getDeviceInfo(): DeviceInfo
    {
        return $this->backend->getDeviceInfo();
    }

    /** @param list<float>|list<int> $values */
    public function upload(array $values): Buffer
    {
        return $this->backend->upload($values);
    }

    public function uploadBinary(string $bytes): Buffer
    {
        return $this->backend->uploadBinary($bytes);
    }

    public function allocate(int $length): Buffer
    {
        return $this->backend->allocate($length);
    }

    public function compile(string $function): CompiledKernel
    {
        return $this->backend->compile(new KernelDefinition($function, $this->compiler));
    }

    public function map(string|CompiledKernel $function, Buffer|float ...$inputs): Buffer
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

    public function synchronize(): void
    {
        $this->backend->synchronize();
    }
}
