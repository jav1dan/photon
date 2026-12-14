<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use Photon\Backend\Contracts\Backend;
use Photon\Backend\Contracts\CompactionBackend;
use Photon\Backend\Contracts\ReductionBackend;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Runtime\Reduction;
use Photon\Exception\BufferException;
use Photon\Backend\Resources;
use Photon\Codegen\Cuda\Generator;
use Photon\Exception\BackendUnavailableException;
use Photon\Memory\Buffer;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

final class CudaBackend implements Backend, ReductionBackend, CompactionBackend
{
    /** @var Resources<int, \Closure(string): int> */
    private readonly Resources $resources;
    private readonly NativeBridge $bridge;

    public function __construct(
        Generator $generator = new Generator(),
        int $device = 0,
        private readonly FloatType|IntegerType $type = FloatType::Float64,
    ) {
        $this->bridge = new NativeBridge($device, $generator, type: $type);
        $this->resources = new Resources($type);
    }

    private function __clone()
    {
    }

    public static function isAvailable(int $device = 0): bool
    {
        try {
            new self(device: $device);
            return true;
        } catch (BackendUnavailableException) {
            return false;
        }
    }

    public function getDeviceInfo(): DeviceInfo
    {
        return $this->bridge->info();
    }

    public function upload(array $values): Buffer
    {
        return $this->uploadBinary($this->type->encode($values));
    }

    public function uploadBinary(string $bytes): Buffer
    {
        return $this->buffer($this->bridge->upload($bytes), $this->type->length($bytes));
    }

    public function allocate(int $length): Buffer
    {
        return $this->buffer($this->bridge->allocate($length), $length);
    }

    private function buffer(int $id, int $length): Buffer
    {
        return $this->resources->buffer($length, $id, $this->bridge->download(...), $this->bridge->free(...));
    }

    public function compile(KernelDefinition $kernel): CompiledKernel
    {
        $bridge = $this->bridge;
        $modules = ['' => $bridge->load($kernel)];
        $resolve = static function (string $layout) use ($bridge, $kernel, &$modules): int {
            return $modules[$layout] ??= $bridge->load($kernel, $layout);
        };
        return $this->resources->kernel(
            $kernel->arity,
            $resolve,
            predicate: $kernel->ir->returnType === ScalarType::Boolean,
        );
    }

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer|float ...$inputs): Buffer
    {
        return $this->resources->execute($this, $kernel, $inputs, $this->run(...));
    }

    /**
     * @param \Closure(string): int $resolve
     * @param list<int|float> $handles
     */
    private function run(\Closure $resolve, array $handles, int $length, ?float &$time = null): Buffer
    {
        $layout = '';
        foreach ($handles as $handle) {
            $layout .= is_float($handle) ? 's' : 'b';
        }
        $module = $resolve(str_contains($layout, 's') ? $layout : '');
        return $this->buffer($this->bridge->launch($module, $handles, $time), $length);
    }

    /** @internal Run an extra launch and discard the output after timing it. */
    public function profileMilliseconds(CompiledKernel $kernel, Buffer|float ...$inputs): float
    {
        $time = 0.0;
        $this->resources->execute(
            $this,
            $kernel,
            $inputs,
            function (\Closure $resolve, array $handles, int $length) use (&$time): Buffer {
                return $this->run($resolve, $handles, $length, $time);
            },
        )->release();
        return $time ?? throw new \LogicException('Missing CUDA event measurement');
    }

    public function reduce(Reduction $operation, Buffer $input): Buffer
    {
        $id = $this->resources->data($input);
        if ($this->type instanceof IntegerType) {
            throw new BufferException('Reduction requires floating-point buffers');
        }
        if ($input->count() === 0) {
            if ($operation !== Reduction::Sum) {
                throw new BufferException('Minimum and maximum require a nonempty buffer');
            }
            return $this->allocate(1);
        }
        return $this->buffer($this->bridge->reduce($operation, $id), 1);
    }

    public function compact(Buffer $values, Buffer $mask): Buffer
    {
        [$data, $flags] = $this->resources->pair($values, $mask);
        if ($this->type instanceof IntegerType) {
            throw new BufferException('Compaction requires floating-point buffers');
        }
        if ($values->count() === 0) {
            return $this->allocate(0);
        }
        [$id, $length] = $this->bridge->compact($data, $flags);
        return $this->buffer($id, $length);
    }

    public function synchronize(): void
    {
        $this->bridge->synchronize();
    }
}
