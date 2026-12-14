<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use Photon\Backend\Contracts\Backend;
use Photon\Backend\Resources;
use Photon\Codegen\Cuda\Generator;
use Photon\Exception\BackendUnavailableException;
use Photon\Memory\Buffer;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

final class CudaBackend implements Backend
{
    /** @var Resources<int, int> */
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
        return $this->resources->kernel($kernel->arity, $this->bridge->load($kernel));
    }

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer ...$inputs): Buffer
    {
        return $this->resources->execute($this, $kernel, $inputs, $this->run(...));
    }

    /** @param list<int> $handles */
    private function run(int $module, array $handles, int $length): Buffer
    {
        return $this->buffer($this->bridge->launch($module, $handles), $length);
    }

    /** @internal Run an extra launch and discard the output after timing it. */
    public function profileMilliseconds(CompiledKernel $kernel, Buffer ...$inputs): float
    {
        $time = 0.0;
        $this->resources->execute(
            $this,
            $kernel,
            $inputs,
            function (int $module, array $handles, int $length) use (&$time): Buffer {
                return $this->buffer($this->bridge->launch($module, $handles, $time), $length);
            },
        )->release();
        return $time ?? throw new \LogicException('Missing CUDA event measurement');
    }

    public function synchronize(): void
    {
        $this->bridge->synchronize();
    }
}
