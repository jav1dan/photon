<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use Photon\Backend\Contracts\Backend;
use Photon\Backend\Contracts\FilterBackend;
use Photon\Backend\Contracts\MapReductionBackend;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Runtime\Reduction;
use Photon\Exception\BufferException;
use Photon\Backend\Resources;
use Photon\Backend\IntegerArgument;
use Photon\Codegen\Cuda\Generator;
use Photon\Exception\BackendUnavailableException;
use Photon\Memory\Buffer;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

final class CudaBackend implements Backend, MapReductionBackend, FilterBackend
{
    /** @var Resources<int, \Closure(string, Reduction|bool): int> */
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
        $this->resources->check($kernel->ir);
        $bridge = $this->bridge;
        $modules = ['map:' => $bridge->load($kernel)];
        // Fused filter and map-reduce modules load on first use, per argument
        // layout. The mode is true for a filter and a Reduction for map-reduce.
        $resolve = static function (string $layout, Reduction|bool $mode) use ($bridge, $kernel, &$modules): int {
            return match (true) {
                $mode instanceof Reduction => $modules[strtolower($mode->name) . ":$layout"]
                    ??= $bridge->loadMapReduce($kernel, $mode, $layout),
                $mode => $modules["filter:$layout"] ??= $bridge->loadFilter($kernel, $layout),
                default => $modules["map:$layout"] ??= $bridge->load($kernel, $layout),
            };
        };
        return $this->resources->kernel(
            $kernel->arity,
            $resolve,
            predicate: $kernel->ir->returnType === ScalarType::Boolean,
        );
    }

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer|float|int ...$inputs): Buffer
    {
        return $this->resources->execute($this, $kernel, $inputs, $this->run(...));
    }

    /**
     * @param \Closure(string, bool): int $resolve
     * @param list<int|float|IntegerArgument> $handles
     */
    private function run(\Closure $resolve, array $handles, int $length, ?float &$time = null): Buffer
    {
        $module = $resolve(self::layout($handles), false);
        return $this->buffer($this->bridge->launch($module, $handles, $time), $length);
    }

    /** @param list<int|float|IntegerArgument> $handles */
    private static function layout(array $handles): string
    {
        $layout = '';
        foreach ($handles as $handle) {
            $layout .= is_int($handle) ? 'b' : 's';
        }
        return str_contains($layout, 's') ? $layout : '';
    }

    public function filter(CompiledKernel|KernelDefinition $predicate, Buffer $values, Buffer|float|int ...$arguments): Buffer
    {
        $this->resources->data($values);
        if ($this->type instanceof IntegerType) {
            throw new BufferException('Filters require floating-point buffers');
        }
        return $this->resources->execute(
            $this,
            $predicate,
            [$values, ...array_values($arguments)],
            function (\Closure $resolve, array $handles): Buffer {
                [$id, $length] = $this->bridge->filter($resolve(self::layout($handles), true), $handles);
                return $this->buffer($id, $length);
            },
        );
    }

    /** @internal Run an extra launch and discard the output after timing it. */
    public function profileMilliseconds(CompiledKernel $kernel, Buffer|float|int ...$inputs): float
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

    public function mapReduce(Reduction $operation, CompiledKernel|KernelDefinition $kernel, Buffer|float|int ...$inputs): Buffer
    {
        if ($this->type instanceof IntegerType) {
            throw new BufferException('Reduction requires floating-point buffers');
        }
        $result = $this->resources->execute(
            $this,
            $kernel,
            array_values($inputs),
            function (\Closure $resolve, array $handles) use ($operation): Buffer {
                return $this->buffer($this->bridge->mapReduce($resolve(self::layout($handles), $operation), $handles), 1);
            },
        );
        // Empty inputs skip the launch and return an empty buffer.
        if ($result->count() === 0) {
            $result->release();
            if ($operation !== Reduction::Sum) {
                throw new BufferException('Minimum and maximum require a nonempty buffer');
            }
            return $this->allocate(1);
        }
        return $result;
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

    /**
     * Released device buffers stay pooled for reuse by buffers of the same
     * size, up to a quarter of device memory. Trim returns them to the driver,
     * for example before another process needs the memory.
     */
    public function trim(): void
    {
        $this->bridge->trim();
    }

    public function synchronize(): void
    {
        $this->bridge->synchronize();
    }
}
