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
    /** @var Resources<int, \Closure(string, Reduction|bool, list<FloatType|IntegerType|null>): int> */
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

    public function upload(array $values, FloatType|IntegerType|null $type = null): Buffer
    {
        $type ??= $this->type;
        return $this->uploadBinary($type->encode($values), $type);
    }

    public function uploadBinary(string $bytes, FloatType|IntegerType|null $type = null): Buffer
    {
        $type ??= $this->type;
        return $this->buffer($this->bridge->upload($bytes, $type), $type->length($bytes), $type);
    }

    public function allocate(int $length, FloatType|IntegerType|null $type = null): Buffer
    {
        $type ??= $this->type;
        return $this->buffer($this->bridge->allocate($length, $type), $length, $type);
    }

    private function buffer(int $id, int $length, FloatType|IntegerType|null $type = null): Buffer
    {
        $type ??= $this->type;
        $bridge = $this->bridge;
        return $this->resources->buffer(
            $length,
            $id,
            static fn (int $id, int $length): string => $bridge->download($id, $length, $type),
            $bridge->free(...),
            $type,
        );
    }

    public function compile(KernelDefinition $kernel): CompiledKernel
    {
        $bridge = $this->bridge;
        $defaults = Resources::defaults($kernel->ir, $this->type);
        $modules = ['map::' . self::signature($defaults) => $bridge->load($kernel, '', $defaults)];
        // Other layouts, element types and the fused filter and map-reduce
        // modules load on first use. The mode is true for a filter and a
        // Reduction for map-reduce.
        return $this->resources->kernel(
            $kernel->ir,
            static function (string $layout, Reduction|bool $mode, array $types) use ($bridge, $kernel, &$modules): int {
                $key = "$layout:" . self::signature($types);
                return match (true) {
                    $mode instanceof Reduction => $modules[strtolower($mode->name) . ":$key"]
                        ??= $bridge->loadMapReduce($kernel, $mode, $layout, $types),
                    $mode => $modules["filter:$key"] ??= $bridge->loadFilter($kernel, $layout, $types),
                    default => $modules["map:$key"] ??= $bridge->load($kernel, $layout, $types),
                };
            },
        );
    }

    /** @param list<FloatType|IntegerType|null> $types */
    private static function signature(array $types): string
    {
        return implode(',', array_map(static fn ($type): string => $type === null ? '-' : $type->name, $types));
    }

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer|float|int ...$inputs): Buffer
    {
        return $this->resources->execute($this, $kernel, $inputs, $this->run(...));
    }

    /**
     * @param \Closure(string, bool, list<FloatType|IntegerType|null>): int $resolve
     * @param list<int|float|IntegerArgument> $handles
     * @param list<FloatType|IntegerType|null> $types
     */
    private function run(
        \Closure $resolve,
        array $handles,
        int $length,
        array $types,
        FloatType|IntegerType $output,
        ?float &$time = null,
    ): Buffer {
        $module = $resolve(self::layout($handles), false, $types);
        return $this->buffer($this->bridge->launch($module, $handles, $time), $length, $output);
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
        if ($values->type !== $this->type) {
            throw new BufferException("Filters require {$this->type->name} values");
        }
        return $this->resources->execute(
            $this,
            $predicate,
            [$values, ...array_values($arguments)],
            function (\Closure $resolve, array $handles, int $length, array $types): Buffer {
                [$id, $length] = $this->bridge->filter($resolve(self::layout($handles), true, $types), $handles);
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
            function (\Closure $resolve, array $handles, int $length, array $types, FloatType|IntegerType $output) use (&$time): Buffer {
                return $this->run($resolve, $handles, $length, $types, $output, $time);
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
        if ($input->type !== $this->type) {
            throw new BufferException("Reduction requires {$this->type->name} buffers");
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
        if (($kernel instanceof CompiledKernel ? $kernel->result : $kernel->ir->returnType) === ScalarType::Int64) {
            throw new BufferException('Reduction requires a kernel that returns float or bool');
        }
        $result = $this->resources->execute(
            $this,
            $kernel,
            array_values($inputs),
            function (\Closure $resolve, array $handles, int $length, array $types) use ($operation): Buffer {
                return $this->buffer($this->bridge->mapReduce($resolve(self::layout($handles), $operation, $types), $handles), 1);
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
        if ($values->type !== $this->type || $mask->type !== $this->type) {
            throw new BufferException("Compaction requires {$this->type->name} buffers");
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
