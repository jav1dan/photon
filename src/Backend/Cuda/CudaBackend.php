<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use Photon\Backend\Contracts\Backend;
use Photon\Backend\Contracts\BlockBackend;
use Photon\Backend\Contracts\DeferredBackend;
use Photon\Backend\Contracts\MatrixBackend;
use Photon\Backend\Contracts\MultiwordBackend;
use Photon\Backend\Contracts\FilterBackend;
use Photon\Backend\Contracts\MapReductionBackend;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Runtime\Reduction;
use Photon\Exception\BufferException;
use Photon\Backend\Resources;
use Photon\Backend\IntegerArgument;
use Photon\Backend\IndexArgument;
use Photon\Backend\TableArgument;
use Photon\Codegen\Cuda\Generator;
use Photon\Exception\BackendUnavailableException;
use Photon\Memory\Buffer;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

final class CudaBackend implements Backend, MapReductionBackend, FilterBackend, BlockBackend, MultiwordBackend, DeferredBackend, MatrixBackend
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
        $layout = Generator::layout($kernel->ir);
        $modules = ["map:$layout:" . self::signature($defaults) => $bridge->load($kernel, $layout, $defaults)];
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
     * @param list<int|float|IntegerArgument|TableArgument|IndexArgument> $handles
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
        [$layout, $slots] = self::slots($handles);
        $module = $resolve($layout, false, $types);
        return $this->buffer($this->bridge->launch($module, $slots, $time), $length, $output);
    }

    /**
     * The argument layout and one value per slot. A table passes its
     * buffer and then its length.
     *
     * @param list<int|float|IntegerArgument|TableArgument|IndexArgument> $handles
     * @return array{string, list<int|float|IntegerArgument>}
     */
    private static function slots(array $handles): array
    {
        $layout = '';
        $slots = [];
        foreach ($handles as $handle) {
            if ($handle instanceof TableArgument) {
                $layout .= 'ts';
                $slots[] = (int) $handle->data;
                $slots[] = new IntegerArgument($handle->length);
                continue;
            }
            $layout .= is_int($handle) ? 'b' : 's';
            // The kernel derives the row or column from the row length.
            $slots[] = $handle instanceof IndexArgument ? new IntegerArgument($handle->columns) : $handle;
        }
        return [str_contains($layout, 's') ? $layout : '', $slots];
    }

    public function filter(CompiledKernel|KernelDefinition $predicate, Buffer $values, Buffer|float|int ...$arguments): Buffer
    {
        $this->resources->data($values);
        $result = $this->resources->execute(
            $this,
            $predicate,
            [$values, ...array_values($arguments)],
            function (\Closure $resolve, array $handles, int $length, array $types) use ($values): Buffer {
                [$layout, $slots] = self::slots($handles);
                [$id, $length] = $this->bridge->filter($resolve($layout, true, $types), $slots);
                return $this->buffer($id, $length, $values->type);
            },
        );
        if ($result->count() === 0 && $result->type !== $values->type) {
            // Empty inputs skip the launch; keep the value type.
            $result->release();
            return $this->allocate(0, $values->type);
        }
        return $result;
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
        Resources::reducible($input->type, $this->type, $operation);
        $output = Resources::reduced($input->type);
        if ($input->count() === 0) {
            return $this->upload(Resources::identity($operation, $output), $output);
        }
        return $this->buffer($this->bridge->reduce($operation, $id, $input->type), 1, $output);
    }

    public function mapReduce(Reduction $operation, CompiledKernel|KernelDefinition $kernel, Buffer|float|int ...$inputs): Buffer
    {
        $mapped = $kernel instanceof CompiledKernel
            ? $this->resources->output($kernel->result, $kernel->output)
            : Resources::mapOutput($kernel->ir, $this->type);
        Resources::reducible($mapped, $this->type, $operation);
        $output = Resources::reduced($mapped);
        $result = $this->resources->execute(
            $this,
            $kernel,
            array_values($inputs),
            function (\Closure $resolve, array $handles, int $length, array $types) use ($operation, $output): Buffer {
                [$layout, $slots] = self::slots($handles);
                return $this->buffer($this->bridge->mapReduce($resolve($layout, $operation, $types), $slots), 1, $output);
            },
        );
        // Empty inputs skip the launch and return an empty buffer.
        if ($result->count() === 0) {
            $result->release();
            return $this->upload(Resources::identity($operation, $output), $output);
        }
        return $result;
    }

    public function scan(Reduction $operation, Buffer $input): Buffer
    {
        $id = $this->resources->data($input);
        Resources::reducible($input->type, $this->type, $operation);
        return $this->buffer($this->bridge->scan($operation, $id, $input->type), $input->count(), Resources::reduced($input->type));
    }

    public function histogram(Buffer $values, int $bins): Buffer
    {
        $id = $this->resources->data($values);
        Resources::histogram($values, $bins);
        $type = $values->type instanceof IntegerType ? $values->type : throw new \LogicException('Unreachable');
        return $this->buffer($this->bridge->histogram($id, $type, $bins), $bins, IntegerType::Int64);
    }

    public function matmul(Buffer $a, Buffer $b, int $m, int $n, int $k): Buffer
    {
        $type = $a->type;
        if (!$type instanceof FloatType || $b->type !== $type) {
            throw new BufferException('Matrix products take two float matrices of one type');
        }
        $left = (int) $this->resources->data($a);
        $right = (int) $this->resources->data($b);
        return $this->buffer($this->bridge->matmul($left, $right, $m, $n, $k, $type), $m * $n, $type);
    }

    public function transpose(Buffer $matrix, int $rows, int $columns): Buffer
    {
        $id = (int) $this->resources->data($matrix);
        return $this->buffer($this->bridge->transpose($id, $rows, $columns, $matrix->type), $matrix->count(), $matrix->type);
    }

    public function sort(Buffer $values): Buffer
    {
        $id = $this->resources->data($values);
        return $this->buffer($this->bridge->sort($id, $values->type), $values->count(), $values->type);
    }

    public function argsort(Buffer $values): Buffer
    {
        $id = $this->resources->data($values);
        Resources::sortable($values);
        return $this->buffer($this->bridge->argsort($id, $values->type), $values->count(), IntegerType::UInt32);
    }

    public function gather(Buffer $values, Buffer $indexes): Buffer
    {
        $data = $this->resources->data($values);
        $positions = $this->resources->data($indexes);
        $type = Resources::indexes($indexes);
        if ($indexes->count() === 0) {
            return $this->allocate(0, $values->type);
        }
        $id = $this->bridge->gather($data, $values->count(), $positions, $values->type, $type);
        return $this->buffer($id, $indexes->count(), $values->type);
    }

    public function multiword(string $operation, int $limbs, int $count, Buffer ...$operands): Buffer
    {
        // A per-element operand is a buffer; a broadcast one, and the
        // modular context, a table. Maps need one buffer.
        $kinds = [];
        foreach (array_values($operands) as $k => $operand) {
            $kinds[] = $k === 2 || ($operand->count() === $limbs && $count > 1) ? 'ts' : 'b';
        }
        if (!in_array('b', $kinds, true)) {
            $kinds[0] = 'b';
        }
        $layout = implode('', $kinds);
        $slots = [];
        foreach (array_values($operands) as $k => $operand) {
            $slots[] = (int) $this->resources->data($operand);
            if ($kinds[$k] === 'ts') {
                $slots[] = new IntegerArgument($operand->count());
            }
        }
        $id = $this->bridge->multiword($operation, $limbs, str_contains($layout, 's') ? $layout : '', $slots);
        return $this->buffer($id, $count * $limbs, IntegerType::UInt64);
    }

    public function compact(Buffer $values, Buffer $mask): Buffer
    {
        [$data, $flags] = $this->resources->pair($values, $mask);
        if ($values->count() === 0) {
            return $this->allocate(0, $values->type);
        }
        [$id, $length] = $this->bridge->compact($data, $flags, $values->type, $mask->type);
        return $this->buffer($id, $length, $values->type);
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

    public function defer(bool $enabled): bool
    {
        return $this->bridge->defer($enabled);
    }
}
