<?php

declare(strict_types=1);

namespace Photon\Backend\Cpu;

use Photon\Backend\Contracts\Backend;
use Photon\Backend\Contracts\CompactionBackend;
use Photon\Backend\Contracts\ReductionBackend;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Backend\Resources;
use Photon\Exception\BufferException;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\Buffer;
use Photon\Memory\Float64;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Backend\IntegerArgument;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;
use Photon\Runtime\Reduction;

final class CpuBackend implements Backend, CompactionBackend, ReductionBackend
{
    /** @var Resources<string, \Closure(float|int...): (float|int|bool)> */
    private readonly Resources $resources;

    /** Without a type the backend stores Float64 values. */
    public function __construct(private readonly ?IntegerType $type = null)
    {
        $this->resources = new Resources($type ?? FloatType::Float64);
    }

    private function __clone()
    {
    }

    public static function isAvailable(int $device = 0): bool
    {
        return $device === 0;
    }

    public function getDeviceInfo(): DeviceInfo
    {
        return new DeviceInfo('cpu', 'PHP ' . PHP_VERSION);
    }

    public function upload(array $values): Buffer
    {
        return $this->uploadBinary($this->type?->encode($values) ?? Float64::encode($values));
    }

    public function allocate(int $length): Buffer
    {
        return $this->uploadBinary(str_repeat("\0", $this->type?->bytes($length) ?? Float64::bytes($length)));
    }

    public function uploadBinary(string $bytes): Buffer
    {
        return $this->resources->buffer(
            $this->type?->length($bytes) ?? Float64::length($bytes),
            $bytes,
            static fn (string $data): string => $data,
        );
    }

    public function compile(KernelDefinition $kernel): CompiledKernel
    {
        $function = $kernel->ir->name;
        if (!is_callable($function)) {
            throw new KernelExecutionException("Unavailable function $function");
        }
        $this->resources->check($kernel->ir);
        /** @var \Closure(float|int...): (float|int|bool) $call */
        $call = \Closure::fromCallable($function);
        $ranges = array_map(static fn ($parameter): ?array => $parameter->range, $kernel->ir->parameters);
        if (array_filter($ranges) !== []) {
            $inner = $call;
            // CUDA checks declared ranges before the kernel body runs.
            $call = static function (float|int ...$arguments) use ($inner, $ranges): float|int|bool {
                foreach ($arguments as $index => $value) {
                    $range = $ranges[$index] ?? null;
                    if ($range !== null && ($value < $range[0] || $value > $range[1])) {
                        throw new KernelExecutionException('Kernel argument outside its declared range');
                    }
                }
                return $inner(...$arguments);
            };
        }
        return $this->resources->kernel(
            $kernel->arity,
            $call,
            predicate: $kernel->ir->returnType === ScalarType::Boolean,
        );
    }

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer|float|int ...$inputs): Buffer
    {
        return $this->resources->execute($this, $kernel, $inputs, $this->run(...));
    }

    /**
     * @param \Closure(float|int...): (float|int|bool) $call
     * @param list<string|float|IntegerArgument> $columns
     */
    private function run(\Closure $call, array $columns, int $length): Buffer
    {
        if ($this->type !== null) {
            return $this->integers($call, $columns, $length, $this->type);
        }
        $result = '';
        try {
            for ($i = 0; $i < $length; ++$i) {
                $args = [];
                foreach ($columns as $column) {
                    if (!is_string($column)) {
                        $args[] = is_float($column) ? $column : (float) $column->value;
                        continue;
                    }
                    /** @var array{1: float} $value */
                    $value = unpack('e', $column, $i * 8);
                    $args[] = $value[1];
                }
                // Predicates store true and false as 1.0 and 0.0, like CUDA.
                $result .= pack('e', (float) $call(...$args));
            }
        } catch (\ArithmeticError | \ValueError $error) {
            throw new KernelExecutionException($error->getMessage(), 0, $error);
        }
        return $this->uploadBinary($result);
    }

    /**
     * Stores keep the low bits of the result, as CUDA conversions do.
     *
     * @param \Closure(float|int...): (float|int|bool) $call
     * @param list<string|float|IntegerArgument> $columns
     */
    private function integers(\Closure $call, array $columns, int $length, IntegerType $type): Buffer
    {
        $width = $type->width();
        $result = [];
        try {
            for ($i = 0; $i < $length; ++$i) {
                $args = [];
                foreach ($columns as $column) {
                    $args[] = match (true) {
                        is_string($column) => $type->decode(substr($column, $i * $width, $width))[0],
                        $column instanceof IntegerArgument => $column->value,
                        default => throw new \LogicException('Unexpected float argument'),
                    };
                }
                $result[] = $type->wrap((int) $call(...$args));
            }
        } catch (\ArithmeticError | \ValueError $error) {
            throw new KernelExecutionException($error->getMessage(), 0, $error);
        }
        return $this->uploadBinary($type->encode($result));
    }

    public function reduce(Reduction $operation, Buffer $input): Buffer
    {
        $data = $this->resources->data($input);
        if ($this->type !== null) {
            throw new BufferException('Reduction requires floating-point buffers');
        }
        if ($input->count() === 0) {
            if ($operation !== Reduction::Sum) {
                throw new BufferException('Minimum and maximum require a nonempty buffer');
            }
            return $this->allocate(1);
        }
        /** @var non-empty-list<float> $values */
        $values = array_values((array) unpack('e*', (string) $data));
        $result = match ($operation) {
            Reduction::Sum => self::sum($values),
            Reduction::Min => self::extremum($values, false),
            Reduction::Max => self::extremum($values, true),
        };
        return $this->uploadBinary(pack('e', $result));
    }

    /**
     * Add in the order of the CUDA reduction, so Float64 sums match CUDA bit
     * for bit. Each pass covers the values with a grid of 256-lane blocks:
     * up to 2,048 values use one block, larger inputs up to 1,024 blocks.
     * Every lane adds a grid-stride sequence, then each block halves its
     * active lanes. Passes repeat until one value remains.
     *
     * @param non-empty-list<float> $values
     */
    private static function sum(array $values): float
    {
        $count = count($values);
        do {
            $blocks = $count <= 2048 ? 1 : min(intdiv($count + 255, 256), 1024);
            $stride = $blocks * 256;
            $partials = [];
            for ($block = 0; $block < $blocks; ++$block) {
                $base = $block * 256;
                $lanes = array_fill(0, 256, 0.0);
                for ($lane = 0; $lane < 256 && $base + $lane < $count; ++$lane) {
                    $a = $values[$base + $lane];
                    for ($j = $base + $lane + $stride; $j < $count; $j += $stride) {
                        $a += $values[$j];
                    }
                    $lanes[$lane] = $a;
                }
                // Lanes beyond the input never take part.
                for ($step = 128; $step > 0; $step >>= 1) {
                    for ($lane = 0; $lane < $step && $base + $lane + $step < $count; ++$lane) {
                        $lanes[$lane] += $lanes[$lane + $step];
                    }
                }
                $partials[] = $lanes[0];
            }
            $values = $partials;
            $count = $blocks;
        } while ($count > 1);
        return $values[0];
    }

    /**
     * NaN propagates. Otherwise -0.0 orders below +0.0, as CUDA fmin and fmax
     * order them, so the result does not depend on the combination order.
     *
     * @param non-empty-list<float> $values
     */
    private static function extremum(array $values, bool $max): float
    {
        $result = $values[0];
        foreach ($values as $value) {
            if (is_nan($value)) {
                return NAN;
            }
            if ($max ? $value > $result : $value < $result) {
                $result = $value;
            } elseif ($value === 0.0 && $result === 0.0 && (fdiv(1.0, $value) > 0.0) === $max) {
                $result = $value;
            }
        }
        return $result;
    }

    public function compact(Buffer $values, Buffer $mask): Buffer
    {
        [$data, $flags] = $this->resources->pair($values, $mask);
        if ($this->type !== null) {
            throw new BufferException('Compaction requires floating-point buffers');
        }
        $result = '';
        foreach (str_split($flags, 8) as $index => $flag) {
            /** @var array{1: float} $value */
            $value = unpack('e', $flag);
            // Both zeros drop the element. NaN compares unequal to zero and
            // keeps it, matching the CUDA bit test.
            if ($value[1] != 0.0 || is_nan($value[1])) {
                $result .= substr($data, $index * 8, 8);
            }
        }
        return $this->uploadBinary($result);
    }

    public function synchronize(): void
    {
        // Calls complete synchronously.
    }
}
