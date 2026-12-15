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
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Backend\IntegerArgument;
use Photon\Backend\TableArgument;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;
use Photon\Runtime\Reduction;

final class CpuBackend implements Backend, CompactionBackend, ReductionBackend
{
    /** @var Resources<string, \Closure(float|int|list<float|int>...): (float|int|bool)> */
    private readonly Resources $resources;

    private readonly FloatType|IntegerType $type;

    /**
     * Without a type the backend stores Float64 values. Float32 backends run
     * kernels through an interpreter that rounds every float operation to
     * single precision, as CUDA Float32 kernels do.
     */
    public function __construct(FloatType|IntegerType|null $type = null)
    {
        $this->type = $type ?? FloatType::Float64;
        $this->resources = new Resources($this->type);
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

    public function upload(array $values, FloatType|IntegerType|null $type = null): Buffer
    {
        $type ??= $this->type;
        return $this->uploadBinary($type->encode($values), $type);
    }

    public function allocate(int $length, FloatType|IntegerType|null $type = null): Buffer
    {
        $type ??= $this->type;
        return $this->uploadBinary(str_repeat("\0", $type->bytes($length)), $type);
    }

    public function uploadBinary(string $bytes, FloatType|IntegerType|null $type = null): Buffer
    {
        $type ??= $this->type;
        return $this->resources->buffer(
            $type->length($bytes),
            $bytes,
            static fn (string $data): string => $data,
            type: $type,
        );
    }

    public function compile(KernelDefinition $kernel): CompiledKernel
    {
        $function = $kernel->ir->name;
        if (!is_callable($function)) {
            throw new KernelExecutionException("Unavailable function $function");
        }
        /** @var \Closure(float|int|list<float|int>...): (float|int|bool) $call */
        $call = $this->type === FloatType::Float32
            ? (new Interpreter($kernel->ir))(...)
            : \Closure::fromCallable($function);
        $ranges = array_map(static fn ($parameter): ?array => $parameter->range, $kernel->ir->parameters);
        if (array_filter($ranges) !== []) {
            $inner = $call;
            // CUDA checks declared ranges before the kernel body runs.
            $call = static function (float|int|array ...$arguments) use ($inner, $ranges): float|int|bool {
                /** @var list<float|int|list<float|int>> $arguments */
                foreach ($arguments as $index => $value) {
                    $range = $ranges[$index] ?? null;
                    if ($range !== null && ($value < $range[0] || $value > $range[1])) {
                        throw new KernelExecutionException('Kernel argument outside its declared range');
                    }
                }
                return $inner(...$arguments);
            };
        }
        return $this->resources->kernel($kernel->ir, $call);
    }

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer|float|int ...$inputs): Buffer
    {
        return $this->resources->execute($this, $kernel, $inputs, $this->run(...));
    }

    /**
     * Integer stores keep the low bits of the result, as CUDA conversions do,
     * and bool results store 1 or 0.
     *
     * @param \Closure(float|int|list<float|int>...): (float|int|bool) $call
     * @param list<string|float|IntegerArgument|TableArgument> $columns
     * @param list<FloatType|IntegerType|null> $types
     */
    private function run(\Closure $call, array $columns, int $length, array $types, FloatType|IntegerType $output): Buffer
    {
        $arguments = [];
        $columnar = [];
        foreach ($columns as $index => $column) {
            $type = $types[$index] ?? null;
            $arguments[] = match (true) {
                is_string($column) => ($type ?? throw new \LogicException('Missing buffer type'))->decode($column),
                $column instanceof TableArgument => ($type ?? throw new \LogicException('Missing table type'))->decode((string) $column->data),
                $column instanceof IntegerArgument => $column->value,
                default => $column,
            };
            $columnar[] = is_string($column);
        }
        $result = [];
        // PHP warns about an undefined array key and reads null; CUDA stops.
        set_error_handler(static function (int $level, string $message): never {
            throw new KernelExecutionException("Table index outside the table: $message");
        }, E_WARNING);
        try {
            for ($i = 0; $i < $length; ++$i) {
                $args = [];
                foreach ($arguments as $index => $argument) {
                    $args[] = $columnar[$index] && is_array($argument) ? $argument[$i] : $argument;
                }
                $value = $call(...$args);
                $result[] = $output instanceof IntegerType ? $output->wrap((int) $value) : (float) $value;
            }
        } catch (\ArithmeticError | \ValueError $error) {
            throw new KernelExecutionException($error->getMessage(), 0, $error);
        } finally {
            restore_error_handler();
        }
        return $this->uploadBinary($output->encode($result), $output);
    }

    public function reduce(Reduction $operation, Buffer $input): Buffer
    {
        $data = (string) $this->resources->data($input);
        Resources::reducible($input->type, $this->type, $operation);
        $output = Resources::reduced($input->type);
        if ($input->count() === 0) {
            return $this->upload(Resources::identity($operation, $output), $output);
        }
        if ($input->type instanceof IntegerType) {
            /** @var non-empty-list<int> $values */
            $values = $input->type->decode($data);
            return $this->upload([self::integers($operation, $values, $input->type === IntegerType::UInt64)], $output);
        }
        /** @var non-empty-list<float> $values */
        $values = $input->type->decode($data);
        $result = match ($operation) {
            Reduction::Sum => self::sum($values, $input->type === FloatType::Float32),
            Reduction::Min => self::extremum($values, false),
            Reduction::Max => self::extremum($values, true),
            default => throw new \LogicException('Unreachable'),
        };
        return $this->upload([$result], $input->type);
    }

    /**
     * Integer operations are associative, so any order matches CUDA. Sums
     * wrap modulo 2^64.
     *
     * @param non-empty-list<int> $values
     */
    private static function integers(Reduction $operation, array $values, bool $unsigned): int
    {
        $result = array_shift($values);
        foreach ($values as $value) {
            $result = match ($operation) {
                Reduction::Sum => \Photon\u64\add($result, $value),
                Reduction::BitAnd => $result & $value,
                Reduction::BitOr => $result | $value,
                Reduction::BitXor => $result ^ $value,
                Reduction::Min => ($unsigned ? \Photon\u64\lt($value, $result) : $value < $result) ? $value : $result,
                Reduction::Max => ($unsigned ? \Photon\u64\lt($result, $value) : $value > $result) ? $value : $result,
            };
        }
        return $result;
    }

    /**
     * Add in the order of the CUDA reduction, rounding each Float32 sum, so
     * sums match CUDA bit for bit. Each pass covers the values with a grid of 256-lane blocks:
     * up to 2,048 values use one block, larger inputs up to 1,024 blocks.
     * Every lane adds a grid-stride sequence, then each block halves its
     * active lanes. Passes repeat until one value remains.
     *
     * @param non-empty-list<float> $values
     */
    private static function sum(array $values, bool $single): float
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
                        $a = $single ? Interpreter::single($a + $values[$j]) : $a + $values[$j];
                    }
                    $lanes[$lane] = $a;
                }
                // Lanes beyond the input never take part.
                for ($step = 128; $step > 0; $step >>= 1) {
                    for ($lane = 0; $lane < $step && $base + $lane + $step < $count; ++$lane) {
                        $sum = $lanes[$lane] + $lanes[$lane + $step];
                        $lanes[$lane] = $single ? Interpreter::single($sum) : $sum;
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
        $width = $values->type->width();
        $result = '';
        foreach ($mask->type->decode((string) $flags) as $index => $flag) {
            // Both zeros drop the element. NaN compares unequal to zero and
            // keeps it, matching the CUDA bit test.
            if (is_int($flag) ? $flag !== 0 : $flag != 0.0 || is_nan($flag)) {
                $result .= substr((string) $data, $index * $width, $width);
            }
        }
        return $this->uploadBinary($result, $values->type);
    }

    public function synchronize(): void
    {
        // Calls complete synchronously.
    }
}
