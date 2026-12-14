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
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;
use Photon\Runtime\Reduction;

final class CpuBackend implements Backend, CompactionBackend, ReductionBackend
{
    /** @var Resources<string, \Closure(float...): (float|bool)> */
    private readonly Resources $resources;

    public function __construct()
    {
        $this->resources = new Resources();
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
        return $this->uploadBinary(Float64::encode($values));
    }

    public function allocate(int $length): Buffer
    {
        return $this->uploadBinary(str_repeat("\0", Float64::bytes($length)));
    }

    public function uploadBinary(string $bytes): Buffer
    {
        return $this->resources->buffer(
            Float64::length($bytes),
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
        /** @var \Closure(float...): (float|bool) $call */
        $call = \Closure::fromCallable($function);
        return $this->resources->kernel(
            $kernel->arity,
            $call,
            predicate: $kernel->ir->returnType === ScalarType::Boolean,
        );
    }

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer|float ...$inputs): Buffer
    {
        return $this->resources->execute($this, $kernel, $inputs, $this->run(...));
    }

    /**
     * @param \Closure(float...): (float|bool) $call
     * @param list<string|float> $columns
     */
    private function run(\Closure $call, array $columns, int $length): Buffer
    {
        $result = '';
        try {
            for ($i = 0; $i < $length; ++$i) {
                $args = [];
                foreach ($columns as $column) {
                    if (is_float($column)) {
                        $args[] = $column;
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

    public function reduce(Reduction $operation, Buffer $input): Buffer
    {
        $data = $this->resources->data($input);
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
