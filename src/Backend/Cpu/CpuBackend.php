<?php

declare(strict_types=1);

namespace Photon\Backend\Cpu;

use Photon\Backend\Contracts\Backend;
use Photon\Backend\Contracts\CompactionBackend;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Backend\Resources;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\Buffer;
use Photon\Memory\Float64;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

final class CpuBackend implements Backend, CompactionBackend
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
