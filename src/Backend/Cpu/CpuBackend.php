<?php

declare(strict_types=1);

namespace Photon\Backend\Cpu;

use Photon\Backend\Contracts\Backend;
use Photon\Backend\Contracts\BlockBackend;
use Photon\Backend\Contracts\MultiwordBackend;
use Photon\Backend\Contracts\MatrixBackend;
use Photon\Math\Multiword;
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
use Photon\Backend\IndexArgument;
use Photon\Backend\TableArgument;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;
use Photon\Runtime\Reduction;

final class CpuBackend implements Backend, CompactionBackend, ReductionBackend, BlockBackend, MultiwordBackend, MatrixBackend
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
     * @param list<string|float|IntegerArgument|TableArgument|IndexArgument> $columns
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
        set_error_handler(static function (int $level, string $message): bool {
            // PHP 8.5 warns about conversions whose results PHP defines and CUDA reproduces.
            if (str_contains($message, 'is not representable as an int') || str_contains($message, 'NAN value was coerced to bool')) {
                return true;
            }
            if (str_starts_with($message, 'Undefined array key')) {
                throw new KernelExecutionException("Table index outside the table: $message");
            }
            throw new KernelExecutionException($message);
        }, E_WARNING);
        try {
            for ($i = 0; $i < $length; ++$i) {
                $args = [];
                foreach ($arguments as $index => $argument) {
                    $args[] = match (true) {
                        $columnar[$index] && is_array($argument) => $argument[$i],
                        $argument instanceof IndexArgument => $argument->at($i),
                        default => $argument,
                    };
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

    public function scan(Reduction $operation, Buffer $input): Buffer
    {
        $data = (string) $this->resources->data($input);
        Resources::reducible($input->type, $this->type, $operation);
        $output = Resources::reduced($input->type);
        $values = $input->type->decode($data);
        if ($values === []) {
            return $this->allocate(0, $output);
        }
        if ($input->type instanceof IntegerType) {
            /** @var list<int> $values */
            $result = [];
            $running = null;
            foreach ($values as $value) {
                $running = $running === null ? $value : self::integers($operation, [$running, $value], $input->type === IntegerType::UInt64);
                $result[] = $running;
            }
            return $this->upload($result, $output);
        }
        /** @var list<float> $values */
        $single = $input->type === FloatType::Float32;
        if ($operation === Reduction::Sum) {
            return $this->upload(self::scanSum($values, $single), $output);
        }
        // Min and Max do not depend on the combination order.
        $result = [];
        $running = null;
        foreach ($values as $value) {
            $running = $running === null ? $value : self::extremum([$running, $value], $operation === Reduction::Max);
            $result[] = $running;
        }
        return $this->upload($result, $output);
    }

    /**
     * Add in the order of the CUDA scan: tiles of 2,048 values, eight
     * contiguous values per lane added in order, a Hillis-Steele scan of
     * the lane totals, then the inclusive totals of earlier tiles, scanned
     * the same way, added to each later tile.
     *
     * @param list<float> $values
     * @return list<float>
     */
    private static function scanSum(array $values, bool $single): array
    {
        $add = $single
            ? static fn (float $a, float $b): float => Interpreter::single($a + $b)
            : static fn (float $a, float $b): float => $a + $b;
        $count = count($values);
        $out = [];
        $totals = [];
        for ($tile = 0; $tile * 2048 < $count; ++$tile) {
            $lanes = [];
            $running = [];
            for ($lane = 0; $lane < 256; ++$lane) {
                $base = $tile * 2048 + $lane * 8;
                if ($base >= $count) {
                    break;
                }
                $a = $values[$base];
                $running[$lane] = [$a];
                for ($k = $base + 1; $k < $base + 8 && $k < $count; ++$k) {
                    $a = $add($a, $values[$k]);
                    $running[$lane][] = $a;
                }
                $lanes[$lane] = $a;
            }
            for ($step = 1; $step < 256; $step <<= 1) {
                $next = $lanes;
                foreach ($lanes as $lane => $value) {
                    if ($lane >= $step) {
                        $next[$lane] = $add($lanes[$lane - $step], $value);
                    }
                }
                $lanes = $next;
            }
            foreach ($running as $lane => $sums) {
                foreach ($sums as $j => $sum) {
                    $out[$tile * 2048 + $lane * 8 + $j] = $lane > 0 ? $add($lanes[$lane - 1], $sum) : $sum;
                }
            }
            $totals[] = $lanes[count($lanes) - 1];
        }
        if (count($totals) > 1) {
            $before = self::scanSum($totals, $single);
            for ($k = 2048; $k < $count; ++$k) {
                $out[$k] = $add($before[intdiv($k, 2048) - 1], $out[$k]);
            }
        }
        ksort($out);
        return array_values($out);
    }

    public function multiword(string $operation, int $limbs, int $count, Buffer ...$operands): Buffer
    {
        $integers = [];
        $context = [];
        foreach (array_values($operands) as $k => $operand) {
            /** @var list<int> $limbList */
            $limbList = IntegerType::UInt64->decode((string) $this->resources->data($operand));
            if ($k === 2) {
                // The context holds m, R^2 mod m and -m^-1 mod 2^64.
                $context = $limbList;
                continue;
            }
            $integers[] = array_chunk($limbList, max(1, $limbs));
        }
        $m = array_slice($context, 0, $limbs);
        $square = array_slice($context, $limbs, $limbs);
        $inverse = $context[2 * $limbs] ?? 0;
        $out = [];
        for ($i = 0; $i < $count; ++$i) {
            $a = $integers[0][$i] ?? $integers[0][0];
            $b = $integers[1][$i] ?? $integers[1][0];
            if (str_starts_with($operation, 'mod')
                && (!Multiword::less($a, $m) || ($operation !== 'modpow' && !Multiword::less($b, $m)))) {
                throw new KernelExecutionException('BigInt operand not below the modulus');
            }
            $result = match ($operation) {
                'add' => Multiword::add($a, $b),
                'sub' => Multiword::sub($a, $b),
                'mul' => Multiword::mul($a, $b),
                'modadd' => Multiword::modAdd($a, $b, $m),
                'modsub' => Multiword::modSub($a, $b, $m),
                'modmul' => Multiword::modMul($a, $b, $m, $inverse, $square),
                'modpow' => Multiword::fastPow($a, $b, $m) ?? Multiword::modPow($a, $b, $m, $inverse, $square),
                default => throw new \InvalidArgumentException("Unknown multiword operation $operation"),
            };
            array_push($out, ...$result);
        }
        return $this->upload($out, IntegerType::UInt64);
    }

    public function histogram(Buffer $values, int $bins): Buffer
    {
        $data = (string) $this->resources->data($values);
        Resources::histogram($values, $bins);
        $counts = array_fill(0, $bins, 0);
        foreach ($values->type->decode($data) as $value) {
            if (!is_int($value) || $value < 0 || $value >= $bins) {
                throw new KernelExecutionException('Histogram value outside the bins');
            }
            ++$counts[$value];
        }
        return $this->upload(array_values($counts), IntegerType::Int64);
    }

    /**
     * Sort by the keys of the CUDA radix sort, so floats keep their exact
     * bits and order -NaN < -INF < -0.0 < +0.0 < INF < NaN. Equal keys have
     * equal bits, so the order among them is not observable.
     */
    public function sort(Buffer $values): Buffer
    {
        $type = $values->type;
        $data = (string) $this->resources->data($values);
        [$format, $flip] = match ($type) {
            FloatType::Float32 => ['l', 0x7FFFFFFF],
            FloatType::Float64 => ['q', PHP_INT_MAX],
            IntegerType::UInt64 => [null, PHP_INT_MIN],
            default => [null, 0],
        };
        if ($format === null) {
            $keys = $type->decode($data);
            if ($flip !== 0) {
                // UInt64 orders unsigned: flip the sign bit, sort, flip back.
                $keys = array_map(static fn (int|float $v): int => (int) $v ^ $flip, $keys);
                sort($keys);
                return $this->upload(array_map(static fn (int $k): int => $k ^ $flip, $keys), $type);
            }
            sort($keys);
            return $this->upload($keys, $type);
        }
        $width = $type->width();
        $keys = [];
        foreach (str_split($data, $width) as $bits) {
            /** @var array{1: int} $word */
            $word = unpack($format, $bits);
            $keys[] = $word[1] >= 0 ? $word[1] : $word[1] ^ $flip;
        }
        sort($keys);
        $bytes = '';
        foreach ($keys as $key) {
            $bytes .= pack($format, $key >= 0 ? $key : $key ^ $flip);
        }
        return $this->uploadBinary($bytes, $type);
    }

    public function argsort(Buffer $values): Buffer
    {
        $type = $values->type;
        $data = (string) $this->resources->data($values);
        Resources::sortable($values);
        [$format, $flip] = match ($type) {
            FloatType::Float32 => ['l*', 0x7FFFFFFF],
            FloatType::Float64 => ['q*', PHP_INT_MAX],
            default => [null, 0],
        };
        if ($format === null) {
            /** @var list<int> $keys */
            $keys = $type->decode($data);
            if ($type === IntegerType::UInt64) {
                $keys = array_map(static fn (int $v): int => $v ^ PHP_INT_MIN, $keys);
            }
        } else {
            /** @var array<int> $words */
            $words = $data === '' ? [] : unpack($format, $data);
            // The keys of sort(), so NaN and signed zeros order alike.
            $keys = array_map(static fn (int $v): int => $v >= 0 ? $v : $v ^ $flip, array_values($words));
        }
        // PHP sorts are stable.
        asort($keys);
        return $this->upload(array_keys($keys), IntegerType::UInt32);
    }

    public function gather(Buffer $values, Buffer $indexes): Buffer
    {
        $data = (string) $this->resources->data($values);
        $positions = (string) $this->resources->data($indexes);
        $width = $values->type->width();
        $count = $values->count();
        $result = '';
        /** @var int $index */
        foreach (Resources::indexes($indexes)->decode($positions) as $index) {
            if ($index < 0 || $index >= $count) {
                throw new KernelExecutionException('Gather index outside the values');
            }
            $result .= substr($data, $index * $width, $width);
        }
        return $this->uploadBinary($result, $values->type);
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

    public function matmul(Buffer $a, Buffer $b, int $m, int $n, int $k): Buffer
    {
        $type = $a->type;
        if (!$type instanceof FloatType || $b->type !== $type) {
            throw new BufferException('Matrix products take two float matrices of one type');
        }
        /** @var list<float> $left */
        $left = $type->decode((string) $this->resources->data($a));
        /** @var list<float> $right */
        $right = $type->decode((string) $this->resources->data($b));
        $single = $type === FloatType::Float32;
        $result = [];
        // The order and rounding of every step match the CUDA kernel.
        for ($i = 0; $i < $m; ++$i) {
            $row = $i * $k;
            for ($j = 0; $j < $n; ++$j) {
                $sum = 0.0;
                for ($q = 0, $at = $j; $q < $k; ++$q, $at += $n) {
                    $sum = $single
                        ? Interpreter::single($sum + Interpreter::single($left[$row + $q] * $right[$at]))
                        : $sum + $left[$row + $q] * $right[$at];
                }
                $result[] = $sum;
            }
        }
        return $this->upload($result, $type);
    }

    public function transpose(Buffer $matrix, int $rows, int $columns): Buffer
    {
        $width = $matrix->type->width();
        $data = (string) $this->resources->data($matrix);
        $elements = $data === '' ? [] : str_split($data, $width);
        $result = '';
        for ($c = 0; $c < $columns; ++$c) {
            for ($r = 0; $r < $rows; ++$r) {
                $result .= $elements[$r * $columns + $c];
            }
        }
        return $this->uploadBinary($result, $matrix->type);
    }
}
