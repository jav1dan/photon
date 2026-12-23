<?php

declare(strict_types=1);

use Photon\Backend\Cpu\CpuBackend;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Backend\Cuda\NativeBridge;
use Photon\CLI\Application;
use Photon\Exception\BackendUnavailableException;
use Photon\Exception\BufferException;
use Photon\Exception\CompilationException;
use Photon\Codegen\Cuda\ConstantTimePtx;
use Photon\Compiler\Lowering\Compiler;
use Photon\Exception\KernelExecutionException;
use Photon\Exception\PhotonException;
use Photon\Runtime\KernelDefinition;
use Photon\Runtime\Runtime;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\Attributes\Group;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Memory\Matrix;
use Photon\Runtime\Reduction;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';
require_once __DIR__ . '/../Fixtures/indexes.php';
require_once __DIR__ . '/../Fixtures/integers.php';
require_once __DIR__ . '/../Fixtures/constant.php';
require_once __DIR__ . '/../Fixtures/mixed.php';
require_once __DIR__ . '/../Fixtures/tables.php';
require_once __DIR__ . '/../Fixtures/returns.php';
require_once __DIR__ . '/../Fixtures/geometry.php';
require_once __DIR__ . '/../Fixtures/calls.php';
require_once __DIR__ . '/../Fixtures/casts.php';

require_once __DIR__ . '/../../benchmarks/kernels.php';

final class CudaMapTest extends TestCase
{
    private function runtime(FloatType|IntegerType $type = FloatType::Float64): Runtime
    {
        try {
            return new Runtime(new CudaBackend(type: $type));
        } catch (BackendUnavailableException $error) {
            if ($error->getMessage() === 'CUDA_ERROR_NO_DEVICE') {
                self::markTestSkipped($error->getMessage());
            }
            throw $error;
        }
    }

    public function testParallelReductions(): void
    {
        foreach (FloatType::cases() as $type) {
            $runtime = $this->runtime($type);
            foreach ([1, 255, 256, 257, 2048, 2049, 65537, 262145, 600001] as $length) {
                $values = array_fill(0, $length - 1, 1.0);
                $values[] = 4.0;
                $input = $runtime->upload($values);
                $sum = $runtime->reduce(Reduction::Sum, $input);
                self::assertSame($type, $sum->type);
                self::assertSame(1, $sum->count());
                self::assertSame([$length + 3.0], $sum->toArray());
                self::assertSame([4.0], $runtime->reduce(Reduction::Max, $input)->toArray());
                self::assertSame([$length === 1 ? 4.0 : 1.0], $runtime->reduce(Reduction::Min, $input)->toArray());
                self::assertSame($values, $input->toArray());
            }
            $negative = $runtime->upload(array_fill(0, 257, -3.5));
            $max = $runtime->reduce(Reduction::Max, $negative);
            self::assertSame([-2.5], $runtime->map('First\add', $max, 1.0)->toArray());
            $nan = $runtime->upload([2.0, NAN, 1.0]);
            foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
                self::assertNan($runtime->reduce($operation, $nan)->toArray()[0]);
            }
            // NaN inside a grid-stride tail, far beyond the first pass.
            foreach ([0, 2049, 600000] as $at) {
                $values = array_fill(0, 600001, 1.0);
                $tail = $runtime->upload(array_values(array_replace($values, [$at => NAN])));
                foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
                    self::assertNan($runtime->reduce($operation, $tail)->toArray()[0], "$operation->name at $at");
                }
            }
        }
    }

    /** @return list<float> */
    private static function sample(int $length, int $seed): array
    {
        mt_srand($seed);
        $values = [];
        for ($i = 0; $i < $length; ++$i) {
            $values[] = mt_rand(-1000, 1000) / 8.0;
        }
        return $values;
    }

    public function testFilterMatchesCpuReference(): void
    {
        $cpu = new Runtime(new CpuBackend());
        foreach (FloatType::cases() as $type) {
            $runtime = $this->runtime($type);
            $kernel = $runtime->compile('Predicate\above');
            foreach ([1, 255, 256, 2047, 2048, 2049, 100003, 600001] as $length) {
                $values = self::sample($length, $length);
                $input = $runtime->upload($values);
                foreach ([-200.0, 0.0, 100.0, 200.0] as $limit) {
                    $expected = $cpu->filter('Predicate\above', $cpu->upload($values), $limit)->toArray();
                    $result = $runtime->filter($kernel, $input, $limit);
                    self::assertSame($type, $result->type);
                    self::assertSame($expected, $result->toArray(), "$type->name length $length limit $limit");
                }
                self::assertSame($values, $input->toArray());
            }
        }
    }

    public function testCompactWithMapMasksAndNan(): void
    {
        foreach (FloatType::cases() as $type) {
            $runtime = $this->runtime($type);
            $x = $runtime->upload([1.0, 2.0, 3.0, 4.0, 5.0]);
            $mask = $runtime->upload([1.0, 0.0, -0.0, NAN, -2.5]);
            self::assertSame([1.0, 4.0, 5.0], $runtime->compact($x, $mask)->toArray());
            $low = $runtime->upload([0.0, 2.5, 0.0, 9.0, 4.5]);
            $flags = $runtime->map('Predicate\inside', $x, $low, 5.0);
            self::assertSame([1.0, 0.0, 1.0, 0.0, 1.0], $flags->toArray());
            self::assertSame([1.0, 3.0, 5.0], $runtime->compact($x, $flags)->toArray());
            $kept = $runtime->filter('Predicate\above', $x, 2.0);
            self::assertSame([12.0], $runtime->reduce(Reduction::Sum, $kept)->toArray());
            self::assertSame([], $runtime->compact($runtime->allocate(0), $runtime->allocate(0))->toArray());
            self::assertSame([], $runtime->compact($x, $runtime->allocate(5))->toArray());
        }
    }

    public function testFusedFilterLayoutsAndErrors(): void
    {
        foreach (FloatType::cases() as $type) {
            $runtime = $this->runtime($type);
            $x = $runtime->upload([3.0, -1.0, 7.5, 0.0, 2.0, 9.0]);
            $high = $runtime->upload([3.0, 3.0, 3.0, 3.0, 3.0, 10.0]);
            $low = $runtime->upload([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            $kernel = $runtime->compile('Predicate\\inside');
            self::assertSame([3.0, 0.0, 2.0], $runtime->filter($kernel, $x, 0.0, 3.0)->toArray());
            self::assertSame([3.0, 0.0, 2.0, 9.0], $runtime->filter($kernel, $x, 0.0, $high)->toArray());
            self::assertSame([3.0, 0.0, 2.0, 9.0], $runtime->filter($kernel, $x, $low, $high)->toArray());
            self::assertSame([3.0, 0.0, 2.0], $runtime->filter('Predicate\\inside', $x, $low, 3.0)->toArray());
            self::assertSame([1.0, 0.0, 1.0, 1.0, 1.0, 0.0], $runtime->map($kernel, $x, 0.0, 7.5)->toArray());
            self::assertSame([], $runtime->filter($kernel, $x, 100.0, 200.0)->toArray());
            self::assertSame([], $runtime->filter($kernel, $runtime->allocate(0), 0.0, 1.0)->toArray());
            self::assertSame([3.0, 7.5, 2.0, 9.0], $runtime->filter('Predicate\\ratioAbove', $x, 1.0)->toArray());
            try {
                $runtime->filter('Predicate\\ratioAbove', $x, $low);
                self::fail('Division by zero must fail');
            } catch (KernelExecutionException $error) {
                self::assertStringContainsString('Division by zero', $error->getMessage());
            }
            self::assertSame([3.0, 7.5, 2.0, 9.0], $runtime->filter('Predicate\\ratioAbove', $x, 1.0)->toArray());
            try {
                $runtime->filter($kernel, $x, 0.0, $runtime->upload([1.0]));
                self::fail('Length mismatch must fail');
            } catch (BufferException) {
            }
        }
    }

    public function testDownloadsReturnIndependentStrings(): void
    {
        foreach (FloatType::cases() as $type) {
            $runtime = $this->runtime($type);
            $format = $type === FloatType::Float32 ? 'g' : 'e';
            $one = $runtime->upload([1.5]);
            $two = $runtime->upload([2.5]);
            $first = $one->toBinary();
            $alias = $first;
            $second = $two->toBinary();
            $again = $one->toBinary();
            self::assertSame(pack($format, 1.5), $first);
            self::assertSame($first, $alias);
            self::assertSame(pack($format, 2.5), $second);
            self::assertSame($first, $again);
            $large = $runtime->uploadBinary(str_repeat(pack($format, 0.25), 300000));
            $copy = $large->toBinary();
            $runtime->map('First\\add', $large, 1.0)->toBinary();
            self::assertSame(str_repeat(pack($format, 0.25), 300000), $copy);
            self::assertSame(pack($format, 1.5), $first);
        }
    }

    public function testPooledBuffersAreReusedSafely(): void
    {
        foreach (FloatType::cases() as $type) {
            $backend = new CudaBackend(type: $type);
            $runtime = new Runtime($backend);
            $kernel = $runtime->compile('First\\add');
            $x = $runtime->upload([1.0, 2.0, 3.0]);
            for ($i = 0; $i < 5; ++$i) {
                $out = $runtime->map($kernel, $x, (float) $i);
                self::assertSame([1.0 + $i, 2.0 + $i, 3.0 + $i], $out->toArray());
                $out->release();
            }
            $runtime->upload([7.0, 8.0, 9.0])->release();
            self::assertSame([0.0, 0.0, 0.0], $runtime->allocate(3)->toArray());
            self::assertSame([4.0, 5.0, 6.0], $runtime->upload([4.0, 5.0, 6.0])->toArray());
            $kept = $runtime->map($kernel, $x, 1.0);
            $backend->trim();
            self::assertSame([2.0, 3.0, 4.0], $kept->toArray());
            self::assertSame([1.0, 2.0, 3.0], $x->toArray());
        }
    }

    // The driver reports the intended out-of-memory failure as an API error,
    // so the Compute Sanitizer run excludes this group.
    #[Group('memory-pressure')]
    public function testPoolYieldsMemoryUnderPressure(): void
    {
        $backend = new CudaBackend();
        $runtime = new Runtime($backend);
        $total = $backend->getDeviceInfo()->memoryBytes ?? 0;
        // One fifth of the device fits under the pool limit of one quarter.
        $block = intdiv($total, 5 * 8 * 1024 * 1024) * 1024 * 1024 * 8;
        $runtime->allocate(intdiv($block, 8))->release();
        // More than the driver has left, but less than it has after the
        // pooled block is freed. The allocation must trim and retry.
        $free = (new NativeBridge(0))->freeMemory();
        $large = intdiv($free + intdiv($block, 2), 8);
        $buffer = $runtime->allocate($large);
        self::assertSame($large, $buffer->count());
        $buffer->release();
        $backend->trim();
    }

    public function testCompactRejectsInvalidInputs(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([1.0, 2.0]);
        foreach ([$runtime->upload([1.0]), $this->runtime()->upload([1.0, 1.0])] as $mask) {
            try {
                $runtime->compact($x, $mask);
                self::fail('Invalid mask must fail');
            } catch (BufferException) {
            }
        }
        try {
            $runtime->filter('First\add', $x, 1.0);
            self::fail('Float kernels must not filter');
        } catch (KernelExecutionException $error) {
            self::assertStringContainsString('returns bool', $error->getMessage());
        }
    }

    public function testMapReduceMatchesReducingTheMap(): void
    {
        foreach (FloatType::cases() as $type) {
            $runtime = $this->runtime($type);
            $norm = $runtime->compile('Second\norm');
            foreach ([1, 255, 2048, 2049, 262145, 600001] as $length) {
                $x = $runtime->upload(self::sample($length, $length));
                $y = $runtime->upload(self::sample($length, $length + 1));
                foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
                    $map = $runtime->map($norm, $x, $y);
                    $expected = $runtime->reduce($operation, $map)->toBinary();
                    $map->release();
                    $fused = $runtime->mapReduce($operation, $norm, $x, $y);
                    self::assertSame($type, $fused->type);
                    self::assertSame(1, $fused->count());
                    // The same grid combines values in the same order.
                    self::assertSame(bin2hex($expected), bin2hex($fused->toBinary()), "$operation->name of $length");
                }
                // Scalar layouts load their own fused module.
                $scaled = $runtime->map('First\add', $x, 0.5);
                self::assertSame(
                    $runtime->reduce(Reduction::Max, $scaled)->toBinary(),
                    $runtime->mapReduce(Reduction::Max, 'First\add', $x, 0.5)->toBinary(),
                );
            }
            // Bool kernels contribute 1.0 or 0.0, so Sum counts matches.
            $values = $runtime->upload([3.0, -1.0, 7.5, NAN, 2.0, 9.0]);
            self::assertSame([3.0], $runtime->mapReduce(Reduction::Sum, 'Predicate\above', $values, 2.0)->toArray());
            self::assertSame([1.0], $runtime->mapReduce(Reduction::Sum, 'Predicate\special', $values)->toArray());
            self::assertSame([0.0], $runtime->mapReduce(Reduction::Min, 'Predicate\above', $values, 2.0)->toArray());
            // NaN from the kernel and from the input reach every reduction.
            foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
                self::assertNan($runtime->mapReduce($operation, 'First\single', $values)->toArray()[0]);
            }
        }
    }

    /** The CPU backend adds in the CUDA order, so Float64 results match bit for bit. */
    public function testCpuReductionsMatchCudaBitForBit(): void
    {
        $gpu = $this->runtime();
        $cpu = new Runtime(new CpuBackend());
        foreach ([1, 2, 255, 257, 2048, 2049, 262143, 262145, 600001] as $length) {
            $values = self::sample($length, 7 * $length);
            foreach ($values as $i => $value) {
                $values[$i] = $value / 3.0 * ($i % 5 === 0 ? 1.0e-9 : 1.0);
            }
            $values = array_values(array_replace($values, [intdiv($length, 2) => -0.0]));
            $x = $gpu->upload($values);
            $y = $cpu->upload($values);
            foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
                self::assertSame(
                    bin2hex($gpu->reduce($operation, $x)->toBinary()),
                    bin2hex($cpu->reduce($operation, $y)->toBinary()),
                    "$operation->name of $length",
                );
            }
            self::assertSame(
                bin2hex($gpu->mapReduce(Reduction::Sum, 'Second\norm', $x, $x)->toBinary()),
                bin2hex($cpu->mapReduce(Reduction::Sum, 'Second\norm', $y, $y)->toBinary()),
                "norm of $length",
            );
        }
    }

    public function testMapReduceErrors(): void
    {
        $runtime = $this->runtime();
        $empty = $runtime->allocate(0);
        self::assertSame([0.0], $runtime->mapReduce(Reduction::Sum, 'Second\norm', $empty, $empty)->toArray());
        foreach ([Reduction::Min, Reduction::Max] as $operation) {
            try {
                $runtime->mapReduce($operation, 'Second\norm', $empty, $empty);
                self::fail('Empty extrema must fail');
            } catch (BufferException $error) {
                self::assertStringContainsString('nonempty', $error->getMessage());
            }
        }
        $x = $runtime->upload(array_fill(0, 5000, 1.0));
        $y = $runtime->upload(array_values(array_replace(array_fill(0, 5000, 2.0), [4321 => 0.0])));
        try {
            $runtime->mapReduce(Reduction::Sum, 'Second\divide', $x, $y);
            self::fail('Division by zero must fail');
        } catch (KernelExecutionException $error) {
            self::assertStringContainsString('Division by zero', $error->getMessage());
        }
        // The status word is cleared before the next launch.
        self::assertSame([2500.0], $runtime->mapReduce(Reduction::Sum, 'Second\divide', $x, 2.0)->toArray());
        try {
            $runtime->mapReduce(Reduction::Sum, 'Second\norm', $x, $runtime->allocate(3));
            self::fail('Lengths must match');
        } catch (BufferException $error) {
            self::assertStringContainsString('lengths differ', $error->getMessage());
        }
        $this->expectException(BufferException::class);
        $runtime->mapReduce(Reduction::Sum, 'Second\norm', $x, $this->runtime()->allocate(5000));
    }

    public function testEmptyReduction(): void
    {
        $runtime = $this->runtime();
        $input = $runtime->allocate(0);
        self::assertSame([0.0], $runtime->reduce(Reduction::Sum, $input)->toArray());
        foreach ([Reduction::Min, Reduction::Max] as $operation) {
            try {
                $runtime->reduce($operation, $input);
                self::fail('Empty extrema must fail');
            } catch (BufferException $error) {
                self::assertStringContainsString('nonempty', $error->getMessage());
            }
        }
    }

    public function testReductionRejectsForeignBuffer(): void
    {
        $runtime = $this->runtime();
        $foreign = $this->runtime()->allocate(0);
        $this->expectException(BufferException::class);
        $runtime->reduce(Reduction::Sum, $foreign);
    }

    public function testIntegerReductionsFiltersAndCompactionMatchTheCpu(): void
    {
        mt_srand(23);
        foreach ([IntegerType::UInt8, IntegerType::Int32, IntegerType::UInt32, IntegerType::Int64, IntegerType::UInt64] as $type) {
            [$low, $high] = match ($type) {
                IntegerType::UInt8 => [0, 255],
                IntegerType::Int32 => [-0x80000000, 0x7FFFFFFF],
                IntegerType::UInt32 => [0, 0xFFFFFFFF],
                default => [PHP_INT_MIN, PHP_INT_MAX],
            };
            foreach ([1, 7, 2049, 300001] as $length) {
                $values = [];
                for ($i = 0; $i < $length; ++$i) {
                    $values[] = mt_rand($low, $high);
                }
                $results = [];
                foreach ([$this->runtime(), new Runtime(new CpuBackend())] as $runtime) {
                    $buffer = $runtime->upload($values, $type);
                    $result = [];
                    foreach (Reduction::cases() as $operation) {
                        $reduced = $runtime->reduce($operation, $buffer);
                        $result[] = [$reduced->type, $reduced->toArray()];
                        $fused = $runtime->mapReduce($operation, 'Mixed\\lowBits', $buffer, 0xFFFF);
                        $result[] = [$fused->type, $fused->toArray()];
                    }
                    $odd = $runtime->filter('Mixed\\odd', $buffer);
                    $result[] = [$odd->type, $odd->toArray()];
                    $mask = $runtime->map('Mixed\\odd', $buffer);
                    $floats = $runtime->map('Mixed\\toFloat', $buffer);
                    $result[] = $runtime->compact($floats, $mask)->toArray();
                    $result[] = $runtime->compact($buffer, $floats)->toArray();
                    $result[] = $runtime->mapReduce(Reduction::Sum, 'Mixed\\odd', $buffer)->toArray();
                    $results[] = $result;
                }
                self::assertSame($results[1], $results[0], "$type->name × $length");
            }
        }
        $runtime = $this->runtime(IntegerType::UInt8);
        $empty = $runtime->allocate(0);
        self::assertSame([[0], [0], [-1]], [
            $runtime->reduce(Reduction::Sum, $empty)->toArray(),
            $runtime->reduce(Reduction::BitXor, $empty)->toArray(),
            $runtime->reduce(Reduction::BitAnd, $empty)->toArray(),
        ]);
        self::assertSame(IntegerType::UInt8, $runtime->filter('Mixed\\odd', $empty)->type);
        foreach ([
            [fn () => $runtime->reduce(Reduction::Min, $empty), 'Minimum and maximum require a nonempty buffer'],
            [fn () => $runtime->reduce(Reduction::BitOr, $runtime->upload([1.0], FloatType::Float64)), 'Bitwise reductions require integer buffers'],
            [fn () => $runtime->reduce(Reduction::Sum, $runtime->upload([1.0], FloatType::Float32)), 'Reduction requires Float64 or integer buffers'],
            [fn () => $runtime->mapReduce(Reduction::Sum, 'Mixed\\half', $runtime->upload([1.0], FloatType::Float64)), 'Reduction requires Float64 or integer buffers'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Accepted: $message");
            } catch (BufferException $error) {
                self::assertSame($message, $error->getMessage());
            }
        }
    }

    public function testBroadcastWithCompiledKernelAndBothPrecisions(): void
    {
        foreach (FloatType::cases() as $type) {
            $runtime = $this->runtime($type);
            $x = $runtime->upload([1.0, 4.0]);
            $subtract = $runtime->compile('First\subtract');
            self::assertSame([-1.5, 1.5], $runtime->map($subtract, $x, 2.5)->toArray());
            self::assertSame([3.0, 6.0], $runtime->map($subtract, $x, -2.0)->toArray());
            self::assertSame([1.5, -1.5], $runtime->map($subtract, 2.5, $x)->toArray());
            self::assertSame([0.0, 0.0], $runtime->map($subtract, $x, $x)->toArray());
            self::assertSame([], $runtime->map($subtract, 1.0, $runtime->allocate(0))->toArray());
            self::assertSame([3.0, 6.0], $runtime->map('Second\iterate', $x, 2.0, 1.0)->toArray());
            $scaled = $runtime->map('Photon\Benchmarks\multiply', $x, 2.5);
            self::assertSame([2.5, 10.0], $scaled->toArray());
        }
    }

    public function testBroadcastDivisionError(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([1.0]);
        $this->expectException(KernelExecutionException::class);
        $runtime->map('Second\divide', $x, -0.0);
    }

    public function testIntegerTransfers(): void
    {
        foreach (IntegerType::cases() as $type) {
            $runtime = $this->runtime($type);
            $values = match ($type) {
                IntegerType::UInt8 => [0, 128, 255],
                IntegerType::Int32 => [-2147483648, 0, 2147483647],
                IntegerType::UInt32 => [0, 2147483648, 4294967295],
                IntegerType::Int64, IntegerType::UInt64 => [PHP_INT_MIN, 9007199254740993, PHP_INT_MAX],
            };
            $buffer = $runtime->upload($values);
            self::assertSame($type, $buffer->type);
            self::assertSame(3, $buffer->count());
            self::assertSame(3 * $type->width(), $buffer->sizeInBytes());
            self::assertSame($values, $buffer->toArray());
            self::assertSame($values, $runtime->uploadBinary($buffer->toBinary())->toArray());
            self::assertSame([0, 0, 0], $runtime->allocate(3)->toArray());
            self::assertSame([], $runtime->uploadBinary('')->toArray());
            $buffer->release();
        }
    }

    public function testIntegerKernelsMatchTheCpuBitForBit(): void
    {
        mt_srand(5);
        $edge = [0, 1, -1, 2, 63, 64, 65, PHP_INT_MAX, PHP_INT_MIN, 0xFFFFFFFF, 0x80000000, 255, 7, -7];
        $a = $b = $m = [];
        foreach ($edge as $x) {
            foreach ($edge as $y) {
                [$a[], $b[]] = [$x, $y];
            }
        }
        for ($i = 0; $i < 400; ++$i) {
            $a[] = mt_rand(PHP_INT_MIN, PHP_INT_MAX);
            $b[] = mt_rand(0, 3) > 0 ? mt_rand(PHP_INT_MIN, PHP_INT_MAX) : mt_rand(-70, 70);
        }
        foreach ($a as $i => $_) {
            $m[] = $i % 3 === 0 ? mt_rand(PHP_INT_MIN, -1) : mt_rand(1, $i % 3 === 1 ? 1000 : PHP_INT_MAX);
        }
        foreach (IntegerType::cases() as $type) {
            $gpu = $this->runtime($type);
            $cpu = new Runtime(new CpuBackend($type));
            $x = array_map($type->wrap(...), $a);
            $y = array_map($type->wrap(...), $b);
            $z = array_map(static fn (int $v): int => $type->wrap($v) ?: 1, $m);
            $shifts = array_map(static fn (int $v): int => $v & 63, $y);
            /** @var array<string, list<list<int>>> $cases */
            $cases = [
                'mix' => [$x, $y], 'shift' => [$x, $shifts], 'wrapping' => [$x, $y], 'words' => [$x, $y],
                'bytes' => [$x, $y], 'modular' => [$x, $y, $z], 'unsigned' => [$x, $y], 'pick' => [$x, $y],
                'counter' => [$x], 'identity' => [$x],
                'power' => [array_slice($x, 0, 120), array_slice($y, 0, 120), array_slice($z, 0, 120)],
            ];
            foreach ($cases as $kernel => $columns) {
                self::assertSame(
                    $cpu->map("Bits\\$kernel", ...array_map($cpu->upload(...), $columns))->toArray(),
                    $gpu->map("Bits\\$kernel", ...array_map($gpu->upload(...), $columns))->toArray(),
                    "$type->name $kernel",
                );
            }
            self::assertSame(
                $cpu->map('Bits\\modular', $cpu->upload($x), 3, $type === IntegerType::UInt8 ? 251 : -59)->toArray(),
                $gpu->map('Bits\\modular', $gpu->upload($x), 3, $type === IntegerType::UInt8 ? 251 : -59)->toArray(),
                "$type->name broadcast",
            );
        }
    }

    public function testMixedElementTypesMatchTheCpu(): void
    {
        mt_srand(17);
        $columns = array_fill(0, 5, []);
        for ($i = 0; $i < 5000; ++$i) {
            $columns[0][] = mt_rand(0, 255);
            // Float32 values, which the Float64 kernel widens exactly.
            $columns[1][] = FloatType::Float32->decode(FloatType::Float32->encode([mt_rand() / mt_getrandmax() * 4 - 2]))[0];
            $columns[2][] = mt_rand() / mt_getrandmax();
            $columns[3][] = mt_rand(0, 255);
            $columns[4][] = mt_rand(-0x80000000, 0x7FFFFFFF);
        }
        $types = [IntegerType::UInt8, FloatType::Float32, FloatType::Float64, IntegerType::UInt8, IntegerType::Int32];
        foreach ([FloatType::Float64, IntegerType::UInt8, IntegerType::Int32, IntegerType::UInt64] as $backend) {
            $results = [];
            foreach ([$this->runtime($backend), new Runtime(new CpuBackend($backend instanceof IntegerType ? $backend : null))] as $runtime) {
                [$samples, $gains, $x, $levels, $offsets] = array_map(
                    static fn (array $values, FloatType|IntegerType $type) => $runtime->upload($values, $type),
                    $columns,
                    $types,
                );
                $outputs = [
                    $runtime->map('Mixed\\scale', $samples, $gains),
                    $runtime->map('Mixed\\bucket', $x, $levels, $offsets),
                    $runtime->map('Mixed\\bucket', $x, $levels, -7),
                    $runtime->map('Mixed\\above', $x, 50),
                    $runtime->map('Mixed\\brightness', $gains, $x, $x),
                    $runtime->map('Mixed\\half', $x),
                ];
                $result = array_map(static fn ($buffer): array => [$buffer->type, $buffer->toArray()], $outputs);
                if ($backend === FloatType::Float64) {
                    $scaled = $runtime->upload(array_map(static fn (float $v): float => $v * 3, $columns[2]));
                    $result[] = $runtime->mapReduce(Reduction::Sum, 'Mixed\\scale', $samples, $gains)->toArray();
                    $result[] = $runtime->filter('Mixed\\above', $scaled, $levels)->toArray();
                    $result[] = $runtime->filter('Mixed\\above', $scaled, 150)->toArray();
                }
                $results[] = $result;
            }
            self::assertSame($results[1], $results[0], $backend->name);
        }
        $gpu = $this->runtime();
        // Int and float comparisons, including lossy conversions, NaN and infinities.
        $ints = [2 ** 53 + 1, 2 ** 53 + 1, PHP_INT_MAX, PHP_INT_MIN, 0, 0, 3, -1, 7];
        $floats = [2.0 ** 53, 2.0 ** 53 + 2, 9.2233720368547758E18, -9.2233720368547758E18, -0.0, NAN, INF, -INF, 7.0];
        for ($i = 0; $i < 5000; ++$i) {
            $ints[] = mt_rand(-2 ** 62, 2 ** 62);
            $floats[] = $ints[$i + 9] + mt_rand(-2, 2) * 1024.0;
        }
        self::assertSame(
            array_map(\Mixed\compare(...), $ints, $floats),
            $gpu->map('Mixed\\compare', $gpu->upload($ints, IntegerType::Int64), $gpu->upload($floats))->toArray(),
        );
        $x = $gpu->upload([0.25, 0.75]);
        // #[UInt8] holds for UInt8 buffers and is checked for others.
        $source = (new NativeBridge(type: FloatType::Float64))->compile(
            (new Compiler())->compile('Mixed\\bucket'),
            'compute_86',
            types: [FloatType::Float64, IntegerType::UInt8, IntegerType::Int32],
        )->cuda;
        self::assertStringNotContainsString('atomicExch(status, 5)', $source);
        try {
            $gpu->map('Mixed\\bucket', $x, $gpu->upload([1, 256], IntegerType::Int32), 0);
            self::fail('Out-of-range level accepted');
        } catch (KernelExecutionException $error) {
            self::assertSame('Kernel argument outside its declared range in CUDA kernel', $error->getMessage());
        }
        $bytes = $gpu->upload([1, 2], IntegerType::UInt8);
        foreach ([
            [fn () => $gpu->map('Mixed\\scale', $x, $x), 'Argument 1 requires an int or an integer buffer'],
            [fn () => $gpu->map('Mixed\\above', $x, 0.5), 'Argument 2 requires an int or an integer buffer'],
            [fn () => $gpu->reduce(Reduction::Sum, $gpu->upload([1.0], FloatType::Float32)), 'Reduction requires Float64 or integer buffers'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Accepted: $message");
            } catch (BufferException $error) {
                self::assertSame($message, $error->getMessage());
            }
        }
        // Float32 kernels compute in float and store Float32 results.
        $single = $this->runtime(FloatType::Float32);
        $out = $single->map('Mixed\\scale', $single->upload([3, 200], IntegerType::UInt8), $single->upload([0.5, 1.25], FloatType::Float64));
        self::assertSame([FloatType::Float32, [1.0, 249.5]], [$out->type, $out->toArray()]);
    }

    public function testFloat32CpuBackendMatchesCuda(): void
    {
        mt_srand(31);
        $columns = [];
        for ($k = 0; $k < 3; ++$k) {
            $column = [];
            for ($i = 0; $i < 4000; ++$i) {
                $column[] = $i % 13 < 9
                    ? (mt_rand() / mt_getrandmax() - 0.5) * 20
                    : [0.0, -0.0, 1e30, -3e38, 1e-40, INF, -INF, NAN][$i % 8];
            }
            $columns[] = FloatType::Float32->decode(FloatType::Float32->encode($column));
        }
        $gpu = $this->runtime(FloatType::Float32);
        $cpu = new Runtime(new CpuBackend(FloatType::Float32));
        /**
         * @param list<float|int> $a
         * @param list<float|int> $b
         */
        $same = static function (array $a, array $b): bool {
            foreach ($a as $i => $value) {
                // NaN payloads differ: CUDA arithmetic produces 0x7fffffff.
                $other = $b[$i] ?? null;
                if ($value !== $other && !(is_float($value) && is_nan($value) && is_float($other) && is_nan($other))) {
                    return false;
                }
            }
            return count($a) === count($b);
        };
        $exact = ['Second\\add', 'Second\\norm', 'Second\\guarded', 'Second\\iterate', 'Second\\nearest', 'Second\\remainder',
            'Second\\ratio', 'Second\\angles', 'Second\\smallest', 'Second\\largest', 'Second\\integers', 'Predicate\\inside',
            'Predicate\\special', 'Photon\\Benchmarks\\polynomial', 'Mixed\\half'];
        $close = ['Second\\math', 'Second\\inverse', 'Second\\hyperbolic', 'Second\\exponents', 'Second\\length'];
        foreach ([...$exact, ...$close] as $kernel) {
            $arity = count((new Compiler())->compile($kernel)->parameters);
            $results = [];
            foreach ([$gpu, $cpu] as $runtime) {
                $results[] = $runtime->map($kernel, ...array_map($runtime->upload(...), array_slice($columns, 0, $arity)))->toArray();
            }
            if (in_array($kernel, $exact, true)) {
                self::assertTrue($same($results[0], $results[1]), $kernel);
                continue;
            }
            // CUDA's single-precision math functions differ from correctly rounded results by a few units.
            foreach ($results[0] as $i => $value) {
                $other = $results[1][$i];
                self::assertTrue(
                    $value === $other || (is_nan($value) && is_nan($other)) || abs($value - $other) <= 1e-5 * max(1.0, abs($other)),
                    "$kernel at $i",
                );
            }
        }
        $finite = array_values(array_filter($columns[0], is_finite(...)));
        foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
            self::assertSame($cpu->reduce($operation, $cpu->upload($finite))->toArray(), $gpu->reduce($operation, $gpu->upload($finite))->toArray());
        }
        $values = array_map(static fn (): float => mt_rand() / mt_getrandmax(), range(1, 300000));
        self::assertSame(
            $cpu->mapReduce(Reduction::Sum, 'Photon\\Benchmarks\\norm', $cpu->upload($values), $cpu->upload($values))->toArray(),
            $gpu->mapReduce(Reduction::Sum, 'Photon\\Benchmarks\\norm', $gpu->upload($values), $gpu->upload($values))->toArray(),
        );
        // Ints convert to the nearest float once, without double rounding.
        $big = [2 ** 60 + 2 ** 36 + 1, PHP_INT_MAX, -(2 ** 60 + 2 ** 36), 16777217];
        $near = [2.0 ** 60 + 2.0 ** 37, 2.0 ** 63, -(2.0 ** 60), 16777216.0];
        self::assertSame(
            $cpu->map('Mixed\\compare', $cpu->upload($big, IntegerType::Int64), $cpu->upload($near))->toArray(),
            $gpu->map('Mixed\\compare', $gpu->upload($big, IntegerType::Int64), $gpu->upload($near))->toArray(),
        );
    }

    public function testTablesMatchTheCpu(): void
    {
        mt_srand(41);
        $sbox = range(0, 255);
        shuffle($sbox);
        $set = array_map(static fn (): int => mt_rand(0, 1), range(0, 255));
        $samples = array_map(static fn (): float => mt_rand() / mt_getrandmax() * 100 - 50, range(0, 256));
        $words = array_map(static fn (): int => mt_rand(0, 0xFFFFFFFF), range(0, 9));
        $signed = array_map(static fn (): int => mt_rand(-0x80000000, 0x7FFFFFFF), range(0, 256));
        // 70001 elements need several reduction and compaction blocks.
        foreach ([1, 1000, 70001] as $length) {
            $bytes = array_map(static fn (): int => mt_rand(0, 255), range(1, $length));
            $longs = array_map(static fn (): int => mt_rand(PHP_INT_MIN, PHP_INT_MAX), range(1, $length));
            $fractions = array_map(static fn (): float => mt_rand() / mt_getrandmax(), range(1, $length));
            $rounds = array_map(static fn (): int => mt_rand(0, 9), range(1, $length));
            $gathered = array_map(static fn (): int => mt_rand(0, 256), range(1, $length));
            foreach ([FloatType::Float64, FloatType::Float32] as $precision) {
                $results = [];
                foreach ([$this->runtime($precision), new Runtime(new CpuBackend($precision))] as $runtime) {
                    $u8 = static fn (int ...$values) => $runtime->upload(array_values($values), IntegerType::UInt8);
                    $i64 = static fn (int ...$values) => $runtime->upload(array_values($values), IntegerType::Int64);
                    $f64 = $runtime->upload($samples, FloatType::Float64);
                    $results[] = [
                        $runtime->map('Tables\\substitute', $u8(...$bytes), $u8(...$sbox))->toArray(),
                        $runtime->map('Tables\\curve', $u8(...$bytes), $runtime->upload($fractions), $f64)->toArray(),
                        $runtime->map('Tables\\gather', $i64(...$gathered), $runtime->upload($samples, FloatType::Float32))->toArray(),
                        $runtime->map('Tables\\chain', $i64(...$longs), $u8(...$sbox), $runtime->upload($signed, IntegerType::Int32))->toArray(),
                        $runtime->map('Tables\\keyed', $i64(...$rounds), $runtime->upload($words, IntegerType::UInt32), $i64(...$longs))->toArray(),
                        $runtime->map('Tables\\keyed', $i64(...$rounds), $runtime->upload($words, IntegerType::UInt32), 0x5A5A5A5A)->toArray(),
                        $runtime->filter('Tables\\member', $i64(...$longs), $u8(...$set))->toArray(),
                        $runtime->mapReduce(Reduction::Sum, 'Tables\\member', $i64(...$longs), $u8(...$set))->toArray(),
                        $runtime->mapReduce(Reduction::Max, 'Tables\\substitute', $u8(...$bytes), $u8(...$sbox))->toArray(),
                    ];
                }
                self::assertSame($results[1], $results[0], "$length $precision->name");
            }
        }
        $runtime = $this->runtime();
        $bytes = $runtime->upload([0, 7, 2], IntegerType::UInt8);
        foreach ([
            [static fn () => $runtime->map('Tables\\substitute', $bytes, $runtime->upload([1, 2, 3], IntegerType::UInt8)), 'Table index outside the table in CUDA kernel'],
            [static fn () => $runtime->filter('Tables\\member', $runtime->upload([-1], IntegerType::Int64), $runtime->upload([1], IntegerType::UInt8)), 'Table index outside the table in CUDA kernel'],
            [static fn () => $runtime->mapReduce(Reduction::Sum, 'Tables\\gather', $runtime->upload([0, 1], IntegerType::Int64), $runtime->upload([], FloatType::Float32)), 'Table index outside the table in CUDA kernel'],
            [static fn () => $runtime->map('Tables\\substitute', $bytes, $runtime->upload([1, 2, 3], IntegerType::UInt32)), 'Argument 2 requires a UInt8 table buffer'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Expected: $message");
            } catch (\Photon\Exception\PhotonException $error) {
                self::assertStringContainsString($message, $error->getMessage());
            }
        }
        // A precompiled kernel serves both table and scalar layouts.
        $kernel = $runtime->compile('Tables\\keyed');
        $keys = $runtime->upload([1, 2], IntegerType::UInt32);
        self::assertSame([1 ^ 5, 2 ^ 5], $runtime->map($kernel, $runtime->upload([0, 1], IntegerType::Int64), $keys, 5)->toArray());
        self::assertSame([1 ^ 5, 2 ^ 6], $runtime->map($kernel, $runtime->upload([0, 1], IntegerType::Int64), $keys, $runtime->upload([5, 6], IntegerType::Int64))->toArray());
    }

    public function testScansHistogramsAndSortsMatchTheCpu(): void
    {
        mt_srand(53);
        $specials = [0.0, -0.0, INF, -INF, NAN, -NAN, 1e-310, -1e-310];
        // 70001 elements scan in three levels of 2,048-element tiles.
        foreach ([0, 1, 7, 2049, 70001] as $length) {
            $floats = array_map(static fn (int $k): float => $k % 40 === 0 ? $specials[$k % 8] : (mt_rand() / mt_getrandmax() - 0.5) * 100, range(1, $length));
            $floats = array_slice($floats, 0, $length);
            foreach ([FloatType::Float64, FloatType::Float32] as $precision) {
                $gpu = $this->runtime($precision);
                $cpu = new Runtime(new CpuBackend($precision));
                foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
                    $expected = $cpu->scan($operation, $cpu->upload($floats))->toArray();
                    $actual = $gpu->scan($operation, $gpu->upload($floats))->toArray();
                    self::assertCount(count($expected), $actual);
                    foreach ($expected as $k => $value) {
                        // NaN payloads differ between PHP and CUDA arithmetic.
                        self::assertTrue($value === $actual[$k] || (is_nan($value) && is_nan($actual[$k])), "$length $precision->name $operation->name at $k");
                    }
                }
                foreach (FloatType::cases() as $type) {
                    self::assertSame($cpu->sort($cpu->upload($floats, $type))->toBinary(), $gpu->sort($gpu->upload($floats, $type))->toBinary(), "$length $type->name");
                }
            }
            $gpu = $this->runtime();
            $cpu = new Runtime(new CpuBackend());
            foreach (IntegerType::cases() as $type) {
                $values = [];
                for ($k = 0; $k < $length; ++$k) {
                    $values[] = $type->wrap(mt_rand(PHP_INT_MIN, PHP_INT_MAX));
                }
                foreach (Reduction::cases() as $operation) {
                    $expected = $cpu->scan($operation, $cpu->upload($values, $type));
                    $actual = $gpu->scan($operation, $gpu->upload($values, $type));
                    self::assertSame($expected->type, $actual->type);
                    self::assertSame($expected->toArray(), $actual->toArray(), "$length $type->name $operation->name");
                }
                self::assertSame($cpu->sort($cpu->upload($values, $type))->toBinary(), $gpu->sort($gpu->upload($values, $type))->toBinary(), "$length $type->name");
                $bins = array_map(static fn (int $v): int => $v & 0xFF, $values);
                foreach ([256, 20000] as $count) {
                    // 20000 bins exceed shared memory and count in global memory.
                    self::assertSame(
                        $cpu->histogram($cpu->upload($bins, $type), $count)->toArray(),
                        $gpu->histogram($gpu->upload($bins, $type), $count)->toArray(),
                        "$length $type->name $count",
                    );
                }
            }
        }
        $gpu = $this->runtime();
        foreach ([
            [static fn () => $gpu->histogram($gpu->upload([1, 5], IntegerType::UInt8), 5), 'Histogram value outside the bins in CUDA kernel'],
            [static fn () => $gpu->histogram($gpu->upload([-1], IntegerType::Int64), 5), 'Histogram value outside the bins in CUDA kernel'],
            [static fn () => $gpu->histogram($gpu->upload([1.0]), 5), 'Histograms count integer buffers'],
            [static fn () => $gpu->scan(Reduction::Sum, $gpu->upload([1.0], FloatType::Float32)), 'Reduction requires Float64 or integer buffers'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Expected: $message");
            } catch (\Photon\Exception\PhotonException $error) {
                self::assertStringContainsString($message, $error->getMessage());
            }
        }
    }

    public function testOrderingBuffersMatchesTheCpu(): void
    {
        mt_srand(59);
        $specials = [0.0, -0.0, INF, -INF, NAN, -NAN, 1e-310, -1e-310];
        $gpu = $this->runtime();
        $cpu = new Runtime(new CpuBackend());
        foreach ([0, 1, 7, 2049, 70001] as $length) {
            $payload = $length === 0 ? [] : range(0, $length - 1);
            foreach ([...FloatType::cases(), ...IntegerType::cases()] as $type) {
                // Few distinct values, so that equal keys test the stability.
                $values = [];
                for ($k = 0; $k < $length; ++$k) {
                    $values[] = $type instanceof IntegerType
                        ? $type->wrap(($k % 3 === 0 ? mt_rand(PHP_INT_MIN, PHP_INT_MAX) : mt_rand(-20, 20)))
                        : ($k % 5 === 0 ? $specials[mt_rand(0, 7)] : (float) mt_rand(-20, 20));
                }
                $keys = $gpu->upload($values, $type);
                $order = $gpu->argsort($keys);
                self::assertSame(IntegerType::UInt32, $order->type);
                self::assertSame($cpu->argsort($cpu->upload($values, $type))->toArray(), $order->toArray(), "$length $type->name");
                self::assertSame($gpu->sort($keys)->toBinary(), $gpu->gather($keys, $order)->toBinary(), "$length $type->name");
                self::assertSame($order->toArray(), $gpu->gather($gpu->upload($payload, IntegerType::Int64), $order)->toArray());
            }
            foreach (IntegerType::cases() as $type) {
                $indexes = [];
                for ($k = 0; $k < $length; ++$k) {
                    $indexes[] = ($k * 7) % max(1, min($length, 256));
                }
                self::assertSame(
                    $cpu->gather($cpu->upload($payload, IntegerType::Int32), $cpu->upload($indexes, $type))->toArray(),
                    $gpu->gather($gpu->upload($payload, IntegerType::Int32), $gpu->upload($indexes, $type))->toArray(),
                    "$length $type->name",
                );
            }
        }
        $x = $gpu->upload([3.0, 1.0, 2.0]);
        self::assertSame([1.0, 2.0, 3.0], $gpu->batch(static fn (Runtime $r) => $r->gather($x, $r->argsort($x)))->toArray());
        foreach ([
            [static fn () => $gpu->gather($x, $gpu->upload([0, 3], IntegerType::UInt8)), 'Gather index outside the values in CUDA kernel'],
            [static fn () => $gpu->gather($x, $gpu->upload([-1], IntegerType::Int32)), 'Gather index outside the values in CUDA kernel'],
            [static fn () => $gpu->gather($gpu->upload([]), $gpu->upload([0], IntegerType::Int64)), 'Gather index outside the values in CUDA kernel'],
            [static fn () => $gpu->batch(static fn (Runtime $r) => $r->gather($x, $r->upload([3], IntegerType::UInt32))), 'Gather index outside the values in CUDA kernel'],
            [static fn () => $gpu->gather($x, $x), 'Gather takes an integer buffer of indexes'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Expected: $message");
            } catch (\Photon\Exception\PhotonException $error) {
                self::assertStringContainsString($message, $error->getMessage());
            }
        }
        // A failed gather leaves the runtime usable.
        self::assertSame([2.0], $gpu->gather($x, $gpu->upload([2], IntegerType::UInt8))->toArray());
    }

    public function testEarlyReturnsAndTernariesMatchTheCpu(): void
    {
        mt_srand(71);
        foreach ([1, 1000, 70001] as $length) {
            $floats = array_map(static fn (): float => mt_rand() / mt_getrandmax() * 3 - 1, range(1, $length));
            $divisors = array_map(static fn (): float => mt_rand(0, 3) === 0 ? 0.0 : mt_rand() / mt_getrandmax(), range(1, $length));
            $floats[0] = NAN;
            foreach ([FloatType::Float64, FloatType::Float32] as $precision) {
                $results = [];
                foreach ([$this->runtime($precision), new Runtime(new CpuBackend($precision))] as $runtime) {
                    $x = $runtime->upload($floats);
                    $results[] = array_map(
                        static fn (array $values): array => array_map(static fn ($value) => is_float($value) && is_nan($value) ? 'NaN' : $value, $values),
                        [
                            $runtime->map('Returns\\clamp01', $x)->toArray(),
                            $runtime->map('Returns\\smoothstep', -0.5, 1.5, $x)->toArray(),
                            $runtime->map('Returns\\sign', $x)->toArray(),
                            $runtime->map('Returns\\safeRatio', $x, $runtime->upload($divisors))->toArray(),
                            $runtime->filter('Returns\\inBand', $x)->toArray(),
                            $runtime->mapReduce(Reduction::Sum, 'Returns\\inBand', $x)->toArray(),
                            $runtime->mapReduce(Reduction::Max, 'Returns\\clamp01', $x)->toArray(),
                        ],
                    );
                }
                self::assertSame($results[1], $results[0], "$length $precision->name");
            }
            $integers = array_map(static fn (): int => mt_rand(0, 40), range(1, $length));
            $longs = array_map(static fn (): int => mt_rand(-4000000000, 4000000000), range(1, $length));
            $results = [];
            foreach ([$this->runtime(IntegerType::Int64), new Runtime(new CpuBackend(IntegerType::Int64))] as $runtime) {
                $results[] = [
                    $runtime->map('Returns\\firstOne', $runtime->upload($integers, IntegerType::UInt32))->toArray(),
                    $runtime->map('Returns\\guardedSquare', $runtime->upload($longs, IntegerType::Int64))->toArray(),
                    $runtime->map('Returns\\mixed', $runtime->upload($longs, IntegerType::Int64), $runtime->upload($integers, IntegerType::Int64))->toArray(),
                ];
            }
            self::assertSame($results[1], $results[0], "$length integers");
        }
    }

    public function testUserFunctionCallsMatchTheCpu(): void
    {
        mt_srand(83);
        foreach ([1, 1000, 70001] as $length) {
            $xs = array_map(static fn (): float => mt_rand() / mt_getrandmax() * 3 - 1, range(1, $length));
            $ys = array_map(static fn (): float => mt_rand() / mt_getrandmax() * 4 - 2, range(1, $length));
            $ints = array_map(static fn (): int => mt_rand(-1000000, 1000000), range(1, $length));
            foreach ([FloatType::Float64, FloatType::Float32] as $precision) {
                $results = [];
                foreach ([$this->runtime($precision), new Runtime(new CpuBackend($precision))] as $runtime) {
                    [$x, $y] = [$runtime->upload($xs), $runtime->upload($ys)];
                    $results[] = [
                        $runtime->map('Calls\\fade', $x, -3.0, 7.0)->toArray(),
                        $runtime->map('Calls\\distance', $x, $y)->toArray(),
                        $runtime->map('Calls\\distanceSquared', $x, $y)->toArray(),
                        $runtime->map('Calls\\halfOf', $runtime->upload($ints, IntegerType::Int64))->toArray(),
                        $runtime->filter('Calls\\selected', $x)->toArray(),
                        $runtime->mapReduce(Reduction::Sum, 'Calls\\selected', $x)->toArray(),
                        $runtime->mapReduce(Reduction::Max, 'Calls\\distance', $x, $y)->toArray(),
                    ];
                }
                self::assertSame($results[1], $results[0], "$length $precision->name");
            }
            $words = array_map(static fn (): int => mt_rand(0, 0xFFFFFFFF), range(1, $length));
            $longs = array_map(static fn (): int => mt_rand(PHP_INT_MIN, PHP_INT_MAX), range(1, $length));
            $results = [];
            foreach ([$this->runtime(IntegerType::Int64), new Runtime(new CpuBackend(IntegerType::Int64))] as $runtime) {
                $results[] = [
                    $runtime->map('Calls\\collatz', $runtime->upload($words, IntegerType::UInt32))->toArray(),
                    $runtime->map('Calls\\keyed', $runtime->upload($longs, IntegerType::Int64), 0x1234)->toArray(),
                ];
            }
            self::assertSame($results[1], $results[0], "$length integers");
        }
    }

    public function testCastsAndNestedLoopsMatchTheCpu(): void
    {
        mt_srand(97);
        $specials = [NAN, INF, -INF, 1e19, -1e19, 9.2233720368547758e18, -9.2233720368547758e18, 9.223372036854774e18, -2.9, 2.9, -0.0, 1.5e300, 3.0e19, -3.0e19, 1.8446744073709552e19, 4.0e18, -0.5];
        foreach ([1, 1000, 70001] as $length) {
            $floats = array_map(static function (): float {
                $magnitude = 10 ** (mt_rand(0, 4000) / 100 - 5);
                return mt_rand(0, 1) === 1 ? $magnitude : -$magnitude;
            }, range(1, $length));
            array_splice($floats, 0, count($specials), $specials);
            $floats = array_slice($floats, 0, $length);
            foreach ([FloatType::Float64, FloatType::Float32] as $precision) {
                $results = [];
                foreach ([$this->runtime($precision), new Runtime(new CpuBackend($precision))] as $runtime) {
                    $x = $runtime->upload($floats);
                    $results[] = array_map(
                        static fn (array $values): array => array_map(static fn ($value) => is_float($value) && is_nan($value) ? 'NaN' : $value, $values),
                        [
                            $runtime->map('Casts\\truncate', $x)->toArray(),
                            $runtime->map('Casts\\truthy', $x)->toArray(),
                            $runtime->map('Casts\\bucket', $x, 7)->toArray(),
                            $runtime->map('Casts\\grid', $x)->toArray(),
                        ],
                    );
                }
                self::assertSame($results[1], $results[0], "$length $precision->name");
            }
            $bytes = array_map(static fn (): int => mt_rand(0, 255), range(1, $length));
            $longs = array_map(static fn (): int => mt_rand(PHP_INT_MIN, PHP_INT_MAX), range(1, $length));
            $results = [];
            foreach ([$this->runtime(IntegerType::Int64), new Runtime(new CpuBackend(IntegerType::Int64))] as $runtime) {
                $results[] = [
                    $runtime->map('Casts\\flags', $runtime->upload($longs, IntegerType::Int64))->toArray(),
                    $runtime->map('Casts\\pairs', $runtime->upload($bytes, IntegerType::UInt8), $runtime->upload(array_reverse($bytes), IntegerType::UInt8))->toArray(),
                ];
            }
            self::assertSame($results[1], $results[0], "$length integers");
        }
    }

    public function testBatchesQueueWorkAndMatchImmediateLaunches(): void
    {
        mt_srand(101);
        foreach ([FloatType::Float64, FloatType::Float32] as $precision) {
            $runtime = $this->runtime($precision);
            $values = array_map(static fn (): float => mt_rand() / mt_getrandmax(), range(1, 70001));
            $work = static function (Runtime $runtime) use ($values): array {
                $x = $runtime->upload($values);
                $y = $x;
                for ($k = 0; $k < 20; ++$k) {
                    $next = $runtime->map('First\\add', $y, 0.25);
                    if ($y !== $x) {
                        // Released blocks return to the pool while queued kernels may read them.
                        $y->release();
                    }
                    $y = $next;
                    $runtime->upload(array_fill(0, 70001, 9.0))->release();
                }
                return [
                    $y->toArray(),
                    $runtime->reduce(Reduction::Sum, $y)->toArray(),
                    $runtime->mapReduce(Reduction::Max, 'Second\\norm', $x, $y)->toArray(),
                    $runtime->scan(Reduction::Sum, $y)->toArray(),
                    $runtime->sort($y)->toArray(),
                    $runtime->filter('Returns\\inBand', $x)->toArray(),
                ];
            };
            self::assertSame($work($runtime), $runtime->batch($work), $precision->name);
            self::assertSame(42, $runtime->batch(static fn (Runtime $inner): int => $inner->batch(static fn (): int => 42)));
        }
        $runtime = $this->runtime();
        $x = $runtime->upload([1.0, 2.0]);
        $zero = $runtime->upload([1.0, 0.0]);
        // The failure surfaces at the download, not at the launch.
        $runtime->batch(function (Runtime $runtime) use ($x, $zero): void {
            $quotient = $runtime->map('Second\\divide', $x, $zero);
            $sum = $runtime->map('First\\add', $quotient, 1.0);
            try {
                $sum->toArray();
                self::fail('Expected a deferred division by zero');
            } catch (KernelExecutionException $error) {
                self::assertSame('Division by zero in CUDA kernel', $error->getMessage());
            }
            // The failure was reported once.
            self::assertSame([1.0, 2.0], $runtime->map('First\\add', $x, 0.0)->toArray());
        });
        // A failure nobody downloads surfaces when the batch ends.
        try {
            $runtime->batch(static fn (Runtime $runtime) => $runtime->map('Second\\divide', $x, $zero));
            self::fail('Expected a division by zero at the end of the batch');
        } catch (KernelExecutionException $error) {
            self::assertSame('Division by zero in CUDA kernel', $error->getMessage());
        }
        // The work's own exception wins, and the runtime launches immediately again.
        try {
            $runtime->batch(static function (Runtime $runtime) use ($x, $zero): never {
                $runtime->map('Second\\divide', $x, $zero);
                throw new \RuntimeException('work failed');
            });
        } catch (\RuntimeException $error) {
            self::assertSame('work failed', $error->getMessage());
        }
        try {
            $runtime->map('Second\\divide', $x, $zero);
            self::fail('Expected an immediate division by zero');
        } catch (KernelExecutionException $error) {
            self::assertSame('Division by zero in CUDA kernel', $error->getMessage());
        }
        $runtime->batch(static function (Runtime $runtime) use ($x, $zero): void {
            $runtime->map('Second\\divide', $x, $zero);
            try {
                $runtime->synchronize();
                self::fail('Expected synchronize() to report the failure');
            } catch (KernelExecutionException) {
            }
        });
    }

    public function testMatricesMatchTheCpuBitForBit(): void
    {
        mt_srand(17);
        foreach ([FloatType::Float64, FloatType::Float32] as $type) {
            $gpu = $this->runtime($type);
            $cpu = new Runtime(new CpuBackend(type: $type));
            // Shapes cover partial tiles, a single row or column, an empty
            // inner dimension and empty results.
            foreach ([[1, 1, 1], [3, 5, 2], [65, 70, 17], [130, 1, 129], [64, 16, 64], [2, 3, 0], [0, 4, 5], [4, 0, 3]] as [$m, $k, $n]) {
                $left = $right = [];
                for ($e = 0; $e < $m * $k; ++$e) {
                    $left[] = mt_rand(-1000, 1000) / 7.0;
                }
                for ($e = 0; $e < $k * $n; ++$e) {
                    $right[] = mt_rand(-1000, 1000) / 3.0;
                }
                [$product, $flipped, $expected, $transposed] = [
                    $gpu->matmul(new Matrix($gpu->upload($left), $m, $k), new Matrix($gpu->upload($right), $k, $n)),
                    $gpu->transpose(new Matrix($gpu->upload($left), $m, $k)),
                    $cpu->matmul(new Matrix($cpu->upload($left), $m, $k), new Matrix($cpu->upload($right), $k, $n)),
                    $cpu->transpose(new Matrix($cpu->upload($left), $m, $k)),
                ];
                self::assertSame([$m, $n], [$product->rows, $product->columns]);
                self::assertSame($expected->buffer->toBinary(), $product->buffer->toBinary(), "{$type->name} {$m}x{$k}x{$n}");
                self::assertSame([$k, $m], [$flipped->rows, $flipped->columns]);
                self::assertSame($transposed->buffer->toBinary(), $flipped->buffer->toBinary());
            }
            $a = $gpu->matrix([[1.0, 2.0], [3.0, 4.0]]);
            self::assertSame([[7.0, 10.0], [15.0, 22.0]], $gpu->matmul($a, $a)->toArray());
            // Special values propagate as in a plain loop; NaN bit patterns may differ.
            $special = $gpu->matrix([[INF, 1.0], [NAN, 0.0]]);
            $show = static fn (array $rows): string => var_export($rows, true);
            self::assertSame(
                $show($cpu->matmul($cpu->matrix([[INF, 1.0], [NAN, 0.0]]), $cpu->matrix([[1.0, 0.0], [2.0, -1.0]]))->toArray()),
                $show($gpu->matmul($special, $gpu->matrix([[1.0, 0.0], [2.0, -1.0]]))->toArray()),
            );
        }
        $runtime = $this->runtime();
        foreach ([IntegerType::UInt8, IntegerType::Int32, IntegerType::UInt64] as $type) {
            $matrix = $runtime->matrix([[1, 2, 3], [4, 5, 6]], $type);
            self::assertSame([[1, 4], [2, 5], [3, 6]], $runtime->transpose($matrix)->toArray());
        }
        $wide = $runtime->matrix([array_map(static fn (int $v): float => (float) $v, range(1, 1000))]);
        self::assertSame(array_map(static fn (int $v): array => [(float) $v], range(1, 1000)), $runtime->transpose($wide)->toArray());
        // Products run in batches and keep their order.
        self::assertSame([[7.0, 10.0], [15.0, 22.0]], $runtime->batch(static function (Runtime $runtime): array {
            $a = $runtime->matrix([[1.0, 2.0], [3.0, 4.0]]);
            $product = $runtime->matmul($a, $a);
            $a->release();
            return $runtime->transpose($runtime->transpose($product))->toArray();
        }));
        try {
            $runtime->matmul($runtime->matrix([[1, 2]], IntegerType::Int64), $runtime->matrix([[1], [2]], IntegerType::Int64));
            self::fail('Expected integer products to fail');
        } catch (BufferException $error) {
            self::assertSame('Matrix products take two float matrices of one type', $error->getMessage());
        }
        $this->expectExceptionMessage('Cannot multiply a 1 x 2 matrix by a 1 x 2 matrix');
        $runtime->matmul($runtime->matrix([[1.0, 2.0]]), $runtime->matrix([[1.0, 2.0]]));
    }

    public function testRowAndColumnParametersMatchTheCpu(): void
    {
        mt_srand(23);
        foreach ([FloatType::Float64, FloatType::Float32] as $type) {
            $gpu = $this->runtime($type);
            $cpu = new Runtime(new CpuBackend(type: $type));
            // 37 x 70 leaves partial blocks; 1 x n and n x 1 are edge shapes.
            foreach ([[37, 70], [1, 300], [300, 1]] as [$rows, $columns]) {
                $values = [];
                for ($e = 0; $e < $rows * $columns; ++$e) {
                    $values[] = mt_rand(-1000, 1000) / 7.0;
                }
                foreach (['Indexes\\scaled', 'Indexes\\lower'] as $kernel) {
                    self::assertSame(
                        $cpu->mapMatrix($kernel, new Matrix($cpu->upload($values), $rows, $columns))->buffer->toBinary(),
                        $gpu->mapMatrix($kernel, new Matrix($gpu->upload($values), $rows, $columns))->buffer->toBinary(),
                        "$kernel {$type->name} {$rows}x{$columns}",
                    );
                }
            }
            $values = array_map(static fn (int $k): float => $k / 3.0, range(0, 70000));
            foreach (['map', 'filter'] as $operation) {
                $kernel = $operation === 'map' ? 'Indexes\\position' : 'Indexes\\evenIndex';
                self::assertSame(
                    $cpu->{$operation}($kernel, $cpu->upload($values))->toBinary(),
                    $gpu->{$operation}($kernel, $gpu->upload($values))->toBinary(),
                );
            }
            $sum = $gpu->mapReduce(Reduction::Max, 'Indexes\\position', $gpu->upload($values))->toArray();
            self::assertSame($cpu->mapReduce(Reduction::Max, 'Indexes\\position', $cpu->upload($values))->toArray(), $sum);
        }
        $runtime = $this->runtime();
        $grid = $runtime->mapMatrix('Indexes\\checker', $runtime->matrix([[0, 0], [0, 0], [0, 0]], IntegerType::Int64));
        self::assertSame([[0, 1], [65536, 65537], [131072, 131073]], $grid->toArray());
        // The constant-time PTX check accepts the public index.
        self::assertSame([7, 6, 5], $runtime->map('Indexes\\masked', $runtime->upload([7, 7, 7], IntegerType::Int64))->toArray());
        $kernel = $runtime->compile('Indexes\\rowOnly');
        self::assertSame([[1.0], [-2.0]], $runtime->mapMatrix($kernel, $runtime->matrix([[1.0], [2.0]]))->toArray());
    }

    public function testBigIntegersMatchTheCpu(): void
    {
        mt_srand(61);
        foreach ([64, 256, 1024] as $bits) {
            $limbs = intdiv($bits, 64);
            /** @return list<int> */
            $random = static function () use ($limbs): array {
                $value = [];
                for ($k = 0; $k < $limbs; ++$k) {
                    $value[] = mt_rand(PHP_INT_MIN, PHP_INT_MAX);
                }
                return $value;
            };
            $modulus = $random();
            $modulus[0] |= 1;
            $modulus[$limbs - 1] |= PHP_INT_MIN;
            $modulus = array_values($modulus);
            $hex = \Photon\Math\Multiword::hex($modulus);
            $below = static function () use ($random, $modulus): string {
                do {
                    $value = $random();
                } while (!\Photon\Math\Multiword::less($value, $modulus));
                return \Photon\Math\Multiword::hex($value);
            };
            $count = $bits === 1024 ? 64 : 500;
            $a = array_map(static fn () => $below(), range(1, $count));
            $b = array_map(static fn () => $below(), range(1, $count));
            $e = array_map(static fn () => \Photon\Math\Multiword::hex($random()), range(1, $count));
            $results = [];
            foreach ([$this->runtime(), new Runtime(new CpuBackend())] as $runtime) {
                $big = new \Photon\Runtime\BigIntegers($runtime, $bits);
                $m = $big->modulus($hex);
                [$x, $y, $z, $single] = [$big->upload($a), $big->upload($b), $big->upload($e), $big->upload([$b[0]])];
                $results[] = [
                    $big->toHex($big->add($x, $y)),
                    $big->toHex($big->sub($x, $y)),
                    $big->toHex($big->mul($x, $y)),
                    $big->toHex($big->mul($single, $y)),
                    $big->toHex($big->modAdd($x, $y, $m)),
                    $big->toHex($big->modSub($x, $y, $m)),
                    $big->toHex($big->modMul($x, $y, $m)),
                    $big->toHex($big->modMul($single, $y, $m)),
                    $big->toHex($big->modMul($single, $single, $m)),
                    $big->toHex($big->modPow($x, $z, $m)),
                    $big->toHex($big->modPow($single, $z, $m)),
                    $big->toHex($big->modPow($x, $big->upload(['0x10001']), $m)),
                ];
            }
            self::assertSame($results[1], $results[0], "$bits bits");
        }
        $big = new \Photon\Runtime\BigIntegers($this->runtime(), 128);
        $m = $big->modulus('340282366920938463463374607431768211297');
        $this->expectExceptionMessage('BigInt operand not below the modulus in CUDA kernel');
        $big->modPow($big->upload([1, '340282366920938463463374607431768211297']), $big->upload([3]), $m);
    }

    public function testRangeTypedKernelsMatchTheWrappingFunctions(): void
    {
        mt_srand(13);
        $columns = [];
        for ($k = 0; $k < 4; ++$k) {
            $column = [];
            for ($i = 0; $i < 3000; ++$i) {
                $column[] = $i < 16 ? [0, 1, 0x7FFFFFFF, 0xFFFFFFFF][$i % 4] : mt_rand(0, 0xFFFFFFFF);
            }
            $columns[] = $column;
        }
        foreach ([IntegerType::UInt32, IntegerType::UInt64] as $type) {
            $cpu = new Runtime(new CpuBackend($type));
            $expected = $cpu->map('Bits\\quarter', ...array_map($cpu->upload(...), array_map(static fn (array $c): array => array_slice($c, 0, 200), $columns)))->toArray();
            $gpu = $this->runtime($type);
            $inputs = array_map($gpu->upload(...), $columns);
            $plain = $gpu->map('Bits\\quarter', ...$inputs)->toArray();
            self::assertSame($gpu->map('Bits\\quarterWrapping', ...$inputs)->toArray(), $plain, $type->name);
            self::assertSame($expected, array_slice($plain, 0, 200), $type->name);
        }
        $gpu = $this->runtime(IntegerType::Int64);
        self::assertSame([8000, -65017000, -281000], $gpu->map('Bits\\affine', $gpu->upload([0, 255, 17]), -1000)->toArray());
        foreach ([[[256], 5], [[3], 1001], [[-1], 0]] as [$values, $k]) {
            try {
                $gpu->map('Bits\\affine', $gpu->upload($values), $k);
                self::fail('Out-of-range argument accepted');
            } catch (KernelExecutionException $error) {
                self::assertSame('Kernel argument outside its declared range in CUDA kernel', $error->getMessage());
            }
        }
    }

    public function testIntegerKernelErrors(): void
    {
        $runtime = $this->runtime(IntegerType::Int64);
        $one = $runtime->upload([1]);
        foreach ([
            ['Bits\\remainder', [$one, 0], 'Modulo by zero in CUDA kernel'],
            ['Bits\\quotient', [$one, 0], 'Division by zero in CUDA kernel'],
            ['Bits\\quotient', [$runtime->upload([PHP_INT_MIN]), -1], 'Division of PHP_INT_MIN by -1 is not an integer in CUDA kernel'],
            ['Bits\\shift', [$one, -1], 'Bit shift by negative number in CUDA kernel'],
            ['Bits\\power', [$one, 1, 0], 'Modulo by zero in CUDA kernel'],
        ] as [$kernel, $arguments, $message]) {
            try {
                $runtime->map($kernel, ...$arguments);
                self::fail("$kernel succeeded");
            } catch (KernelExecutionException $error) {
                self::assertSame($message, $error->getMessage());
            }
        }
        self::assertSame([0], $runtime->map('Bits\\remainder', $runtime->upload([PHP_INT_MIN]), -1)->toArray());
        foreach ([
            fn () => $runtime->map('Bits\\float', $one),
            fn () => $runtime->map('Bits\\shift', $one, 1.0),
            fn () => $this->runtime()->map('Bits\\identity', $this->runtime()->upload([1.0])),
        ] as $call) {
            try {
                $call();
                self::fail('Type mismatch accepted');
            } catch (BufferException) {
                self::addToAssertionCount(1);
            }
        }
    }

    public function testConstantTimeKernelsPassThePtxCheck(): void
    {
        $gpu = $this->runtime(IntegerType::UInt64);
        $cpu = new Runtime(new CpuBackend(IntegerType::UInt64));
        mt_srand(9);
        $a = $b = [];
        for ($i = 0; $i < 300; ++$i) {
            $a[] = mt_rand(PHP_INT_MIN, PHP_INT_MAX);
            $b[] = $i % 5 === 0 ? $a[$i] : mt_rand(PHP_INT_MIN, PHP_INT_MAX);
        }
        foreach (['chacha' => [$a, $b], 'choose' => [$a, $b], 'exponent' => [array_slice($a, 0, 50), array_slice($b, 0, 50)]] as $kernel => $columns) {
            $extra = $kernel === 'exponent' ? [-4294967295] : [];
            self::assertSame(
                $cpu->map("Secret\\$kernel", ...array_map($cpu->upload(...), $columns), ...$extra)->toArray(),
                $gpu->map("Secret\\$kernel", ...array_map($gpu->upload(...), $columns), ...$extra)->toArray(),
                $kernel,
            );
        }
        // The same kernel with a secret modulus fails the source check.
        $bridge = new NativeBridge(type: IntegerType::UInt64);
        $ptx = $bridge->compile((new Compiler())->compile('Secret\\exponent'), layout: 'bbs')->ptx;
        self::assertSame([], ConstantTimePtx::violations($ptx, [true, true, false], 'bbs'));
        self::assertNotSame([], ConstantTimePtx::violations($ptx, [true, true, true], 'bbs'));
        // An ordinary kernel that skips work for a matching key branches on it in PTX.
        $ptx = $bridge->compile((new Compiler())->compile('Secret\\branchy'))->ptx;
        self::assertStringContainsString('branch on a secret predicate', implode("\n", ConstantTimePtx::violations($ptx, [true, false])));
        self::assertSame([], ConstantTimePtx::violations($ptx, [false, false]));
        $floats = $this->runtime();
        self::assertSame([1.0, 0.0], $floats->map('Secret\\positive', $floats->upload([2.0, -2.0]))->toArray());
        $this->expectException(CompilationException::class);
        $this->expectExceptionMessage('Constant-time kernels run only as maps');
        $floats->filter('Secret\\positive', $floats->upload([2.0, -2.0]));
    }

    public function testEmptyIntegerMapsCannotBypassTypeChecks(): void
    {
        $runtime = $this->runtime(IntegerType::Int32);
        $empty = $runtime->allocate(0);
        $this->expectException(BufferException::class);
        $runtime->map('Second\add', $empty, $empty);
    }

    public function testFloat32RoundsIntermediateResults(): void
    {
        $runtime = $this->runtime(FloatType::Float32);
        $x = $runtime->upload([16777216.0]);
        $one = $runtime->upload([1.0]);
        $result = $runtime->map('Second\add', $x, $one);
        self::assertSame([16777216.0], $result->toArray());
        $this->expectException(KernelExecutionException::class);
        $runtime->map('Second\divide', $x, $runtime->allocate(1));
    }

    public function testFloat32Maps(): void
    {
        $double = $this->runtime();
        $runtime = $this->runtime(FloatType::Float32);
        $x = $runtime->upload([3.0, 5.0, 8.0]);
        $y = $runtime->uploadBinary(pack('g*', 4.0, 12.0, 15.0));
        $norm = $runtime->compile('Second\norm');
        $out = $runtime->map($norm, $x, $y);
        self::assertSame(FloatType::Float32, $out->type);
        self::assertSame(12, $out->sizeInBytes());
        self::assertSame([5.0, 13.0, 17.0], $out->toArray());
        self::assertSame($out->toBinary(), $runtime->map('Second\add', $out, $runtime->allocate(3))->toBinary());
        $empty = $runtime->allocate(0);
        self::assertSame(FloatType::Float32, $runtime->map($norm, $empty, $empty)->type);
        $this->expectException(BufferException::class);
        $runtime->map($norm, $x, $double->allocate(3));
    }

    public function testBinaryDownloadsReturnIndependentSnapshots(): void
    {
        $runtime = $this->runtime();
        $original = pack('e*', 1.0, -0.0, 3.0);
        $buffer = $runtime->uploadBinary($original);
        $snapshot = $buffer->toBinary();
        foreach ([3, 1, 0, 1024, 1048576, 1048577, 2] as $length) {
            $payload = str_repeat(pack('e', -2.5), $length);
            self::assertSame($payload, $runtime->uploadBinary($payload)->toBinary());
            self::assertSame($original, $snapshot);
        }
        self::assertSame($original, $buffer->toBinary());
    }

    public function testPrecisionComparison(): void
    {
        $this->runtime();
        $json = (new Application())->run([
            'benchmark', '--compare-precision', '--case=norm', '--size=1000', '--repeat=3',
        ]);
        /** @var array{results: array{norm: array<int, array<string, array{payload_bytes: int}>>}} $report */
        $report = json_decode($json, true, flags: JSON_THROW_ON_ERROR);
        $rows = $report['results']['norm'][1000];
        self::assertSame(24000, $rows['photon']['payload_bytes']);
        self::assertSame(12000, $rows['photon_f32']['payload_bytes']);
    }

    public function testBenchmarkCompilationAndTiming(): void
    {
        $this->runtime();
        self::assertGreaterThan(0, (new NativeBridge(0))->freeMemory());
        $name = 'Photon\Benchmarks\norm';
        $phases = (new \Photon\Benchmark\Compilation())->measure($name, 3)->summary();
        foreach (['parse', 'analysis', 'ir', 'codegen', 'nvrtc', 'module', 'cold', 'warm', 'disk'] as $key) {
            self::assertGreaterThan(0, $phases[$key]['median']);
        }
        $stats = (new \Photon\Benchmark\Execution())->measure($name, 10000, 3)->summary();
        foreach (['upload', 'resident', 'download', 'total', 'kernel'] as $key) {
            self::assertGreaterThanOrEqual(0, $stats[$key]['median']);
        }
    }

    public function testDoctorRunsCudaProbe(): void
    {
        $this->runtime();
        $report = (new Application())->run(['doctor']);
        self::assertStringContainsString('CUDA kernel passed', $report);
    }

    public function testModuleCacheIsContextLocal(): void
    {
        $this->runtime();
        $first = new NativeBridge(0);
        $second = new NativeBridge(0);
        $kernel = new KernelDefinition('Second\norm');
        $module = $first->load($kernel);
        self::assertSame($module, $first->load($kernel));
        self::assertNotSame($module, $second->load($kernel));
    }

    public function testDeviceInfoAcrossBridgeLifetimes(): void
    {
        $runtime = $this->runtime();
        $device = $runtime->getDeviceInfo();
        unset($runtime);
        for ($i = 0; $i < 32; ++$i) {
            gc_collect_cycles();
            self::assertEquals($device, (new NativeBridge())->info(0));
        }
    }

    public function testDeviceAndBinaryTransfers(): void
    {
        $runtime = $this->runtime();
        $info = $runtime->getDeviceInfo();
        self::assertSame('cuda', $info->backend);
        self::assertSame(0, $info->ordinal);
        self::assertNotSame('', $info->name);
        self::assertNotNull($info->computeCapability);
        self::assertGreaterThan(0, $info->memoryBytes);
        $bytes = pack('e*', -0.0, INF, -INF, NAN, 1.0e-300);
        $buffer = $runtime->uploadBinary($bytes);
        $runtime->synchronize();
        self::assertSame($bytes, $buffer->toBinary());
        self::assertSame([0.0, 0.0, 0.0], $runtime->allocate(3)->toArray());
    }

    public function testCompiledModuleReuseAndRelease(): void
    {
        $runtime = $this->runtime();
        $kernel = $runtime->compile('First\subtract');
        $x = $runtime->uploadBinary(pack('e*', 2.5, -4.0));
        $y = $runtime->upload([1.5, 2.0]);
        $first = $runtime->map($kernel, $x, $y);
        $second = $runtime->map($kernel, $first, $y);
        $kernel->release();
        $kernel->release();
        self::assertSame([1.0, -6.0], $first->toArray());
        self::assertSame([-0.5, -8.0], $second->toArray());
        $this->expectException(KernelExecutionException::class);
        $runtime->map($kernel, $x, $y);
    }

    public function testCompiledKernelRejectsOtherContext(): void
    {
        $runtime = $this->runtime();
        $other = $this->runtime();
        $kernel = $runtime->compile('First\single');
        $this->expectException(KernelExecutionException::class);
        $other->map($kernel, $other->allocate(1));
    }

    public function testMixedBackendsRejected(): void
    {
        $gpu = $this->runtime();
        $cpu = new Runtime(new CpuBackend());
        $this->expectException(BufferException::class);
        $gpu->map('First\add', $gpu->allocate(1), $cpu->allocate(1));
    }

    public function testDeviceBufferOutlivesRuntime(): void
    {
        $buffer = $this->runtime()->upload([12.5]);
        self::assertSame([12.5], $buffer->toArray());
        $buffer->release();
        $this->expectException(BufferException::class);
        $buffer->toBinary();
    }

    /** @return iterable<string, array{string, list<list<float>>}> */
    public static function comparisons(): iterable
    {
        yield 'boundaries' => ['Second\math', [[-1.0, 0.0, 1.0e-300, 700.0, 710.0]]];
        yield 'products' => ['Photon\Benchmarks\multiply', [[-1.0e308, 1.0e-300, 0.0], [2.0, -1.0e-10, INF]]];
        yield 'norm' => ['Second\norm', [[3.0, -5.0, 1.0e-100, 1.0e100], [4.0, 12.0, 1.0e-100, 1.0e100]]];
        yield 'math' => ['Second\math', [[0.25, 1.0, 1.25, 2.5]]];
        yield 'guarded' => ['Second\guarded', [[3.0, 1.5, -4.0], [-0.0, 0.25, 2.0]]];
        yield 'loop' => ['Second\iterate', [[1.25, -2.0], [2.0, 3.5], [-1.0, 0.25]]];
        yield 'non-finite' => ['First\single', [[NAN, INF, -INF]]];
    }

    /** @param list<list<float>> $columns */
    #[DataProvider('comparisons')]
    public function testExplicitCpuAndGpuAgree(string $function, array $columns): void
    {
        $gpu = $this->runtime();
        $cpu = new Runtime(new CpuBackend());
        $expected = $cpu->map($function, ...array_map($cpu->upload(...), $columns))->toArray();
        $actual = $gpu->map($function, ...array_map($gpu->upload(...), $columns))->toArray();
        self::assertCount(count($expected), $actual);
        foreach ($expected as $i => $value) {
            if (is_nan($value)) {
                self::assertNan($actual[$i]);
            } elseif (is_infinite($value)) {
                self::assertSame($value, $actual[$i]);
            } else {
                self::assertTrue(is_finite($actual[$i]));
                self::assertEqualsWithDelta($value, $actual[$i], 1e-9 + 1e-9 * abs($value));
            }
        }
    }

    /** @return iterable<string, array{string, int, bool}> */
    public static function mathFunctions(): iterable
    {
        yield 'inverse' => ['Second\inverse', 2, false];
        yield 'hyperbolic' => ['Second\hyperbolic', 1, false];
        yield 'exponents' => ['Second\exponents', 1, false];
        yield 'length' => ['Second\length', 2, false];
        yield 'nearest' => ['Second\nearest', 1, true];
        yield 'remainder' => ['Second\remainder', 2, true];
        yield 'ratio' => ['Second\ratio', 2, true];
        yield 'angles' => ['Second\angles', 1, true];
        yield 'smallest' => ['Second\smallest', 3, true];
        yield 'largest' => ['Second\largest', 2, true];
        yield 'integers' => ['Second\integers', 1, true];
        yield 'special' => ['Predicate\special', 1, true];
        yield 'finite' => ['Predicate\finite', 1, true];
    }

    /**
     * Exact functions must match PHP bit for bit, signed zeros included. NaN
     * payloads may differ.
     */
    #[DataProvider('mathFunctions')]
    public function testMathFunctionsMatchPhp(string $function, int $arity, bool $exact): void
    {
        $values = [-2.5, -1.5, -1.0, -0.5, -0.0, 0.0, 0.25, 0.49999999999999994, 0.5, 1.0, 1.5, 2.5, 3.0,
            -7.0, 4503599627370497.0, 1.0e-310, 1.0e300, NAN, INF, -INF];
        $columns = [];
        foreach (range(0, $arity - 1) as $shift) {
            $column = [];
            foreach ($values as $i => $_) {
                foreach ($values as $j => $__) {
                    $column[] = $values[$shift === 0 ? $i : ($shift === 1 ? $j : ($i + $j) % count($values))];
                }
            }
            $columns[] = $column;
        }
        $gpu = $this->runtime();
        $cpu = new Runtime(new CpuBackend());
        $expected = $cpu->map($function, ...array_map($cpu->upload(...), $columns))->toArray();
        $actual = $gpu->map($function, ...array_map($gpu->upload(...), $columns))->toArray();
        self::assertCount(count($expected), $actual);
        foreach ($expected as $i => $value) {
            $inputs = implode(', ', array_map(fn (array $column): string => var_export($column[$i], true), $columns));
            if (is_nan($value)) {
                self::assertNan($actual[$i], "$function($inputs)");
            } elseif ($exact || is_infinite($value) || $value === 0.0) {
                self::assertSame(bin2hex(pack('E', $value)), bin2hex(pack('E', $actual[$i])), "$function($inputs)");
            } else {
                // Terms near pi may cancel, so allow a few units in the last place of pi.
                self::assertEqualsWithDelta($value, $actual[$i], 2.0e-15 + 4.0e-16 * abs($value), "$function($inputs)");
            }
        }
    }

    public function testSinglePrecisionMathFunctions(): void
    {
        $runtime = $this->runtime(FloatType::Float32);
        $x = $runtime->upload([-2.5, -0.0, 0.5, NAN, INF]);
        self::assertSame([-3.0, -0.0, 1.0], array_slice($runtime->map('Second\nearest', $x)->toArray(), 0, 3));
        self::assertSame([0.0, 0.0, 0.0, 1.0, 1.0], $runtime->map('Predicate\special', $x)->toArray());
        // NaN and signed zeros follow this process: Xdebug changes PHP's two-argument max().
        $largest = $runtime->map('Second\largest', $x, 0.0)->toArray();
        $expected = array_map(fn (float $v): float => max($v, 0.0), [-2.5, -0.0, 0.5, NAN, INF]);
        self::assertCount(count($expected), $largest);
        foreach ($expected as $i => $value) {
            if (is_nan($value)) {
                self::assertNan($largest[$i]);
            } else {
                self::assertSame(bin2hex(pack('g', $value)), bin2hex(pack('g', $largest[$i])));
            }
        }
        self::assertSame([-2.5, 0.5], $runtime->filter('Predicate\finite', $runtime->upload([-2.5, NAN, 0.5]))->toArray());
        $inverse = $runtime->map('Second\inverse', $runtime->upload([0.5]), 1.0)->toArray()[0];
        self::assertEqualsWithDelta(asin(0.5) + acos(0.5) + atan(0.5) + atan2(0.5, 1.0), $inverse, 1.0e-6);
    }

    public function testForeignContextRejected(): void
    {
        $runtime = $this->runtime();
        $other = $this->runtime();
        $a = $runtime->upload([1.0]);
        $b = $other->upload([2.0]);
        $this->expectExceptionMessage('Incompatible input buffers');
        $runtime->map('First\add', $a, $b);
    }

    public function testLengthMismatch(): void
    {
        $runtime = $this->runtime();
        $this->expectExceptionMessage('Input lengths differ');
        $runtime->map('First\add', $runtime->upload([]), $runtime->upload([1.0]));
    }

    public function testMissingInput(): void
    {
        $runtime = $this->runtime();
        $this->expectExceptionMessage('Expected 2 input buffers');
        $runtime->map('First\add', $runtime->upload([]));
    }

    public function testEuclideanNorm(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([3.0, 5.0, 8.0]);
        $y = $runtime->upload([4.0, 12.0, 15.0]);
        self::assertSame([5.0, 13.0, 17.0], $runtime->map('Second\norm', $x, $y)->toArray());
    }

    public function testUnaryKernelAcrossBlockBoundary(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload(array_fill(0, 257, -1.5));
        self::assertSame(array_fill(0, 257, -3.0), $runtime->map('First\single', $x)->toArray());
    }

    public function testMathFunctions(): void
    {
        $runtime = $this->runtime();
        $result = $runtime->map('Second\math', $runtime->upload([1.0]));
        // At x = 1 the expression reduces to 5 + sin(1) + cos(1) + tan(1) + e.
        self::assertEqualsWithDelta(10.657462844, $result->toArray()[0], 1e-9);
    }

    public function testDescendingLoopAndFinalCounter(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([1.0, 5.0]);
        $y = $runtime->upload([3.0, -2.0]);
        $z = $runtime->upload([4.0, 1.0]);
        self::assertSame([-1.0, -1.0], $runtime->map('Second\iterate', $x, $y, $z)->toArray());
    }

    public function testShortCircuitSkipsUnsafeDivision(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([2.0, 4.0, -3.0, 0.0]);
        $y = $runtime->upload([-0.0, 2.0, 1.0, 1.0]);
        self::assertSame([0.0, 2.0, -1.0, 0.0], $runtime->map('Second\guarded', $x, $y)->toArray());
    }

    public function testFailedMapLeavesInputsUsable(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([2.0, 3.0]);
        $y = $runtime->upload([1.0, 0.0]);
        try {
            $runtime->map('Second\divide', $x, $y);
            self::fail('Expected a device division error');
        } catch (KernelExecutionException $error) {
            self::assertStringContainsString('Division by zero', $error->getMessage());
        }
        self::assertSame([0.5, 0.0], $runtime->map('Second\divide', $y, $x)->toArray());
    }

    public function testAdditionOnDevice(): void
    {
        $runtime = $this->runtime();
        $a = $runtime->upload([1.5, -4.0, 0.0]);
        $b = $runtime->upload([2.25, 1.0, -0.5]);
        $sum = $runtime->map('First\add', $a, $b);
        self::assertSame(24, $sum->sizeInBytes());
        self::assertSame([6.0, -2.0, -1.0], $runtime->map('First\add', $sum, $b)->toArray());
        self::assertSame([3.75, -3.0, -0.5], $sum->toArray());
        self::assertSame([1.5, -4.0, 0.0], $a->toArray());
        $empty = $runtime->upload([]);
        self::assertSame([], $runtime->map('First\add', $empty, $empty)->toArray());
        $sum->release();
        $sum->release();
        $this->expectException(PhotonException::class);
        $sum->toArray();
    }
}
