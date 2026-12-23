<?php

declare(strict_types=1);

use Photon\Backend\Cpu\CpuBackend;
use Photon\Backend\Cpu\Interpreter;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Runtime\Reduction;
use Photon\Runtime\Runtime;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';
require_once __DIR__ . '/../Fixtures/integers.php';
require_once __DIR__ . '/../Fixtures/mixed.php';

final class InterpreterTest extends TestCase
{
    public function testIntsRoundToFloat32Once(): void
    {
        // Through a double, 2^60 + 2^36 + 1 first rounds to a tie and then to 2^60.
        self::assertSame(2.0 ** 60, Interpreter::single((float) (2 ** 60 + 2 ** 36 + 1)));
        self::assertSame(2.0 ** 60 + 2.0 ** 37, Interpreter::fromInt(2 ** 60 + 2 ** 36 + 1));
        self::assertSame(-(2.0 ** 60 + 2.0 ** 37), Interpreter::fromInt(-(2 ** 60 + 2 ** 36 + 1)));
        // An exact tie rounds to the even significand.
        self::assertSame(2.0 ** 60, Interpreter::fromInt(2 ** 60 + 2 ** 36));
        self::assertSame(2.0 ** 63, Interpreter::fromInt(PHP_INT_MAX));
        self::assertSame(-(2.0 ** 63), Interpreter::fromInt(PHP_INT_MIN));
        self::assertSame(16777216.0, Interpreter::fromInt(16777217));
    }

    public function testFloat32BackendRoundsEveryOperation(): void
    {
        $runtime = new Runtime(new CpuBackend(FloatType::Float32));
        $x = $runtime->upload([0.1, 1e30, 3.0]);
        $y = $runtime->upload([0.2, 1e10, 7.0]);
        self::assertSame(FloatType::Float32, $x->type);
        $sum = $runtime->map('Second\add', $x, $y);
        self::assertSame(FloatType::Float32, $sum->type);
        $single = Interpreter::single(...);
        self::assertSame(
            [$single($single(0.1) + $single(0.2)), $single($single(1e30) + $single(1e10)), 10.0],
            $sum->toArray(),
        );
        // A Float64 PHP computation would give 1e40; Float32 overflows to infinity.
        self::assertSame([INF], $runtime->map('Photon\Benchmarks\multiply', $runtime->upload([1e30]), 1e10)->toArray());
        // Int parameters keep PHP integer semantics.
        $words = $runtime->upload([0x12345678], IntegerType::UInt32);
        self::assertSame([\Bits\mix(0x12345678, 3)], $runtime->map('Bits\mix', $words, 3)->toArray());
        self::assertSame([41], $runtime->map('Mixed\compare', $runtime->upload([2 ** 60 + 2 ** 36 + 1], IntegerType::Int64), 2.0 ** 60 + 2.0 ** 37)->toArray());
        $this->expectException(KernelExecutionException::class);
        $this->expectExceptionMessage('Division by zero');
        $runtime->map('Second\divide', $x, $runtime->upload([1.0, 0.0, 1.0]));
    }

    public function testMinAndMaxMatchPhpForNanAndSignedZeros(): void
    {
        $x = [-2.5, NAN, 0.0, -0.0, 1.0];
        $y = [NAN, -2.5, -0.0, 0.0, 2.0];
        $bits = static fn (array $values): array => array_map(
            static fn (mixed $v): string => is_float($v) && is_nan($v) ? 'nan' : var_export($v, true),
            $values,
        );
        foreach ([FloatType::Float32, FloatType::Float64] as $type) {
            $runtime = new Runtime(new CpuBackend($type));
            $a = $runtime->upload($x);
            $b = $runtime->upload($y);
            self::assertSame($bits(array_map(\Second\largest(...), $x, $y)), $bits($runtime->map('Second\largest', $a, $b)->toArray()));
            self::assertSame(
                $bits(array_map(\Second\smallest(...), $x, $y, $x)),
                $bits($runtime->map('Second\smallest', $a, $b, $a)->toArray()),
            );
        }
    }

    public function testFloat32SumsRoundInTheCudaOrder(): void
    {
        $runtime = new Runtime(new CpuBackend(FloatType::Float32));
        $values = [];
        for ($i = 0; $i < 5000; ++$i) {
            $values[] = 1.0 + $i * 1e-7;
        }
        $sum = $runtime->reduce(Reduction::Sum, $runtime->upload($values))->toArray()[0];
        self::assertSame(Interpreter::single($sum), $sum);
        self::assertNotSame(array_sum(FloatType::Float32->decode(FloatType::Float32->encode($values))), $sum);
        self::assertSame(
            $runtime->reduce(Reduction::Sum, $runtime->map('Second\add', $runtime->upload($values), 0.5))->toArray(),
            $runtime->mapReduce(Reduction::Sum, 'Second\add', $runtime->upload($values), 0.5)->toArray(),
        );
    }
}
