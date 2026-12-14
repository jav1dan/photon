<?php

declare(strict_types=1);

use Photon\Benchmark\Inputs;
use Photon\Benchmark\Reference;
use Photon\Benchmark\Statistics;
use Photon\CLI\Application;
use Photon\Compiler\Frontend;
use Photon\Compiler\Lowering\Compiler;
use Photon\Compiler\Timings;
use Photon\Exception\PhotonException;
use Photon\Memory\FloatType;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../../benchmarks/kernels.php';

final class BenchmarkTest extends TestCase
{
    public function testSinglePrecisionPeriods(): void
    {
        $inputs = new Inputs(1000, FloatType::Float32);
        self::assertSame(4000, strlen($inputs->x));
        self::assertSame(4000, strlen($inputs->y));
        $identity = static fn (float $x, float $y): float => $x;
        $inputs->validate($inputs->x, $identity);
        $this->expectException(PhotonException::class);
        $inputs->validate(substr_replace($inputs->x, pack('g', NAN), -4), $identity);
    }

    public function testPrecisionComparisonRequiresCuda(): void
    {
        $this->expectException(PhotonException::class);
        $this->expectExceptionMessage('requires CUDA');
        (new Application())->run(['benchmark', '--compare-precision', '--cpu']);
    }

    public function testMedianAndNearestRank(): void
    {
        $stats = new Statistics();
        foreach (range(20, 1) as $value) {
            $stats->record(['total' => $value]);
        }
        self::assertSame(['median' => 10.5, 'p95' => 19.0], $stats->summary()['total']);
        $this->expectException(PhotonException::class);
        $stats->record(['total' => NAN]);
    }

    public function testValidationCatchesCorruptionBeyondFirstBlock(): void
    {
        $data = new Inputs(100000);
        $identity = static fn (float $x, float $y): float => $x;
        $data->validate($data->x, $identity);
        $this->expectException(PhotonException::class);
        $data->validate(substr_replace($data->x, pack('e', NAN), -8), $identity);
    }

    public function testRejectsBadFirstPeriod(): void
    {
        $data = new Inputs(1000);
        $this->expectException(PhotonException::class);
        $data->validate($data->x, 'Photon\Benchmarks\add');
    }

    public function testWorkerAndFrontend(): void
    {
        $trace = new Timings();
        $compiler = new Compiler(new Frontend(timings: $trace));
        foreach (['add', 'multiply', 'norm', 'polynomial', 'trig', 'iterate'] as $name) {
            $ir = $compiler->compile('Photon\\Benchmarks\\' . $name);
            self::assertCount(2, $ir->parameters);
            self::assertSame(['parse', 'analysis'], array_keys($trace->take()));
        }
        $summary = (new Reference())->measure('php', 'norm', 10000, 3)->summary();
        self::assertGreaterThan(0, $summary['total']['median']);
        self::assertGreaterThan(0, $summary['peak_bytes']['median']);
    }

    public function testInvalidArguments(): void
    {
        foreach (['--size=0', '--repeat=1', '--case=unknown', '--size=1000000000'] as $option) {
            try {
                (new Application())->run(['benchmark', $option]);
                self::fail('Expected rejection');
            } catch (PhotonException $error) {
                self::assertStringContainsString($option, $error->getMessage());
            }
        }
    }
}
