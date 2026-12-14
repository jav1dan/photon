<?php

declare(strict_types=1);

use Photon\CLI\Application;
use PHPUnit\Framework\TestCase;

final class BenchmarkReportTest extends TestCase
{
    public function testCpuOnlyReport(): void
    {
        if (!is_executable(__DIR__ . '/../../build/photon_reference')) {
            self::markTestSkipped('Build the optional benchmark target with -DPHOTON_BENCHMARKS=ON');
        }
        $report = (new Application())->run(['benchmark', '--cpu', '--case=norm', '--size=1000', '--repeat=3']);
        self::assertJson($report);
        self::assertStringContainsString('"device": null', $report);
        foreach (['php', 'jit', 'cpp', 'parallel'] as $mode) {
            self::assertStringContainsString('"' . $mode . '": {', $report);
        }
        self::assertSame(4, substr_count($report, '"elements_per_second"'));
        self::assertStringNotContainsString('"kernel"', $report);
        self::assertStringNotContainsString('"photon"', $report);
    }
}
