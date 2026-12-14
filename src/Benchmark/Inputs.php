<?php

declare(strict_types=1);

namespace Photon\Benchmark;

use Photon\Exception\PhotonException;
use Photon\Memory\Float64;

final readonly class Inputs
{
    public string $x;
    public string $y;

    public function __construct(public int $size)
    {
        if ($size <= 0 || $size % 250 !== 0) {
            throw new PhotonException('Expected full input periods');
        }
        $x = $y = '';
        for ($i = 0; $i < 250; ++$i) {
            $x .= pack('e', ($i - 125) / 64.0);
            $y .= pack('e', ($i + 1) / 128.0);
        }
        $this->x = str_repeat($x, intdiv($size, 250));
        $this->y = str_repeat($y, intdiv($size, 250));
    }

    /** @param callable(float, float): float $function */
    public function validate(string $output, callable $function): void
    {
        if (strlen($output) !== 8 * $this->size) {
            throw new PhotonException('Unexpected output length');
        }
        $period = substr($output, 0, 2000);
        foreach (Float64::decode($period) as $i => $actual) {
            $expected = $function(($i - 125) / 64.0, ($i + 1) / 128.0);
            if (!is_finite($actual) || abs($expected - $actual) > 1e-9 + 1e-9 * abs($expected)) {
                throw new PhotonException("Incorrect benchmark result at $i");
            }
        }
        $block = str_repeat($period, 256);
        for ($i = 0; $i < strlen($output); $i += strlen($block)) {
            $length = min(strlen($block), strlen($output) - $i);
            if (substr_compare($output, $block, $i, $length) !== 0) {
                throw new PhotonException("Incorrect benchmark block at byte $i");
            }
        }
    }
}
