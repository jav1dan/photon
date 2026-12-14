<?php

declare(strict_types=1);

namespace Photon\Benchmarks;

use Photon\Attributes\Kernel;

#[Kernel]
function add(float $x, float $y): float
{
    return $x + $y;
}

#[Kernel]
function multiply(float $x, float $y): float
{
    return $x * $y;
}

#[Kernel]
function norm(float $x, float $y): float
{
    return sqrt($x * $x + $y * $y);
}

#[Kernel]
function polynomial(float $x, float $y): float
{
    return (($x + 2.0) * $x - 3.0) * $x + $y;
}

#[Kernel]
function trig(float $x, float $y): float
{
    return sin($x) + cos($y);
}

#[Kernel]
function iterate(float $x, float $y): float
{
    $value = $x;
    for ($i = 0; $i < 32; $i++) {
        $value = sqrt($value * $value + $y);
    }
    return $value;
}
