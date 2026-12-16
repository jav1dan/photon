<?php

declare(strict_types=1);

namespace Casts;

use Photon\Attributes\Kernel;
use Photon\Attributes\Output;
use Photon\Attributes\UInt8;
use Photon\Memory\IntegerType;

/** (int) truncates toward zero, maps NaN and infinities to 0 and wraps large floats. */
#[Kernel, Output(IntegerType::Int64)]
function truncate(float $x): int
{
    return (int) $x;
}

#[Kernel]
function truthy(float $x): float
{
    return (float) (bool) $x + 2.0 * (float) ($x > 1.0);
}

#[Kernel]
function bucket(float $x, int $buckets): float
{
    $k = (int) ($x * $buckets);
    if ($k < 0) {
        $k = 0;
    }
    return (float) $k / $buckets;
}

#[Kernel, Output(IntegerType::Int64)]
function flags(int $x): int
{
    return (int) (bool) $x + 2 * (int) ($x > 10) + 4 * (int) (bool) ($x & 4);
}

/** Count the pairs $i, $j below 40 with $i * $j <= $n and $i + $j >= $k, by nested loops. */
#[Kernel, Output(IntegerType::Int64)]
function pairs(#[UInt8] int $n, #[UInt8] int $k): int
{
    $count = 0;
    for ($i = 0; $i < 40; ++$i) {
        for ($j = 0; $j < 40; ++$j) {
            $count += (int) ($i * $j <= $n && $i + $j >= $k);
        }
    }
    return $count;
}

/** A float polynomial evaluated with nested loops. */
#[Kernel]
function grid(float $x): float
{
    $sum = 0.0;
    for ($i = 0; $i < 8; ++$i) {
        for ($j = 0; $j < 8; ++$j) {
            $sum += $x * $i - $j * 0.5;
        }
    }
    return $sum;
}
