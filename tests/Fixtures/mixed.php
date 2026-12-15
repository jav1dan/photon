<?php

declare(strict_types=1);

namespace Mixed;

use Photon\Attributes\Kernel;
use Photon\Attributes\Output;
use Photon\Attributes\UInt8;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

/** Scale 8-bit samples by per-element float gains. */
#[Kernel]
function scale(int $sample, float $gain): float
{
    return $sample * $gain - 0.5;
}

/** Integer result from float and integer inputs. */
#[Kernel]
function bucket(float $x, #[UInt8] int $level, int $offset): int
{
    $k = $offset;
    if ($x > 0.5) {
        $k = ($level << 4) + ($offset & 0xFFFF);
    }
    return $k;
}

#[Kernel]
function above(float $x, int $percent): bool
{
    return $x > $percent * 0.01;
}

/** Store a float computation as bytes on any backend. */
#[Kernel, Output(IntegerType::UInt8)]
function brightness(float $r, float $g, float $b): int
{
    $y = 0.299 * $r + 0.587 * $g + 0.114 * $b;
    $level = 0;
    for ($i = 1; $i < 256; ++$i) {
        if ($i <= $y * 255.0) {
            $level = $i;
        }
    }
    return $level;
}

#[Kernel, Output(FloatType::Float32)]
function half(float $x): float
{
    return $x / 2.0;
}

/** Int and float comparisons, as PHP converts the int to a float. */
#[Kernel, Output(IntegerType::UInt8)]
function compare(int $n, float $x): int
{
    $bits = 0;
    if ($n == $x) {
        $bits |= 1;
    }
    if ($n != $x) {
        $bits |= 2;
    }
    if ($n < $x) {
        $bits |= 4;
    }
    if ($x <= $n) {
        $bits |= 8;
    }
    if ($n > $x) {
        $bits |= 16;
    }
    if ($x >= $n) {
        $bits |= 32;
    }
    return $bits;
}

#[Kernel]
function odd(int $x): bool
{
    return ($x & 1) === 1;
}

#[Kernel]
function lowBits(int $x, int $mask): int
{
    return $x & $mask;
}

#[Kernel]
function toFloat(int $x): float
{
    return ($x & 0xFF) - 100.5;
}
