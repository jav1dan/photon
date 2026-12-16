<?php

declare(strict_types=1);

namespace Returns;

use Photon\Attributes\ConstantTime;
use Photon\Attributes\Kernel;
use Photon\Attributes\NotSecret;
use Photon\Attributes\UInt32;

#[Kernel]
function clamp01(float $x): float
{
    if ($x < 0.0) {
        return 0.0;
    }
    if ($x > 1.0) {
        return 1.0;
    }
    return $x;
}

#[Kernel]
function smoothstep(float $edge0, float $edge1, float $x): float
{
    $t = ($x - $edge0) / ($edge1 - $edge0);
    $t = $t < 0.0 ? 0.0 : ($t > 1.0 ? 1.0 : $t);
    return $t * $t * (3.0 - 2.0 * $t);
}

/** The ternary evaluates only the selected operand, so a zero divisor is never used. */
#[Kernel]
function safeRatio(float $a, float $b): float
{
    return $b == 0.0 ? 0.0 : $a / $b;
}

/** The first of ten Collatz steps that reaches 1, or -1. */
#[Kernel]
function firstOne(#[UInt32] int $n): int
{
    for ($i = 0; $i < 10; ++$i) {
        if ($n === 1) {
            return $i;
        }
        $n = ($n & 1) === 0 ? $n >> 1 : (3 * $n + 1) & 0xFFFFFFFF;
    }
    return -1;
}

/** Guard clauses narrow the range of $x, so $x * $x provably stays an int. */
#[Kernel]
function guardedSquare(int $x): int
{
    if ($x < -3037000499 || $x > 3037000499) {
        return -1;
    }
    return $x * $x;
}

#[Kernel]
function sign(float $x): float
{
    if ($x > 0.0) {
        return 1.0;
    } elseif ($x < 0.0) {
        return -1.0;
    } else {
        return 0.0;
    }
}

#[Kernel]
function inBand(float $x): bool
{
    if (is_nan($x)) {
        return false;
    }
    return $x > 0.25 ? $x < 0.75 : false;
}

#[Kernel, ConstantTime]
function mixed(int $secret, #[NotSecret] int $rounds): int
{
    if ($rounds === 0) {
        return $secret;
    }
    return $rounds > 4 ? $secret ^ 0x5A : \Photon\u64\rotl($secret, 3);
}
