<?php

declare(strict_types=1);

namespace Calls;

use Photon\Attributes\ConstantTime;
use Photon\Attributes\Kernel;
use Photon\Attributes\NotSecret;
use Photon\Attributes\UInt32;

use function Geometry\clamp;
use function Geometry\lerp;

function smoothstep(float $edge0, float $edge1, float $x): float
{
    $t = clamp(($x - $edge0) / ($edge1 - $edge0), 0.0, 1.0);
    return $t * $t * (3.0 - 2.0 * $t);
}

#[Kernel]
function fade(float $x, float $from, float $to): float
{
    return lerp($from, $to, smoothstep(0.0, 1.0, $x));
}

#[Kernel]
function distance(float $x, float $y): float
{
    return \Geometry\length($x - 1, $y + 2);
}

/** A kernel may call another kernel. */
#[Kernel]
function distanceSquared(float $x, float $y): float
{
    $d = distance($x, $y);
    return $d * $d;
}

function step(int $n): int
{
    if (($n & 1) === 0) {
        return $n >> 1;
    }
    return (3 * $n + 1) & 0xFFFFFFFF;
}

function bits(int $n): int
{
    return ($n << 3) >> 3;
}

/** Ranges flow into called functions: $n stays a UInt32, so 3 * $n + 1 fits. */
#[Kernel]
function collatz(#[UInt32] int $n): int
{
    for ($i = 0; $i < 8; ++$i) {
        $n = step($n);
    }
    return bits($n) << 2;
}

function inRange(float $x): bool
{
    return $x >= 0.25 && $x < 0.75;
}

#[Kernel]
function selected(float $x): bool
{
    return inRange($x) && !is_nan($x);
}

function mix(int $a, int $b): int
{
    return \Photon\u64\rotl($a ^ $b, 13) ^ ($a & $b);
}

#[Kernel, ConstantTime]
function keyed(int $secret, #[NotSecret] int $public): int
{
    return mix($secret, $public) ^ mix($public, 7);
}

/** An int argument converts to a float parameter, as in PHP. */
#[Kernel]
function halfOf(int $n): float
{
    return lerp(0, $n, 0.5);
}
