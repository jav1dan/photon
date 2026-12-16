<?php

declare(strict_types=1);

namespace Geometry;

/** Plain functions that kernels in another file call. */
function lerp(float $a, float $b, float $t): float
{
    return $a + ($b - $a) * $t;
}

function clamp(float $x, float $low, float $high): float
{
    return max($low, min($high, $x));
}

function length(float $x, float $y): float
{
    return sqrt(square($x) + square($y));
}

function square(float $x): float
{
    return $x * $x;
}
