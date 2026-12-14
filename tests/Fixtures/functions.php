<?php

declare(strict_types=1);

namespace First;

use Photon\Attributes\Kernel;

#[Kernel]
function add(float $class, float $out): float
{
    return $class + $out;
}

function plain(float $a, float $b): float
{
    return $a + $b;
}

#[Kernel]
function wrong(int $a, float $b): float
{
    return $a + $b;
}

#[Kernel]
function extra(float $a, float $b): float
{
    echo 'side effect';
    return $a + $b;
}

#[Kernel]
function duplicate(float $a, float $b): float
{
    return $a + $a;
}

#[Kernel]
function subtract(float $a, float $b): float
{
    return $a - $b;
}

#[Kernel]
function reference(float &$a, float $b): float
{
    return $a + $b;
}

#[Kernel]
function single(float $a): float
{
    return $a + $a;
}

namespace Second;

#[\Photon\Attributes\Kernel]
function add(float $x, float $y): float
{
    return $y + $x;
}

#[\Photon\Attributes\Kernel, \Deprecated]
function badAttribute(float $x, float $y): float
{
    return $x + $y;
}

#[\Photon\Attributes\Kernel]
function norm(float $x, float $y): float
{
    return sqrt($x * $x + $y * $y);
}
