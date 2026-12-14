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

#[\Photon\Attributes\Kernel]
function guarded(float $x, float $y): float
{
    if ($y !== 0.0 && $x / $y > 0.0) {
        $result = $x / $y;
    } elseif ($y === 0.0 || $x / $y === 0.0) {
        $result = 0.0;
    } else {
        $result = -1.0;
    }
    return $result;
}

#[\Photon\Attributes\Kernel]
function divide(float $x, float $y): float
{
    return $x / $y;
}

#[\Photon\Attributes\Kernel]
function iterate(float $x, float $y, float $z): float
{
    $value = $x;
    for ($i = 2; $i >= -1; $i--) {
        $value += $y * $i;
    }
    return $value + $z * $i;
}

#[\Photon\Attributes\Kernel]
function math(float $x): float
{
    $a = abs($x) + sqrt($x) + sin($x) + cos($x) + tan($x);
    return $a + exp($x) + log($x) + log10($x) + pow($x, 2) + floor($x) + ceil($x);
}

#[\Photon\Attributes\Kernel]
function inverse(float $x, float $y): float
{
    return asin($x) + acos($x) + atan($x) + atan2($x, $y);
}

#[\Photon\Attributes\Kernel]
function hyperbolic(float $x): float
{
    $a = sinh($x) + cosh($x) + tanh($x);
    return $a + asinh($x) + acosh(abs($x) + 1.0) + atanh($x * 0.5);
}

#[\Photon\Attributes\Kernel]
function exponents(float $x): float
{
    return expm1($x) + log1p($x);
}

#[\Photon\Attributes\Kernel]
function nearest(float $x): float
{
    return round($x);
}

#[\Photon\Attributes\Kernel]
function remainder(float $x, float $y): float
{
    return fmod($x, $y);
}

#[\Photon\Attributes\Kernel]
function ratio(float $x, float $y): float
{
    return fdiv($x, $y);
}

#[\Photon\Attributes\Kernel]
function length(float $x, float $y): float
{
    return hypot($x, $y);
}

#[\Photon\Attributes\Kernel]
function angles(float $x): float
{
    return rad2deg(deg2rad($x)) + pi() * $x;
}

#[\Photon\Attributes\Kernel]
function smallest(float $x, float $y, float $z): float
{
    return min($x, $y, $z);
}

#[\Photon\Attributes\Kernel]
function largest(float $x, float $y): float
{
    return max($x, $y);
}

#[\Photon\Attributes\Kernel]
function integers(float $x): float
{
    return round(2) + fmod(7, 4) + hypot(3, 4) + atan2(0, 1) + $x;
}

namespace Predicate;

#[\Photon\Attributes\Kernel]
function above(float $x, float $limit): bool
{
    return $x > $limit;
}

#[\Photon\Attributes\Kernel]
function inside(float $x, float $low, float $high): bool
{
    $inside = $x >= $low && $x <= $high;
    return $inside;
}

#[\Photon\Attributes\Kernel]
function always(float $x): bool
{
    return true;
}

#[\Photon\Attributes\Kernel]
function mismatch(float $x): bool
{
    // @phpstan-ignore return.type (rejected by the type checker)
    return $x;
}

#[\Photon\Attributes\Kernel]
function integer(float $x): int
{
    return 1;
}

#[\Photon\Attributes\Kernel]
function ratioAbove(float $x, float $y): bool
{
    return $x / $y > 1.0;
}

#[\Photon\Attributes\Kernel]
function special(float $x): bool
{
    return is_nan($x) || is_infinite($x);
}

#[\Photon\Attributes\Kernel]
function finite(float $x): bool
{
    return is_finite($x);
}
