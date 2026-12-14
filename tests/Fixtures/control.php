<?php

declare(strict_types=1);

namespace Analysis;

use Photon\Attributes\Kernel;

use function sqrt as root;

throw new \LogicException('IR fixtures must only be parsed');

#[Kernel]
function series(float $x, float $y, float $z): float
{
    $value = -$x;
    $ok = $y !== 0.0 && !($x < $z);
    if ($x === 0.0) {
        $ok = false;
    }
    if ($ok || $z > $x) {
        $value /= $y;
    } elseif ($y <= $z) {
        $value *= 2;
    } else {
        $value -= 1.0;
    }
    for ($i = 2; $i >= -1; $i--) {
        $value += sin($z * $i);
    }
    return root($value) + pow($x, 2);
}

#[Kernel]
function zero(float $x): float
{
    // @phpstan-ignore smaller.alwaysFalse (exercise a zero-trip loop)
    for ($i = 5; $i < 3; ++$i) {
        $x += 1;
    }
    return $x + $i;
}

#[Kernel]
function updated(float $x, float $y): float
{
    $x += 0.5;
    return $x + $y;
}
