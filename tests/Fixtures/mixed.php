<?php

declare(strict_types=1);

namespace Mixed;

use Photon\Attributes\Kernel;
use Photon\Attributes\UInt8;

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
