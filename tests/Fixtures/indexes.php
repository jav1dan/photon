<?php

declare(strict_types=1);

namespace Indexes;

use Photon\Attributes\Column;
use Photon\Attributes\ConstantTime;
use Photon\Attributes\Kernel;
use Photon\Attributes\Row;

#[Kernel]
function scaled(#[Row] int $row, #[Column] int $column, float $x): float
{
    return $x * (float) ($row + 1) + (float) $column;
}

/** Keep the lower triangle, diagonal included. */
#[Kernel]
function lower(float $x, #[Row] int $row, #[Column] int $column): float
{
    if ($column > $row) {
        return 0.0;
    }
    return $x;
}

#[Kernel]
function position(float $x, #[Column] int $index): float
{
    return $x + (float) $index;
}

#[Kernel]
function evenIndex(float $x, #[Column] int $index): bool
{
    return ($index & 1) === 0;
}

#[Kernel]
function checker(#[Row] int $row, #[Column] int $column, int $seed): int
{
    return ($row * 65536 + $column) ^ $seed;
}

#[Kernel, ConstantTime]
function masked(int $key, #[Column] int $index): int
{
    return $key ^ $index;
}

#[Kernel]
function rowOnly(#[Row] int $row, float $x): float
{
    return $row === 0 ? $x : -$x;
}

#[Kernel]
function indexFirst(#[Column] int $index, float $x): bool
{
    return $index > 0 && $x > 0.0;
}
