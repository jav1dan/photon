<?php

declare(strict_types=1);

namespace Tables;

use Photon\Attributes\ConstantTime;
use Photon\Attributes\Kernel;
use Photon\Attributes\NotSecret;
use Photon\Attributes\Output;
use Photon\Attributes\Table;
use Photon\Attributes\UInt8;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

/**
 * Substitute each byte through a 256-entry table.
 *
 * @param list<int> $sbox
 */
#[Kernel, Output(IntegerType::UInt8)]
function substitute(#[UInt8] int $x, #[Table(IntegerType::UInt8)] array $sbox): int
{
    return $sbox[$x];
}

/**
 * Linear interpolation between samples $k and $k + 1 of a curve.
 *
 * @param list<float> $samples
 */
#[Kernel]
function curve(#[UInt8] int $k, float $t, #[Table(FloatType::Float64)] array $samples): float
{
    return $samples[$k] + ($samples[$k + 1] - $samples[$k]) * $t;
}

/**
 * Gather values by an index buffer.
 *
 * @param list<float> $values
 */
#[Kernel]
function gather(int $k, #[Table(FloatType::Float32)] array $values): float
{
    return $values[$k] * 2.0;
}

/**
 * Combine two tables: the low byte indexes the first, the result plus one indexes the second.
 *
 * @param list<int> $first
 * @param list<int> $second
 */
#[Kernel]
function chain(int $x, #[Table(IntegerType::UInt8)] array $first, #[Table(IntegerType::Int32)] array $second): int
{
    return $second[$first[$x & 0xFF] + 1] + $first[0];
}

/**
 * Public table indexes are allowed in constant-time kernels; the table itself may be secret.
 *
 * @param list<int> $keys
 */
#[Kernel, ConstantTime]
function keyed(#[NotSecret] int $round, #[Table(IntegerType::UInt32)] array $keys, int $block): int
{
    return ($block ^ $keys[$round]) & 0xFFFFFFFF;
}

/**
 * Keep values whose low byte is marked in a 256-entry set.
 *
 * @param list<int> $set
 */
#[Kernel]
function member(int $x, #[Table(IntegerType::UInt8)] array $set): bool
{
    return $set[$x & 0xFF] !== 0;
}
