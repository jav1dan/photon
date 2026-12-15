<?php

declare(strict_types=1);

namespace Photon\Attributes;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

/**
 * Marks an array parameter as a read-only lookup table, such as an S-box or
 * a sampled curve. Every index reads the whole buffer passed for it, so it
 * may have any length, and $table[$k] reads element $k. The index must be
 * an int, and an index outside the table stops the kernel with an error, as
 * PHP warns about an undefined array key.
 *
 * The type names the element type of the buffer, as a constant such as
 * #[Table(IntegerType::UInt8)]. Int tables read ints within the range of
 * that type, and float tables read floats.
 *
 * Constant-time kernels reject secret indexes, because the address of a
 * table read reaches the memory system.
 */
#[\Attribute(\Attribute::TARGET_PARAMETER)]
final class Table
{
    public function __construct(public readonly FloatType|IntegerType $type)
    {
    }
}
