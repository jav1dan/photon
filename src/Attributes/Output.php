<?php

declare(strict_types=1);

namespace Photon\Attributes;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

/**
 * Element type of the buffer that a map stores the kernel's results in. An
 * int result needs an IntegerType and a float result a FloatType; a bool
 * result accepts either and stores 1 and 0. Without it, maps use the
 * backend type when the result kind matches and Float64 or Int64 otherwise.
 * Filters, reductions and fused map-reduce ignore it.
 *
 * Write the type as a constant, such as #[Output(IntegerType::UInt8)].
 */
#[\Attribute(\Attribute::TARGET_FUNCTION)]
final class Output
{
    public function __construct(public readonly FloatType|IntegerType $type)
    {
    }
}
