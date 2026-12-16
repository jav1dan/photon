<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

/**
 * `(int)` of a float, as PHP converts: toward zero, NaN and infinities to
 * 0, and other floats outside the int range modulo 2^64.
 */
final readonly class Truncation extends Expression
{
    public function __construct(Position $position, public Expression $operand)
    {
        parent::__construct($position, ScalarType::Int64);
    }
}
