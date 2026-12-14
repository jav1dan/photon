<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class BinaryOperation extends Expression
{
    public function __construct(
        Position $position,
        public Arithmetic $operator,
        public Expression $left,
        public Expression $right,
        ?ScalarType $type = null,
    ) {
        // + - * are integer when the frontend proved that they cannot overflow.
        parent::__construct($position, $type ?? ($operator->isInteger() ? ScalarType::Int64 : ScalarType::Float64));
    }
}
