<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class TypeConversion extends Expression
{
    public function __construct(
        Position $position,
        public Expression $operand,
    ) {
        parent::__construct($position, ScalarType::Float64);
    }
}
