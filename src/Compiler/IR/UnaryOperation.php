<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class UnaryOperation extends Expression
{
    public function __construct(
        Position $position,
        ScalarType $type,
        public Unary $operator,
        public Expression $operand,
    ) {
        parent::__construct($position, $type);
    }
}
