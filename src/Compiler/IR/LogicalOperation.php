<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class LogicalOperation extends Expression
{
    public function __construct(
        Position $position,
        public Logic $operator,
        public Expression $left,
        public Expression $right,
    ) {
        parent::__construct($position, ScalarType::Boolean);
    }
}
