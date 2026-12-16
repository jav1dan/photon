<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

/** `$condition ? $then : $else`, which evaluates only the selected operand. */
final readonly class Conditional extends Expression
{
    public function __construct(
        Position $position,
        ScalarType $type,
        public Expression $condition,
        public Expression $then,
        public Expression $else,
    ) {
        parent::__construct($position, $type);
    }
}
