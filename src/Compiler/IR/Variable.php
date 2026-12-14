<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class Variable extends Expression
{
    public function __construct(
        Position $position,
        ScalarType $type,
        public string $name,
    ) {
        parent::__construct($position, $type);
    }
}
