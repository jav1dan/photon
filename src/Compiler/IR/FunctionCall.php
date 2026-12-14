<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class FunctionCall extends Expression
{
    /**
     * @param list<Expression> $arguments
     */
    public function __construct(
        Position $position,
        public string $name,
        public array $arguments,
        ScalarType $type = ScalarType::Float64,
    ) {
        parent::__construct($position, $type);
    }
}
