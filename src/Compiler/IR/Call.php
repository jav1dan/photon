<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

/** A call of a user function from KernelFunction::$helpers. */
final readonly class Call extends Expression
{
    /** @param list<Expression> $arguments */
    public function __construct(
        Position $position,
        ScalarType $type,
        public string $function,
        public array $arguments,
    ) {
        parent::__construct($position, $type);
    }
}
