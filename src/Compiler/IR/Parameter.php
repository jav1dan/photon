<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class Parameter
{
    /** @param array{int, int}|null $range Declared inclusive range of an int parameter. */
    public function __construct(
        public Position $position,
        public string $name,
        public ScalarType $type,
        public ?array $range = null,
    ) {
    }
}
