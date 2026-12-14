<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class Parameter
{
    public function __construct(
        public Position $position,
        public string $name,
        public ScalarType $type,
    ) {
    }
}
