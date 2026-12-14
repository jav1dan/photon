<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

abstract readonly class Expression
{
    public function __construct(public Position $position, public ScalarType $type)
    {
    }
}
