<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

abstract readonly class Statement
{
    public function __construct(public Position $position)
    {
    }
}
