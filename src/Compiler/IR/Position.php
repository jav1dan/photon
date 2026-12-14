<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

final readonly class Position
{
    public function __construct(public string $file, public int $line)
    {
    }
}
