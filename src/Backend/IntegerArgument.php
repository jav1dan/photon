<?php

declare(strict_types=1);

namespace Photon\Backend;

/** @internal An int scalar broadcast to every index of an integer map. */
final readonly class IntegerArgument
{
    public function __construct(public int $value)
    {
    }
}
