<?php

declare(strict_types=1);

namespace Photon\Backend;

/** @internal A whole buffer that every index of a kernel reads as a lookup table. */
final readonly class TableArgument
{
    public function __construct(public int|string $data, public int $length)
    {
    }
}
