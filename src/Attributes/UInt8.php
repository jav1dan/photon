<?php

declare(strict_types=1);

namespace Photon\Attributes;

/** An int kernel parameter holding a unsigned 8-bit value: 0 through 0xFF. */
#[\Attribute(\Attribute::TARGET_PARAMETER)]
final class UInt8 extends Range
{
    public function __construct()
    {
        parent::__construct(0, 0xFF);
    }
}
