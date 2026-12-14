<?php

declare(strict_types=1);

namespace Photon\Attributes;

/** An int kernel parameter holding a unsigned 32-bit value: 0 through 0xFFFFFFFF. */
#[\Attribute(\Attribute::TARGET_PARAMETER)]
final class UInt32 extends Range
{
    public function __construct()
    {
        parent::__construct(0, 0xFFFFFFFF);
    }
}
