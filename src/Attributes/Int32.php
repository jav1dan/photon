<?php

declare(strict_types=1);

namespace Photon\Attributes;

/** An int kernel parameter holding a signed 32-bit value: -0x80000000 through 0x7FFFFFFF. */
#[\Attribute(\Attribute::TARGET_PARAMETER)]
final class Int32 extends Range
{
    public function __construct()
    {
        parent::__construct(-0x80000000, 0x7FFFFFFF);
    }
}
