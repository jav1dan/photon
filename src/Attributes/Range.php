<?php

declare(strict_types=1);

namespace Photon\Attributes;

/**
 * Declares the values an int kernel parameter takes. The compiler uses the
 * range to prove that `+`, `-` and `*` cannot overflow, and both backends
 * reject an argument outside it before the kernel uses it.
 */
#[\Attribute(\Attribute::TARGET_PARAMETER)]
class Range
{
    public function __construct(public readonly int $min, public readonly int $max)
    {
    }
}
