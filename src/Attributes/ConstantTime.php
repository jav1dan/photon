<?php

declare(strict_types=1);

namespace Photon\Attributes;

/**
 * Marks a kernel whose CUDA code must not branch, index memory or divide on
 * secret data. Every parameter is secret unless its name is listed as public.
 * The compiler checks the kernel source and the generated PTX. The guarantee
 * covers the code that Photon generates, not the hardware or the driver.
 * The CPU backend runs the PHP function and makes no timing guarantee.
 */
#[\Attribute(\Attribute::TARGET_FUNCTION)]
final readonly class ConstantTime
{
    /** @param list<string> $public Names of parameters that are not secret, without `$`. */
    public function __construct(public array $public = [])
    {
    }
}
