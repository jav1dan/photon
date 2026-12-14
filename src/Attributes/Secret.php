<?php

declare(strict_types=1);

namespace Photon\Attributes;

/**
 * A secret kernel parameter. A kernel with a secret parameter is constant-time:
 * its other parameters are public unless the kernel also has #[ConstantTime].
 */
#[\Attribute(\Attribute::TARGET_PARAMETER)]
final class Secret
{
}
