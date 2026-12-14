<?php

declare(strict_types=1);

namespace Photon\Attributes;

/** A public parameter of a #[ConstantTime] kernel, whose other parameters are secret. */
#[\Attribute(\Attribute::TARGET_PARAMETER)]
final class NotSecret
{
}
