<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Memory\Buffer;

/**
 * An odd modulus above 1 with its Montgomery context on the backend, from
 * BigIntegers::modulus(). Reuse it for every operation with the same
 * modulus, and release it when done.
 */
final class Modulus
{
    /** @internal */
    public function __construct(
        /** The modulus as lowercase 0x-prefixed hex. */
        public readonly string $hex,
        /** @internal m, R^2 mod m and -m^-1 mod 2^64 as UInt64 limbs. */
        public readonly Buffer $context,
        public readonly int $bits,
    ) {
    }

    public function release(): void
    {
        $this->context->release();
    }
}
