<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

/** Both parameter slots and the return value are statically Float64. */
final readonly class Float64Addition
{
    public function __construct(
        public string $function,
        public string $file,
        public int $line,
        public bool $reversed,
    ) {
    }
}
