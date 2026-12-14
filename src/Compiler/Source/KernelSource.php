<?php

declare(strict_types=1);

namespace Photon\Compiler\Source;

use PhpParser\Node\Stmt\Function_;

final readonly class KernelSource
{
    /** @param array<string, true> $declarations Case-folded names in the source file. */
    public function __construct(
        public string $file,
        public Function_ $function,
        public array $declarations,
    ) {
    }
}
