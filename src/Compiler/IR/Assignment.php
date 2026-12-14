<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

final readonly class Assignment extends Statement
{
    public function __construct(
        Position $position,
        public Variable $target,
        public Expression $value,
    ) {
        parent::__construct($position);
    }
}
