<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

final readonly class ReturnStatement extends Statement
{
    public function __construct(
        Position $position,
        public Expression $value,
    ) {
        parent::__construct($position);
    }
}
