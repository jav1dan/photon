<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

final readonly class ForLoop extends Statement
{
    /**
     * @param list<Statement> $body
     */
    public function __construct(
        Position $position,
        public Variable $counter,
        public int $first,
        public int $step,
        public int $iterations,
        public array $body,
    ) {
        parent::__construct($position);
    }
}
