<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

final readonly class IfStatement extends Statement
{
    /**
     * @param list<Statement> $then
     * @param list<Statement> $else
     */
    public function __construct(
        Position $position,
        public Expression $condition,
        public array $then,
        public array $else,
    ) {
        parent::__construct($position);
    }
}
