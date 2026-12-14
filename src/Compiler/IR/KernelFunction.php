<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class KernelFunction
{
    /**
     * @param list<Parameter> $parameters
     * @param list<Statement> $body
     * @param list<string>|null $public Public parameter names of a constant-time kernel, or null.
     */
    public function __construct(
        public Position $position,
        public string $name,
        public array $parameters,
        public ScalarType $returnType,
        public array $body,
        public ?array $public = null,
    ) {
    }
}
