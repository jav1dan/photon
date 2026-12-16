<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

final readonly class KernelFunction
{
    /**
     * @param list<Parameter> $parameters
     * @param list<Statement> $body
     * @param list<string>|null $public Public parameter names of a constant-time kernel, or null.
     * @param array<string, KernelFunction> $helpers User functions that the kernel calls, directly or
     *        through each other, by name. A function precedes the functions that call it.
     */
    public function __construct(
        public Position $position,
        public string $name,
        public array $parameters,
        public ScalarType $returnType,
        public array $body,
        public ?array $public = null,
        /** Output element type of maps, from #[Output], or null for the default. */
        public FloatType|IntegerType|null $output = null,
        public array $helpers = [],
    ) {
    }
}
