<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Compiler\IR\KernelFunction;
use Photon\Compiler\Lowering\Compiler;

/** A file-backed, loaded PHP function validated before either backend can run it. */
final readonly class KernelDefinition
{
    public KernelFunction $ir;
    public int $arity;

    public function __construct(string $function, Compiler $compiler = new Compiler())
    {
        $this->ir = $compiler->compile($function);
        $this->arity = count($this->ir->parameters);
    }
}
