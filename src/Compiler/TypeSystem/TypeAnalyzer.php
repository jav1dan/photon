<?php

declare(strict_types=1);

namespace Photon\Compiler\TypeSystem;

use PhpParser\Node\Identifier;
use PhpParser\Node\Stmt\Function_;
use Photon\Exception\CompilationException;

final class TypeAnalyzer
{
    public function check(Function_ $function, string $file): void
    {
        foreach ([$function->returnType, ...array_map(static fn ($p) => $p->type, $function->params)] as $type) {
            if (!$type instanceof Identifier || strtolower($type->name) !== 'float') {
                throw new CompilationException('PHT2001', $file, $function->getStartLine(), 'Expected float types');
            }
        }
    }
}
