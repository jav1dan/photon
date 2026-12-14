<?php

declare(strict_types=1);

namespace Photon\Compiler\Lowering;

use PhpParser\Node\Expr\Variable;
use Photon\Compiler\IR\Float64Addition;
use Photon\Compiler\Semantic\Analyzer;
use Photon\Compiler\Source\SourceResolver;
use Photon\Compiler\TypeSystem\TypeAnalyzer;
use Photon\Exception\CompilationException;

final readonly class Compiler
{
    public function __construct(
        private SourceResolver $source = new SourceResolver(),
        private Analyzer $semantic = new Analyzer(),
        private TypeAnalyzer $types = new TypeAnalyzer(),
    ) {
    }

    public function compile(string $name): Float64Addition
    {
        $node = $this->source->resolve($name);
        /** @var string $file */
        $file = $node->getAttribute('file');
        $sum = $this->semantic->validate($node, $file);
        $this->types->check($node, $file);
        $parameters = [];
        foreach ($node->params as $param) {
            if ($param->var instanceof Variable) {
                $parameters[] = $param->var->name;
            }
        }
        /** @var Variable $left */
        $left = $sum->left;
        /** @var Variable $right */
        $right = $sum->right;
        $order = [$left->name, $right->name];
        if ($order !== $parameters && $order !== array_reverse($parameters)) {
            throw new CompilationException('PHT1005', $file, $sum->getStartLine(), 'Add each parameter exactly once');
        }
        return new Float64Addition((string) $node->namespacedName, $file, $sum->getStartLine(), $order !== $parameters);
    }
}
